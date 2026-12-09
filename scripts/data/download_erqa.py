"""Download FlagEval/ERQA, save local images, and create/sync configs/samples.json.

Usage:
  # First run (generates and freezes configs/samples.json):
  python scripts/data/download_erqa.py --num_samples 250 --seed 42

  # Teammates syncing exact same samples on their own GPU machines:
  python scripts/data/download_erqa.py --use_existing_manifest

  # Offline smoke test without downloading Hugging Face data:
  python scripts/data/download_erqa.py --mock
"""

from __future__ import annotations

import argparse
import os
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image, ImageDraw
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.common.io_utils import (
    get_data_dir,
    load_config,
    load_env,
    read_json,
    set_seed,
    write_json,
)
from scripts.common.metrics import normalize_gt_answer


def _create_mock_dataset(manifest_path: Path, data_dir: Path, num_samples: int = 12) -> None:
    """Create tiny synthetic ERQA samples for offline pipeline smoke testing."""
    raw_dir = data_dir / "raw_images"
    raw_dir.mkdir(parents=True, exist_ok=True)
    categories = [
        "Spatial Reasoning",
        "Trajectory Reasoning",
        "Action Reasoning",
        "State Estimation",
    ]
    answers = ["A", "B", "C", "D"]
    manifest: List[Dict[str, Any]] = []

    for i in range(num_samples):
        qid = f"mock_erqa_{i:04d}"
        qtype = categories[i % len(categories)]
        ans = answers[i % len(answers)]
        rel_img = f"raw_images/{qid}_0.jpg"
        img_path = data_dir / rel_img

        img = Image.new("RGB", (512, 384), color=(235, 240, 248))
        draw = ImageDraw.Draw(img)
        draw.rectangle([70, 90, 210, 250], fill=(220, 80, 70), outline=(40, 40, 40), width=3)
        draw.ellipse([280, 130, 420, 270], fill=(60, 140, 210), outline=(40, 40, 40), width=3)
        draw.text((20, 20), f"{qid} | {qtype}", fill=(20, 20, 20))
        img.save(img_path, format="JPEG", quality=88)

        manifest.append(
            {
                "question_id": qid,
                "question_type": qtype,
                "question": (
                    f"[MOCK] Regarding the red box and blue mug in the workspace ({qtype}), "
                    "which option is correct?\nA. Move left toward the red box\n"
                    "B. Move right toward the blue mug\nC. Stop immediately\nD. Lift upward"
                ),
                "answer": ans,
                "num_images": 1,
                "image_paths": [rel_img],
                "visual_indices": [0],
            }
        )

    write_json(manifest_path, manifest)
    print(f"[MOCK] Created {len(manifest)} synthetic samples at {manifest_path}")
    print(f"[MOCK] Saved images under {raw_dir}")


def _stratified_sample(rows: List[Dict[str, Any]], num_samples: int, seed: int) -> List[Dict[str, Any]]:
    """Deterministically sample rows stratified by question_type."""
    if num_samples <= 0 or num_samples >= len(rows):
        return sorted(rows, key=lambda x: str(x["question_id"]))

    rng = random.Random(seed)
    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        buckets[str(row.get("question_type", "Other"))].append(row)

    total = len(rows)
    selected: List[Dict[str, Any]] = []
    remainders: List[Dict[str, Any]] = []

    for qtype in sorted(buckets.keys()):
        group = sorted(buckets[qtype], key=lambda x: str(x["question_id"]))
        rng.shuffle(group)
        quota = max(1, int(round(num_samples * len(group) / total)))
        quota = min(quota, len(group))
        selected.extend(group[:quota])
        remainders.extend(group[quota:])

    if len(selected) > num_samples:
        rng.shuffle(selected)
        selected = selected[:num_samples]
    elif len(selected) < num_samples and remainders:
        rng.shuffle(remainders)
        selected.extend(remainders[: num_samples - len(selected)])

    return sorted(selected, key=lambda x: str(x["question_id"]))


def _save_pil_image(img: Any, out_path: Path, quality: int = 88) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not isinstance(img, Image.Image):
        img = Image.fromarray(img)
    if img.mode != "RGB":
        img = img.convert("RGB")
    img.save(out_path, format="JPEG", quality=quality)


def main() -> None:
    load_env()
    cfg = load_config()
    ds_cfg = cfg["dataset"]

    parser = argparse.ArgumentParser(description="Download and prepare FlagEval/ERQA dataset.")
    parser.add_argument("--hf_repo", type=str, default=ds_cfg["hf_repo"])
    parser.add_argument("--split", type=str, default=ds_cfg["split"])
    parser.add_argument("--num_samples", type=int, default=ds_cfg["num_samples"])
    parser.add_argument("--seed", type=int, default=cfg["project"]["seed"])
    parser.add_argument("--single_image_only", action="store_true", default=ds_cfg.get("single_image_only", False))
    parser.add_argument("--use_existing_manifest", action="store_true", help="Sync exact IDs from configs/samples.json")
    parser.add_argument("--manifest_path", type=str, default=str(REPO_ROOT / ds_cfg["manifest_path"]))
    parser.add_argument("--mock", action="store_true", help="Create tiny synthetic samples without downloading HF data")
    args = parser.parse_args()

    set_seed(args.seed)
    data_dir = get_data_dir()
    manifest_path = Path(args.manifest_path)

    if args.mock:
        _create_mock_dataset(manifest_path, data_dir, num_samples=min(args.num_samples, 16))
        return

    from datasets import load_dataset

    print(f"HF_ENDPOINT={os.environ.get('HF_ENDPOINT', '(default)')}")
    print(f"Loading dataset {args.hf_repo} (split={args.split}) ...")
    ds = load_dataset(args.hf_repo, split=args.split)

    # Index all examples by question_id
    all_rows: List[Dict[str, Any]] = []
    by_qid: Dict[str, Any] = {}
    for idx, item in enumerate(ds):
        qid = str(item.get("question_id", f"erqa_{idx:04d}"))
        images = item.get("images") or []
        if args.single_image_only and len(images) != 1:
            continue
        by_qid[qid] = item
        all_rows.append(
            {
                "question_id": qid,
                "question_type": str(item.get("question_type", "Other")),
            }
        )

    if args.use_existing_manifest:
        if not manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")
        existing = read_json(manifest_path)
        target_qids = [str(x["question_id"]) for x in existing]
        print(f"Syncing {len(target_qids)} frozen samples from {manifest_path} ...")
    else:
        sampled = _stratified_sample(all_rows, args.num_samples, args.seed)
        target_qids = [x["question_id"] for x in sampled]
        print(f"Stratified sampled {len(target_qids)} / {len(all_rows)} samples (seed={args.seed}).")

    manifest: List[Dict[str, Any]] = []
    type_counts: Dict[str, int] = defaultdict(int)
    jpeg_quality = int(ds_cfg.get("jpeg_quality", 88))

    for qid in tqdm(target_qids, desc="Exporting ERQA images"):
        if qid not in by_qid:
            print(f"[WARN] question_id={qid} missing in HF split; skipping.")
            continue
        item = by_qid[qid]
        images = item.get("images") or []
        rel_paths: List[str] = []

        for img_idx, pil_img in enumerate(images):
            rel_path = f"raw_images/{qid}_{img_idx}.jpg"
            out_path = data_dir / rel_path
            if not out_path.exists():
                _save_pil_image(pil_img, out_path, quality=jpeg_quality)
            rel_paths.append(rel_path)

        qtype = str(item.get("question_type", "Other"))
        type_counts[qtype] += 1
        manifest.append(
            {
                "question_id": qid,
                "question_type": qtype,
                "question": str(item.get("question", "")),
                "answer": normalize_gt_answer(str(item.get("answer", ""))),
                "num_images": len(rel_paths),
                "image_paths": rel_paths,
                "visual_indices": list(item.get("visual_indices") or list(range(len(rel_paths)))),
            }
        )

    if not args.use_existing_manifest:
        write_json(manifest_path, manifest)
        print(f"Saved frozen manifest to {manifest_path}")

    print("\nCategory distribution:")
    for k, v in sorted(type_counts.items()):
        print(f"  - {k}: {v}")
    print(f"All images ready under: {data_dir / 'raw_images'}")


if __name__ == "__main__":
    main()
