"""Semantic segmentation (SAM 2) Set-of-Mark (SoM) visual prompt generator.

Supports three modes:
  - som_sparse: full-image SoM with coarser mask grid (less clutter)
  - som_dense:  full-image SoM with denser mask grid (to study visual-clutter hallucination)
  - local_som:  ROI-restricted SoM guided by GroundingDINO boxes in results/meta/grounding_boxes.json

Usage:
  python scripts/seg/run_sam2_som.py --mode som_dense --mock
  python scripts/seg/run_sam2_som.py --mode som_sparse
  python scripts/seg/run_sam2_som.py --mode local_som
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.common.io_utils import (
    get_data_dir,
    load_config,
    load_env,
    load_samples,
    read_json,
    resolve_data_path,
    set_seed,
    write_json,
)

# Distinct high-contrast RGB palette for SoM masks
_PALETTE = [
    (230, 57, 70),
    (29, 120, 116),
    (69, 123, 157),
    (244, 162, 97),
    (131, 56, 236),
    (42, 157, 143),
    (231, 111, 81),
    (58, 134, 255),
    (255, 0, 110),
    (138, 201, 38),
]


def _overlay_som_masks(
    image: Image.Image,
    masks: List[np.ndarray],
    alpha: float = 0.35,
    draw_labels: bool = True,
) -> Tuple[Image.Image, float]:
    """Overlay translucent colored masks and numbered Set-of-Mark tags on an image."""
    base = np.array(image.convert("RGB"), dtype=np.float32)
    h, w = base.shape[:2]
    union_mask = np.zeros((h, w), dtype=bool)
    centroids: List[Tuple[int, int, int]] = []

    for idx, mask in enumerate(masks, start=1):
        m = np.asarray(mask, dtype=bool)
        if m.shape != (h, w):
            m = np.array(Image.fromarray(m.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)) > 0
        area = int(m.sum())
        if area < 32:
            continue
        union_mask |= m
        color = np.array(_PALETTE[(idx - 1) % len(_PALETTE)], dtype=np.float32)
        base[m] = base[m] * (1.0 - alpha) + color * alpha
        ys, xs = np.where(m)
        centroids.append((idx, int(xs.mean()), int(ys.mean())))

    out_img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    if draw_labels and centroids:
        draw = ImageDraw.Draw(out_img)
        for idx, cx, cy in centroids:
            label = str(idx)
            pad = 3
            tw = 7 * len(label)
            th = 11
            x0 = max(0, cx - tw // 2 - pad)
            y0 = max(0, cy - th // 2 - pad)
            x1 = min(w - 1, cx + tw // 2 + pad)
            y1 = min(h - 1, cy + th // 2 + pad)
            draw.rectangle([x0, y0, x1, y1], fill=(15, 23, 42), outline=(255, 255, 255), width=1)
            draw.text((x0 + pad, y0 + 1), label, fill=(255, 255, 255))

    coverage = float(union_mask.sum()) / float(h * w) if h * w > 0 else 0.0
    return out_img, round(coverage, 4)


def _generate_mock_masks(
    width: int,
    height: int,
    mode: str,
    boxes_norm: List[List[float]] | None = None,
) -> List[np.ndarray]:
    """Generate deterministic mock masks for offline pipeline verification."""
    masks: List[np.ndarray] = []
    if mode == "local_som" and boxes_norm:
        for b in boxes_norm[:3]:
            x1, y1, x2, y2 = [
                int(max(0, min(width - 1, b[0] * width))),
                int(max(0, min(height - 1, b[1] * height))),
                int(max(1, min(width, b[2] * width))),
                int(max(1, min(height, b[3] * height))),
            ]
            m = np.zeros((height, width), dtype=bool)
            m[y1:y2, x1:x2] = True
            masks.append(m)
        return masks

    grid = 3 if mode == "som_sparse" else 5
    step_y, step_x = height // grid, width // grid
    for r in range(grid):
        for c in range(grid):
            m = np.zeros((height, width), dtype=bool)
            y0, y1 = r * step_y + 4, min(height, (r + 1) * step_y - 4)
            x0, x1 = c * step_x + 4, min(width, (c + 1) * step_x - 4)
            if y1 > y0 and x1 > x0:
                m[y0:y1, x0:x1] = True
                masks.append(m)
    return masks


def _filter_masks_by_boxes(
    masks: List[np.ndarray],
    boxes_norm: List[List[float]],
    width: int,
    height: int,
    min_overlap: float = 0.25,
) -> List[np.ndarray]:
    """Keep and clip masks that overlap with GroundingDINO ROI boxes."""
    if not boxes_norm:
        return masks[:5]

    roi = np.zeros((height, width), dtype=bool)
    for b in boxes_norm:
        x1 = int(max(0, min(width - 1, b[0] * width)))
        y1 = int(max(0, min(height - 1, b[1] * height)))
        x2 = int(max(1, min(width, b[2] * width)))
        y2 = int(max(1, min(height, b[3] * height)))
        roi[y1:y2, x1:x2] = True

    kept: List[np.ndarray] = []
    for mask in masks:
        m = np.asarray(mask, dtype=bool)
        area = int(m.sum())
        if area == 0:
            continue
        inter = m & roi
        if (inter.sum() / area) >= min_overlap:
            kept.append(inter)

    # Fallback: if SAM produced no sub-mask inside ROI, return each box ROI itself
    if not kept:
        for b in boxes_norm[:3]:
            x1 = int(max(0, min(width - 1, b[0] * width)))
            y1 = int(max(0, min(height - 1, b[1] * height)))
            x2 = int(max(1, min(width, b[2] * width)))
            y2 = int(max(1, min(height, b[3] * height)))
            m = np.zeros((height, width), dtype=bool)
            m[y1:y2, x1:x2] = True
            kept.append(m)
    return kept


def _build_hf_mask_generator(model_id: str, points_per_side: int):
    """Initialize HuggingFace mask-generation pipeline (supports SAM 2 / SAM)."""
    import torch
    from transformers import pipeline

    device = 0 if torch.cuda.is_available() else -1
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    print(f"Loading segmentation model: {model_id} (device={device}, points_per_side={points_per_side})")
    return pipeline(
        "mask-generation",
        model=model_id,
        device=device,
        torch_dtype=dtype,
    )


def main() -> None:
    load_env()
    cfg = load_config()
    seg_cfg = cfg["visual_prompting"]["seg"]

    parser = argparse.ArgumentParser(description="Generate SAM 2 SoM segmentation visual prompts.")
    parser.add_argument(
        "--mode",
        type=str,
        default="som_dense",
        choices=["som_sparse", "som_dense", "local_som"],
    )
    parser.add_argument(
        "--model_id",
        type=str,
        default=os.environ.get("SAM2_CHECKPOINT_PATH", seg_cfg["model_id"]),
    )
    parser.add_argument("--alpha", type=float, default=seg_cfg["overlay_alpha"])
    parser.add_argument("--grounding_meta", type=str, default=str(REPO_ROOT / "results/meta/grounding_boxes.json"))
    parser.add_argument("--mock", action="store_true", help="Run offline mock mask generation without GPU weights")
    args = parser.parse_args()

    set_seed(cfg["project"]["seed"])
    samples = load_samples()
    data_dir = get_data_dir()

    grounding_meta: Dict[str, Any] = {}
    if args.mode == "local_som":
        gpath = Path(args.grounding_meta)
        if not gpath.exists():
            raise FileNotFoundError(
                f"local_som requires grounding boxes at {gpath}. "
                "Run `python scripts/grounding/run_grounding.py` first."
            )
        grounding_meta = read_json(gpath)

    points_per_side = (
        int(seg_cfg["sparse_points_per_side"])
        if args.mode == "som_sparse"
        else int(seg_cfg["dense_points_per_side"])
    )
    generator = None if args.mock else _build_hf_mask_generator(args.model_id, points_per_side)

    meta_out: Dict[str, Any] = {}
    out_subdir = f"cache/seg/{args.mode}"

    for sample in tqdm(samples, desc=f"Seg [{args.mode}]"):
        qid = sample["question_id"]
        img_entries: List[Dict[str, Any]] = []
        g_images = grounding_meta.get(qid, {}).get("images", [])

        for img_idx, rel_img in enumerate(sample["image_paths"]):
            src_path = resolve_data_path(rel_img)
            img = Image.open(src_path).convert("RGB")
            w, h = img.size

            boxes_norm: List[List[float]] = []
            if args.mode == "local_som" and img_idx < len(g_images):
                boxes_norm = [d["bbox_xyxy_norm"] for d in g_images[img_idx].get("detections", [])]

            if args.mock:
                masks = _generate_mock_masks(w, h, args.mode, boxes_norm=boxes_norm)
            else:
                outputs = generator(img, points_per_batch=64)
                raw_masks = [np.asarray(m, dtype=bool) for m in outputs.get("masks", [])]
                # Sort by area descending and cap to avoid extreme label clutter
                raw_masks.sort(key=lambda m: int(m.sum()), reverse=True)
                max_m = 12 if args.mode == "som_sparse" else 35
                masks = raw_masks[:max_m]
                if args.mode == "local_som":
                    masks = _filter_masks_by_boxes(masks, boxes_norm, w, h)

            rendered, coverage = _overlay_som_masks(
                img,
                masks,
                alpha=args.alpha,
                draw_labels=bool(seg_cfg.get("draw_som_labels", True)),
            )

            out_rel = f"{out_subdir}/{qid}_{img_idx}.jpg"
            out_abs = data_dir / out_rel
            out_abs.parent.mkdir(parents=True, exist_ok=True)
            rendered.save(out_abs, format="JPEG", quality=88)

            img_entries.append(
                {
                    "img_idx": img_idx,
                    "output_rel_path": out_rel,
                    "num_masks": len(masks),
                    "coverage_ratio": coverage,
                    "mask_summary": (
                        f"Mode={args.mode}: {len(masks)} labeled mask region(s) "
                        f"covering {int(coverage * 100)}% of image area."
                    ),
                }
            )

        meta_out[qid] = {"mode": args.mode, "images": img_entries}

    meta_path = REPO_ROOT / "results" / "meta" / f"seg_meta_{args.mode}.json"
    write_json(meta_path, meta_out)
    print(f"Saved segmentation metadata to {meta_path}")
    print(f"Rendered images saved under {data_dir / out_subdir}")


if __name__ == "__main__":
    main()
