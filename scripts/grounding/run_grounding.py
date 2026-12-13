"""Visual Grounding (GroundingDINO via HuggingFace Transformers) prompt generator.

Extracts candidate embodied object phrases from ERQA questions, runs zero-shot
grounding to obtain normalized BBoxes, renders boxed images & Top-1 zoom-in crops,
and exports lightweight `results/meta/grounding_boxes.json` for GitHub sync.

Usage:
  python scripts/grounding/run_grounding.py --mock --limit 3 --run_name smoke
  python scripts/grounding/run_grounding.py --box_threshold 0.30 --text_threshold 0.25
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import math
import os
import re
import sys
from pathlib import Path
from shutil import copyfile
from time import perf_counter
from typing import Any, Dict, List, Tuple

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
    set_seed,
    write_json,
)
from scripts.grounding.box_ops import suppress_same_label
from scripts.grounding.phrase_extraction import extract_improved_phrases
from scripts.grounding.option_phrases import extract_option_aware_phrases

# Common embodied / robotics scene keywords & stopwords for lightweight phrase extraction
_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "to", "of", "in", "on", "at",
    "for", "from", "with", "by", "about", "into", "through", "during", "before", "after",
    "above", "below", "between", "under", "again", "further", "then", "once", "here", "there",
    "when", "where", "why", "how", "all", "any", "both", "each", "few", "more", "most",
    "other", "some", "such", "no", "nor", "not", "only", "own", "same", "so", "than", "too",
    "very", "can", "will", "just", "should", "now", "which", "what", "who", "whom", "this",
    "that", "these", "those", "image", "images", "picture", "photo", "frame", "shown", "following",
    "option", "options", "answer", "correct", "best", "describe", "describes", "question",
    "trajectory", "action", "move", "moving", "left", "right", "up", "down", "front", "back",
    "mock", "regarding", "workspace", "next", "step", "would", "could", "does", "do",
}

_COLORS_AND_ADJS = {
    "red", "blue", "green", "yellow", "black", "white", "orange", "purple", "pink", "brown",
    "gray", "grey", "silver", "wooden", "metal", "plastic", "glass", "small", "large", "big",
    "open", "closed", "empty", "full", "top", "bottom", "left", "right",
}


def extract_query_phrases(question_text: str, max_phrases: int = 5) -> List[str]:
    """Extract lightweight object noun phrases from ERQA question stem."""
    # Keep question stem before ERQA "Choices: A. ..." or newline option list
    stem = re.split(r"(?:\bChoices\s*:|\n\s*[A-D][\.\)]\s+)", question_text, maxsplit=1)[0]
    tokens = re.findall(r"[a-zA-Z]+", stem.lower())

    phrases: List[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in _STOPWORDS or len(tok) <= 2:
            i += 1
            continue
        # Combine adjective/color + noun pair if present
        if tok in _COLORS_AND_ADJS and i + 1 < len(tokens) and tokens[i + 1] not in _STOPWORDS:
            phrase = f"{tok} {tokens[i + 1]}"
            i += 2
        else:
            phrase = tok
            i += 1
        if phrase not in phrases:
            phrases.append(phrase)
        if len(phrases) >= max_phrases:
            break

    if not phrases:
        phrases = ["object", "robot gripper", "table"]
    return phrases


def _draw_boxes(
    image: Image.Image, detections: List[Dict[str, Any]], style: str = "original",
) -> Image.Image:
    out = image.copy().convert("RGB")
    w, h = out.size
    draw = ImageDraw.Draw(out)
    colors = [(239, 68, 68), (37, 99, 235), (16, 185, 129), (245, 158, 11), (139, 92, 246)]
    width = max(1, min(2, round(min(w, h) / 600))) if style == "low_clutter" else 3

    for idx, det in enumerate(detections):
        x1, y1, x2, y2 = det["bbox_xyxy_norm"]
        px1, py1, px2, py2 = int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h)
        color = colors[idx % len(colors)]
        draw.rectangle([px1, py1, px2, py2], outline=color, width=width)
        if style == "low_clutter":
            continue
        tag = f"{det['label']} ({det['score']:.2f})"
        ty0 = max(0, py1 - 15)
        draw.rectangle([px1, ty0, min(w - 1, px1 + 7 * len(tag) + 6), ty0 + 15], fill=color)
        draw.text((px1 + 3, ty0 + 2), tag, fill=(255, 255, 255))
    return out


def _save_top1_crop(
    image: Image.Image,
    detections: List[Dict[str, Any]],
    out_path: Path,
    pad_ratio: float = 0.12,
) -> bool:
    if not detections:
        return False
    w, h = image.size
    x1, y1, x2, y2 = detections[0]["bbox_xyxy_norm"]
    bw, bh = (x2 - x1) * w, (y2 - y1) * h
    px1 = int(max(0, x1 * w - bw * pad_ratio))
    py1 = int(max(0, y1 * h - bh * pad_ratio))
    px2 = int(min(w, x2 * w + bw * pad_ratio))
    py2 = int(min(h, y2 * h + bh * pad_ratio))
    if px2 <= px1 + 4 or py2 <= py1 + 4:
        return False
    crop = image.crop((px1, py1, px2, py2))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    crop.save(out_path, format="JPEG", quality=90)
    return True


def _load_grounding_dino(model_id: str, revision: str | None = None):
    from huggingface_hub import try_to_load_from_cache
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    device = "cuda"
    print(f"Loading GroundingDINO model: {model_id} on {device}")
    processor = AutoProcessor.from_pretrained(model_id, revision=revision)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id, revision=revision).to(device)
    model.eval()
    revision = getattr(model.config, "_commit_hash", None) or revision
    if revision is None and not Path(model_id).is_dir():
        config_path = try_to_load_from_cache(model_id, "config.json")
        if isinstance(config_path, str):
            revision = Path(config_path).parent.name
    return processor, model, device, revision


def _run_dino_single(
    processor: Any,
    model: Any,
    device: str,
    image: Image.Image,
    phrases: List[str],
    box_threshold: float,
    text_threshold: float,
) -> List[Dict[str, Any]]:
    import torch

    text_prompt = ". ".join(phrases) + "."
    inputs = processor(images=image, text=text_prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)

    w, h = image.size
    # Compatible across transformers 4.45+ (threshold / box_threshold arg name)
    try:
        results = processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=box_threshold,
            text_threshold=text_threshold,
            target_sizes=[(h, w)],
        )[0]
    except TypeError:
        results = processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            target_sizes=[(h, w)],
        )[0]

    boxes = results["boxes"].cpu().tolist()
    scores = results["scores"].cpu().tolist()
    labels = results.get("text_labels") or results.get("labels") or []

    dets: List[Dict[str, Any]] = []
    for box, score, label in zip(boxes, scores, labels):
        if not all(math.isfinite(value) for value in (*box, score)):
            continue
        x1, y1, x2, y2 = box
        normalized = [
            round(max(0.0, min(1.0, x1 / w)), 4),
            round(max(0.0, min(1.0, y1 / h)), 4),
            round(max(0.0, min(1.0, x2 / w)), 4),
            round(max(0.0, min(1.0, y2 / h)), 4),
        ]
        if normalized[0] >= normalized[2] or normalized[1] >= normalized[3]:
            continue
        dets.append(
            {
                "label": str(label).strip(),
                "score": round(float(score), 4),
                "bbox_xyxy_norm": normalized,
            }
        )
    dets.sort(key=lambda d: d["score"], reverse=True)
    return dets


def main() -> None:
    started = perf_counter()
    load_env()
    cfg = load_config()
    g_cfg = cfg["visual_prompting"]["grounding"]

    parser = argparse.ArgumentParser(description="Run GroundingDINO visual grounding on ERQA samples.")
    parser.add_argument(
        "--model_id",
        type=str,
        default=os.environ.get("GROUNDING_DINO_MODEL_PATH", g_cfg["model_id"]),
    )
    parser.add_argument("--box_threshold", type=float, default=g_cfg["box_threshold"])
    parser.add_argument("--text_threshold", type=float, default=g_cfg["text_threshold"])
    parser.add_argument("--max_boxes", type=int, default=g_cfg["max_boxes_per_image"])
    parser.add_argument("--nms_iou", type=float, help="Same-label suppression IoU before --max_boxes")
    parser.add_argument("--render_style", choices=("original", "low_clutter"), default="original")
    parser.add_argument("--mock", action="store_true", help="Run offline mock grounding without GPU weights")
    parser.add_argument("--limit", type=int, help="Process at most this many selected questions")
    parser.add_argument("--question_ids", nargs="+", help="Select question IDs in frozen manifest order")
    parser.add_argument("--run_name", help="New directory under cache/grounding_runs")
    parser.add_argument("--phrase_strategy", choices=("baseline", "improved", "option_aware"), default="baseline")
    parser.add_argument("--model_revision", help="Pin the Hugging Face commit for the weights and processor")
    args = parser.parse_args()

    if (args.mock or args.limit is not None or args.question_ids) and args.run_name is None:
        parser.error("--mock, --limit and --question_ids require --run_name")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.nms_iou is not None and not 0 < args.nms_iou <= 1:
        parser.error("--nms_iou must be in (0, 1]")
    if args.run_name is not None and not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_name):
        parser.error("--run_name may only contain letters, digits, underscores and hyphens")

    samples = load_samples()
    if args.question_ids:
        requested = set(args.question_ids)
        unknown = requested - {sample["question_id"] for sample in samples}
        if unknown:
            parser.error(f"unknown question IDs: {', '.join(sorted(unknown))}")
        if len(requested) != len(args.question_ids):
            parser.error("--question_ids contains duplicates")
        samples = [sample for sample in samples if sample["question_id"] in requested]
    if args.limit is not None:
        samples = samples[: args.limit]
    if not samples:
        parser.error("no samples selected")

    data_dir = get_data_dir().resolve()
    output_dir = data_dir / "cache" / "grounding"
    out_json = REPO_ROOT / "results" / "meta" / "grounding_boxes.json"
    if args.run_name:
        output_dir = data_dir / "cache" / "grounding_runs" / args.run_name
        if output_dir.parent.resolve() != output_dir.parent:
            parser.error("named run output parents must not be symlinks")
        if output_dir.exists() or output_dir.is_symlink():
            parser.error(f"run output already exists: {output_dir}")
        out_json = output_dir / "grounding_boxes.json"

    if args.phrase_strategy == "option_aware":
        phrases_by_id = {}
        option_audit = {}
        for sample in samples:
            qid = sample["question_id"]
            phrases_by_id[qid], option_audit[qid] = extract_option_aware_phrases(sample["question"])
    else:
        extract = extract_query_phrases if args.phrase_strategy == "baseline" else extract_improved_phrases
        phrases_by_id = {sample["question_id"]: extract(sample["question"]) for sample in samples}
    first = next((sample for sample in samples if phrases_by_id[sample["question_id"]]), None)
    device = "mock" if args.mock else "cuda"
    model_info = None
    load_seconds = warmup_seconds = inference_seconds = render_seconds = 0.0
    seed = cfg["project"]["seed"]
    if not args.mock:
        import torch
        import transformers

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for real grounding; no CUDA device is visible")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    set_seed(seed)
    if args.run_name:
        output_dir.mkdir(parents=True, exist_ok=False)
        (output_dir / "boxed").mkdir()
        (output_dir / "crops").mkdir()
    else:
        (output_dir / "boxed").mkdir(parents=True, exist_ok=True)

    pad_ratio = float(g_cfg.get("crop_padding_ratio", 0.12))
    if not args.mock and first is not None:
        before = perf_counter()
        processor, model, device, revision = _load_grounding_dino(args.model_id, args.model_revision)
        torch.cuda.synchronize()
        load_seconds = perf_counter() - before
        model_info = {
            "id": args.model_id,
            "revision": revision,
            "model_class": type(model).__name__,
            "transformers_version": transformers.__version__,
            "torch_version": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "parameter_device": str(next(model.parameters()).device),
            "gpu": torch.cuda.get_device_name(),
        }
        with Image.open(data_dir / first["image_paths"][0]) as source:
            warmup_image = source.convert("RGB")
        before = perf_counter()
        _run_dino_single(
            processor, model, device, warmup_image, phrases_by_id[first["question_id"]],
            args.box_threshold, args.text_threshold,
        )
        torch.cuda.synchronize()
        warmup_seconds = perf_counter() - before
        print(f"CUDA warm-up complete in {warmup_seconds:.3f} s", flush=True)

    all_meta: Dict[str, Any] = {}
    sample_ids = []
    by_type: Dict[str, Dict[str, int]] = {}
    skipped_images = []
    nms_audit = []
    image_inference_seconds: Dict[str, List[float | None]] = {}

    for sample in tqdm(samples, desc="Grounding"):
        qid = sample["question_id"]
        phrases = phrases_by_id[qid]
        image_inference_seconds[qid] = []
        img_entries: List[Dict[str, Any]] = []
        qtype = sample["question_type"]
        sample_ids.append({"question_id": qid, "question_type": qtype, "num_images": len(sample["image_paths"])})
        counts = by_type.setdefault(
            qtype, dict(
                questions=0, images=0, detected_images=0, boxes=0, successful_crops=0,
                skipped_images=0, phrases=0,
            ),
        )
        counts["questions"] += 1
        counts["phrases"] += len(phrases)

        for img_idx, rel_img in enumerate(sample["image_paths"]):
            with Image.open(data_dir / rel_img) as source:
                img = source.convert("RGB")
            w, h = img.size

            elapsed = None
            if not phrases:
                dets = []
                counts["skipped_images"] += 1
                skipped_images.append({"question_id": qid, "img_idx": img_idx, "reason": "no_localizable_phrases"})
            elif args.mock:
                dets = [
                    {"label": phrases[0], "score": 0.86, "bbox_xyxy_norm": [0.14, 0.23, 0.41, 0.65]},
                    {
                        "label": phrases[min(1, len(phrases) - 1)],
                        "score": 0.74,
                        "bbox_xyxy_norm": [0.55, 0.34, 0.82, 0.70],
                    },
                ]
            else:
                torch.cuda.synchronize()
                before = perf_counter()
                dets = _run_dino_single(
                    processor,
                    model,
                    device,
                    img,
                    phrases,
                    args.box_threshold,
                    args.text_threshold,
                )
                torch.cuda.synchronize()
                elapsed = perf_counter() - before
                inference_seconds += elapsed
            image_inference_seconds[qid].append(elapsed)

            if args.nms_iou is not None and phrases:
                kept, removed = suppress_same_label(dets, args.nms_iou)
                nms_audit.append({
                    "question_id": qid,
                    "img_idx": img_idx,
                    "candidates_before": dets,
                    "candidates_after_nms": kept,
                    "removed": removed,
                })
                dets = kept
            dets = dets[: args.max_boxes]
            before = perf_counter()
            boxed_abs = output_dir / "boxed" / f"{qid}_{img_idx}.jpg"
            if dets:
                _draw_boxes(img, dets, args.render_style).save(boxed_abs, format="JPEG", quality=88)
            else:
                copyfile(data_dir / rel_img, boxed_abs)

            crop_abs = output_dir / "crops" / f"{qid}_{img_idx}_top1.jpg"
            has_crop = _save_top1_crop(img, dets, crop_abs, pad_ratio=pad_ratio)
            render_seconds += perf_counter() - before
            counts["images"] += 1
            counts["detected_images"] += bool(dets)
            counts["boxes"] += len(dets)
            counts["successful_crops"] += has_crop

            img_entries.append(
                {
                    "img_idx": img_idx,
                    "boxed_rel_path": boxed_abs.relative_to(data_dir).as_posix(),
                    "crop_rel_path": crop_abs.relative_to(data_dir).as_posix() if has_crop else None,
                    "width": w,
                    "height": h,
                    "detections": dets,
                }
            )

        all_meta[qid] = {"query_phrases": phrases, "images": img_entries}

    write_json(out_json, all_meta)
    write_json(output_dir / "sample_ids.json", sample_ids)
    totals = {key: sum(group[key] for group in by_type.values()) for key in counts}
    n_images = totals["images"]
    n_detected = totals["detected_images"]
    n_crops = totals["successful_crops"]
    n_attempted = n_images - totals["skipped_images"]
    summary = {
        "run_name": args.run_name,
        "mock": args.mock,
        "device": device,
        "model": model_info,
        "config": {
            "model_id": args.model_id,
            "model_revision": args.model_revision,
            "phrase_strategy": args.phrase_strategy,
            "seed": seed,
            "box_threshold": args.box_threshold,
            "text_threshold": args.text_threshold,
            "max_boxes": args.max_boxes,
            "nms_iou": args.nms_iou,
            "render_style": args.render_style,
            "crop_padding_ratio": pad_ratio,
            "limit": args.limit,
            "question_ids": args.question_ids,
            "manifest_sha256": sha256((REPO_ROOT / "configs/samples.json").read_bytes()).hexdigest(),
        },
        **totals,
        "undetected_images": n_images - n_detected,
        "detection_rate": n_detected / n_images,
        "detection_rate_attempted": n_detected / n_attempted if n_attempted else None,
        "skipped_image_details": skipped_images,
        "image_inference_seconds": image_inference_seconds,
        "mean_boxes_per_image": totals["boxes"] / n_images,
        "crop_rate_per_image": n_crops / n_images,
        "crop_success_rate_when_detected": n_crops / n_detected if n_detected else None,
        "by_question_type": by_type,
        "timing_seconds": {
            "model_load": load_seconds if model_info else None,
            "warmup": warmup_seconds if model_info else None,
            "inference_total": inference_seconds if not args.mock else None,
            "inference_per_image": inference_seconds / n_images if not args.mock else None,
            "inference_per_attempted_image": inference_seconds / n_attempted if model_info else None,
            "render_total": render_seconds,
            "end_to_end": perf_counter() - started,
        },
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated() if not args.mock else None,
        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved() if not args.mock else None,
    }
    if args.phrase_strategy == "option_aware":
        write_json(output_dir / "option_phrase_audit.json", option_audit)
    if args.nms_iou is not None:
        write_json(output_dir / "nms_audit.json", nms_audit)
    write_json(output_dir / "summary.json", summary)
    print(f"Saved grounding boxes metadata to {out_json}")
    print(f"Boxed/cropped images and run statistics saved under {output_dir}")


if __name__ == "__main__":
    main()
