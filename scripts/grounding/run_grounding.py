"""Visual Grounding (GroundingDINO via HuggingFace Transformers) prompt generator.

Extracts candidate embodied object phrases from ERQA questions, runs zero-shot
grounding to obtain normalized BBoxes, renders boxed images & Top-1 zoom-in crops,
and exports lightweight `results/meta/grounding_boxes.json` for GitHub sync.

Usage:
  python scripts/grounding/run_grounding.py --mock
  python scripts/grounding/run_grounding.py --box_threshold 0.30 --text_threshold 0.25
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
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
    resolve_data_path,
    set_seed,
    write_json,
)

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


def _draw_boxes(image: Image.Image, detections: List[Dict[str, Any]]) -> Image.Image:
    out = image.copy().convert("RGB")
    w, h = out.size
    draw = ImageDraw.Draw(out)
    colors = [(239, 68, 68), (37, 99, 235), (16, 185, 129), (245, 158, 11), (139, 92, 246)]

    for idx, det in enumerate(detections):
        x1, y1, x2, y2 = det["bbox_xyxy_norm"]
        px1, py1, px2, py2 = int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h)
        color = colors[idx % len(colors)]
        draw.rectangle([px1, py1, px2, py2], outline=color, width=3)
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


def _load_grounding_dino(model_id: str):
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading GroundingDINO model: {model_id} on {device}")
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device)
    model.eval()
    return processor, model, device


def _run_dino_single(
    processor: Any,
    model: Any,
    device: str,
    image: Image.Image,
    phrases: List[str],
    box_threshold: float,
    text_threshold: float,
    max_boxes: int,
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
        x1, y1, x2, y2 = box
        dets.append(
            {
                "label": str(label).strip(),
                "score": round(float(score), 4),
                "bbox_xyxy_norm": [
                    round(max(0.0, min(1.0, x1 / w)), 4),
                    round(max(0.0, min(1.0, y1 / h)), 4),
                    round(max(0.0, min(1.0, x2 / w)), 4),
                    round(max(0.0, min(1.0, y2 / h)), 4),
                ],
            }
        )
    dets.sort(key=lambda d: d["score"], reverse=True)
    return dets[:max_boxes]


def main() -> None:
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
    parser.add_argument("--mock", action="store_true", help="Run offline mock grounding without GPU weights")
    args = parser.parse_args()

    set_seed(cfg["project"]["seed"])
    samples = load_samples()
    data_dir = get_data_dir()

    processor = model = device = None
    if not args.mock:
        processor, model, device = _load_grounding_dino(args.model_id)

    all_meta: Dict[str, Any] = {}
    pad_ratio = float(g_cfg.get("crop_padding_ratio", 0.12))

    for sample in tqdm(samples, desc="Grounding"):
        qid = sample["question_id"]
        phrases = extract_query_phrases(sample["question"])
        img_entries: List[Dict[str, Any]] = []

        for img_idx, rel_img in enumerate(sample["image_paths"]):
            src_path = resolve_data_path(rel_img)
            img = Image.open(src_path).convert("RGB")
            w, h = img.size

            if args.mock:
                dets = [
                    {"label": phrases[0], "score": 0.86, "bbox_xyxy_norm": [0.14, 0.23, 0.41, 0.65]},
                    {
                        "label": phrases[min(1, len(phrases) - 1)],
                        "score": 0.74,
                        "bbox_xyxy_norm": [0.55, 0.34, 0.82, 0.70],
                    },
                ][: args.max_boxes]
            else:
                dets = _run_dino_single(
                    processor,
                    model,
                    device,
                    img,
                    phrases,
                    args.box_threshold,
                    args.text_threshold,
                    args.max_boxes,
                )

            boxed_rel = f"cache/grounding/boxed/{qid}_{img_idx}.jpg"
            boxed_abs = data_dir / boxed_rel
            boxed_abs.parent.mkdir(parents=True, exist_ok=True)
            _draw_boxes(img, dets).save(boxed_abs, format="JPEG", quality=88)

            crop_rel = f"cache/grounding/crops/{qid}_{img_idx}_top1.jpg"
            has_crop = _save_top1_crop(img, dets, data_dir / crop_rel, pad_ratio=pad_ratio)

            img_entries.append(
                {
                    "img_idx": img_idx,
                    "boxed_rel_path": boxed_rel,
                    "crop_rel_path": crop_rel if has_crop else None,
                    "width": w,
                    "height": h,
                    "detections": dets,
                }
            )

        all_meta[qid] = {"query_phrases": phrases, "images": img_entries}

    out_json = REPO_ROOT / "results" / "meta" / "grounding_boxes.json"
    write_json(out_json, all_meta)
    print(f"Saved grounding boxes metadata to {out_json}")
    print(f"Boxed/cropped images saved under {data_dir / 'cache/grounding'}")


if __name__ == "__main__":
    main()
