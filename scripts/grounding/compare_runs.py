"""Compare two completed grounding runs on the same frozen samples."""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
from itertools import combinations
import json
import re
import sys
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.common.io_utils import get_data_dir, load_samples, read_json, write_json
from scripts.grounding.box_ops import box_area, box_iou
from scripts.grounding.phrase_extraction import question_stem


_METHODS = ("baseline", "improved")
_FLAGS = (
    "relevant_phrase_precision", "key_target_recall", "correct_key_object",
    "reference_object_omitted", "original_marking_obscured",
)


def image_stats(image, skipped, seconds):
    detections = image["detections"]
    coords = [item["bbox_xyxy_norm"] for item in detections]
    large = sum(box_area(box) >= 0.5 for box in coords)
    duplicates = sum(box_iou(first, second) >= 0.8 for first, second in combinations(coords, 2))
    return {
        "boxes": len(detections),
        "skipped": skipped,
        "crop": bool(image["crop_rel_path"]),
        "large_boxes": large,
        "duplicate_pairs": duplicates,
        "inference_seconds": seconds,
    }


def calculate_metrics(phrases, images, inference_seconds=None):
    def ratio(count, total):
        return count / total if total else None

    questions, total = len(phrases), len(images)
    skipped = sum(image["skipped"] for image in images)
    attempted = total - skipped
    detected = sum(image["boxes"] > 0 for image in images)
    boxes = sum(image["boxes"] for image in images)
    crops = sum(image["crop"] for image in images)
    large = sum(image["large_boxes"] > 0 for image in images)
    duplicate = sum(image["duplicate_pairs"] > 0 for image in images)
    if inference_seconds is None and all(
        image["skipped"] or image["inference_seconds"] is not None for image in images
    ):
        inference_seconds = sum(image["inference_seconds"] or 0 for image in images)
    return {
        "questions": questions,
        "phrases": sum(phrases),
        "mean_phrases_per_question": ratio(sum(phrases), questions),
        "images": total,
        "attempted_images": attempted,
        "skipped_images": skipped,
        "detected_images": detected,
        "undetected_images": total - detected,
        "attempted_without_detection": attempted - detected,
        "detection_rate_all_images": ratio(detected, total),
        "detection_rate_attempted_images": ratio(detected, attempted),
        "boxes": boxes,
        "mean_boxes_per_image": ratio(boxes, total),
        "successful_crops": crops,
        "crop_rate_all_images": ratio(crops, total),
        "crop_rate_detected_images": ratio(crops, detected),
        "images_with_large_boxes": large,
        "large_image_rate": ratio(large, total),
        "large_boxes": sum(image["large_boxes"] for image in images),
        "images_with_candidate_duplicates": duplicate,
        "candidate_duplicate_image_rate": ratio(duplicate, total),
        "candidate_duplicate_pairs": sum(image["duplicate_pairs"] for image in images),
        "inference_seconds_per_image": ratio(inference_seconds, total) if inference_seconds is not None else None,
        "inference_seconds_per_attempted_image": ratio(inference_seconds, attempted)
        if inference_seconds is not None else None,
    }


def write_csv(path, rows, mode="w"):
    with path.open(mode, newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def scores_text(image, skipped):
    if skipped:
        return "Skipped: no localizable phrases"
    return ", ".join(f"{det['label']} {det['score']:.3f}" for det in image["detections"]) or "No detection"


def comparison_image(data_dir, item, paths, scores, panel_size, font_size):
    panel_w, panel_h = panel_size
    margin = 12
    width = 5 * panel_w + 6 * margin
    font = ImageFont.load_default(size=font_size)
    lines = [f"{item['question_id']}  |  {item['question_type']}  |  img_idx {item['img_idx']}"]
    for line in (
        item["question"],
        f"Baseline phrases: {item['baseline_query_phrases']}",
        f"Improved phrases: {item['improved_query_phrases']}",
        f"Baseline detections: {scores[0]}",
        f"Improved detections: {scores[1]}",
    ):
        lines.extend(textwrap.wrap(line, width=(width - 2 * margin) // font_size))
    line_h = font_size + 5
    header_h = margin + len(lines) * line_h + 8
    canvas = Image.new("RGB", (width, header_h + line_h + panel_h + margin), "#f3f5f8")
    draw = ImageDraw.Draw(canvas)
    for index, line in enumerate(lines):
        draw.text((margin, margin + index * line_h), line, font=font, fill="#171e29")
    labels = ("Original", "Baseline boxes", "Improved boxes", "Baseline Top-1 crop", "Improved Top-1 crop")
    y = header_h + line_h
    for index, (path, label) in enumerate(zip(paths, labels)):
        x = margin + index * (panel_w + margin)
        draw.text((x, header_h), label, font=font, fill="#171e29")
        if path:
            with Image.open(data_dir / path) as source:
                panel = ImageOps.contain(source.convert("RGB"), panel_size, Image.Resampling.LANCZOS)
            canvas.paste(panel, (x + (panel_w - panel.width) // 2, y + (panel_h - panel.height) // 2))
        else:
            draw.rectangle((x, y, x + panel_w - 1, y + panel_h - 1), fill="#e4e9ef")
            result = scores[index - 3]
            status = result if result.startswith(("Skipped", "No detection")) else "Crop unavailable"
            draw.text((x + panel_w // 2, y + panel_h // 2), status, anchor="mm", font=font, fill="#314664")
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("improved")
    parser.add_argument("--references", type=Path, required=True, help="Question-stem references and baseline audit")
    args = parser.parse_args()
    if args.baseline == args.improved or not all(re.fullmatch(r"[A-Za-z0-9_-]+", name) for name in (args.baseline, args.improved)):
        parser.error("specify two distinct run names")

    data_dir = get_data_dir().resolve()
    run_root = data_dir / "cache" / "grounding_runs"
    baseline, run = [run_root / name for name in (args.baseline, args.improved)]
    states = [read_json(path / "summary.json") for path in (baseline, run)]
    expected_strategies = tuple(state["config"].get("phrase_strategy", "baseline") for state in states)
    if expected_strategies != _METHODS or any(state["mock"] for state in states):
        parser.error("expected a real baseline run and a real improved run")
    for key in ("model", "device"):
        if states[0][key] != states[1][key]:
            parser.error(f"runs differ in {key}")
    for key in ("model_id", "seed", "box_threshold", "text_threshold", "max_boxes", "crop_padding_ratio", "manifest_sha256"):
        if states[0]["config"][key] != states[1]["config"][key]:
            parser.error(f"runs differ in {key}")
    digest = sha256((REPO_ROOT / "configs/samples.json").read_bytes()).hexdigest()
    sample_ids = read_json(run / "sample_ids.json")
    if read_json(baseline / "sample_ids.json") != sample_ids or states[0]["config"]["manifest_sha256"] != digest:
        parser.error("runs must share the same ordered samples and current manifest")
    samples = {row["question_id"]: row for row in load_samples()}
    boxes = [read_json(path / "grounding_boxes.json") for path in (baseline, run)]
    refs = read_json(args.references)
    if set(refs) != {row["question_id"] for row in sample_ids}:
        parser.error("references must cover exactly the paired samples")
    skipped = [
        {(item["question_id"], item["img_idx"]): item["reason"] for item in state.get("skipped_image_details", [])}
        for state in states
    ]

    comparisons = run / "paired_comparisons"
    comparisons.mkdir(exist_ok=True)
    phrases, images, manual, pages = [], [], [], []
    for row in sample_ids:
        qid = row["question_id"]
        sample = samples[qid]
        entries = [output[qid] for output in boxes]
        stem = question_stem(sample["question"])
        refs_for_question, categories, explanation = refs[qid]
        phrase_row = {"question_id": qid, "question_type": row["question_type"], "question": stem}
        for method, entry in zip(_METHODS, entries):
            phrase_row[f"{method}_query_phrases"] = json.dumps(entry["query_phrases"], ensure_ascii=False)
        phrases.append({
            **phrase_row,
            "num_images": row["num_images"],
            "baseline_phrase_count": len(entries[0]["query_phrases"]),
            "improved_phrase_count": len(entries[1]["query_phrases"]),
            "candidate_relevant_phrases": json.dumps(refs_for_question, ensure_ascii=False),
            "baseline_failure_modes": categories,
            "baseline_analysis": explanation,
        })
        expected_indices = list(range(len(sample["image_paths"])))
        if any([image["img_idx"] for image in entry["images"]] != expected_indices for entry in entries):
            raise ValueError(f"image order differs from manifest for {qid}")

        for img_idx, raw in enumerate(sample["image_paths"]):
            pair = [entry["images"][img_idx] for entry in entries]
            if (pair[0]["width"], pair[0]["height"]) != (pair[1]["width"], pair[1]["height"]):
                raise ValueError(f"image dimensions differ for {qid} image {img_idx}")
            stats, scores = [], []
            image_row = {**phrase_row, "img_idx": img_idx}
            for method, state, skip_reasons, image in zip(_METHODS, states, skipped, pair):
                reason = skip_reasons.get((qid, img_idx), "")
                seconds = state.get("image_inference_seconds", {}).get(qid, [None] * len(expected_indices))[img_idx]
                stat = image_stats(image, bool(reason), seconds)
                if reason and (stat["boxes"] or stat["crop"] or seconds is not None):
                    raise ValueError(f"skipped image has inference data for {qid} image {img_idx}")
                stats.append(stat)
                scores.append(scores_text(image, bool(reason)))
                image_row.update({f"{method}_{key}": value for key, value in stat.items()})
                image_row[f"{method}_skip_reason"] = reason
                image_row[f"{method}_detections"] = json.dumps(image["detections"], ensure_ascii=False)
            image_row["baseline_detected"] = stats[0]["boxes"] > 0
            image_row["improved_detected"] = stats[1]["boxes"] > 0
            paths = (raw, pair[0]["boxed_rel_path"], pair[1]["boxed_rel_path"], pair[0]["crop_rel_path"], pair[1]["crop_rel_path"])
            filename = comparisons / f"{qid}_{img_idx}.jpg"
            image_row["comparison_rel_path"] = filename.relative_to(data_dir).as_posix()
            images.append(image_row)
            manual.append({
                **phrase_row,
                "img_idx": img_idx,
                "candidate_relevant_phrases": json.dumps(refs_for_question, ensure_ascii=False),
                **{f"{method}_{flag}": "" for method in _METHODS for flag in _FLAGS},
                "better_method": "",
                "error_reason_notes": "",
                "comparison_rel_path": image_row["comparison_rel_path"],
            })
            comparison_image(data_dir, image_row, paths, scores, (640, 480), 22).save(filename, quality=94)
            pages.append(comparison_image(data_dir, image_row, paths, scores, (284, 200), 15))

    stat_keys = ("boxes", "skipped", "crop", "large_boxes", "duplicate_pairs", "inference_seconds")
    def group_metrics(phrase_rows, image_rows, use_run_timing=False):
        return {
            method: calculate_metrics(
                [row[f"{method}_phrase_count"] for row in phrase_rows],
                [{key: row[f"{method}_{key}"] for key in stat_keys} for row in image_rows],
                state["timing_seconds"]["inference_total"] if use_run_timing else None,
            )
            for method, state in zip(_METHODS, states)
        }

    def transitions(image_rows):
        return {
            "no_box_to_box": [
                {"question_id": row["question_id"], "img_idx": row["img_idx"]}
                for row in image_rows if not row["baseline_detected"] and row["improved_detected"]
            ],
            "box_to_no_box": [
                {"question_id": row["question_id"], "img_idx": row["img_idx"], "improved_skipped": row["improved_skipped"]}
                for row in image_rows if row["baseline_detected"] and not row["improved_detected"]
            ],
        }

    metrics = group_metrics(phrases, images, use_run_timing=True)
    for method, state in zip(_METHODS, states):
        for key in ("questions", "images", "boxes", "detected_images", "successful_crops"):
            if metrics[method][key] != state[key]:
                raise ValueError(f"{method} paired counts differ from summary for {key}")

    both_attempted = [row for row in images if not row["baseline_skipped"] and not row["improved_skipped"]]
    both_attempted_ids = {row["question_id"] for row in both_attempted}
    by_type = {}
    for qtype in sorted({row["question_type"] for row in phrases}):
        group_phrases = [row for row in phrases if row["question_type"] == qtype]
        group_images = [row for row in images if row["question_type"] == qtype]
        by_type[qtype] = {**group_metrics(group_phrases, group_images), "transitions": transitions(group_images)}
    write_json(run / "comparison_summary.json", {
        "manifest_sha256": digest,
        "run_names": {"baseline": args.baseline, "improved": args.improved},
        "model": states[1]["model"],
        "config": states[1]["config"],
        "large_box_area_threshold": 0.50,
        "duplicate_candidate_iou_threshold": 0.80,
        **metrics,
        "both_attempted": group_metrics(
            [row for row in phrases if row["question_id"] in both_attempted_ids], both_attempted,
        ),
        "transitions": transitions(images),
        "by_question_type": by_type,
    })
    write_csv(run / "phrase_comparison.csv", phrases)
    write_csv(run / "grounding_comparison.csv", images)
    try:
        write_csv(run / "manual_review.csv", manual, mode="x")
    except FileExistsError:
        print("Kept existing manual_review.csv")

    rows_per_page = 4
    for offset in range(0, len(pages), rows_per_page):
        page = pages[offset : offset + rows_per_page]
        sheet = Image.new("RGB", (page[0].width, sum(row.height for row in page)), "white")
        y = 0
        for panel in page:
            sheet.paste(panel, (0, y))
            y += panel.height
        sheet.save(run / f"paired_review_sheet_{offset // rows_per_page + 1:02d}.jpg", quality=92)
    print(f"Compared {len(phrases)} questions and {len(images)} images in {run}")


if __name__ == "__main__":
    main()
