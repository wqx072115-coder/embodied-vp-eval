"""Validate the formal GroundingDINO cache and generate the handoff statistics."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
from itertools import combinations
from pathlib import Path
import json
import math
import platform
import sys

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.common.io_utils import get_data_dir, load_samples, read_json, write_json
from scripts.grounding.box_ops import box_iou, normalize_label
from scripts.grounding.compare_runs import calculate_metrics, image_stats
from scripts.grounding.review_detection_runs import overlay_pixels
from scripts.grounding.run_grounding import _draw_boxes


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON key: {key}")
        result[key] = value
    return result


def validate_image(data, cache, sample, image, index, max_boxes, render_style):
    qid = sample["question_id"]
    where = f"{qid}/{index}"
    require(image["img_idx"] == index, f"image order mismatch: {where}")
    detections = image["detections"]
    require(isinstance(detections, list) and len(detections) <= max_boxes, f"box budget: {where}")
    for box in detections:
        label, score, coords = box["label"], box["score"], box["bbox_xyxy_norm"]
        require(isinstance(label, str) and bool(label.strip()), f"empty label: {where}")
        require(type(score) in (int, float) and math.isfinite(score) and 0 <= score <= 1, f"score: {where}")
        require(len(coords) == 4 and all(type(x) in (int, float) and math.isfinite(x) for x in coords), f"coordinates: {where}")
        x1, y1, x2, y2 = coords
        require(0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1, f"coordinate bounds/order: {where}")

    raw = data / sample["image_paths"][index]
    boxed = cache / "boxed" / f"{qid}_{index}.jpg"
    require(image["boxed_rel_path"] == boxed.relative_to(data).as_posix(), f"boxed path: {where}")
    require(boxed.resolve(strict=True) == boxed and boxed.is_file(), f"boxed path escaped cache: {where}")
    with Image.open(raw) as original, Image.open(boxed) as rendered:
        original = original.convert("RGB")
        rendered.load()
        require(original.size == rendered.size == (image["width"], image["height"]), f"image dimensions: {where}")

    crop = image["crop_rel_path"]
    if crop is not None:
        expected = cache / "crops" / f"{qid}_{index}_top1.jpg"
        require(bool(detections) and crop == expected.relative_to(data).as_posix(), f"crop path: {where}")
        require(expected.resolve(strict=True) == expected and expected.is_file(), f"crop path escaped cache: {where}")
        with Image.open(expected) as image_file:
            image_file.load()
    if not detections:
        require(crop is None and boxed.read_bytes() == raw.read_bytes(), f"raw fallback differs: {where}")
        return 0

    # Audit the footprint before JPEG encoding, then reproduce the cache bytes.
    overlay = _draw_boxes(original, detections, render_style)
    buffer = BytesIO()
    overlay.save(buffer, format="JPEG", quality=88)
    require(buffer.getvalue() == boxed.read_bytes(), f"rendered cache content mismatch: {where}")
    return overlay_pixels(original, overlay)


def subset_metrics(question_ids, metadata, per_image):
    selected = set(question_ids)
    images = [row for row in per_image if row["question_id"] in selected]
    phrases = [metadata[qid]["query_phrases"] for qid in question_ids]
    skipped = Counter(row["status"] for row in images if row["skipped"])
    metrics = calculate_metrics([len(items) for items in phrases], images)
    metrics.update({
        "attempted_questions": sum(bool(items) for items in phrases),
        "skipped_questions": sum(not items for items in phrases),
        "skip_reasons_images": dict(skipped),
        "skip_reasons_questions": {"no_localizable_phrases": sum(not items for items in phrases)},
        "attempted_without_detection_questions": sum(
            bool(metadata[qid]["query_phrases"]) and not any(im["detections"] for im in metadata[qid]["images"])
            for qid in question_ids
        ),
        "same_label_duplicate_images": sum(row["same_label_duplicate_pairs"] > 0 for row in images),
        "same_label_duplicate_pairs": sum(row["same_label_duplicate_pairs"] for row in images),
        "same_label_duplicate_image_rate": sum(row["same_label_duplicate_pairs"] > 0 for row in images) / len(images),
        "nms_removed_candidates": sum(row["nms_removed"] for row in images),
        "inference_seconds_total": sum(row["inference_seconds"] or 0.0 for row in images),
        "overlay_pixels": sum(row["overlay_pixels"] for row in images),
        "image_pixels": sum(row["image_pixels"] for row in images),
    })
    metrics["overlay_pixel_fraction"] = metrics["overlay_pixels"] / metrics["image_pixels"]
    return metrics


def main():
    data = get_data_dir().resolve()
    cache = data / "cache" / "grounding"
    destination = REPO_ROOT / "results" / "meta"
    boxes_path = destination / "grounding_boxes.json"
    metadata = json.loads(boxes_path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    state = read_json(cache / "summary.json")
    config = state["config"]
    diagnostic = read_json(destination / "grounding_diagnostic_subset.json")
    subset = diagnostic["samples"]
    samples = load_samples()
    expected = [
        {"question_id": row["question_id"], "question_type": row["question_type"], "num_images": len(row["image_paths"])}
        for row in samples
    ]
    expected_ids = [row["question_id"] for row in expected]
    require(len(samples) == len(set(expected_ids)) == 250, "frozen question count")
    require(sum(row["num_images"] for row in expected) == 362, "frozen image count")
    require(sum(row["num_images"] > 1 for row in expected) == 69, "frozen multi-image question count")
    require(list(metadata) == expected_ids and read_json(cache / "sample_ids.json") == expected, "frozen question/image order")
    diagnostic_ids = [row["question_id"] for row in subset]
    diagnostic_set = set(diagnostic_ids)
    require(subset == [row for row in expected if row["question_id"] in diagnostic_set], "diagnostic subset order")
    require(len(subset) == 24 and sum(row["num_images"] for row in subset) == 47, "diagnostic subset size")
    digest = sha256((REPO_ROOT / "configs/samples.json").read_bytes()).hexdigest()
    require(digest == config["manifest_sha256"] == diagnostic["selection"]["manifest_sha256"], "manifest checksum")
    require(state["mock"] is False and state["run_name"] is None and state["device"] == "cuda", "formal CUDA provenance")
    model = state["model"]
    require(model["parameter_device"].startswith("cuda:"), "model parameter device")
    require(config["limit"] is None and config["question_ids"] is None, "restricted run cannot be formal")
    required_config = {
        "model_id": "IDEA-Research/grounding-dino-tiny",
        "model_revision": "a2bb814dd30d776dcf7e30523b00659f4f141c71",
        "phrase_strategy": "option_aware", "seed": 42, "box_threshold": 0.30,
        "text_threshold": 0.25, "max_boxes": 5, "nms_iou": 0.80, "render_style": "low_clutter",
    }
    require(all(config[k] == value for k, value in required_config.items()), "official configuration")
    require(model["revision"] == config["model_revision"] and model["id"] == config["model_id"], "loaded model")
    skipped = {
        (item["question_id"], item["img_idx"]): item["reason"]
        for item in state["skipped_image_details"]
    }
    nms = {(item["question_id"], item["img_idx"]): item for item in read_json(cache / "nms_audit.json")}
    nms_keys = set()
    skipped_keys = set()
    per_image = []
    for sample in samples:
        qid = sample["question_id"]
        entry = metadata[qid]
        phrases = entry["query_phrases"]
        require(isinstance(phrases, list) and len(phrases) <= 5, f"query phrases: {qid}")
        require(all(isinstance(phrase, str) and phrase.strip() for phrase in phrases), f"invalid phrase: {qid}")
        require(len(entry["images"]) == len(sample["image_paths"]), f"image record count: {qid}")
        for index, image in enumerate(entry["images"]):
            key = qid, index
            elapsed = state["image_inference_seconds"][qid][index]
            detections = image["detections"]
            footprint = validate_image(data, cache, sample, image, index, config["max_boxes"], config["render_style"])
            if phrases:
                nms_keys.add(key)
                require(key not in skipped and math.isfinite(elapsed) and elapsed > 0, f"missing inference provenance: {key}")
                audit = nms[key]
                require(audit["candidates_after_nms"][: config["max_boxes"]] == detections, f"NMS output mismatch: {key}")
                removed = len(audit["removed"])
                require(len(audit["candidates_before"]) - len(audit["candidates_after_nms"]) == removed, f"NMS count: {key}")
                status = "detected" if detections else "inferred_no_detection"
            else:
                skipped_keys.add(key)
                require(skipped.get(key) == "no_localizable_phrases" and not detections and elapsed is None, f"invalid skip: {key}")
                removed = 0
                status = skipped[key]
            same_label_pairs = sum(
                normalize_label(a["label"]) == normalize_label(b["label"])
                and box_iou(a["bbox_xyxy_norm"], b["bbox_xyxy_norm"]) >= 0.8
                for a, b in combinations(detections, 2)
            )
            per_image.append({
                "question_id": qid, "img_idx": index, "status": status, "nms_removed": removed,
                "same_label_duplicate_pairs": same_label_pairs,
                "overlay_pixels": footprint, "image_pixels": image["width"] * image["height"],
                **image_stats(image, not phrases, elapsed),
            })

    require(nms_keys == set(nms) and skipped_keys == set(skipped), "extra/missing NMS or skip records")
    for folder, field in (("boxed", "boxed_rel_path"), ("crops", "crop_rel_path")):
        written = {entry.relative_to(data).as_posix() for entry in (cache / folder).iterdir()}
        referenced = {im[field] for entry in metadata.values() for im in entry["images"] if im[field]}
        require(written == referenced, f"stale or missing files in {folder}")

    groups = {
        "all": expected_ids,
        "development_subset": diagnostic_ids,
        "remaining_frozen_samples": [qid for qid in expected_ids if qid not in diagnostic_set],
    }
    statistics = {}
    for name, ids in groups.items():
        statistics[name] = {
            **subset_metrics(ids, metadata, per_image),
            "by_question_type": {
                qtype: subset_metrics([row["question_id"] for row in expected if row["question_id"] in ids and row["question_type"] == qtype], metadata, per_image)
                for qtype in sorted({row["question_type"] for row in expected if row["question_id"] in ids})
            },
            "by_image_count": {
                label: subset_metrics([row["question_id"] for row in expected if row["question_id"] in ids and (row["num_images"] > 1) == multi], metadata, per_image)
                for label, multi in (("single_image", False), ("multi_image", True))
            },
        }
    all_metrics = statistics["all"]
    for key in ("questions", "images", "phrases", "boxes", "detected_images", "skipped_images", "successful_crops"):
        require(all_metrics[key] == state[key], f"run summary mismatch: {key}")
    require(math.isclose(all_metrics["inference_seconds_total"], state["timing_seconds"]["inference_total"]), "inference timer totals")

    write_json(destination / "grounding_summary.json", {
        "manifest_sha256": digest,
        "groups": statistics,
        "timing_seconds_full_run": state["timing_seconds"],
        "cuda_peak_allocated_bytes": state["cuda_peak_allocated_bytes"],
        "cuda_peak_reserved_bytes": state["cuda_peak_reserved_bytes"],
        "no_box_images": [
            {key: row[key] for key in ("question_id", "img_idx", "status")}
            for row in per_image if row["boxes"] == 0
        ],
        "definitions": {
            "large_box": "Normalized area >= 0.50",
            "candidate_duplicate": "At least one box pair with IoU >= 0.80",
            "same_label_duplicate": "Candidate duplicate pair sharing the normalized label",
            "image_rates": "All images in the respective group unless explicitly conditioned on attempted/detected images",
            "overlay_pixel_fraction": "Pixels changed by the renderer before JPEG encoding / all original pixels in the group",
            "subset_timing": "Sum of synchronized per-image detector durations. Process timing and peak memory are shared run measurements.",
        },
    })
    write_json(destination / "grounding_run_config.json", {
        "config": config, "model": model, "device": state["device"], "mock": state["mock"],
        "environment": {name: version(name) for name in ("torch", "transformers", "pillow", "huggingface-hub")}
        | {"python": platform.python_version(), "cuda_runtime": model["cuda_runtime"]},
        "outputs": {
            "boxes": "results/meta/grounding_boxes.json",
            "boxed_under_proj_data_dir": "cache/grounding/boxed",
            "crops_under_proj_data_dir": "cache/grounding/crops",
        },
        "grounding_boxes_sha256": sha256(boxes_path.read_bytes()).hexdigest(),
    })
    print(f"Accepted {all_metrics['questions']} questions, {all_metrics['images']} images and {all_metrics['boxes']} boxes")


if __name__ == "__main__":
    main()
