"""Summarize the fixed-pilot threshold, NMS and rendering experiments."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
from itertools import combinations
import json
from pathlib import Path
from shutil import copyfile
import sys

from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.common.io_utils import get_data_dir, load_samples, read_json, write_json
from scripts.grounding.box_ops import box_area, box_iou, normalize_label
from scripts.grounding.compare_runs import calculate_metrics, image_stats, write_csv
from scripts.grounding.run_grounding import _draw_boxes

RUNS = {
    "threshold025": ("pilot_v3_threshold025", 0.25, None),
    "threshold030": ("pilot_phrase_v3", 0.30, None),
    "threshold035": ("pilot_v3_threshold035", 0.35, None),
    "nms": ("pilot_v3_nms", 0.30, 0.80),
}
REFERENCE = "threshold030"
REVIEW_IDS = {
    "ERQA_12", "ERQA_14", "ERQA_15", "ERQA_26", "ERQA_77", "ERQA_79",
    "ERQA_138", "ERQA_165", "ERQA_216", "ERQA_326", "ERQA_352", "ERQA_397",
}


def detection_key(box):
    return box["label"], tuple(box["bbox_xyxy_norm"]), box["score"]


def box_changes(reference, result):
    prior = Counter(map(detection_key, reference))
    current = Counter(map(detection_key, result))
    return {
        action: [{"label": label, "bbox_xyxy_norm": coords, "score": score, "count": count}
                 for (label, coords, score), count in difference.items()]
        for action, difference in (("added", current - prior), ("lost", prior - current))
    }


def labels(detections):
    return {normalize_label(box["label"]) for box in detections}


def overlay_pixels(original, rendered):
    bands = ImageChops.difference(original, rendered).split()
    return original.width * original.height - ImageChops.lighter(
        ImageChops.lighter(bands[0], bands[1]), bands[2],
    ).histogram()[0]


def render_pair(data, output, row, index, reference, skip):
    """Use fixed 0.30 detections to render the same boxes with fewer marks."""
    relative = row["image_paths"][index]
    raw = data / relative
    with Image.open(raw) as source:
        original = source.convert("RGB")
    assert original.size == (reference["width"], reference["height"])
    detections = reference["detections"]
    legacy = _draw_boxes(original, detections)
    minimal = _draw_boxes(original, detections, "low_clutter")
    boxed = output / "boxed" / f"{row['question_id']}_{index}.jpg"
    if skip:
        copyfile(raw, boxed)
    else:
        buffer = BytesIO()
        legacy.save(buffer, format="JPEG", quality=88)
        assert buffer.getvalue() == (data / reference["boxed_rel_path"]).read_bytes()
        minimal.save(boxed, format="JPEG", quality=88)
    return (
        {**reference, "boxed_rel_path": boxed.relative_to(data).as_posix()},
        overlay_pixels(original, legacy), overlay_pixels(original, minimal),
    )


def montage(data, title, panels, columns, panel_size=(340, 255)):
    width, height = panel_size
    gap, header = 10, 38
    rows = (len(panels) + columns - 1) // columns
    page = Image.new("RGB", (columns * (width + gap) + gap, header + rows * (height + 36)), "#f3f5f8")
    draw = ImageDraw.Draw(page)
    font = ImageFont.load_default(size=17)
    draw.text((gap, gap), title, font=font, fill="#172033")
    for index, (label, path) in enumerate(panels):
        x = gap + index % columns * (width + gap)
        y = header + index // columns * (height + 36)
        draw.text((x, y), label, font=font, fill="#172033")
        y += 25
        if path:
            with Image.open(data / path) as source:
                panel = ImageOps.contain(source.convert("RGB"), (width, height), Image.Resampling.LANCZOS)
            page.paste(panel, (x + (width - panel.width) // 2, y + (height - panel.height) // 2))
        else:
            draw.rectangle((x, y, x + width, y + height), fill="#e4e9ef")
            draw.text((x + width // 2, y + height // 2), "No crop", anchor="mm", font=font, fill="#314664")
    return page


def nms_metrics(audit, outputs, reference):
    before = [x["candidates_before"] for x in audit]
    after = [x["candidates_after_nms"] for x in audit]
    final = [outputs[x["question_id"]]["images"][x["img_idx"]]["detections"] for x in audit]
    baseline = [reference[x["question_id"]]["images"][x["img_idx"]]["detections"] for x in audit]
    for original, kept, row, recorded in zip(before, after, baseline, final):
        assert original[:5] == row and kept[:5] == recorded

    def describe(detections):
        return {
            "boxes": sum(map(len, detections)),
            "large_box_images": sum(any(box_area(d["bbox_xyxy_norm"]) >= 0.5 for d in row) for row in detections),
            "candidate_duplicate_images": sum(
                any(box_iou(a["bbox_xyxy_norm"], b["bbox_xyxy_norm"]) >= 0.8 for a, b in combinations(row, 2))
                for row in detections
            ),
            "same_label_duplicate_images": sum(
                any(normalize_label(a["label"]) == normalize_label(b["label"])
                    and box_iou(a["bbox_xyxy_norm"], b["bbox_xyxy_norm"]) >= 0.8
                    for a, b in combinations(row, 2))
                for row in detections
            ),
            "label_categories": sorted(set().union(*(labels(row) for row in detections))),
            "image_label_pairs": sum(len(labels(row)) for row in detections),
        }

    return {
        "pre_cap_before": describe(before),
        "pre_cap_after": describe(after),
        "final_reference": describe(baseline),
        "final_nms": describe(final),
        "removed_pre_cap": sum(len(row["removed"]) for row in audit),
        "top1_changed": sum(old[:1] != new[:1] for old, new in zip(baseline, final)),
        "final_images_gained_labels": sum(bool(labels(new) - labels(old)) for old, new in zip(baseline, final)),
        "final_images_lost_labels": sum(bool(labels(old) - labels(new)) for old, new in zip(baseline, final)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report_name", default="pilot_v3_phase5")
    args = parser.parse_args()
    if not args.report_name or Path(args.report_name).name != args.report_name or args.report_name == "..":
        parser.error("--report_name must be a single directory name")
    data = get_data_dir().resolve()
    root = data / "cache" / "grounding_runs"
    output = root / args.report_name
    ordered = read_json(root / "pilot_subset" / "sample_ids.json")
    digest = sha256((REPO_ROOT / "configs/samples.json").read_bytes()).hexdigest()
    dirs = {key: root / name for key, (name, _, _) in RUNS.items()}
    states = {key: read_json(path / "summary.json") for key, path in dirs.items()}
    all_boxes = {key: read_json(path / "grounding_boxes.json") for key, path in dirs.items()}
    reference = states[REFERENCE]
    fixed = ("manifest_sha256", "seed", "text_threshold", "max_boxes", "crop_padding_ratio", "phrase_strategy")
    for key, (_, threshold, nms) in RUNS.items():
        state = states[key]
        config = state["config"]
        if (
            state["mock"] or state["device"] != "cuda" or state["model"] != reference["model"]
            or config["manifest_sha256"] != digest or config["phrase_strategy"] != "option_aware"
            or any(config[k] != reference["config"][k] for k in fixed)
            or config["box_threshold"] != threshold or config.get("nms_iou") != nms
            or config.get("render_style", "original") != "original"
            or read_json(dirs[key] / "sample_ids.json") != ordered
            or state["skipped_image_details"] != reference["skipped_image_details"]
        ):
            raise ValueError(f"invalid controls for {key}")
    if reference["config"]["max_boxes"] != 5:
        raise ValueError("expected the fixed pilot box budget of five")
    skip = {(x["question_id"], x["img_idx"]) for x in reference["skipped_image_details"]}
    nms_audit = read_json(dirs["nms"] / "nms_audit.json")
    nms_stats = nms_metrics(nms_audit, all_boxes["nms"], all_boxes[REFERENCE])

    output.mkdir(exist_ok=False)
    thin = output / "low_clutter"
    (thin / "boxed").mkdir(parents=True)
    comparison = output / "comparisons"
    comparison.mkdir()
    render_comparison = output / "render_comparisons"
    render_comparison.mkdir()
    samples = {row["question_id"]: row for row in load_samples()}
    metrics_rows = {key: [] for key in RUNS}
    render_rows, change_rows, question_rows = [], [], []
    low_boxes = {}
    for question in ordered:
        qid = question["question_id"]
        row = samples[qid]
        qtype = row["question_type"]
        identity = {"question_id": qid, "question_type": qtype}
        entries = {key: output_boxes[qid] for key, output_boxes in all_boxes.items()}
        phrases = entries[REFERENCE]["query_phrases"]
        for entry in entries.values():
            assert phrases == entry["query_phrases"]
            assert [im["img_idx"] for im in entry["images"]] == list(range(question["num_images"]))
        question_rows.append({**identity, "phrases": len(phrases)})
        low_boxes[qid] = {"query_phrases": phrases, "images": []}
        for index, raw in enumerate(row["image_paths"]):
            image_id = {**identity, "img_idx": index}
            pair = {key: entry["images"][index] for key, entry in entries.items()}
            base = pair[REFERENCE]
            skipped = (qid, index) in skip
            low, legacy_pixels, low_pixels = render_pair(data, thin, row, index, base, skipped)
            low_boxes[qid]["images"].append(low)
            render_rows.append({
                **image_id, "original_overlay_pixels": legacy_pixels, "low_clutter_overlay_pixels": low_pixels,
                "image_pixels": base["width"] * base["height"], "boxes": len(base["detections"]),
            })
            change_row = dict(image_id)
            for key, im in pair.items():
                seconds = states[key]["image_inference_seconds"][qid][index]
                stat = image_stats(im, skipped, seconds)
                changes = box_changes(base["detections"], im["detections"])
                record = {
                    **image_id, **stat,
                    **{action: sum(item["count"] for item in results) for action, results in changes.items()},
                    "top1_changed": base["detections"][:1] != im["detections"][:1],
                }
                metrics_rows[key].append(record)
                change_row.update({
                    f"{key}_boxes": stat["boxes"],
                    f"{key}_top1_changed": record["top1_changed"],
                    f"{key}_added": json.dumps(changes["added"], ensure_ascii=False),
                    f"{key}_lost": json.dumps(changes["lost"], ensure_ascii=False),
                })
            change_rows.append(change_row)
            if qid in REVIEW_IDS:
                title = f"{qid} | {qtype} | img_idx {index}"
                names = ("0.25", "0.30", "0.35", "NMS 0.80")
                panels = [("Original", raw)]
                panels += [(f"{name} boxes", im["boxed_rel_path"]) for name, im in zip(names, pair.values())]
                panels += [("0.30 low clutter", low["boxed_rel_path"])]
                panels += [(f"{name} Top-1", im["crop_rel_path"]) for name, im in zip(names, pair.values())]
                montage(data, title, panels, 5).save(comparison / f"{qid}_{index}.jpg", quality=94)
                montage(data, title, [
                    ("Original", raw), ("0.30 original rendering", base["boxed_rel_path"]),
                    ("0.30 low clutter", low["boxed_rel_path"]), ("Shared Top-1", base["crop_rel_path"]),
                ], 4).save(render_comparison / f"{qid}_{index}.jpg", quality=94)

    summaries = {}
    table = []
    for key, rows in metrics_rows.items():
        for group in ("All", *sorted({row["question_type"] for row in rows})):
            group_rows = [row for row in rows if group == "All" or row["question_type"] == group]
            phrase_counts = [row["phrases"] for row in question_rows if group == "All" or row["question_type"] == group]
            stats = calculate_metrics(phrase_counts, group_rows)
            stats.update({
                "added_boxes_vs_030": sum(row["added"] for row in group_rows),
                "lost_boxes_vs_030": sum(row["lost"] for row in group_rows),
                "images_top1_changed_vs_030": sum(row["top1_changed"] for row in group_rows),
            })
            table.append({"method": key, "question_type": group, **stats})
            if group == "All":
                assert stats["boxes"] == states[key]["boxes"]
                assert stats["detected_images"] == states[key]["detected_images"]
                summaries[key] = stats
    write_csv(output / "experiment_metrics.csv", table)
    write_csv(output / "detection_changes_vs_030.csv", change_rows)
    write_csv(output / "render_footprint.csv", render_rows)
    write_json(thin / "grounding_boxes.json", low_boxes)
    write_json(output / "summary.json", {
        "manifest_sha256": digest, "model": reference["model"],
        "runs": {key: path.name for key, path in dirs.items()},
        "overall": summaries, "by_question_type": [row for row in table if row["question_type"] != "All"],
        "nms": nms_stats, "rendering": {
            "source_run": dirs[REFERENCE].name, "total_images": len(render_rows),
            "images_with_boxes": sum(bool(row["boxes"]) for row in render_rows),
            "original_overlay_pixels": sum(row["original_overlay_pixels"] for row in render_rows),
            "low_clutter_overlay_pixels": sum(row["low_clutter_overlay_pixels"] for row in render_rows),
        },
    })
    print(f"Verified and compared {len(render_rows)} images in {output}")


if __name__ == "__main__":
    main()
