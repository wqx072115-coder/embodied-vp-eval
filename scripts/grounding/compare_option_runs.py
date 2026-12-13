"""Audit skipped ERQA images and prepare a blinded three-run comparison."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import random
import sys
import textwrap

from PIL import Image, ImageDraw, ImageFont, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.common.io_utils import get_data_dir, load_samples, read_json, write_json
from scripts.grounding.compare_runs import calculate_metrics, image_stats, write_csv
from scripts.grounding.option_phrases import split_options
from scripts.grounding.phrase_extraction import question_stem

_RUNS = {"baseline": "pilot_baseline", "v2": "pilot_phrase_v2", "v3": "pilot_phrase_v3"}
_STRATEGIES = ("baseline", "improved", "option_aware")
_SLOTS = ("A", "B", "C")
_REVIEW_FIELDS = (
    "key_object_coverage", "box_quality", "visual_prompt_interference",
    "crop_value", "fallback_reasonableness",
)


def render(data, title, stem, options, paths, size, font_size):
    panel_w, panel_h = size
    margin = 10
    width = 7 * panel_w + 8 * margin
    font = ImageFont.load_default(size=font_size)
    question = [stem, "  ".join(f"{label}. {opt}" for label, opt in zip("ABCDEFGH", options))]
    wrap_width = (width - 2 * margin) // font_size
    lines = [title] + [line for part in question for line in textwrap.wrap(part, width=wrap_width)]
    step = font_size + 4
    labels_y = margin + len(lines) * step + 3
    y = labels_y + step
    canvas = Image.new("RGB", (width, y + panel_h + margin), "#f3f5f8")
    draw = ImageDraw.Draw(canvas)
    for index, line in enumerate(lines):
        draw.text((margin, margin + index * step), line, font=font, fill="#171e29")
    labels = ("Original", "A boxes", "A crop", "B boxes", "B crop", "C boxes", "C crop")
    for index, (label, path) in enumerate(zip(labels, paths)):
        x = margin + index * (panel_w + margin)
        draw.text((x, labels_y), label, font=font, fill="#171e29")
        if path:
            with Image.open(data / path) as photo:
                panel = ImageOps.contain(photo.convert("RGB"), size, Image.Resampling.LANCZOS)
            canvas.paste(panel, (x + (panel_w - panel.width) // 2, y + (panel_h - panel.height) // 2))
        else:
            draw.rectangle((x, y, x + panel_w - 1, y + panel_h - 1), fill="#e4e9ef")
            draw.text((x + panel_w // 2, y + panel_h // 2), "No crop", font=font, anchor="mm", fill="#314664")
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-notes", type=Path, required=True, help="Stem, option and image observations for the V2 skips")
    args = parser.parse_args()
    data = get_data_dir()
    run_root = data / "cache" / "grounding_runs"
    directories = {method: run_root / name for method, name in _RUNS.items()}
    out = directories["v3"]
    states = {method: read_json(path / "summary.json") for method, path in directories.items()}
    configurations = ("seed", "box_threshold", "text_threshold", "max_boxes", "crop_padding_ratio", "manifest_sha256")
    sample_ids = read_json(run_root / "pilot_subset" / "sample_ids.json")
    digest = sha256((REPO_ROOT / "configs/samples.json").read_bytes()).hexdigest()
    for (method, state), strategy in zip(states.items(), _STRATEGIES):
        base = states["baseline"]
        if (
            state["mock"] or state["device"] != "cuda" or state["model"] != base["model"]
            or state["config"].get("phrase_strategy", "baseline") != strategy
            or state["config"]["manifest_sha256"] != digest
            or any(state["config"][key] != base["config"][key] for key in configurations)
            or read_json(directories[method] / "sample_ids.json") != sample_ids
        ):
            raise ValueError(f"{method} is not comparable on the frozen pilot")
    rows = {row["question_id"]: row for row in load_samples()}
    outputs = {method: read_json(path / "grounding_boxes.json") for method, path in directories.items()}
    skipped = {
        method: {(item["question_id"], item["img_idx"]) for item in state.get("skipped_image_details", [])}
        for method, state in states.items()
    }
    notes = read_json(args.skip_notes)
    if set(notes) != {qid for qid, _ in skipped["v2"]}:
        raise ValueError("skip notes must cover exactly the V2 skipped questions")
    option_audit = read_json(out / "option_phrase_audit.json")

    image_count = sum(row["num_images"] for row in sample_ids)
    orders = (list(permutations(_RUNS)) * ((image_count + 5) // 6))[:image_count]
    random.Random(42).shuffle(orders)
    blinded = out / "blind_comparisons"
    blinded.mkdir(exist_ok=True)
    pairs, mappings, review, skip_rows, pages = [], [], [], [], []
    phrase_rows = []
    for chosen in sample_ids:
        qid = chosen["question_id"]
        row = rows[qid]
        entries = {method: meta[qid] for method, meta in outputs.items()}
        stem = question_stem(row["question"])
        options = split_options(row["question"])
        identity = {"question_id": qid, "question_type": row["question_type"]}
        question = {**identity, "question_stem": stem, "options": json.dumps(options, ensure_ascii=False)}
        phrase_rows.append({
            **question,
            **{method: json.dumps(entry["query_phrases"], ensure_ascii=False) for method, entry in entries.items()},
            **{key: json.dumps(value, ensure_ascii=False) for key, value in option_audit[qid].items()},
        })
        for method, entry in entries.items():
            if [im["img_idx"] for im in entry["images"]] != list(range(chosen["num_images"])):
                raise ValueError(f"image order differs for {method} {qid}")

        for idx, raw in enumerate(row["image_paths"]):
            order = orders[len(pairs)]
            images = {method: entry["images"][idx] for method, entry in entries.items()}
            stats = {
                method: image_stats(
                    im, (qid, idx) in skipped[method],
                    states[method].get("image_inference_seconds", {}).get(qid, [None] * chosen["num_images"])[idx],
                )
                for method, im in images.items()
            }
            pair = {**identity, "img_idx": idx, "method_stats": stats}
            pairs.append(pair)
            path = blinded / f"{qid}_{idx}.jpg"
            paths = [raw]
            for method in order:
                paths.extend(images[method][key] for key in ("boxed_rel_path", "crop_rel_path"))
            title = f"{qid} | {row['question_type']} | img_idx {idx}"
            render(data, title, stem, options, paths, (485, 365), 20).save(path, quality=94)
            pages.append(render(data, title, stem, options, paths, (205, 155), 14))
            mapping = dict(zip(_SLOTS, order))
            mappings.append({**identity, "img_idx": idx, **mapping})
            review.append({
                **question, "img_idx": idx, "comparison_rel_path": path.relative_to(data).as_posix(),
                **{f"{slot}_{field}": "" for slot in _SLOTS for field in _REVIEW_FIELDS},
                "preferred_slot": "", "notes": "",
            })
            pair["csv"] = {
                **question, "img_idx": idx,
                **{f"{method}_{key}": value for method, stat in stats.items() for key, value in stat.items()},
                **{f"{method}_detections": json.dumps(image["detections"], ensure_ascii=False) for method, image in images.items()},
                "comparison_rel_path": path.relative_to(data).as_posix(),
            }
            if (qid, idx) in skipped["v2"]:
                note = notes[qid]
                skip_rows.append({
                    **question, "img_idx": idx, "skip_category": note["category"],
                    "stem_target_diagnosis": note["stem_target"],
                    "concrete_option_entities": json.dumps(note["option_entities"], ensure_ascii=False),
                    "native_evidence": note["marker_evidence"],
                    "v2_filtered_named_stem_object": note["v2_filtered_named_object"],
                    "raw_fallback_tradeoff": note["image_notes"][idx],
                    "baseline_box_count": stats["baseline"]["boxes"],
                    "v3_status": "skipped" if stats["v3"]["skipped"] else "attempted",
                    "v3_query_phrases": json.dumps(entries["v3"]["query_phrases"], ensure_ascii=False),
                    "v3_detections": pair["csv"]["v3_detections"],
                })

    def metrics(image_rows, question_ids, use_run_timings=False):
        return {
            method: {
                **calculate_metrics(
                    [len(outputs[method][qid]["query_phrases"]) for qid in question_ids],
                    [item["method_stats"][method] for item in image_rows],
                    state["timing_seconds"]["inference_total"] if use_run_timings else None,
                ),
                "skipped_questions": sum(not outputs[method][qid]["query_phrases"] for qid in question_ids),
            }
            for method, state in states.items()
        }

    def ids(image_rows):
        return {row["question_id"] for row in image_rows}

    all_metrics = metrics(pairs, ids(pairs), use_run_timings=True)
    for method, state in states.items():
        for key in ("questions", "images", "boxes", "detected_images", "successful_crops"):
            if all_metrics[method][key] != state[key]:
                raise ValueError(f"{method} {key} differs from run summary")
    common = [row for row in pairs if not any(stat["skipped"] for stat in row["method_stats"].values())]
    restored = [row for row in skip_rows if row["v3_status"] == "attempted"]
    write_json(out / "three_way_summary.json", {
        "manifest_sha256": digest,
        "model": states["v3"]["model"],
        "config": states["v3"]["config"],
        "runs": _RUNS,
        "metrics": all_metrics,
        "all_three_attempted": metrics(common, ids(common)),
        "v2_skips_by_reason_images": dict(Counter(row["skip_category"] for row in skip_rows)),
        "v2_skips_by_reason_questions": dict(Counter(note["category"] for note in notes.values())),
        "v2_skipped_v3_attempted": [
            {key: row[key] for key in ("question_id", "img_idx", "v3_query_phrases", "v3_detections")}
            for row in restored
        ],
        "option_budget_shortfall_questions": [qid for qid, audit in option_audit.items() if audit["omitted_for_budget"]],
        "by_question_type": {
            qtype: metrics(group, ids(group))
            for qtype in sorted({row["question_type"] for row in pairs})
            for group in [[row for row in pairs if row["question_type"] == qtype]]
        },
    })
    write_csv(out / "three_way_grounding.csv", [row["csv"] for row in pairs])
    write_csv(out / "three_way_phrases.csv", phrase_rows)
    write_csv(out / "skip_audit.csv", skip_rows)
    write_csv(out / "blind_method_mapping.csv", mappings)
    if not (out / "blind_manual_review.csv").exists():
        write_csv(out / "blind_manual_review.csv", review, mode="x")
    for offset in range(0, len(pages), 4):
        page = pages[offset : offset + 4]
        sheet = Image.new("RGB", (page[0].width, sum(row.height for row in page)), "white")
        y = 0
        for panel in page:
            sheet.paste(panel, (0, y))
            y += panel.height
        sheet.save(out / f"blind_review_sheet_{offset // 4 + 1:02d}.jpg", quality=92)
    print(f"Compared {len(phrase_rows)} questions and {len(pairs)} images, audited {len(skip_rows)} skips")


if __name__ == "__main__":
    main()
