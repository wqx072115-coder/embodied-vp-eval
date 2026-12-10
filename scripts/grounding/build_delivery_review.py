"""Build fixed-sample and representative figures for the grounding handoff."""

from __future__ import annotations

from pathlib import Path
import random
import sys

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.common.io_utils import get_data_dir, load_samples, read_json, write_json
from scripts.grounding.compare_runs import write_csv
from scripts.grounding.review_detection_runs import montage

_CASES = ("ERQA_26", "ERQA_98", "ERQA_165", "ERQA_12", "ERQA_14", "ERQA_77", "ERQA_138", "ERQA_79")


def main():
    data = get_data_dir().resolve()
    deliver = data / "grounding_delivery"
    review_dir = deliver / "review"
    review_dir.mkdir(parents=True, exist_ok=False)
    meta_dir = REPO_ROOT / "results" / "meta"
    full = read_json(meta_dir / "grounding_boxes.json")
    subset = read_json(meta_dir / "grounding_diagnostic_subset.json")
    development = {row["question_id"] for row in subset["samples"]}
    runs = data / "cache" / "grounding_runs"
    baseline = read_json(runs / "pilot_baseline" / "grounding_boxes.json")
    originals = {row["question_id"]: row for row in load_samples()}
    rng = random.Random(42)
    selected = []
    selected_ids = set()
    sheet_rows = []

    def create(qid, index, group):
        sample = originals[qid]
        raw = sample["image_paths"][index]
        current = full[qid]["images"][index]
        title = f"{qid} | {sample['question_type']} | img_idx {index}"
        if group == "representative":
            prior = baseline[qid]["images"][index]
            panels = [
                ("Original", raw), ("Phase 3 baseline boxes", prior["boxed_rel_path"]),
                ("Final low-clutter boxes", current["boxed_rel_path"]),
                ("Baseline Top-1", prior["crop_rel_path"]), ("Final Top-1", current["crop_rel_path"]),
            ]
        else:
            panels = [
                ("Original", raw), ("Final low-clutter boxes", current["boxed_rel_path"]),
                ("Final Top-1", current["crop_rel_path"]),
            ]
        path = review_dir / group / f"{qid}_{index}.jpg"
        path.parent.mkdir(exist_ok=True)
        size = max(640, current["width"]), max(480, current["height"])
        montage(data, title, panels, len(panels), panel_size=size).save(path, quality=94)
        selected.append({
            "group": group, "question_id": qid, "img_idx": index, "question_type": sample["question_type"],
            "development_subset": qid in development, "detections": len(current["detections"]),
            "path_under_proj_data_dir": path.relative_to(data).as_posix(),
        })
        if group == "fixed_audit":
            sheet_rows.append(montage(data, title, panels, len(panels)))

    for qtype in sorted({row["question_type"] for row in originals.values()}):
        group = [qid for qid, row in originals.items() if row["question_type"] == qtype]
        for is_development, count in ((True, 1), (False, 2)):
            pool = [qid for qid in group if (qid in development) == is_development]
            for qid in rng.sample(pool, count):
                create(qid, rng.randrange(len(originals[qid]["image_paths"])), "fixed_audit")
                selected_ids.add(qid)

    pool = [qid for qid in originals if qid not in development and qid not in selected_ids]
    for qid in rng.sample(pool, 6):
        create(qid, rng.randrange(len(originals[qid]["image_paths"])), "extra_remaining")
    for qid in _CASES:
        for index in range(len(originals[qid]["image_paths"])):
            create(qid, index, "representative")

    for offset in range(0, len(sheet_rows), 4):
        sheet = sheet_rows[offset : offset + 4]
        page = Image.new("RGB", (sheet[0].width, sum(row.height for row in sheet)), "white")
        top = 0
        for row in sheet:
            page.paste(row, (0, top))
            top += row.height
        page.save(review_dir / f"audit_sheet_{offset // 4 + 1:02d}.jpg", quality=92)
    write_csv(review_dir / "image_index.csv", selected)
    write_json(review_dir / "sampling_rule.json", {
        "seed": 42,
        "fixed_audit": "Traverse sorted question types. Sample one development question and two remaining questions per type, without replacement, from each pool in frozen manifest order. Draw one uniformly random img_idx per selected question.",
        "extra_remaining": "Continue the same RNG. Sample six remaining questions in frozen manifest order after excluding the development and already audited questions, then draw one uniformly random img_idx per question.",
        "representative": {"question_ids": list(_CASES), "images": "all frames of each listed question"},
    })
    print(f"Saved {len(selected)} review figures and {len(sheet_rows) // 4} contact sheets under {review_dir}")


if __name__ == "__main__":
    main()
