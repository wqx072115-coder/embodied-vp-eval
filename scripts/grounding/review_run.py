"""Build a phrase audit and visual comparisons for a completed named run."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.common.io_utils import get_data_dir, load_samples, read_json


def comparison(paths, heading, phrases, panel_size, font_size):
    panel_w, panel_h = panel_size
    margin = 12
    header_h = 2 * (font_size + 8)
    label_h = font_size + 12
    canvas = Image.new(
        "RGB", (3 * panel_w + 4 * margin, panel_h + header_h + label_h + 2 * margin),
        "#f3f5f8",
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=font_size)
    draw.text((margin, 6), heading, font=font, fill="#171e29")
    draw.text((margin, font_size + 14), ", ".join(phrases), font=font, fill="#314664")
    for index, (path, label) in enumerate(zip(paths, ("Original", "GroundingDINO boxes", "Top-1 crop"))):
        x = margin + index * (panel_w + margin)
        y = header_h + label_h
        draw.text((x, header_h), label, font=font, fill="#171e29")
        if path is not None:
            with Image.open(path) as source:
                panel = ImageOps.contain(source.convert("RGB"), panel_size, Image.Resampling.LANCZOS)
            canvas.paste(panel, (x + (panel_w - panel.width) // 2, y + (panel_h - panel.height) // 2))
        else:
            draw.rectangle((x, y, x + panel_w - 1, y + panel_h - 1), fill="#e4e9ef")
            reason = "No detection" if "No detection" in heading else "Crop unavailable"
            draw.text((x + panel_w // 2, y + panel_h // 2), reason, anchor="mm", font=font, fill="#314664")
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_name", help="Completed real run under cache/grounding_runs")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_name):
        parser.error("invalid run name")

    data_dir = get_data_dir()
    run = data_dir / "cache" / "grounding_runs" / args.run_name
    metadata = read_json(run / "grounding_boxes.json")
    if read_json(run / "summary.json")["mock"]:
        parser.error("the review requires a real run")
    samples = {row["question_id"]: row for row in load_samples()}
    comparisons = run / "comparisons"
    comparisons.mkdir(exist_ok=True)
    columns = (
        "question_id", "question_type", "question", "query_phrases", "num_images",
        "boxes_per_image", "images_without_detections",
    )
    thumbnails = []
    with (run / "phrase_audit.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for qid, entry in metadata.items():
            sample = samples[qid]
            images = entry["images"]
            if [item["img_idx"] for item in images] != list(range(len(sample["image_paths"]))):
                raise ValueError(f"Incomplete image indices for {qid}")
            counts = [len(item["detections"]) for item in images]
            writer.writerow({
                "question_id": qid,
                "question_type": sample["question_type"],
                "question": sample["question"],
                "query_phrases": json.dumps(entry["query_phrases"], ensure_ascii=False),
                "num_images": len(images),
                "boxes_per_image": json.dumps(counts),
                "images_without_detections": json.dumps([idx for idx, count in enumerate(counts) if count == 0]),
            })
            for item in images:
                idx = item["img_idx"]
                paths = (
                    data_dir / sample["image_paths"][idx],
                    data_dir / item["boxed_rel_path"],
                    data_dir / item["crop_rel_path"] if item["crop_rel_path"] else None,
                )
                heading = f"{qid} | {sample['question_type']} | img_idx {idx} | "
                heading += f"{counts[idx]} boxes" if counts[idx] else "No detection"
                size = max(item["width"], 640), max(item["height"], 480)
                comparison(paths, heading, entry["query_phrases"], size, 22).save(
                    comparisons / f"{qid}_{idx}.jpg", quality=94,
                )
                thumbnails.append(comparison(paths, heading, entry["query_phrases"], (400, 290), 17))

    rows_per_page = 5
    for offset in range(0, len(thumbnails), rows_per_page):
        page = thumbnails[offset : offset + rows_per_page]
        width, height = page[0].size
        sheet = Image.new("RGB", (width, height * len(page)), "white")
        for index, row in enumerate(page):
            sheet.paste(row, (0, index * height))
        page_number = offset // rows_per_page + 1
        filename = "review_sheet.jpg" if page_number == 1 else f"review_sheet_{page_number:02d}.jpg"
        sheet.save(run / filename, quality=92)
    print(f"Saved {len(thumbnails)} image comparisons and phrase audit under {run}")


if __name__ == "__main__":
    main()
