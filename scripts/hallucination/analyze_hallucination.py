"""Analyze prompt-overload negative transfer (visual clutter hallucination) and recovery cases.

Compares predictions across ablation modes (`raw`, `som_full`, `grounding`, `local_som`, `self_check`),
computes positive/negative transfer rates, and exports top qualitative Case IDs for the report & PPT.

Usage:
  python scripts/hallucination/analyze_hallucination.py --model_tag qwen25-vl-7b
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.common.io_utils import read_jsonl, write_json
from scripts.common.metrics import compute_accuracy_summary, compute_transfer_stats

DEFAULT_MODES = ["raw", "som_full", "grounding", "local_som", "self_check"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantify visual-prompt negative transfer & hallucination recovery.")
    parser.add_argument("--model_tag", type=str, required=True, help="e.g., qwen25-vl-7b or mock-vlm")
    parser.add_argument("--results_dir", type=str, default=str(REPO_ROOT / "results"))
    parser.add_argument("--top_k_cases", type=int, default=10)
    args = parser.parse_args()

    if args.top_k_cases < 0:
        parser.error("--top_k_cases must be nonnegative")

    res_dir = Path(args.results_dir)
    mode_preds: Dict[str, List[Dict[str, Any]]] = {}
    for mode in DEFAULT_MODES:
        p = res_dir / f"preds_{args.model_tag}_{mode}.jsonl"
        if p.exists():
            records = read_jsonl(p)
            seen = set()
            for row in records:
                qid = row["question_id"]
                if qid in seen or type(row.get("is_correct")) is not bool:
                    raise ValueError(f"{p}: duplicate ID or invalid is_correct for {qid}")
                seen.add(qid)
            mode_preds[mode] = records

    if "raw" not in mode_preds:
        raise FileNotFoundError(
            f"Baseline predictions missing: {res_dir / f'preds_{args.model_tag}_raw.jsonl'}"
        )

    report: Dict[str, Any] = {
        "model_tag": args.model_tag,
        "accuracy_by_mode": {},
        "vs_raw_transfer": {},
        "som_full_to_local_recovery": {},
        "golden_case_ids": [],
    }

    for mode, recs in mode_preds.items():
        report["accuracy_by_mode"][mode] = compute_accuracy_summary(recs)
        if mode != "raw":
            report["vs_raw_transfer"][mode] = compute_transfer_stats(mode_preds["raw"], recs)

    # Identify golden storytelling cases:
    # 1) raw RIGHT -> som_full WRONG (prompt-overload hallucination) -> local_som / self_check RECOVERED
    # 2) raw WRONG -> local_som / self_check RIGHT (pure positive gain)
    raw_map = {r["question_id"]: r for r in mode_preds["raw"]}
    som_map = {r["question_id"]: r for r in mode_preds.get("som_full", [])}
    local_map = {r["question_id"]: r for r in mode_preds.get("local_som", [])}
    check_map = {r["question_id"]: r for r in mode_preds.get("self_check", [])}

    if som_map and local_map:
        report["som_full_to_local_recovery"] = compute_transfer_stats(
            mode_preds["som_full"], mode_preds["local_som"]
        )

    report["missing_modes"] = [mode for mode in DEFAULT_MODES if mode not in mode_preds]
    if "local_som" in mode_preds and "self_check" in mode_preds:
        report["local_som_to_self_check"] = compute_transfer_stats(
            mode_preds["local_som"], mode_preds["self_check"]
        )

    overload_recovered: List[str] = []
    baseline_recovered: List[str] = []

    for qid, raw_r in sorted(raw_map.items()):
        r_ok = bool(raw_r.get("is_correct"))
        s_ok = bool(som_map[qid].get("is_correct")) if qid in som_map else None
        l_ok = bool(local_map[qid].get("is_correct")) if qid in local_map else None
        c_ok = bool(check_map[qid].get("is_correct")) if qid in check_map else None
        final_ok = c_ok if c_ok is not None else l_ok

        if r_ok and (s_ok is False) and (final_ok is True):
            overload_recovered.append(qid)
        elif (not r_ok) and (final_ok is True):
            baseline_recovered.append(qid)

    report["golden_case_ids"] = {
        "overload_hallucination_then_recovered": overload_recovered[: args.top_k_cases],
        "baseline_wrong_then_recovered": baseline_recovered[: args.top_k_cases],
    }

    negative_ids = report["vs_raw_transfer"].get("som_full", {}).get("negative_ids", [])
    review_ids = random.Random(42).sample(negative_ids, min(25, len(negative_ids)))
    maps = {mode: {r["question_id"]: r for r in rows} for mode, rows in mode_preds.items()}
    selected = sorted(set(review_ids + overload_recovered[:args.top_k_cases] + baseline_recovered[:args.top_k_cases]))
    report["case_evidence"] = {
        qid: {mode: rows[qid] for mode, rows in maps.items() if qid in rows}
        for qid in selected
    }
    # Keep reviewer labels in a separate copy of this reproducible template.
    template = res_dir / f"hallucination_review_template_{args.model_tag}.csv"
    with template.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["question_id", "question_type", "gt_answer", "raw_answer", "som_full_answer",
                         "error_category", "visual_evidence"])
        for qid in review_ids:
            raw, som = raw_map[qid], som_map[qid]
            writer.writerow([qid, raw.get("question_type"), raw.get("gt_answer"),
                             raw.get("pred_answer"), som.get("pred_answer"), "", ""])

    out_json = res_dir / f"hallucination_report_{args.model_tag}.json"
    write_json(out_json, report)

    # Write concise human-readable Markdown case summary
    md_lines = [
        f"# Hallucination & Visual-Prompt Transfer Report (`{args.model_tag}`)\n",
        "## 1. Transfer Analysis vs. Raw Baseline",
        "| Mode | Acc (%) | Pos Transfer (W→R) | Neg Transfer (R→W) | Net Gain (%) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    raw_acc = report["accuracy_by_mode"]["raw"]["accuracy"]
    md_lines.append(f"| `raw` | {raw_acc:.2f} | - | - | - |")
    for mode in DEFAULT_MODES[1:]:
        if mode not in report["vs_raw_transfer"]:
            continue
        acc = report["accuracy_by_mode"][mode]["accuracy"]
        st = report["vs_raw_transfer"][mode]
        md_lines.append(
            f"| `{mode}` | {acc:.2f} | {st['positive_transfer_count']} ({st['positive_transfer_rate_pct']}%) | "
            f"{st['negative_transfer_count']} ({st['negative_transfer_rate_pct']}%) | {st['net_gain_pct']:+.2f} |"
        )

    md_lines.extend(
        [
            "\n## 2. Highlighted Qualitative Case IDs (for Report & 7-Min PPT)",
            f"- **Overload Hallucination → Recovered (`raw` ✓ → `som_full` ✗ → `local_som/self_check` ✓)**: "
            f"`{overload_recovered[:args.top_k_cases]}`",
            f"- **Baseline Error → Recovered (`raw` ✗ → `local_som/self_check` ✓)**: "
            f"`{baseline_recovered[:args.top_k_cases]}`",
        ]
    )

    if "local_som_to_self_check" in report:
        stats = report["local_som_to_self_check"]
        md_lines.extend(["", "## Self-check vs. local SoM",
                         f"Paired questions: {stats['common_samples']}. "
                         f"Corrected: {stats['positive_transfer_count']}. "
                         f"Regressed: {stats['negative_transfer_count']}. "
                         f"Accuracy change: {stats['net_gain_pct']:+.2f} percentage points."])

    out_md = res_dir / f"hallucination_cases_{args.model_tag}.md"
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"Saved hallucination analysis JSON -> {out_json}")
    print(f"Saved qualitative cases summary   -> {out_md}")


if __name__ == "__main__":
    main()
