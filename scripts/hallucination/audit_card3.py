"""Reproduce the supplementary analysis of the fixed Qwen ERQA run, without a GPU.

This keeps the original evaluation intact. The strict score only accepts a
bare letter or an explicit final answer at the very end of the response.
"""
from __future__ import annotations

import csv
import re
import sys
from collections import Counter
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.common.io_utils import load_samples, read_json, read_jsonl, write_json
from scripts.common.metrics import compute_transfer_stats, extract_choice_letter

RESULTS = ROOT / "results"
TAG = "qwen25-vl-7b"
MODES = ("raw", "som_full", "grounding", "local_som", "self_check", "sparse")
FINAL = re.compile(r"(?:\A\s*|\bFinal\s+Answer\s*:\s*)([A-D])\.?\s*\Z", re.I)


def final_choice(text: str) -> str:
    match = FINAL.search(text)
    return match[1].upper() if match else "UNKNOWN"


def load_mode(name, samples):
    tag, mode = (TAG + "-sparse", "som_full") if name == "sparse" else (TAG, name)
    path = RESULTS / f"preds_{tag}_{mode}.jsonl"
    rows = read_jsonl(path)
    by_id = {r["question_id"]: r for r in rows}
    if len(rows) != len(samples) or by_id.keys() != samples.keys():
        raise ValueError(f"{path}: duplicate, missing or extra question IDs")
    for q, r in by_id.items():
        gt = samples[q]["answer"]
        if (r["mode"] != mode or r["model_tag"] != tag or r["gt_answer"] != gt
                or r["question_type"] != samples[q]["question_type"]
                or r["pred_answer"] != extract_choice_letter(r["raw_response"])
                or r["is_correct"] is not (r["pred_answer"] == gt)):
            raise ValueError(f"{path}: inconsistent prediction for {q}")
    return by_id


def paired(a, b, ids):
    stats = compute_transfer_stats([a[q] for q in ids], [b[q] for q in ids])
    pos, neg = stats["positive_transfer_count"], stats["negative_transfer_count"]
    n = pos + neg
    # Exact two-sided McNemar test on the discordant pairs only.
    p = min(1, 2 * sum(comb(n, k) for k in range(min(pos, neg) + 1)) / (2 ** n))
    return {
        "n": stats["common_samples"], "before_correct": stats["both_right"] + neg,
        "after_correct": stats["both_right"] + pos, "wrong_to_right": pos,
        "right_to_wrong": neg, "both_right": stats["both_right"],
        "both_wrong": stats["both_wrong"], "delta_pp": stats["net_gain_pct"],
        "right_to_wrong_pct": stats["negative_transfer_rate_pct"],
        "loss_on_initially_correct_pct": stats["corruption_ratio_on_base_right_pct"],
        "mcnemar_exact_p_unadjusted": round(p, 6),
    }


def category_counts(rows, template_size):
    """Count the original AI suggestions and the final human decisions separately."""
    groups = {"template": rows[:template_size], "all": rows}
    for i, row in enumerate(rows):
        q = row["question_id"]
        expected_set = "原抽样" if i < template_size else "补充"
        if row["review_set"] != expected_set:
            raise ValueError(f"{q}: wrong review set")
        if row["review_status"] != "已人工确认" or not (row["human_category"] or "").strip():
            raise ValueError(f"{q}: missing human confirmation or category")

    def counts(column):
        return {name: dict(Counter(r[column].strip() for r in group))
                for name, group in groups.items()}

    return {
        "dense_loss_categories_ai_preliminary": counts("error_category"),
        "dense_loss_categories_human_reviewed": counts("human_category"),
    }


def review_counts(preds, negatives):
    def read_rows(label):
        path = RESULTS / f"hallucination_review_{label}{TAG}.csv"
        with path.open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    template = read_rows("template_")
    rows = read_rows("")
    ids = [r["question_id"] for r in rows]
    if (len(template) != 25 or len(ids) != len(negatives) or set(ids) != set(negatives)
            or ids[:len(template)] != [r["question_id"] for r in template]):
        raise ValueError("Review IDs must cover all losses with original template first")
    for row, q in zip(rows, ids):
        for mode in ("raw", "som_full", "local_som", "self_check", "strict"):
            if row[f"{mode}_answer"] != preds[mode][q]["pred_answer"]:
                raise ValueError(f"{q}: review answer differs for {mode}")
        if row["gt_answer"] != preds["raw"][q]["gt_answer"]:
            raise ValueError(f"{q}: review ground truth differs")
    return category_counts(rows, len(template))


def main():
    manifest = load_samples()
    samples = {s["question_id"]: s for s in manifest}
    if len(manifest) != 250 or len(samples) != 250:
        raise ValueError("Expected the 250 unique questions in the ERQA manifest")
    preds = {m: load_mode(m, samples) for m in MODES}
    raw, dense, local, check = (preds[m] for m in ("raw", "som_full", "local_som", "self_check"))
    strict, invalid = {}, []
    for q, r in check.items():
        text = r["raw_response"].strip()
        letter = final_choice(text)
        strict[q] = dict(r, pred_answer=letter, is_correct=letter == r["gt_answer"])
        if letter == "UNKNOWN":
            reason = "no_final_choice"
            for suffix in ("N/A", "None of the above"):
                if text.endswith("Final Answer: " + suffix):
                    reason = suffix
            invalid.append(dict(question_id=q, reason=reason, original=r["pred_answer"],
                                credited=r["is_correct"], local_correct=local[q]["is_correct"],
                                ending=text[-125:]))
    preds["strict"] = strict
    for m in MODES:
        for q, r in preds[m].items():
            candidate = final_choice(r["raw_response"])
            if candidate != r["pred_answer"] and (m != "self_check" or candidate != "UNKNOWN"):
                raise ValueError(f"{q}: unexpected parser disagreement in {m}")

    groups = read_json(RESULTS / "hallucination_native_cues.json")["groups"]
    marked = [q for group in groups.values() for q in group]
    if len(marked) != len(set(marked)) or not set(marked) < samples.keys():
        raise ValueError("Native cue IDs must be unique and within the manifest")
    negatives = [q for q in samples if raw[q]["is_correct"] and not dense[q]["is_correct"]]
    types = sorted({s["question_type"] for s in manifest})
    report = {
        "model_tag": TAG,
        "unknown_by_mode": {m: sum(r["pred_answer"] == "UNKNOWN" for r in preds[m].values())
                            for m in preds},
        "vs_raw": {m: paired(raw, preds[m], samples) for m in MODES if m != "raw"},
        "raw_to_dense_by_cue_ai_preliminary": {
            "with": paired(raw, dense, marked),
            "without": paired(raw, dense, samples.keys() - set(marked)),
        },
        "raw_to_dense_by_type": {
            t: paired(raw, dense, [q for q in samples if samples[q]["question_type"] == t])
            for t in types
        },
        **review_counts(preds, negatives),
        "local_to_self_check": paired(local, check, samples),
        "local_to_strict": paired(local, strict, samples),
        "on_raw_to_dense_losses_only": {
            "local_to_self_check": paired(local, check, negatives),
            "local_to_strict": paired(local, strict, negatives),
        },
        "invalid_final_counts": dict(Counter(r["reason"] for r in invalid)),
        "invalid_originally_credited": [r["question_id"] for r in invalid if r["credited"]],
        "invalid_final_responses": invalid,
    }
    path = RESULTS / f"hallucination_audit_{TAG}.json"
    write_json(path, report)
    print(f"Saved {path.name}. Strict self-check: {report['local_to_strict']}")


if __name__ == "__main__":
    main()
