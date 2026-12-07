"""Multiple-choice answer extraction and evaluation metrics for ERQA."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple


_ANSWER_PATTERNS = [
    re.compile(r"(?:final\s*answer|answer|choice|option|答案|选项)\s*[:：is为]*\s*\(?([A-E])\)?", re.IGNORECASE),
    re.compile(r"\*\*([A-E])\*\*"),
    re.compile(r"^\s*\(?([A-E])\)?[\.\s\)\n]", re.MULTILINE),
]


def extract_choice_letter(response: str, valid_choices: str = "ABCDE") -> str:
    """Extract a single multiple-choice option letter (A-E) from model output."""
    if not response:
        return "UNKNOWN"
    text = response.strip()
    if len(text) == 1 and text.upper() in valid_choices:
        return text.upper()

    for pattern in _ANSWER_PATTERNS:
        matches = pattern.findall(text)
        if matches:
            cand = matches[-1].upper()
            if cand in valid_choices:
                return cand

    # Fallback: standalone capital letter near the end of the response
    standalone = re.findall(r"\b([A-E])\b", text)
    if standalone:
        cand = standalone[-1].upper()
        if cand in valid_choices:
            return cand
    return "UNKNOWN"


def normalize_gt_answer(gt: str) -> str:
    """Normalize ground-truth option string to single uppercase letter."""
    return extract_choice_letter(str(gt))


def compute_accuracy_summary(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute overall and per-question_type accuracy."""
    total = len(records)
    correct = sum(1 for r in records if r.get("is_correct"))
    unknown = sum(1 for r in records if r.get("pred_answer") == "UNKNOWN")

    by_type_counts: Dict[str, List[bool]] = defaultdict(list)
    for r in records:
        qtype = r.get("question_type", "Other")
        by_type_counts[qtype].append(bool(r.get("is_correct")))

    by_type = {
        qtype: {
            "count": len(flags),
            "correct": sum(flags),
            "accuracy": round(100.0 * sum(flags) / len(flags), 2) if flags else 0.0,
        }
        for qtype, flags in sorted(by_type_counts.items())
    }

    return {
        "total": total,
        "correct": correct,
        "unknown": unknown,
        "accuracy": round(100.0 * correct / total, 2) if total else 0.0,
        "by_question_type": by_type,
    }


def compute_transfer_stats(
    base_records: List[Dict[str, Any]],
    target_records: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compare baseline vs. target predictions to quantify positive & negative transfer.

    Negative transfer (Right -> Wrong) measures cases where adding visual prompts
    induces visual clutter / hallucination on samples the model originally got right.
    """
    base_map = {r["question_id"]: r for r in base_records}
    target_map = {r["question_id"]: r for r in target_records}
    common_ids = sorted(set(base_map) & set(target_map))

    both_right: List[str] = []
    both_wrong: List[str] = []
    pos_transfer: List[str] = []  # Wrong -> Right
    neg_transfer: List[str] = []  # Right -> Wrong

    for qid in common_ids:
        b_ok = bool(base_map[qid].get("is_correct"))
        t_ok = bool(target_map[qid].get("is_correct"))
        if b_ok and t_ok:
            both_right.append(qid)
        elif (not b_ok) and (not t_ok):
            both_wrong.append(qid)
        elif (not b_ok) and t_ok:
            pos_transfer.append(qid)
        else:
            neg_transfer.append(qid)

    n = len(common_ids)
    base_right_n = len(both_right) + len(neg_transfer)
    base_wrong_n = len(both_wrong) + len(pos_transfer)

    return {
        "common_samples": n,
        "both_right": len(both_right),
        "both_wrong": len(both_wrong),
        "positive_transfer_count": len(pos_transfer),
        "negative_transfer_count": len(neg_transfer),
        "positive_transfer_rate_pct": round(100.0 * len(pos_transfer) / n, 2) if n else 0.0,
        "negative_transfer_rate_pct": round(100.0 * len(neg_transfer) / n, 2) if n else 0.0,
        "corruption_ratio_on_base_right_pct": (
            round(100.0 * len(neg_transfer) / base_right_n, 2) if base_right_n else 0.0
        ),
        "recovery_ratio_on_base_wrong_pct": (
            round(100.0 * len(pos_transfer) / base_wrong_n, 2) if base_wrong_n else 0.0
        ),
        "net_gain_pct": round(100.0 * (len(pos_transfer) - len(neg_transfer)) / n, 2) if n else 0.0,
        "positive_ids": pos_transfer,
        "negative_ids": neg_transfer,
    }
