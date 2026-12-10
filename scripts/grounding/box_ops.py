"""Normalized-box geometry and conservative same-label suppression."""

import re
import unicodedata


def box_area(box):
    x1, y1, x2, y2 = box
    return (x2 - x1) * (y2 - y1)


def box_iou(first, second):
    intersection = max(0, min(first[2], second[2]) - max(first[0], second[0]))
    intersection *= max(0, min(first[3], second[3]) - max(first[1], second[1]))
    union = box_area(first) + box_area(second) - intersection
    return intersection / union if union else 0.0


def normalize_label(label):
    text = unicodedata.normalize("NFKC", label).casefold().strip(" .,:;")
    return re.sub(r"[\s\-‐‑–—]+", " ", text).strip()


def suppress_same_label(detections, threshold):
    """Suppress candidates against previously retained, same-label boxes."""
    kept = []
    by_label = {}
    removed = []
    for candidate in detections:
        label = normalize_label(candidate["label"])
        related = by_label.setdefault(label, [])
        for prior in related:
            overlap = box_iou(prior["bbox_xyxy_norm"], candidate["bbox_xyxy_norm"])
            if overlap >= threshold:
                removed.append({
                    "reason": "same_normalized_label_iou_at_or_above_threshold",
                    "normalized_label": label,
                    "iou": overlap,
                    "removed": candidate,
                    "retained": prior,
                })
                break
        else:
            kept.append(candidate)
            if label:
                related.append(candidate)
    return kept, removed
