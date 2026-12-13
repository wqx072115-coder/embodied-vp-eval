"""Pure NumPy/PIL core utilities for Set-of-Mark (SoM) rendering.

Kept free of torch/transformers so that CPU unit tests can run without model weights.
All geometry is explicit: masks are boolean HxW arrays in the *original image* space,
bounding boxes are normalized xyxy in [0, 1].
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

# Shared experiment definitions (see S1 report):
# - one SAM2 candidate pool per image (same points_per_crop for both densities)
# - sparse/dense differ only by the number of retained masks
POOL_POINTS_PER_CROP = 32
POOL_POINTS_PER_BATCH = 64
SPARSE_MAX_MASKS = 12
DENSE_MAX_MASKS = 35
MIN_MASK_AREA = 32  # px; masks below this are not rendered nor counted
ROI_MIN_MASK_FRACTION = 0.25  # keep mask if >=25% of its area falls inside the ROI

PALETTE: List[Tuple[int, int, int]] = [
    (230, 57, 70),
    (29, 120, 116),
    (69, 123, 157),
    (244, 162, 97),
    (131, 56, 236),
    (42, 157, 143),
    (231, 111, 81),
    (58, 134, 255),
    (255, 0, 110),
    (138, 201, 38),
]


class SegContractError(RuntimeError):
    """Raised when inputs violate the data contract (missing/mismatched entries, bad shapes...)."""


@dataclass
class RenderStats:
    num_rendered: int
    coverage_ratio: float
    areas: List[int] = field(default_factory=list)
    dropped_small: int = 0
    label_boxes: List[Tuple[int, int, int, int]] = field(default_factory=list)


def as_binary_mask(mask: np.ndarray, shape: Optional[Tuple[int, int]] = None) -> np.ndarray:
    """Convert to a 2-D bool mask, rejecting shape mismatches instead of silently resizing."""
    arr = np.asarray(mask)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise SegContractError(f"mask must be 2-D, got shape {arr.shape}")
    arr = arr.astype(bool, copy=False)
    if shape is not None and arr.shape != tuple(shape):
        raise SegContractError(f"mask shape {arr.shape} != image shape {tuple(shape)}")
    return arr


def _bbox_of_mask(mask: np.ndarray) -> Tuple[int, int, int, int]:
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if rows.size == 0 or cols.size == 0:
        return (0, 0, 0, 0)
    return (int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1)


def sort_masks_deterministic(masks: Sequence[np.ndarray]) -> List[np.ndarray]:
    """Area-descending, then top-left position, then original order (fully deterministic)."""
    indexed = []
    for i, m in enumerate(masks):
        mm = np.asarray(m, dtype=bool)
        area = int(mm.sum())
        if area == 0:
            continue
        x1, y1, _, _ = _bbox_of_mask(mm)
        indexed.append((-area, y1, x1, i, mm))
    indexed.sort(key=lambda t: (t[0], t[1], t[2], t[3]))
    return [t[4] for t in indexed]


def select_masks(masks: Sequence[np.ndarray], max_masks: int) -> List[np.ndarray]:
    """Keep at most ``max_masks`` valid masks using the shared deterministic order."""
    if max_masks < 0:
        raise ValueError("max_masks must be >= 0")
    return sort_masks_deterministic(masks)[:max_masks]


def norm_bbox_to_pixels(
    bbox: Sequence[float], width: int, height: int
) -> Tuple[int, int, int, int]:
    """Convert a normalized [x1, y1, x2, y2] box to integer pixel bounds (x1<x2, y1<y2)."""
    if len(bbox) != 4:
        raise SegContractError(f"bbox must have 4 values, got {bbox!r}")
    vals = [float(v) for v in bbox]
    if not all(np.isfinite(vals)):
        raise SegContractError(f"bbox contains non-finite values: {bbox!r}")
    if any(v < 0.0 or v > 1.0 for v in vals):
        raise SegContractError(f"bbox must be normalized in [0,1]: {bbox!r}")
    x1f, y1f, x2f, y2f = vals
    if not (x2f > x1f and y2f > y1f):
        raise SegContractError(f"bbox must satisfy x2>x1 and y2>y1: {bbox!r}")

    x1 = int(np.clip(np.floor(x1f * width), 0, width - 1))
    y1 = int(np.clip(np.floor(y1f * height), 0, height - 1))
    x2 = int(np.clip(np.ceil(x2f * width), 1, width))
    y2 = int(np.clip(np.ceil(y2f * height), 1, height))
    if x2 <= x1:
        x2 = min(width, x1 + 1)
    if y2 <= y1:
        y2 = min(height, y1 + 1)
    return x1, y1, x2, y2


def boxes_to_roi(
    boxes_norm: Sequence[Sequence[float]], width: int, height: int
) -> Tuple[np.ndarray, List[Tuple[int, int, int, int]]]:
    """Union mask and pixel boxes for a list of normalized boxes."""
    roi = np.zeros((height, width), dtype=bool)
    px_boxes: List[Tuple[int, int, int, int]] = []
    for b in boxes_norm:
        x1, y1, x2, y2 = norm_bbox_to_pixels(b, width, height)
        roi[y1:y2, x1:x2] = True
        px_boxes.append((x1, y1, x2, y2))
    return roi, px_boxes


def filter_masks_by_roi(
    masks: Sequence[np.ndarray],
    roi_mask: np.ndarray,
    min_fraction: float = ROI_MIN_MASK_FRACTION,
) -> Tuple[List[np.ndarray], List[float]]:
    """Keep masks whose area is at least ``min_fraction`` inside the ROI and clip them to it.

    Returns clipped masks (pixels outside the ROI removed) and the kept overlap fractions.
    No synthetic/rectangular fallback masks are ever produced here.
    """
    kept: List[np.ndarray] = []
    fractions: List[float] = []
    for m in masks:
        mm = np.asarray(m, dtype=bool)
        area = int(mm.sum())
        if area == 0:
            continue
        inter = mm & roi_mask
        frac = float(inter.sum()) / float(area)
        if frac >= min_fraction:
            kept.append(inter)
            fractions.append(round(frac, 4))
    return kept, fractions


def roi_overlap_fractions(
    masks: Sequence[np.ndarray], roi_mask: np.ndarray
) -> List[float]:
    """Fraction of each mask's area that falls inside the ROI (diagnostics)."""
    out: List[float] = []
    for m in masks:
        mm = np.asarray(m, dtype=bool)
        area = int(mm.sum())
        out.append(round(float((mm & roi_mask).sum()) / float(area), 4) if area else 0.0)
    return out


def _label_rect(cx: int, cy: int, tw: int, th: int, width: int, height: int) -> Tuple[int, int, int, int]:
    pad = 3
    x0 = cx - tw // 2 - pad
    y0 = cy - th // 2 - pad
    x1 = x0 + tw + 2 * pad
    y1 = y0 + th + 2 * pad
    x0 = int(np.clip(x0, 0, max(0, width - 1)))
    y0 = int(np.clip(y0, 0, max(0, height - 1)))
    x1 = int(np.clip(x1, x0 + 1, width))
    y1 = int(np.clip(y1, y0 + 1, height))
    return x0, y0, x1, y1


def _clamp_rect_into(rect, bounds, width, height):
    x0, y0, x1, y1 = rect
    bx0, by0, bx1, by1 = bounds
    bx0 = max(0, min(bx0, width - 1))
    by0 = max(0, min(by0, height - 1))
    bx1 = max(bx0 + 1, min(bx1, width))
    by1 = max(by0 + 1, min(by1, height))
    w = x1 - x0
    h = y1 - y0
    if x0 < bx0:
        x0, x1 = bx0, bx0 + w
    if x1 > bx1:
        x1, x0 = bx1, bx1 - w
    if y0 < by0:
        y0, y1 = by0, by0 + h
    if y1 > by1:
        y1, y0 = by1, by1 - h
    x0 = max(bx0, min(x0, bx1 - 1))
    y0 = max(by0, min(y0, by1 - 1))
    x1 = min(bx1, max(x1, x0 + 1))
    y1 = min(by1, max(y1, y0 + 1))
    return x0, y0, x1, y1


def overlay_som(
    image: Image.Image,
    masks: Sequence[np.ndarray],
    alpha: float = 0.35,
    draw_labels: bool = True,
    palette: Sequence[Tuple[int, int, int]] = PALETTE,
    min_area: int = MIN_MASK_AREA,
    label_clip_boxes: Optional[Sequence[Tuple[int, int, int, int]]] = None,
) -> Tuple[Image.Image, RenderStats]:
    """Alpha-blend masks and draw sequential 1..N labels.

    Args:
        image: RGB input (converted internally).
        masks: boolean masks in the image coordinate system.
        label_clip_boxes: optional per-mask pixel boxes; when given, each label is
            clamped inside its box (used by local_som to keep marks inside the ROI).
    """
    img = image.convert("RGB")
    width, height = img.size
    base = np.array(img, dtype=np.float32)
    union = np.zeros((height, width), dtype=bool)

    valid: List[Tuple[np.ndarray, Tuple[int, int, int, int]]] = []
    dropped = 0
    for m in masks:
        mm = as_binary_mask(m, shape=(height, width))
        if int(mm.sum()) < min_area:
            dropped += 1
            continue
        valid.append((mm, _bbox_of_mask(mm)))

    if label_clip_boxes is not None and len(label_clip_boxes) != len(masks):
        raise SegContractError("label_clip_boxes must align 1:1 with masks (including dropped ones)")

    out_img = img
    label_rects: List[Tuple[int, int, int, int]] = []
    if valid:
        # Recompute clip boxes for the masks that survived the area filter.
        clip_iter = None
        if label_clip_boxes is not None:
            clip_iter = []
            for m, box in zip(masks, label_clip_boxes):
                if int(np.asarray(m, dtype=bool).sum()) >= min_area:
                    clip_iter.append(box)

        for idx, (m, _) in enumerate(valid, start=1):
            union |= m
            color = np.array(palette[(idx - 1) % len(palette)], dtype=np.float32)
            base[m] = base[m] * (1.0 - alpha) + color * alpha

        out_arr = np.clip(np.rint(base), 0, 255).astype(np.uint8)
        out_img = Image.fromarray(out_arr)

        if draw_labels:
            draw = ImageDraw.Draw(out_img)
            for idx, (m, _) in enumerate(valid, start=1):
                ys, xs = np.where(m)
                cx, cy = int(xs.mean()), int(ys.mean())
                text = str(idx)
                l, t, r, b = draw.textbbox((0, 0), text)
                rect = _label_rect(cx, cy, r - l, b - t, width, height)
                if clip_iter is not None:
                    rect = _clamp_rect_into(rect, clip_iter[idx - 1], width, height)
                draw.rectangle(rect, fill=(15, 23, 42), outline=(255, 255, 255), width=1)
                draw.text((rect[0] + 3, rect[1] + 1), text, fill=(255, 255, 255))
                label_rects.append(rect)

    coverage = float(union.sum()) / float(width * height) if width * height else 0.0
    return out_img, RenderStats(
        num_rendered=len(valid),
        coverage_ratio=round(coverage, 4),
        areas=[int(m.sum()) for m, _ in valid],
        dropped_small=dropped,
        label_boxes=label_rects,
    )


def nearest_roi_box(
    mask: np.ndarray, roi_boxes: Sequence[Tuple[int, int, int, int]]
) -> Optional[Tuple[int, int, int, int]]:
    """Pick the ROI box containing the mask centroid, else the closest box (for label clamping)."""
    if not roi_boxes:
        return None
    ys, xs = np.where(mask)
    if xs.size == 0:
        return roi_boxes[0]
    cx, cy = float(xs.mean()), float(ys.mean())
    for x1, y1, x2, y2 in roi_boxes:
        if x1 <= cx < x2 and y1 <= cy < y2:
            return (x1, y1, x2, y2)
    best, best_d = roi_boxes[0], None
    for box in roi_boxes:
        x1, y1, x2, y2 = box
        dx = max(x1 - cx, 0, cx - x2)
        dy = max(y1 - cy, 0, cy - y2)
        d = dx * dx + dy * dy
        if best_d is None or d < best_d:
            best, best_d = box, d
    return best


def overlap_stats(masks: Sequence[np.ndarray], palette_size: int = len(PALETTE)) -> Dict[str, float]:
    """Overlap / repeated-coloring diagnostics for a rendered mask set."""
    n = len(masks)
    if n == 0:
        return {"n_masks": 0, "multi_cover_pixels": 0, "multi_cover_ratio": 0.0,
                "multi_cover_of_union": 0.0, "mean_pairwise_iou": 0.0,
                "pairs_overlapping": 0, "color_reuse_count": 0,
                "same_color_overlap_pixels": 0}
    h, w = masks[0].shape
    counts = np.zeros((h, w), dtype=np.uint16)
    for m in masks:
        counts += np.asarray(m, dtype=np.uint16)
    union = counts > 0
    multi = counts >= 2
    ious, pairs_overlap, same_color_overlap = [], 0, 0
    for i in range(n):
        for j in range(i + 1, n):
            inter = int(np.logical_and(masks[i], masks[j]).sum())
            if inter:
                pairs_overlap += 1
                ious.append(inter / int(np.logical_or(masks[i], masks[j]).sum()))
                if i % palette_size == j % palette_size:
                    same_color_overlap += inter
    return {
        "n_masks": n,
        "multi_cover_pixels": int(multi.sum()),
        "multi_cover_ratio": round(float(multi.sum()) / float(h * w), 4),
        "multi_cover_of_union": round(float(multi.sum()) / max(1, int(union.sum())), 4),
        "mean_pairwise_iou": round(float(np.mean(ious)), 4) if ious else 0.0,
        "pairs_overlapping": int(pairs_overlap),
        "color_reuse_count": max(0, n - palette_size),
        "same_color_overlap_pixels": int(same_color_overlap),
    }


def build_meta_entry(
    img_idx: int, output_rel_path: str, mode: str, stats: RenderStats
) -> Dict[str, object]:
    """Contract-compatible per-image metadata (exactly the documented fields)."""
    return {
        "img_idx": int(img_idx),
        "output_rel_path": output_rel_path,
        "num_masks": int(stats.num_rendered),
        "coverage_ratio": float(stats.coverage_ratio),
        "mask_summary": (
            f"Mode={mode}: {stats.num_rendered} labeled mask region(s) "
            f"covering {int(round(stats.coverage_ratio * 100))}% of image area."
        ),
    }
