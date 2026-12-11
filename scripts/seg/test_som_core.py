"""CPU unit tests for the SoM core (no SAM2 / torch required).

Run:
    python -m scripts.seg.test_som_core -v
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.seg.som_core import (
    DENSE_MAX_MASKS,
    MIN_MASK_AREA,
    SPARSE_MAX_MASKS,
    SegContractError,
    boxes_to_roi,
    build_meta_entry,
    filter_masks_by_roi,
    norm_bbox_to_pixels,
    overlay_som,
    select_masks,
    sort_masks_deterministic,
)
from scripts.seg.run_sam2_som import grounding_image_entry


def rect(h, w, x1, y1, x2, y2):
    m = np.zeros((h, w), dtype=bool)
    m[y1:y2, x1:x2] = True
    return m


def solid(w, h, color=(100, 100, 100)):
    return Image.fromarray(np.full((h, w, 3), color, dtype=np.uint8), mode="RGB")


class TestOverlay(unittest.TestCase):
    def test_01_single_rect_alpha_blend(self):
        img = solid(10, 10)
        m = rect(10, 10, 2, 2, 6, 6)
        out, stats = overlay_som(img, [m], alpha=0.5, draw_labels=False, min_area=0)
        arr = np.array(out)
        # palette[0] = (230, 57, 70), base 100, alpha 0.5 -> round(165), round(78.5)=78? np.rint(78.5)=78 (banker's)
        self.assertEqual(stats.num_rendered, 1)
        np.testing.assert_array_equal(arr[2, 2], np.array([165, 78, 85], dtype=np.uint8))
        np.testing.assert_array_equal(arr[0, 0], np.array([100, 100, 100], dtype=np.uint8))

    def test_02_overlap_union_coverage(self):
        img = solid(10, 10)
        a = rect(10, 10, 0, 0, 4, 4)      # 16 px
        b = rect(10, 10, 2, 2, 6, 6)      # 16 px, overlap 4 px -> union 28
        _, stats = overlay_som(img, [a, b], alpha=0.5, draw_labels=False, min_area=0)
        self.assertEqual(stats.num_rendered, 2)
        self.assertAlmostEqual(stats.coverage_ratio, 28 / 100, places=4)

    def test_03_small_mask_filtered_and_not_counted(self):
        img = solid(40, 40)
        tiny = rect(40, 40, 0, 0, 4, 4)          # 16 px < 32
        big = rect(40, 40, 10, 10, 30, 30)       # 400 px
        _, stats = overlay_som(img, [tiny, big], alpha=0.5, draw_labels=False)
        self.assertEqual(stats.num_rendered, 1)
        self.assertEqual(stats.dropped_small, 1)
        self.assertEqual(stats.areas, [400])

    def test_04_empty_masks(self):
        img = solid(8, 8)
        out, stats = overlay_som(img, [], alpha=0.5, draw_labels=True)
        self.assertEqual(stats.num_rendered, 0)
        self.assertEqual(stats.coverage_ratio, 0.0)
        np.testing.assert_array_equal(np.array(out), np.array(img))

    def test_labels_sequential_and_bounded(self):
        img = solid(60, 80)
        masks = [rect(80, 60, 2, 2, 20, 20), rect(80, 60, 30, 30, 58, 58)]
        out, stats = overlay_som(img, masks, alpha=0.3, draw_labels=True)
        self.assertEqual(stats.num_rendered, 2)
        self.assertEqual(len(stats.label_boxes), 2)
        for x0, y0, x1, y1 in stats.label_boxes:
            self.assertTrue(0 <= x0 < x1 <= 60)
            self.assertTrue(0 <= y0 < y1 <= 80)

    def test_shape_mismatch_raises(self):
        img = solid(10, 10)
        with self.assertRaises(SegContractError):
            overlay_som(img, [np.zeros((5, 5), dtype=bool)], alpha=0.5)


class TestSelection(unittest.TestCase):
    def test_05_sparse_dense_caps(self):
        masks = [rect(100, 100, i, 0, i + 2, 2 + i) for i in range(50)]
        sparse = select_masks(masks, SPARSE_MAX_MASKS)
        dense = select_masks(masks, DENSE_MAX_MASKS)
        self.assertEqual(len(sparse), 12)
        self.assertEqual(len(dense), 35)
        # deterministic order: larger areas first (area grows with i)
        areas = [int(m.sum()) for m in dense]
        self.assertEqual(areas, sorted(areas, reverse=True))

    def test_cap_is_upper_bound_not_padding(self):
        masks = [rect(50, 50, 0, 0, 10, 10), rect(50, 50, 2, 2, 8, 8)]
        self.assertEqual(len(select_masks(masks, 35)), 2)

    def test_deterministic_sort_tiebreak(self):
        m1 = rect(20, 20, 0, 0, 4, 4)
        m2 = rect(20, 20, 5, 5, 9, 9)
        first = sort_masks_deterministic([m1, m2])
        second = sort_masks_deterministic([m1, m2])
        for a, b in zip(first, second):
            np.testing.assert_array_equal(a, b)


class TestGeometry(unittest.TestCase):
    def test_06_norm_bbox_to_pixels(self):
        self.assertEqual(norm_bbox_to_pixels([0.1, 0.2, 0.5, 0.6], 100, 50), (10, 10, 50, 30))

    def test_bbox_invalid(self):
        with self.assertRaises(SegContractError):
            norm_bbox_to_pixels([0.5, 0.2, 0.4, 0.6], 100, 100)  # x2 < x1
        with self.assertRaises(SegContractError):
            norm_bbox_to_pixels([-0.1, 0.0, 0.5, 0.5], 100, 100)

    def test_07_multi_roi_union(self):
        roi, boxes = boxes_to_roi([[0.0, 0.0, 0.5, 0.5], [0.5, 0.5, 1.0, 1.0]], 10, 10)
        self.assertEqual(boxes, [(0, 0, 5, 5), (5, 5, 10, 10)])
        self.assertEqual(int(roi.sum()), 50)

    def test_08_roi_filter_and_clip(self):
        roi, _ = boxes_to_roi([[0.0, 0.0, 0.5, 0.5]], 10, 10)
        inside = rect(10, 10, 1, 1, 4, 4)      # fully inside
        straddle = rect(10, 10, 3, 3, 8, 8)    # 4/25 = 16% inside -> dropped at 0.25
        kept, fracs = filter_masks_by_roi([inside, straddle], roi, min_fraction=0.25)
        self.assertEqual(len(kept), 1)
        np.testing.assert_array_equal(kept[0], inside)
        self.assertAlmostEqual(fracs[0], 1.0)

    def test_roi_clipping_removes_outside_pixels(self):
        roi, _ = boxes_to_roi([[0.0, 0.0, 0.5, 0.5]], 10, 10)
        mask = rect(10, 10, 2, 2, 9, 9)        # 49 px, 9 inside (18%) -> drop
        kept, _ = filter_masks_by_roi([mask], roi, min_fraction=0.1)
        self.assertEqual(len(kept), 1)
        self.assertEqual(int(kept[0].sum()), 9)
        self.assertFalse(kept[0][8, 8])

    def test_09_zero_boxes(self):
        roi, boxes = boxes_to_roi([], 10, 10)
        self.assertEqual(int(roi.sum()), 0)
        self.assertEqual(boxes, [])
        kept, fracs = filter_masks_by_roi([rect(10, 10, 1, 1, 5, 5)], roi)
        self.assertEqual(kept, [])
        self.assertEqual(fracs, [])


class TestGroundingContract(unittest.TestCase):
    def _grounding(self):
        return {
            "ERQA_1": {
                "images": [
                    {"img_idx": 0, "width": 10, "height": 10,
                     "detections": [{"bbox_xyxy_norm": [0.1, 0.1, 0.5, 0.5]}]},
                    {"img_idx": 1, "width": 10, "height": 10, "detections": []},
                ]
            }
        }

    def test_10_missing_qid_or_img_idx(self):
        g = self._grounding()
        with self.assertRaises(SegContractError):
            grounding_image_entry(g, "ERQA_999", 0, 10, 10)
        with self.assertRaises(SegContractError):
            grounding_image_entry(g, "ERQA_1", 2, 10, 10)

    def test_size_mismatch(self):
        with self.assertRaises(SegContractError):
            grounding_image_entry(self._grounding(), "ERQA_1", 0, 11, 10)

    def test_zero_detection_is_valid(self):
        boxes, px = grounding_image_entry(self._grounding(), "ERQA_1", 1, 10, 10)
        self.assertEqual(boxes, [])
        self.assertEqual(px, [])

    def test_load_grounding_missing_file(self):
        from scripts.seg.run_sam2_som import load_grounding
        with self.assertRaises(FileNotFoundError):
            load_grounding(Path(tempfile.gettempdir()) / "definitely_missing_grounding.json")


class TestLocalRoiProtection(unittest.TestCase):
    def test_11_pixels_outside_roi_unchanged(self):
        img = solid(60, 80, (40, 50, 60))
        roi, boxes_px = boxes_to_roi([[0.1, 0.1, 0.6, 0.7]], 60, 80)
        mask = rect(80, 60, 5, 5, 30, 30)
        kept, _ = filter_masks_by_roi([mask], roi, min_fraction=0.05)
        clip = [boxes_px[0]] * len(kept)
        out, stats = overlay_som(img, kept, alpha=0.5, draw_labels=True, label_clip_boxes=clip)
        before, after = np.array(img), np.array(out)
        outside = ~roi
        np.testing.assert_array_equal(before[outside], after[outside])
        self.assertTrue(stats.num_rendered >= 1)

    def test_label_clamped_inside_roi(self):
        img = solid(40, 40)
        boxes_px = [(0, 0, 20, 20)]
        mask = rect(40, 40, 1, 1, 19, 19)
        out, stats = overlay_som(img, [mask], alpha=0.4, draw_labels=True,
                                 label_clip_boxes=boxes_px)
        for x0, y0, x1, y1 in stats.label_boxes:
            self.assertTrue(0 <= x0 < x1 <= 20)
            self.assertTrue(0 <= y0 < y1 <= 20)


class TestOverlapAndPools(unittest.TestCase):
    def test_overlap_stats_identical_masks(self):
        from scripts.seg.som_core import overlap_stats
        m = rect(10, 10, 1, 1, 9, 9)
        st = overlap_stats([m, m])
        self.assertEqual(st["n_masks"], 2)
        self.assertEqual(st["multi_cover_pixels"], 64)
        self.assertAlmostEqual(st["multi_cover_ratio"], 0.64)
        self.assertAlmostEqual(st["mean_pairwise_iou"], 1.0)

    def test_pool_roundtrip(self):
        import tempfile
        from scripts.seg.run_sam2_som import load_pool, pool_signature, save_pool
        pool = [rect(20, 30, 1, 1, 9, 9), rect(20, 30, 5, 5, 20, 15)]
        sig = pool_signature("model-x", 0, 32, 0.75, 0.85)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "pool.npz"
            save_pool(p, pool, (20, 30), sig, "abc")
            loaded = load_pool(p, (20, 30), sig, "abc")
            self.assertEqual(len(loaded), 2)
            for a, b in zip(pool, loaded):
                np.testing.assert_array_equal(a, b)
            with self.assertRaises(SegContractError):
                load_pool(p, (20, 30), pool_signature("model-x", 0, 32, 0.88, 0.95), "abc")
            with self.assertRaises(SegContractError):
                load_pool(p, (20, 30), sig, "other-image")

    def test_pool_source_manifest(self):
        import tempfile
        from scripts.seg.run_sam2_som import pool_signature, save_pool, write_pool_source
        sig = pool_signature("model-x", 0, 32, 0.75, 0.85)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            save_pool(d / "a.npz", [rect(20, 30, 1, 1, 9, 9)], (20, 30), sig, "abc")
            out = write_pool_source(d, "cuda", "float32", "model-x", sig)
            m = json.loads(out.read_text())
            self.assertEqual(m["backend"], "cuda")
            self.assertEqual(m["dtype"], "float32")
            self.assertEqual(m["n_files"], 1)
            self.assertIn("a.npz", m["files"])


class TestMetaContract(unittest.TestCase):
    def test_12_meta_fields_and_path(self):
        from scripts.seg.som_core import RenderStats
        stats = RenderStats(num_rendered=3, coverage_ratio=0.1234, areas=[1, 2, 3])
        entry = build_meta_entry(2, "cache/seg/som_dense/ERQA_1_2.jpg", "som_dense", stats)
        self.assertEqual(set(entry), {"img_idx", "output_rel_path", "num_masks",
                                      "coverage_ratio", "mask_summary"})
        self.assertEqual(entry["num_masks"], 3)
        self.assertEqual(entry["img_idx"], 2)
        self.assertIn("3 labeled mask region(s)", entry["mask_summary"])
        json.dumps(entry)  # must be JSON serializable

    def test_13_determinism(self):
        img = solid(50, 50)
        masks = [rect(50, 50, i, i, i + 10, i + 10) for i in range(0, 20, 3)]
        a1, s1 = overlay_som(img, masks, alpha=0.35, draw_labels=True)
        a2, s2 = overlay_som(img, masks, alpha=0.35, draw_labels=True)
        np.testing.assert_array_equal(np.array(a1), np.array(a2))
        self.assertEqual(s1.num_rendered, s2.num_rendered)
        self.assertEqual(s1.label_boxes, s2.label_boxes)


if __name__ == "__main__":
    unittest.main(verbosity=2)
