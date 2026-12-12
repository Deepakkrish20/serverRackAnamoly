"""Unit tests for ORB + RANSAC image alignment and safeguards (Phase 02).

Note: Tests use deterministic synthetic server-rack-like imagery to verify
registration logic and failure safeguards; synthetic testing does not prove
real-world field performance.
"""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from modules.image_alignment import AlignmentConfig, align_inspection_image
from modules.image_preprocessing import PreprocessingConfig, preprocess_image_pair


def _create_textured_rack_scene(width: int = 640, height: int = 480) -> np.ndarray:
    """Create a rich, non-periodic synthetic server rack image for ORB matching."""
    rng = np.random.default_rng(101)
    img = np.full((height, width, 3), 32, dtype=np.uint8)

    # Rack frame & mounting studs
    cv2.rectangle(img, (24, 18), (width - 24, height - 18), (110, 115, 125), 3)
    for y in range(28, height - 28, 22):
        cv2.circle(img, (34, y), 3, (190, 190, 190), -1)
        cv2.circle(img, (width - 34, y), 3, (190, 190, 190), -1)

    # Distinct asymmetrical server bays, labels, ports, and cable runs
    bay_specs = [
        (52, 40, width - 52, 108, "CTRL-A1", (45, 210, 75), 5),
        (52, 120, width - 52, 192, "STOR-B7", (30, 175, 240), 8),
        (52, 206, width - 52, 276, "SWCH-C3", (45, 210, 75), 12),
        (52, 290, width - 52, 365, "COMP-D9", (220, 190, 40), 6),
        (52, 380, width - 52, 450, "UPS-E2", (45, 210, 75), 4),
    ]
    for idx, (x0, y0, x1, y1, label, led_color, ports) in enumerate(bay_specs):
        cv2.rectangle(img, (x0, y0), (x1, y1), (62, 66, 74), -1)
        cv2.rectangle(img, (x0, y0), (x1, y1), (165, 170, 178), 2)
        cv2.putText(
            img,
            label,
            (x0 + 12, y0 + 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (235, 235, 240),
            1,
        )
        # Unique port grid per row so rows are not visually identical
        step = max(18, (x1 - x0 - 160) // ports)
        for p in range(ports):
            px = x0 + 115 + p * step
            py = y0 + 14 + (p % 2) * 18
            cv2.rectangle(img, (px, py), (px + 11, py + 12), (18, 20, 24), -1)
            cv2.rectangle(img, (px, py), (px + 11, py + 12), (140, 145, 155), 1)
        cv2.circle(img, (x1 - 24, y0 + 24), 5, led_color, -1)
        # Diagonal patch cable markings
        cv2.line(
            img,
            (x0 + 130 + idx * 35, y1 - 8),
            (x0 + 210 + idx * 45, y0 + 8),
            (180 - idx * 20, 90 + idx * 25, 210),
            2,
        )

    # Deterministic fine surface texture
    texture = rng.integers(-8, 9, size=img.shape, dtype=np.int16)
    return np.clip(img.astype(np.int16) + texture, 0, 255).astype(np.uint8)


class TestImageAlignment(unittest.TestCase):
    """Verify registration accuracy and failure safeguards across Scenarios 1-8."""

    def setUp(self) -> None:
        self.ref = _create_textured_rack_scene(640, 480)
        self.prep_cfg = PreprocessingConfig(use_clahe=True, noise_filter="gaussian")
        self.align_cfg = AlignmentConfig()

    def test_01_identical_images_align_cleanly(self) -> None:
        """Test 1: Identical images succeed with high inlier ratio and full coverage."""
        ref_res, insp_res = preprocess_image_pair(self.ref, self.ref.copy(), self.prep_cfg)
        result = align_inspection_image(
            ref_res.processed_bgr, insp_res.processed_bgr, self.align_cfg
        )

        self.assertTrue(result.metrics.aligned_successfully, result.metrics.failure_reason)
        self.assertFalse(result.metrics.is_fallback)
        self.assertEqual(result.metrics.alignment_status, "ALIGNED")
        self.assertGreater(result.metrics.ransac_inliers, 20)
        self.assertGreater(result.metrics.inlier_ratio, 0.70)
        self.assertGreater(result.metrics.valid_canvas_coverage, 0.95)

    def test_02_different_resolutions_align_successfully(self) -> None:
        """Test 2: Different input resolutions align accurately onto reference frame."""
        low_res = cv2.resize(self.ref, (400, 300), interpolation=cv2.INTER_AREA)
        ref_res, insp_res = preprocess_image_pair(self.ref, low_res, self.prep_cfg)
        result = align_inspection_image(
            ref_res.processed_bgr, insp_res.processed_bgr, self.align_cfg
        )

        self.assertTrue(result.metrics.aligned_successfully, result.metrics.failure_reason)
        self.assertEqual(result.aligned_bgr.shape, ref_res.processed_bgr.shape)
        self.assertGreater(result.metrics.valid_canvas_coverage, 0.90)

    def test_03_slight_translation_recovers_alignment(self) -> None:
        """Test 3: Slight horizontal and vertical camera shift is aligned."""
        h, w = self.ref.shape[:2]
        shift_m = np.float32([[1.0, 0.0, 18.0], [0.0, 1.0, -12.0]])
        shifted = cv2.warpAffine(self.ref, shift_m, (w, h), borderValue=(25, 25, 25))

        ref_res, insp_res = preprocess_image_pair(self.ref, shifted, self.prep_cfg)
        result = align_inspection_image(
            ref_res.processed_bgr, insp_res.processed_bgr, self.align_cfg
        )

        self.assertTrue(result.metrics.aligned_successfully, result.metrics.failure_reason)
        self.assertGreater(result.metrics.ransac_inliers, 15)
        self.assertGreater(result.metrics.valid_canvas_coverage, 0.85)

    def test_04_small_rotation_recovers_alignment(self) -> None:
        """Test 4: Small rotational difference (~4 degrees) is corrected by homography."""
        h, w = self.ref.shape[:2]
        rot_m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 4.0, 1.0)
        rotated = cv2.warpAffine(self.ref, rot_m, (w, h), borderValue=(25, 25, 25))

        ref_res, insp_res = preprocess_image_pair(self.ref, rotated, self.prep_cfg)
        result = align_inspection_image(
            ref_res.processed_bgr, insp_res.processed_bgr, self.align_cfg
        )

        self.assertTrue(result.metrics.aligned_successfully, result.metrics.failure_reason)
        self.assertIsNotNone(result.metrics.estimated_rotation_deg)
        self.assertAlmostEqual(abs(result.metrics.estimated_rotation_deg or 0.0), 4.0, delta=1.5)

    def test_05_brightness_variations_align_successfully(self) -> None:
        """Test 5: Brightness/exposure shifts align cleanly after preprocessing."""
        bright = np.clip(self.ref.astype(np.float32) * 1.35 + 28.0, 0, 255).astype(np.uint8)
        ref_res, insp_res = preprocess_image_pair(self.ref, bright, self.prep_cfg)
        result = align_inspection_image(
            ref_res.processed_bgr, insp_res.processed_bgr, self.align_cfg
        )

        self.assertTrue(result.metrics.aligned_successfully, result.metrics.failure_reason)
        self.assertGreater(result.metrics.inlier_ratio, 0.50)

    def test_06_insufficient_visual_features_reported_cleanly(self) -> None:
        """Test 6: Featureless image fails cleanly with explicit reason and fallback."""
        blank_insp = np.full((480, 640, 3), 120, dtype=np.uint8)
        ref_res, insp_res = preprocess_image_pair(self.ref, blank_insp, self.prep_cfg)
        result = align_inspection_image(
            ref_res.processed_bgr, insp_res.processed_bgr, self.align_cfg
        )

        self.assertFalse(result.metrics.aligned_successfully)
        self.assertTrue(result.metrics.is_fallback)
        self.assertEqual(result.metrics.alignment_status, "UNALIGNED (Fallback)")
        self.assertIsNotNone(result.metrics.failure_reason)
        self.assertIn("Insufficient", result.metrics.failure_reason or "")
        self.assertEqual(result.aligned_bgr.shape, ref_res.processed_bgr.shape)

    def test_08_significantly_different_viewpoint_rejected(self) -> None:
        """Test 8: Extreme viewpoint change or unrelated scene is rejected safely."""
        # Case A: Completely unrelated scene geometry
        rng = np.random.default_rng(999)
        unrelated = np.zeros((480, 640, 3), dtype=np.uint8)
        for _ in range(40):
            cx, cy = int(rng.integers(40, 600)), int(rng.integers(40, 440))
            r = int(rng.integers(10, 35))
            color = tuple(int(c) for c in rng.integers(80, 255, size=3))
            cv2.circle(unrelated, (cx, cy), r, color, 2)

        ref_res, insp_unrelated = preprocess_image_pair(self.ref, unrelated, self.prep_cfg)
        res_unrelated = align_inspection_image(
            ref_res.processed_bgr, insp_unrelated.processed_bgr, self.align_cfg
        )
        self.assertFalse(res_unrelated.metrics.aligned_successfully)
        self.assertTrue(res_unrelated.metrics.is_fallback)
        self.assertIsNotNone(res_unrelated.metrics.failure_reason)

        # Case B: Severe viewpoint change (65 deg rotation + large off-frame translation)
        h, w = self.ref.shape[:2]
        rot_extreme = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 65.0, 0.75)
        rot_extreme[0, 2] += 180.0
        extreme_view = cv2.warpAffine(self.ref, rot_extreme, (w, h), borderValue=(15, 15, 15))

        _, insp_extreme = preprocess_image_pair(self.ref, extreme_view, self.prep_cfg)
        res_extreme = align_inspection_image(
            ref_res.processed_bgr, insp_extreme.processed_bgr, self.align_cfg
        )
        self.assertFalse(res_extreme.metrics.aligned_successfully)
        self.assertTrue(res_extreme.metrics.is_fallback)
        self.assertIsNotNone(res_extreme.metrics.failure_reason)


if __name__ == "__main__":
    unittest.main()
