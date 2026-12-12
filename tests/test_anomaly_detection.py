"""Unit tests for Structural Similarity (SSIM) analysis (Phase 03 – Module 01).

Note: Tests use deterministic synthetic server-rack imagery to verify SSIM score
calculation, difference map normalization, Phase 02 integration, and invalid-input
handling; synthetic testing does not represent real-world field accuracy.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from modules import AnomalyDetectionConfig, detect_anomalies
from modules.anomaly_detection import (
    AnomalyLocalizationConfig,
    AnomalyMaskError,
    AnomalyScoringConfig,
    AnomalyScoringError,
    PixelDifferenceError,
    SSIMComparisonError,
    apply_difference_threshold,
    calculate_anomaly_score,
    calculate_pixel_difference,
    calculate_ssim,
    combine_difference_maps,
    compare_phase2_outputs,
    detect_anomaly_contours,
    detect_suspicious_regions,
    detect_suspicious_regions_from_phase2,
    evaluate_anomaly_inspection,
    evaluate_anomaly_inspection_from_phase2,
    filter_anomaly_regions,
    generate_anomaly_mask,
    generate_difference_mask,
    generate_difference_mask_from_phase2,
    generate_ssim_difference_map,
)
from modules.visualization import (
    VisualizationError,
    create_binary_mask_visualization,
    create_combined_anomaly_heatmap,
    create_pixel_difference_visualization,
    create_side_by_side_comparison,
    create_ssim_heatmap,
    draw_suspicious_regions,
)
from modules.image_alignment import AlignmentConfig, align_inspection_image
from modules.image_preprocessing import PreprocessingConfig, preprocess_image_pair


def _create_rack_reference(width: int = 640, height: int = 480) -> np.ndarray:
    """Create a deterministic synthetic server rack scene with distinct bays."""
    rng = np.random.default_rng(202)
    img = np.full((height, width, 3), 34, dtype=np.uint8)

    cv2.rectangle(img, (24, 18), (width - 24, height - 18), (115, 120, 128), 3)
    bays = [
        (52, 40, width - 52, 112, "CTRL-A1", 5),
        (52, 126, width - 52, 198, "STOR-B7", 8),
        (52, 212, width - 52, 284, "SWCH-C3", 10),
        (52, 298, width - 52, 370, "COMP-D9", 6),
        (52, 384, width - 52, 452, "UPS-E2", 4),
    ]
    for idx, (x0, y0, x1, y1, label, ports) in enumerate(bays):
        cv2.rectangle(img, (x0, y0), (x1, y1), (64, 68, 76), -1)
        cv2.rectangle(img, (x0, y0), (x1, y1), (170, 175, 182), 2)
        cv2.putText(
            img,
            label,
            (x0 + 12, y0 + 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (235, 235, 240),
            1,
        )
        step = max(18, (x1 - x0 - 160) // ports)
        for p in range(ports):
            px = x0 + 120 + p * step
            py = y0 + 16 + (p % 2) * 18
            cv2.rectangle(img, (px, py), (px + 12, py + 12), (20, 22, 26), -1)
            cv2.rectangle(img, (px, py), (px + 12, py + 12), (145, 150, 160), 1)
        cv2.circle(img, (x1 - 24, y0 + 24), 5, (45, 210, 80), -1)
        cv2.line(
            img,
            (x0 + 135 + idx * 30, y1 - 8),
            (x0 + 215 + idx * 38, y0 + 8),
            (170 - idx * 15, 95 + idx * 20, 205),
            2,
        )

    noise = rng.integers(-5, 6, size=img.shape, dtype=np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


class TestStructuralSimilarityAnalysis(unittest.TestCase):
    """Verify SSIM score calculation, difference map output, and error handling."""

    def setUp(self) -> None:
        self.ref = _create_rack_reference(640, 480)
        self.prep_cfg = PreprocessingConfig(use_clahe=True, noise_filter="gaussian")
        self.align_cfg = AlignmentConfig()

    def test_01_identical_images(self) -> None:
        """Test 1: Identical images yield SSIM ~1.0 and an all-zero difference map."""
        score = calculate_ssim(self.ref, self.ref.copy())
        result = generate_ssim_difference_map(self.ref, self.ref.copy())

        self.assertAlmostEqual(score, 1.0, places=6)
        self.assertAlmostEqual(result.ssim_score, 1.0, places=6)
        self.assertEqual(result.difference_map.shape, (480, 640))
        self.assertEqual(result.difference_map.dtype, np.float32)
        self.assertEqual(result.difference_map_uint8.dtype, np.uint8)
        self.assertEqual(float(np.max(result.difference_map)), 0.0)
        self.assertEqual(int(np.max(result.difference_map_uint8)), 0)
        self.assertEqual(result.info.image_width, 640)
        self.assertEqual(result.info.image_height, 480)

    def test_02_missing_visible_component_reused_with_phase2(self) -> None:
        """Test 2: Missing visible bay produces localized difference via Phase 02 pipeline."""
        insp = self.ref.copy()
        # Remove/blank out a visible hardware bay region (STOR-B7)
        missing_box = (170, 130, 460, 192)
        x0, y0, x1, y1 = missing_box
        insp[y0:y1, x0:x1] = (20, 20, 22)

        ref_res, insp_res = preprocess_image_pair(self.ref, insp, self.prep_cfg)
        align_res = align_inspection_image(
            ref_res.processed_bgr, insp_res.processed_bgr, self.align_cfg
        )
        self.assertTrue(align_res.metrics.aligned_successfully, align_res.metrics.failure_reason)

        ssim_res = compare_phase2_outputs(ref_res, align_res)
        self.assertTrue(ssim_res.info.aligned_input_verified)
        self.assertLess(ssim_res.ssim_score, 0.98)
        self.assertGreaterEqual(float(np.min(ssim_res.difference_map)), 0.0)
        self.assertLessEqual(float(np.max(ssim_res.difference_map)), 1.0)

        # Difference inside the missing component should exceed unchanged region difference
        inside_diff = float(np.mean(ssim_res.difference_map[y0 + 8 : y1 - 8, x0 + 8 : x1 - 8]))
        unchanged_diff = float(np.mean(ssim_res.difference_map[390:440, 70:420]))
        self.assertGreater(inside_diff, unchanged_diff * 3.0)

    def test_03_different_structural_arrangements(self) -> None:
        """Test 3: Rearranging rack components yields substantially lower SSIM and high diffs."""
        rearranged = self.ref.copy()
        # Rearrange multiple rack units and mirror internal layouts horizontally/vertically
        slices = [
            (40, 112),
            (126, 198),
            (212, 284),
            (298, 370),
            (384, 452),
        ]
        reordered = [slices[3], slices[4], slices[0], slices[1], slices[2]]
        for (dst_y0, dst_y1), (src_y0, src_y1) in zip(slices, reordered):
            h = dst_y1 - dst_y0
            patch = self.ref[src_y0 : src_y0 + h, 52:588]
            rearranged[dst_y0:dst_y1, 52:588] = cv2.flip(patch, -1)

        result = generate_ssim_difference_map(self.ref, rearranged)
        self.assertLess(result.ssim_score, 0.85)
        self.assertGreater(result.info.difference_mean, 0.15)
        self.assertGreater(result.info.difference_max, 0.50)

    def test_04_minor_brightness_variations(self) -> None:
        """Test 4: Minor brightness shift preserves relatively high structural similarity."""
        bright_insp = np.clip(self.ref.astype(np.float32) * 1.12 + 12.0, 0, 255).astype(np.uint8)

        direct_res = generate_ssim_difference_map(self.ref, bright_insp)
        self.assertGreater(direct_res.ssim_score, 0.90)

        ref_res, insp_res = preprocess_image_pair(self.ref, bright_insp, self.prep_cfg)
        align_res = align_inspection_image(
            ref_res.processed_bgr, insp_res.processed_bgr, self.align_cfg
        )
        self.assertTrue(align_res.metrics.aligned_successfully, align_res.metrics.failure_reason)
        phase2_ssim = compare_phase2_outputs(ref_res, align_res)
        self.assertGreater(phase2_ssim.ssim_score, 0.88)

    def test_05_invalid_inputs_raise_meaningful_errors(self) -> None:
        """Test 5: Reject None, empty, mismatched shapes, invalid dtypes, NaN, and bad win_size."""
        with self.assertRaises(SSIMComparisonError):
            calculate_ssim(None, self.ref)  # type: ignore[arg-type]

        with self.assertRaises(SSIMComparisonError):
            calculate_ssim(self.ref, np.array([], dtype=np.uint8))

        smaller = cv2.resize(self.ref, (320, 240))
        with self.assertRaises(SSIMComparisonError):
            generate_ssim_difference_map(self.ref, smaller)

        with self.assertRaises(SSIMComparisonError):
            calculate_ssim(self.ref, self.ref, win_size=4)

        tiny = np.zeros((5, 5), dtype=np.uint8)
        with self.assertRaises(SSIMComparisonError):
            calculate_ssim(tiny, tiny, win_size=7)

        nan_img = self.ref.astype(np.float32)
        nan_img[10, 10, 0] = np.nan
        with self.assertRaises(SSIMComparisonError):
            calculate_ssim(self.ref, nan_img)

        # Unaligned Phase 02 fallback should be blocked unless explicitly allowed
        blank = np.full((480, 640, 3), 120, dtype=np.uint8)
        ref_res, blank_res = preprocess_image_pair(self.ref, blank, self.prep_cfg)
        failed_align = align_inspection_image(
            ref_res.processed_bgr, blank_res.processed_bgr, self.align_cfg
        )
        self.assertFalse(failed_align.metrics.aligned_successfully)
        with self.assertRaises(SSIMComparisonError):
            compare_phase2_outputs(ref_res, failed_align)


class TestPixelLevelDifferenceAnalysis(unittest.TestCase):
    """Verify cv2.absdiff, Gaussian noise reduction, thresholding, and masks (Module 02)."""

    def setUp(self) -> None:
        self.ref = _create_rack_reference(640, 480)
        self.prep_cfg = PreprocessingConfig(use_clahe=True, noise_filter="gaussian")
        self.align_cfg = AlignmentConfig()

    def test_01_identical_images_produce_zero_difference_and_empty_mask(self) -> None:
        """Identical images yield zero absdiff, zero stats, and an empty binary mask."""
        res = generate_difference_mask(self.ref, self.ref.copy(), threshold=25)
        self.assertEqual(res.abs_diff_image.shape, (480, 640, 3))
        self.assertEqual(res.gray_diff_image.shape, (480, 640))
        self.assertEqual(res.binary_mask.shape, (480, 640))
        self.assertEqual(res.normalized_diff_image.dtype, np.float32)
        self.assertEqual(res.stats.max_difference, 0)
        self.assertEqual(res.stats.changed_pixel_count, 0)
        self.assertEqual(res.stats.changed_pixel_percentage, 0.0)

        otsu_res = generate_difference_mask(self.ref, self.ref.copy(), method="otsu")
        self.assertEqual(otsu_res.stats.changed_pixel_count, 0)

    def test_02_missing_visible_component_highlights_removed_region(self) -> None:
        """Missing rack component creates localized high intensity and mask pixels."""
        insp = self.ref.copy()
        x0, y0, x1, y1 = 170, 130, 460, 192
        insp[y0:y1, x0:x1] = (15, 15, 18)

        res = generate_difference_mask(self.ref, insp, threshold=20, gaussian_kernel_size=3)
        self.assertGreater(res.stats.changed_pixel_count, 0)
        self.assertGreater(res.stats.mean_difference, 0.0)

        # Binary mask should activate inside the missing bay and stay quiet outside
        inside_pct = float(np.count_nonzero(res.binary_mask[y0 + 6 : y1 - 6, x0 + 6 : x1 - 6]))
        outside_pct = float(np.count_nonzero(res.binary_mask[390:440, 70:420]))
        self.assertGreater(inside_pct, 500.0)
        self.assertEqual(outside_pct, 0.0)

    def test_03_displaced_visible_component_detected_across_old_and_new_locations(self) -> None:
        """Displaced component activates mask at both original and shifted positions."""
        insp = self.ref.copy()
        # Blank out an LED/port module at one spot and place a bright block nearby
        patch = self.ref[218:276, 170:260].copy()
        insp[218:276, 170:260] = (34, 34, 34)
        insp[218:276, 360:450] = np.clip(patch.astype(np.int16) + 90, 0, 255).astype(np.uint8)

        ref_res, insp_res = preprocess_image_pair(self.ref, insp, self.prep_cfg)
        align_res = align_inspection_image(
            ref_res.processed_bgr, insp_res.processed_bgr, self.align_cfg
        )
        self.assertTrue(align_res.metrics.aligned_successfully, align_res.metrics.failure_reason)

        res = generate_difference_mask_from_phase2(ref_res, align_res, threshold=25)
        self.assertTrue(res.stats.aligned_input_verified)
        self.assertGreater(np.count_nonzero(res.binary_mask[222:272, 174:256]), 100)
        self.assertGreater(np.count_nonzero(res.binary_mask[222:272, 364:446]), 100)

    def test_04_minor_brightness_variations_suppressed_by_threshold(self) -> None:
        """Small global brightness drift (+10) stays below higher binary thresholds."""
        bright_insp = np.clip(self.ref.astype(np.int16) + 10, 0, 255).astype(np.uint8)

        low_thresh_res = generate_difference_mask(self.ref, bright_insp, threshold=5)
        high_thresh_res = generate_difference_mask(self.ref, bright_insp, threshold=25)

        self.assertGreater(low_thresh_res.stats.changed_pixel_count, 0)
        self.assertEqual(high_thresh_res.stats.changed_pixel_count, 0)
        self.assertLessEqual(high_thresh_res.stats.max_difference, 12)

    def test_05_image_noise_reduced_by_gaussian_smoothing(self) -> None:
        """Gaussian smoothing lowers noise-induced false mask activations."""
        rng = np.random.default_rng(77)
        noisy = self.ref.copy()
        # Add sparse impulse/Gaussian jitter around threshold boundary
        noise = rng.normal(0.0, 14.0, size=noisy.shape)
        noisy = np.clip(noisy.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        unsmoothed = generate_difference_mask(
            self.ref, noisy, threshold=22, gaussian_kernel_size=None
        )
        smoothed = generate_difference_mask(
            self.ref, noisy, threshold=22, gaussian_kernel_size=5
        )
        self.assertLess(
            smoothed.stats.changed_pixel_count, unsmoothed.stats.changed_pixel_count
        )
        self.assertLess(smoothed.stats.std_difference, unsmoothed.stats.std_difference)

    def test_06_different_image_dimensions_rejected(self) -> None:
        """Mismatched image dimensions raise PixelDifferenceError."""
        resized = cv2.resize(self.ref, (320, 240))
        with self.assertRaises(PixelDifferenceError):
            calculate_pixel_difference(self.ref, resized)
        with self.assertRaises(PixelDifferenceError):
            generate_difference_mask(self.ref, resized)

    def test_07_invalid_inputs_and_parameters_rejected(self) -> None:
        """Invalid images, bad kernels, invalid thresholds, and unaligned fallbacks raise errors."""
        with self.assertRaises(PixelDifferenceError):
            calculate_pixel_difference(None, self.ref)  # type: ignore[arg-type]
        with self.assertRaises(PixelDifferenceError):
            calculate_pixel_difference(self.ref, np.array([], dtype=np.uint8))
        with self.assertRaises(PixelDifferenceError):
            calculate_pixel_difference(self.ref, self.ref, gaussian_kernel_size=4)

        diff_map = calculate_pixel_difference(self.ref, self.ref).gray_diff_image
        with self.assertRaises(PixelDifferenceError):
            apply_difference_threshold(diff_map, threshold=-1)
        with self.assertRaises(PixelDifferenceError):
            apply_difference_threshold(diff_map, threshold=256)
        with self.assertRaises(PixelDifferenceError):
            apply_difference_threshold(diff_map, method="invalid")  # type: ignore[arg-type]

        blank = np.full((480, 640, 3), 120, dtype=np.uint8)
        ref_res, blank_res = preprocess_image_pair(self.ref, blank, self.prep_cfg)
        failed_align = align_inspection_image(
            ref_res.processed_bgr, blank_res.processed_bgr, self.align_cfg
        )
        with self.assertRaises(PixelDifferenceError):
            generate_difference_mask_from_phase2(ref_res, failed_align)


class TestAnomalyMaskAndLocalization(unittest.TestCase):
    """Verify map fusion, morphology cleanup, contour extraction, and filtering (Module 03)."""

    def setUp(self) -> None:
        self.ref = _create_rack_reference(640, 480)
        self.prep_cfg = PreprocessingConfig(use_clahe=True, noise_filter="gaussian")
        self.align_cfg = AlignmentConfig()
        self.loc_cfg = AnomalyLocalizationConfig()

    def _assert_box_within_bounds(self, region, width: int, height: int) -> None:
        self.assertGreaterEqual(region.x, 0)
        self.assertGreaterEqual(region.y, 0)
        self.assertGreater(region.width, 0)
        self.assertGreater(region.height, 0)
        self.assertLessEqual(region.x + region.width, width)
        self.assertLessEqual(region.y + region.height, height)
        expected_pct = (region.contour_area / float(width * height)) * 100.0
        self.assertAlmostEqual(region.percentage_of_image_area, expected_pct, places=6)

    def test_01_identical_images_produce_empty_mask_and_zero_regions(self) -> None:
        """Identical images yield zero combined differences and no suspicious regions."""
        res = detect_suspicious_regions(self.ref, self.ref.copy(), self.loc_cfg)
        self.assertEqual(float(np.max(res.combined_map)), 0.0)
        self.assertEqual(int(np.count_nonzero(res.anomaly_mask)), 0)
        self.assertEqual(res.all_regions, [])
        self.assertEqual(res.suspicious_regions, [])
        self.assertEqual(res.total_suspicious_area, 0.0)
        self.assertEqual(res.total_suspicious_area_percentage, 0.0)

    def test_02_one_visible_changed_region_localized_within_bounds(self) -> None:
        """Single changed region produces one tight bounding box matching target area."""
        insp = self.ref.copy()
        # Blank out a clear region inside STOR-B7: x=200..320, y=135..190
        tx, ty, tw, th = 200, 135, 120, 55
        insp[ty : ty + th, tx : tx + tw] = (20, 20, 24)

        ref_res, insp_res = preprocess_image_pair(self.ref, insp, self.prep_cfg)
        align_res = align_inspection_image(
            ref_res.processed_bgr, insp_res.processed_bgr, self.align_cfg
        )
        self.assertTrue(align_res.metrics.aligned_successfully, align_res.metrics.failure_reason)

        res = detect_suspicious_regions_from_phase2(ref_res, align_res, self.loc_cfg)
        self.assertEqual(len(res.suspicious_regions), 1)
        region = res.suspicious_regions[0]
        self.assertEqual(region.region_id, 1)
        self._assert_box_within_bounds(region, res.image_width, res.image_height)

        # Verify detected box overlaps and closely matches the changed coordinates
        self.assertLessEqual(abs(region.x - tx), 15)
        self.assertLessEqual(abs(region.y - ty), 15)
        self.assertLessEqual(abs(region.width - tw), 20)
        self.assertLessEqual(abs(region.height - th), 20)
        self.assertGreater(region.contour_area, 3000.0)

    def test_03_multiple_changed_regions_detected_and_sorted(self) -> None:
        """Multiple separated changes yield distinct regions sorted by area descending."""
        insp = self.ref.copy()
        # Region A (larger): bay 1 (y=46..104, x=180..360)
        insp[46:104, 180:360] = (220, 220, 225)
        # Region B (medium): bay 4 (y=305..355, x=410..500)
        insp[305:355, 410:500] = (225, 235, 240)

        res = detect_suspicious_regions(self.ref, insp, self.loc_cfg)
        self.assertEqual(len(res.suspicious_regions), 2)
        r1, r2 = res.suspicious_regions
        self.assertEqual([r1.region_id, r2.region_id], [1, 2])
        self.assertGreater(r1.contour_area, r2.contour_area)
        self._assert_box_within_bounds(r1, 640, 480)
        self._assert_box_within_bounds(r2, 640, 480)
        # Larger box near top bay, smaller near bottom-right bay
        self.assertLess(r1.y, 120)
        self.assertGreater(r2.y, 260)
        self.assertGreater(r2.x, 350)

    def test_04_small_noise_variations_removed_by_morphology_and_filtering(self) -> None:
        """Isolated speckle noise is suppressed by opening + min_contour_area."""
        rng = np.random.default_rng(123)
        noisy = self.ref.copy()
        # Inject mild Gaussian jitter plus isolated 1-pixel impulse dots
        jitter = rng.normal(0.0, 6.0, size=noisy.shape)
        noisy = np.clip(noisy.astype(np.float32) + jitter, 0, 255).astype(np.uint8)
        for _ in range(35):
            px = int(rng.integers(30, 610))
            py = int(rng.integers(30, 450))
            noisy[py, px] = (255, 255, 255)

        res = detect_suspicious_regions(self.ref, noisy, self.loc_cfg)
        self.assertEqual(res.suspicious_regions, [])

    def test_05_different_anomaly_sizes_filtered_by_min_area(self) -> None:
        """Small and large changed regions are both detected and filterable by area."""
        insp = self.ref.copy()
        # Large region (~140x56 = 7840 px)
        insp[132:188, 170:310] = (230, 230, 235)
        # Small localized region (~18x18 = 324 px)
        insp[398:416, 480:498] = (240, 240, 245)

        cfg_sensitive = AnomalyLocalizationConfig(min_contour_area=50.0)
        res_both = detect_suspicious_regions(self.ref, insp, cfg_sensitive)
        self.assertEqual(len(res_both.suspicious_regions), 2)
        large_r, small_r = res_both.suspicious_regions
        self.assertGreater(large_r.contour_area, 4000.0)
        self.assertLess(small_r.contour_area, 1200.0)
        self._assert_box_within_bounds(large_r, 640, 480)
        self._assert_box_within_bounds(small_r, 640, 480)

        # Filtering with higher threshold removes the small region and keeps the large one
        filtered = filter_anomaly_regions(res_both.all_regions, min_area=1500.0)
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0].region_id, 1)
        self.assertGreater(filtered[0].contour_area, 4000.0)

    def test_06_validation_and_combination_guards(self) -> None:
        """Invalid maps, weights, morphology args, and unaligned fallbacks raise AnomalyMaskError."""
        a = np.zeros((64, 64), dtype=np.float32)
        b = np.zeros((32, 32), dtype=np.float32)
        with self.assertRaises(AnomalyMaskError):
            combine_difference_maps(a, b)
        with self.assertRaises(AnomalyMaskError):
            combine_difference_maps(a, a, ssim_weight=0.0, pixel_weight=0.0)
        with self.assertRaises(AnomalyMaskError):
            generate_anomaly_mask(a, morph_kernel_size=4)
        with self.assertRaises(AnomalyMaskError):
            detect_anomaly_contours(None)  # type: ignore[arg-type]

        blank = np.full((480, 640, 3), 120, dtype=np.uint8)
        ref_res, blank_res = preprocess_image_pair(self.ref, blank, self.prep_cfg)
        failed_align = align_inspection_image(
            ref_res.processed_bgr, blank_res.processed_bgr, self.align_cfg
        )
        with self.assertRaises(AnomalyMaskError):
            detect_suspicious_regions_from_phase2(ref_res, failed_align)


class TestAnomalyScoringAndVisualization(unittest.TestCase):
    """Verify explainable anomaly scoring, structured results, and visuals (Module 04)."""

    def setUp(self) -> None:
        self.ref = _create_rack_reference(640, 480)
        self.prep_cfg = PreprocessingConfig(use_clahe=True, noise_filter="gaussian")
        self.align_cfg = AlignmentConfig()
        self.loc_cfg = AnomalyLocalizationConfig()
        self.score_cfg = AnomalyScoringConfig()

    def test_01_identical_images_score_zero_and_normal(self) -> None:
        """Identical images yield score 0.0, NORMAL status, and untouched inputs."""
        ref_snap = self.ref.copy()
        insp = self.ref.copy()
        insp_snap = insp.copy()

        res = evaluate_anomaly_inspection(
            self.ref, insp, self.loc_cfg, self.score_cfg
        )
        np.testing.assert_array_equal(self.ref, ref_snap)
        np.testing.assert_array_equal(insp, insp_snap)

        self.assertEqual(res.status, "NORMAL")
        self.assertEqual(res.status_description, "No significant visual anomalies detected.")
        self.assertAlmostEqual(res.anomaly_score, 0.0, places=5)
        self.assertAlmostEqual(res.similarity_score, 1.0, places=5)
        self.assertEqual(res.anomaly_count, 0)
        self.assertEqual(res.bounding_boxes, [])
        self.assertEqual(res.heatmap.shape, (480, 640, 3))
        self.assertEqual(res.binary_mask.shape, (480, 640))
        self.assertEqual(res.highlighted_inspection_image.shape, (480, 640, 3))
        self.assertEqual(res.side_by_side_comparison.shape[1], 640 * 2 + 16)

    def test_02_monotonic_scoring_across_small_large_and_multiple_changes(self) -> None:
        """Scores increase monotonically: identical < small < medium/large < major multiple."""
        # Small localized change (~26x26 = 676 px)
        small_insp = self.ref.copy()
        small_insp[396:422, 478:504] = (235, 235, 240)
        small_res = evaluate_anomaly_inspection(
            self.ref, small_insp, self.loc_cfg, self.score_cfg
        )

        # Single medium/large visible change (~180x60)
        medium_insp = self.ref.copy()
        medium_insp[132:192, 160:340] = (230, 230, 235)
        medium_res = evaluate_anomaly_inspection(
            self.ref, medium_insp, self.loc_cfg, self.score_cfg
        )

        # Multiple large suspicious regions across 3 bays
        multi_insp = self.ref.copy()
        multi_insp[44:108, 120:480] = (225, 225, 230)
        multi_insp[130:194, 100:460] = (15, 15, 18)
        multi_insp[298:366, 140:500] = (225, 225, 230)
        multi_res = evaluate_anomaly_inspection(
            self.ref, multi_insp, self.loc_cfg, self.score_cfg
        )

        self.assertGreater(small_res.anomaly_score, 0.0)
        self.assertGreater(medium_res.anomaly_score, small_res.anomaly_score)
        self.assertGreater(multi_res.anomaly_score, medium_res.anomaly_score)
        self.assertLessEqual(multi_res.anomaly_score, 100.0)

        self.assertEqual(small_res.status, "REVIEW REQUIRED")
        self.assertEqual(multi_res.status, "HIGH ANOMALY")
        self.assertGreaterEqual(multi_res.anomaly_count, 3)
        self.assertEqual(len(multi_res.bounding_boxes), multi_res.anomaly_count)

    def test_03_phase2_integration_and_visual_outputs_preserve_originals(self) -> None:
        """Phase 02 pipeline produces structured results and all 6 non-destructive visuals."""
        insp = self.ref.copy()
        insp[134:192, 180:360] = (228, 228, 232)
        insp_snapshot = insp.copy()

        ref_res, insp_res = preprocess_image_pair(self.ref, insp, self.prep_cfg)
        align_res = align_inspection_image(
            ref_res.processed_bgr, insp_res.processed_bgr, self.align_cfg
        )
        self.assertTrue(align_res.metrics.aligned_successfully, align_res.metrics.failure_reason)

        result = evaluate_anomaly_inspection_from_phase2(
            ref_res, align_res, self.loc_cfg, self.score_cfg, overlay_heatmap=True
        )
        np.testing.assert_array_equal(insp, insp_snapshot)
        self.assertEqual(result.warnings, [])
        self.assertEqual(result.errors, [])
        self.assertGreaterEqual(result.anomaly_count, 1)
        self.assertEqual(result.ssim_heatmap.shape, (480, 640, 3))
        self.assertEqual(result.pixel_difference_visualization.shape, (480, 640, 3))
        self.assertEqual(result.heatmap.shape, (480, 640, 3))
        self.assertEqual(result.binary_mask_visualization.shape, (480, 640, 3))
        self.assertFalse(
            np.array_equal(result.highlighted_inspection_image, align_res.aligned_bgr)
        )

    def test_04_configurable_thresholds_and_visualization_primitives(self) -> None:
        """Custom thresholds, fallback warnings, and individual visual functions behave properly."""
        insp = self.ref.copy()
        insp[132:192, 160:340] = (230, 230, 235)
        loc_res = detect_suspicious_regions(self.ref, insp, self.loc_cfg)

        strict_cfg = AnomalyScoringConfig(review_threshold=5.0, high_anomaly_threshold=15.0)
        score, status, _, breakdown = calculate_anomaly_score(loc_res, strict_cfg)
        self.assertEqual(status, "HIGH ANOMALY")
        self.assertAlmostEqual(score, breakdown.weighted_score, places=6)

        # Standalone visualization helpers do not modify inputs
        ssim_hm = create_ssim_heatmap(loc_res.ssim_result.difference_map)
        pix_vis = create_pixel_difference_visualization(loc_res.pixel_diff_result.gray_diff_image)
        comb_hm = create_combined_anomaly_heatmap(loc_res.combined_map, base_image=insp, alpha=0.5)
        mask_vis = create_binary_mask_visualization(loc_res.anomaly_mask)
        boxed = draw_suspicious_regions(insp, loc_res.suspicious_regions, draw_contours=True)
        side = create_side_by_side_comparison(self.ref, boxed)

        for img in (ssim_hm, pix_vis, comb_hm, mask_vis, boxed):
            self.assertEqual(img.shape, (480, 640, 3))
        self.assertGreater(side.shape[0], 480)

        # Invalid scoring & visualization configurations raise clean errors
        with self.assertRaises(AnomalyScoringError):
            AnomalyScoringConfig(review_threshold=40.0, high_anomaly_threshold=30.0).validate()
        with self.assertRaises(VisualizationError):
            create_combined_anomaly_heatmap(loc_res.combined_map, alpha=1.5)

        # Fallback warning propagation when explicitly allowed
        blank = np.full((480, 640, 3), 120, dtype=np.uint8)
        ref_res, blank_res = preprocess_image_pair(self.ref, blank, self.prep_cfg)
        failed_align = align_inspection_image(
            ref_res.processed_bgr, blank_res.processed_bgr, self.align_cfg
        )
        fallback_eval = evaluate_anomaly_inspection_from_phase2(
            ref_res,
            failed_align,
            self.loc_cfg,
            self.score_cfg,
            allow_unaligned_fallback=True,
        )
        self.assertEqual(len(fallback_eval.warnings), 1)


class TestCompleteAnomalyDetectionEngine(unittest.TestCase):
    """End-to-end integration tests for Module 05 detect_anomalies()."""

    _REQUIRED_KEYS = {
        "success",
        "status",
        "anomaly_score",
        "similarity_score",
        "anomaly_area_percentage",
        "anomaly_count",
        "bounding_boxes",
        "difference_image",
        "ssim_heatmap",
        "anomaly_heatmap",
        "anomaly_mask",
        "highlighted_image",
        "warnings",
        "error",
    }

    def setUp(self) -> None:
        self.ref = _create_rack_reference(640, 480)

    def _assert_valid_contract(self, res: dict, expect_success: bool = True) -> None:
        self.assertTrue(self._REQUIRED_KEYS.issubset(res.keys()))
        self.assertIsInstance(res["success"], bool)
        self.assertEqual(res["success"], expect_success)
        self.assertIsInstance(res["warnings"], list)
        self.assertIsInstance(res["bounding_boxes"], list)
        if expect_success:
            self.assertIsNone(res["error"])
            self.assertIn(res["status"], ("NORMAL", "REVIEW REQUIRED", "HIGH ANOMALY"))
            self.assertGreaterEqual(res["anomaly_score"], 0.0)
            self.assertLessEqual(res["anomaly_score"], 100.0)
            self.assertEqual(res["difference_image"].ndim, 2)
            self.assertEqual(res["anomaly_mask"].ndim, 2)
            self.assertEqual(res["ssim_heatmap"].ndim, 3)
            self.assertEqual(res["anomaly_heatmap"].ndim, 3)
            self.assertEqual(res["highlighted_image"].ndim, 3)
        else:
            self.assertIsNotNone(res["error"])

    def test_01_identical_images(self) -> None:
        """1. Identical images return NORMAL with score 0.0 and zero anomalies."""
        res = detect_anomalies(self.ref, self.ref.copy())
        self._assert_valid_contract(res, expect_success=True)
        self.assertEqual(res["status"], "NORMAL")
        self.assertAlmostEqual(res["anomaly_score"], 0.0, places=4)
        self.assertGreater(res["similarity_score"], 0.999)
        self.assertEqual(res["anomaly_count"], 0)
        self.assertEqual(res["bounding_boxes"], [])

    def test_02_missing_visible_components(self) -> None:
        """2. Missing visible bay component is detected and localized."""
        insp = self.ref.copy()
        insp[130:192, 170:460] = (18, 18, 22)
        res = detect_anomalies(self.ref, insp)
        self._assert_valid_contract(res, expect_success=True)
        self.assertGreaterEqual(res["anomaly_count"], 1)
        self.assertGreater(res["anomaly_score"], 10.0)
        self.assertIn(res["status"], ("REVIEW REQUIRED", "HIGH ANOMALY"))

    def test_03_displaced_components(self) -> None:
        """3. Displaced panel/module is detected across moved positions."""
        insp = self.ref.copy()
        patch = self.ref[218:276, 170:260].copy()
        insp[218:276, 170:260] = (34, 34, 34)
        insp[218:276, 360:450] = np.clip(patch.astype(np.int16) + 90, 0, 255).astype(
            np.uint8
        )
        res = detect_anomalies(self.ref, insp)
        self._assert_valid_contract(res, expect_success=True)
        self.assertGreaterEqual(res["anomaly_count"], 2)
        self.assertGreater(res["anomaly_score"], 15.0)

    def test_04_open_versus_closed_rack_doors(self) -> None:
        """4. Open vs. closed perforated inner door triggers HIGH ANOMALY while rails align."""
        # Reference = open rack showing bays; Inspection = closed central mesh door panel
        closed_door = self.ref.copy()
        cv2.rectangle(closed_door, (140, 48), (500, 444), (52, 56, 62), -1)
        cv2.rectangle(closed_door, (140, 48), (500, 444), (160, 165, 172), 3)
        for y in range(62, 434, 24):
            cv2.line(closed_door, (152, y), (488, y), (74, 78, 84), 2)
        # Door latch handle on right
        cv2.rectangle(closed_door, (472, 220), (492, 280), (200, 200, 205), -1)

        cfg = AnomalyDetectionConfig(
            alignment={"min_inliers": 6} if False else AlignmentConfig(min_inliers=6)
        )
        res = detect_anomalies(self.ref, closed_door, config=cfg)
        self._assert_valid_contract(res, expect_success=True)
        self.assertEqual(res["status"], "HIGH ANOMALY")
        self.assertGreater(res["anomaly_score"], 35.0)
        self.assertGreater(res["anomaly_area_percentage"], 20.0)

    def test_05_minor_brightness_changes(self) -> None:
        """5. Minor global brightness shift (+10) remains NORMAL after CLAHE + alignment."""
        bright = np.clip(self.ref.astype(np.int16) + 10, 0, 255).astype(np.uint8)
        res = detect_anomalies(self.ref, bright)
        self._assert_valid_contract(res, expect_success=True)
        self.assertEqual(res["status"], "NORMAL")
        self.assertLess(res["anomaly_score"], 10.0)
        self.assertGreater(res["similarity_score"], 0.90)

    def test_06_minor_noise(self) -> None:
        """6. Minor Gaussian sensor noise is suppressed and remains NORMAL."""
        rng = np.random.default_rng(55)
        noisy = np.clip(
            self.ref.astype(np.float32) + rng.normal(0.0, 6.0, size=self.ref.shape),
            0,
            255,
        ).astype(np.uint8)
        res = detect_anomalies(self.ref, noisy)
        self._assert_valid_contract(res, expect_success=True)
        self.assertEqual(res["status"], "NORMAL")
        self.assertEqual(res["anomaly_count"], 0)
        self.assertLess(res["anomaly_score"], 10.0)

    def test_07_multiple_changed_regions(self) -> None:
        """7. Multiple changed bays are localized and scored as HIGH ANOMALY."""
        insp = self.ref.copy()
        insp[44:108, 120:480] = (225, 225, 230)
        insp[130:194, 100:460] = (15, 15, 18)
        insp[298:366, 140:500] = (225, 225, 230)
        res = detect_anomalies(self.ref, insp)
        self._assert_valid_contract(res, expect_success=True)
        self.assertGreaterEqual(res["anomaly_count"], 3)
        self.assertEqual(res["status"], "HIGH ANOMALY")
        self.assertGreater(res["anomaly_score"], 35.0)

    def test_08_invalid_files_handled_gracefully(self) -> None:
        """8. Nonexistent, unsupported, corrupted files and None return success=False."""
        res_missing = detect_anomalies("missing_ref_file.png", self.ref)
        self._assert_valid_contract(res_missing, expect_success=False)
        self.assertIn("Input validation failed", res_missing["error"])

        res_none = detect_anomalies(self.ref, None)  # type: ignore[arg-type]
        self._assert_valid_contract(res_none, expect_success=False)

        with tempfile.TemporaryDirectory() as tmpdir:
            bad_ext = Path(tmpdir) / "notes.txt"
            bad_ext.write_text("not an image", encoding="utf-8")
            res_txt = detect_anomalies(self.ref, bad_ext)
            self._assert_valid_contract(res_txt, expect_success=False)

            corrupt_png = Path(tmpdir) / "corrupt.png"
            corrupt_png.write_bytes(b"\x89PNG\r\n\x1a\nbroken")
            res_corrupt = detect_anomalies(self.ref, corrupt_png)
            self._assert_valid_contract(res_corrupt, expect_success=False)

            # Valid PNG file paths also work end-to-end
            ok_ref, buf_ref = cv2.imencode(".png", self.ref)
            self.assertTrue(ok_ref)
            ref_path = Path(tmpdir) / "ref.png"
            ref_path.write_bytes(buf_ref.tobytes())
            res_valid_file = detect_anomalies(ref_path, ref_path)
            self._assert_valid_contract(res_valid_file, expect_success=True)
            self.assertEqual(res_valid_file["status"], "NORMAL")

    def test_09_unsuccessful_alignment_handled_and_fallback_warned(self) -> None:
        """9. Featureless inspection fails safely; fallback mode adds explicit warning."""
        blank = np.full((480, 640, 3), 120, dtype=np.uint8)
        res_fail = detect_anomalies(self.ref, blank)
        self._assert_valid_contract(res_fail, expect_success=False)
        self.assertIn("alignment failed", res_fail["error"].lower())
        self.assertGreater(len(res_fail["warnings"]), 0)

        res_fb = detect_anomalies(
            self.ref, blank, config={"allow_unaligned_fallback": True}
        )
        self._assert_valid_contract(res_fb, expect_success=True)
        self.assertGreater(len(res_fb["warnings"]), 0)

    def test_10_different_image_resolutions(self) -> None:
        """10. Different resolutions align to reference frame and detect anomalies."""
        insp_changed = self.ref.copy()
        insp_changed[132:192, 160:340] = (230, 230, 235)
        low_res_insp = cv2.resize(insp_changed, (400, 300), interpolation=cv2.INTER_AREA)

        res = detect_anomalies(self.ref, low_res_insp)
        self._assert_valid_contract(res, expect_success=True)
        self.assertEqual(res["highlighted_image"].shape, (480, 640, 3))
        self.assertEqual(res["anomaly_mask"].shape, (480, 640))
        self.assertGreaterEqual(res["anomaly_count"], 1)
        self.assertGreater(res["anomaly_score"], 10.0)

    def test_11_streamlit_independence(self) -> None:
        """Verify anomaly_detection module does not import or require Streamlit."""
        self.assertNotIn("streamlit", sys.modules)


if __name__ == "__main__":
    unittest.main()
