"""Unit tests for image validation and preprocessing (Phase 02).

Note: Tests use deterministic synthetic server-rack-like imagery to verify
module behavior; synthetic testing does not prove real-world field performance.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from modules.image_preprocessing import (
    ImageValidationError,
    PreprocessingConfig,
    apply_clahe,
    apply_contrast_normalization,
    apply_gaussian_blur,
    apply_median_blur,
    bgr_to_grayscale,
    calculate_brightness_stats,
    load_image_from_bytes,
    load_image_from_path,
    preprocess_from_source,
    preprocess_image,
    preprocess_image_pair,
    resize_preserve_aspect_ratio,
    standardize_color_format,
)


def _create_synthetic_rack_image(width: int = 640, height: int = 480) -> np.ndarray:
    """Create a deterministic synthetic image resembling server rack panels."""
    rng = np.random.default_rng(42)
    img = np.full((height, width, 3), 38, dtype=np.uint8)

    # Outer rack rails
    cv2.rectangle(img, (20, 15), (width - 20, height - 15), (120, 125, 130), 3)
    # Horizontal server units with drive bays and status LEDs
    unit_h = max(36, (height - 50) // 6)
    for idx in range(5):
        y0 = 28 + idx * (unit_h + 6)
        y1 = min(height - 22, y0 + unit_h)
        cv2.rectangle(img, (32, y0), (width - 32, y1), (70, 74, 80), -1)
        cv2.rectangle(img, (32, y0), (width - 32, y1), (180, 185, 190), 1)
        for bay in range(6):
            bx0 = 44 + bay * ((width - 140) // 6)
            bx1 = bx0 + max(18, (width - 180) // 7)
            cv2.rectangle(img, (bx0, y0 + 6), (bx1, y1 - 6), (28, 30, 34), -1)
            cv2.rectangle(img, (bx0, y0 + 6), (bx1, y1 - 6), (140, 145, 150), 1)
        # Status LEDs
        cv2.circle(img, (width - 55, (y0 + y1) // 2), 4, (40, 220, 60), -1)
        cv2.circle(img, (width - 72, (y0 + y1) // 2), 4, (220, 180, 30), -1)
        cv2.putText(
            img,
            f"NODE-0{idx + 1}",
            (46, y0 + unit_h // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (220, 220, 225),
            1,
        )

    # Subtle sensor noise
    noise = rng.integers(-6, 7, size=img.shape, dtype=np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


class TestImageValidationAndPreprocessing(unittest.TestCase):
    """Verify validation, resizing, filtering, contrast, and brightness handling."""

    def test_valid_formats_load_from_path_and_bytes(self) -> None:
        sample = _create_synthetic_rack_image(320, 240)
        with tempfile.TemporaryDirectory() as tmpdir:
            for ext in (".jpg", ".jpeg", ".png"):
                file_path = Path(tmpdir) / f"rack{ext}"
                ok, encoded = cv2.imencode(ext, sample)
                self.assertTrue(ok)
                file_path.write_bytes(encoded.tobytes())

                loaded_path = load_image_from_path(file_path)
                loaded_bytes = load_image_from_bytes(encoded.tobytes(), filename=file_path.name)
                self.assertEqual(loaded_path.shape[:2], (240, 320))
                self.assertEqual(loaded_bytes.shape[:2], (240, 320))

    def test_invalid_image_files_rejected(self) -> None:
        """Test 7: Reject missing, empty, unsupported extension, corrupted, and tiny files."""
        with self.assertRaises(ImageValidationError):
            load_image_from_path("nonexistent_rack_image.jpg")

        with self.assertRaises(ImageValidationError):
            load_image_from_bytes(b"", filename="empty.png")

        with self.assertRaises(ImageValidationError):
            load_image_from_bytes(b"not an image", filename="bad.txt")

        with self.assertRaises(ImageValidationError):
            load_image_from_bytes(b"corrupted payload bytes", filename="corrupted.jpg")

        with tempfile.TemporaryDirectory() as tmpdir:
            corrupt_path = Path(tmpdir) / "corrupt.png"
            corrupt_path.write_bytes(b"\x89PNG\r\n\x1a\ncorrupteddata")
            with self.assertRaises(ImageValidationError):
                load_image_from_path(corrupt_path)

            tiny = np.zeros((20, 20, 3), dtype=np.uint8)
            ok, encoded = cv2.imencode(".png", tiny)
            self.assertTrue(ok)
            tiny_path = Path(tmpdir) / "tiny.png"
            tiny_path.write_bytes(encoded.tobytes())
            with self.assertRaises(ImageValidationError):
                load_image_from_path(tiny_path, min_width=64, min_height=64)

    def test_grayscale_and_bgra_standardization_preserves_original(self) -> None:
        gray = np.full((120, 160), 128, dtype=np.uint8)
        bgra = np.full((120, 160, 4), 200, dtype=np.uint8)

        bgr_from_gray = standardize_color_format(gray, "BGR")
        bgr_from_bgra = standardize_color_format(bgra, "BGR")
        self.assertEqual(bgr_from_gray.shape, (120, 160, 3))
        self.assertEqual(bgr_from_bgra.shape, (120, 160, 3))

        original = _create_synthetic_rack_image(320, 240)
        original_snapshot = original.copy()
        res = preprocess_image(original)
        np.testing.assert_array_equal(original, original_snapshot)
        self.assertEqual(res.processed_gray.ndim, 2)
        self.assertEqual(res.processed_bgr.ndim, 3)

    def test_resize_preserves_aspect_ratio_without_stretching(self) -> None:
        """Test 2 (preprocessing side): Different resolutions preserve aspect ratio."""
        wide = _create_synthetic_rack_image(1600, 800)  # 2:1 aspect
        tall = _create_synthetic_rack_image(600, 900)   # 2:3 aspect

        cfg = PreprocessingConfig(target_max_width=800, target_max_height=800)
        res_wide = preprocess_image(wide, cfg)
        res_tall = preprocess_image(tall, cfg)

        self.assertEqual((res_wide.metrics.processed_width, res_wide.metrics.processed_height), (800, 400))
        self.assertAlmostEqual(res_wide.metrics.aspect_ratio_original, 2.0, places=3)
        self.assertAlmostEqual(res_wide.metrics.aspect_ratio_processed, 2.0, places=3)

        self.assertAlmostEqual(res_tall.metrics.aspect_ratio_original, 600 / 900, places=2)
        self.assertAlmostEqual(res_tall.metrics.aspect_ratio_processed, 600 / 900, places=2)

        padded = resize_preserve_aspect_ratio(wide, 640, 640, pad_to_target=True)
        self.assertEqual(padded.shape[:2], (640, 640))

    def test_noise_filters_and_brightness_contrast_processing(self) -> None:
        """Test 5 (preprocessing side): Brightness stats, contrast norm, CLAHE, and filters."""
        sample = _create_synthetic_rack_image(320, 240)
        dark = np.clip(sample.astype(np.float32) * 0.45, 0, 255).astype(np.uint8)

        g_blur = apply_gaussian_blur(sample, kernel_size=3)
        m_blur = apply_median_blur(sample, kernel_size=3)
        self.assertEqual(g_blur.shape, sample.shape)
        self.assertEqual(m_blur.shape, sample.shape)

        with self.assertRaises(ValueError):
            apply_gaussian_blur(sample, kernel_size=4)

        dark_stats = calculate_brightness_stats(dark)
        norm_img = apply_contrast_normalization(dark, strength=0.6)
        clahe_img = apply_clahe(dark, clip_limit=2.0)
        norm_stats = calculate_brightness_stats(norm_img)
        clahe_stats = calculate_brightness_stats(clahe_img)

        self.assertGreater(norm_stats["std"], dark_stats["std"])
        self.assertGreater(clahe_stats["mean"], dark_stats["mean"])

        gray_out = bgr_to_grayscale(clahe_img)
        self.assertEqual(gray_out.ndim, 2)

    def test_preprocess_from_source_and_pair(self) -> None:
        ref = _create_synthetic_rack_image(640, 480)
        insp = _create_synthetic_rack_image(480, 360)
        ref_res, insp_res = preprocess_image_pair(ref, insp)

        self.assertEqual(ref_res.metrics.original_width, 640)
        self.assertEqual(insp_res.metrics.original_width, 480)

        ok, encoded = cv2.imencode(".png", ref)
        self.assertTrue(ok)
        src_res = preprocess_from_source(encoded.tobytes(), filename="ref.png")
        self.assertEqual(src_res.metrics.processed_width, 640)


if __name__ == "__main__":
    unittest.main()
