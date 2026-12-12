"""Unit and integration tests for Member 02 Streamlit dashboard helpers."""

from __future__ import annotations

import io
import json
import unittest
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


def _make_encoded_rack_image(
    format_name: str = "PNG",
    size: tuple[int, int] = (320, 240),
    add_anomaly: bool = False,
) -> bytes:
    """Create deterministic synthetic server-rack image bytes for testing."""
    width, height = size
    canvas = np.full((height, width, 3), (38, 42, 48), dtype=np.uint8)
    for idx in range(5):
        y1 = 20 + idx * 40
        cv2.rectangle(canvas, (30, y1), (width - 30, y1 + 28), (75, 82, 92), -1)
        cv2.rectangle(canvas, (30, y1), (width - 30, y1 + 28), (160, 170, 180), 1)
        cv2.circle(canvas, (50, y1 + 14), 4, (0, 220, 60), -1)
        cv2.line(canvas, (90, y1 + 8), (width - 50, y1 + 8), (190, 195, 200), 1)

    if add_anomaly:
        cv2.rectangle(canvas, (120, 95), (210, 155), (0, 0, 235), -1)

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    buf = io.BytesIO()
    pil_img.save(buf, format=format_name)
    return buf.getvalue()


class TestDashboardHelpers(unittest.TestCase):
    """Verify upload validation, previews, engine integration, metrics, and downloads."""

    app: Any

    @classmethod
    def setUpClass(cls) -> None:
        # Import lazily so earlier Streamlit-independence tests in test_anomaly_detection
        # are not affected during unittest discovery.
        import app as dashboard_app

        cls.app = dashboard_app

    def test_validate_uploaded_image_accepts_png_and_jpeg(self) -> None:
        png_bytes = _make_encoded_rack_image("PNG", (200, 150))
        jpg_bytes = _make_encoded_rack_image("JPEG", (180, 120))

        ref_rec = self.app.validate_uploaded_image(png_bytes, "baseline_rack.png")
        insp_rec = self.app.validate_uploaded_image(jpg_bytes, "current_rack.jpg")

        self.assertEqual(ref_rec.image_format, "PNG")
        self.assertEqual((ref_rec.width, ref_rec.height), (200, 150))
        self.assertEqual(ref_rec.image_bytes, png_bytes)
        self.assertEqual(insp_rec.image_format, "JPEG")
        self.assertEqual((insp_rec.width, insp_rec.height), (180, 120))

    def test_validate_uploaded_image_rejects_invalid_inputs(self) -> None:
        png_bytes = _make_encoded_rack_image("PNG", (100, 100))
        bmp_buf = io.BytesIO()
        Image.new("RGB", (40, 40)).save(bmp_buf, format="BMP")

        invalid_inputs = [
            (b"", "empty.png"),
            (b"corrupted-bytes", "broken.jpg"),
            (png_bytes, "notes.txt"),
            (bmp_buf.getvalue(), "spoofed.png"),
            (png_bytes, ""),
        ]
        for raw, name in invalid_inputs:
            with self.subTest(filename=name):
                with self.assertRaises(self.app.ImageUploadValidationError):
                    self.app.validate_uploaded_image(raw, name)

    def test_load_preview_image_preserves_dimensions_and_handles_corruption(self) -> None:
        png_bytes = _make_encoded_rack_image("PNG", (240, 160))
        rec = self.app.validate_uploaded_image(png_bytes, "rack.png")

        preview = self.app.load_preview_image(rec)
        self.assertEqual(preview.size, (240, 160))
        self.assertEqual(rec.image_bytes, png_bytes)

        bad_rec = self.app.UploadedImageRecord("bad.png", b"not-valid", "PNG", 10, 10, 0.1)
        with self.assertRaises(self.app.ImagePreviewError):
            self.app.load_preview_image(bad_rec)

    def test_end_to_end_real_engine_and_report_download_preparation(self) -> None:
        ref_bytes = _make_encoded_rack_image("PNG", (320, 240), add_anomaly=False)
        insp_bytes = _make_encoded_rack_image("PNG", (320, 240), add_anomaly=True)

        ref_rec = self.app.validate_uploaded_image(ref_bytes, "ref_rack.png")
        insp_rec = self.app.validate_uploaded_image(insp_bytes, "insp_rack.png")

        success, raw_result, metadata, error = self.app.run_inspection(ref_rec, insp_rec)
        self.assertTrue(success, msg=f"Expected real engine success, got error={error}")
        self.assertIsNone(error)
        self.assertIsNotNone(raw_result)

        parsed = self.app.parse_detection_result(raw_result)
        self.assertTrue(parsed.success)
        self.assertIn(parsed.status, ("NORMAL", "REVIEW REQUIRED", "HIGH ANOMALY"))
        self.assertIsNotNone(parsed.anomaly_score)
        self.assertIsNotNone(parsed.similarity_score)
        self.assertGreaterEqual(parsed.anomaly_count or 0, 1)

        # Verify all visualization arrays prepare cleanly without errors
        self.assertIsNotNone(self.app.prepare_display_image(parsed.difference_image, is_bgr=False))
        self.assertIsNotNone(self.app.prepare_display_image(parsed.anomaly_heatmap, is_bgr=True))
        self.assertIsNotNone(self.app.prepare_display_image(parsed.anomaly_mask, is_bgr=False))
        self.assertIsNotNone(self.app.prepare_display_image(parsed.highlighted_image, is_bgr=True))

        formatted = self.app.format_anomaly_metrics(parsed)
        self.assertIn("/ 100", formatted["anomaly_score"])
        self.assertNotEqual(formatted["ssim_score"], "N/A")

        reports, rep_err = self.app.prepare_download_reports(raw_result, metadata, ref_rec, insp_rec)
        self.assertIsNone(rep_err)
        self.assertIsNotNone(reports)
        self.assertTrue(reports.csv_filename.endswith(".csv"))
        self.assertTrue(reports.json_filename.endswith(".json"))

        json_payload = json.loads(reports.json_bytes.decode("utf-8"))
        self.assertEqual(json_payload["reference_image_filename"], "ref_rack.png")
        self.assertEqual(json_payload["inspection_image_filename"], "insp_rack.png")
        self.assertEqual(json_payload["final_inspection_status"], parsed.status)

    def test_download_blocked_on_failed_inspection(self) -> None:
        reports, err = self.app.prepare_download_reports(
            {"success": False, "error": "Alignment failed"},
            metadata={},
            ref_record=None,
            insp_record=None,
        )
        self.assertIsNone(reports)
        self.assertIsNotNone(err)

    def test_streamlit_main_renders_cleanly_in_app_script(self) -> None:
        """Verify app.py imports cleanly and exposes expected entrypoints."""
        self.assertTrue(callable(self.app.main))
        self.assertTrue(callable(self.app.validate_uploaded_image))
        self.assertTrue(callable(self.app.load_preview_image))
        self.assertTrue(callable(self.app.run_inspection))
        self.assertTrue(callable(self.app.parse_detection_result))
        self.assertTrue(callable(self.app.prepare_display_image))
        self.assertTrue(callable(self.app.format_anomaly_metrics))
        self.assertTrue(callable(self.app.prepare_download_reports))


if __name__ == "__main__":
    unittest.main()
