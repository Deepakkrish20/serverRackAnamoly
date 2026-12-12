"""Unit tests for Member 02 inspection report generation (Phase 05)."""

from __future__ import annotations

import csv
import io
import json
import unittest

from modules.report_generation import (
    PROJECT_NAME,
    ReportGenerationError,
    build_report_filename,
    build_report_payload,
    format_analysis_timestamp,
    generate_csv_report,
    generate_json_report,
    sanitize_filename_component,
)


class TestReportGeneration(unittest.TestCase):
    """Validate CSV/JSON generation, metadata handling, and filename sanitization."""

    def setUp(self) -> None:
        self.sample_result = {
            "success": True,
            "status": "REVIEW REQUIRED",
            "status_description": "Potential visual differences detected.",
            "anomaly_score": 24.5123,
            "similarity_score": 0.941234,
            "anomaly_count": 2,
            "anomaly_area_percentage": 5.125,
            "bounding_boxes": [
                {
                    "region_id": 1,
                    "x": 10,
                    "y": 20,
                    "width": 30,
                    "height": 40,
                    "contour_area": 1200.0,
                    "percentage_of_image_area": 3.2,
                }
            ],
            "warnings": [],
        }

    def test_csv_report_contains_required_fields_and_handles_special_chars(self) -> None:
        ref_name = 'rack #1, "bay A" (ref) & café.png'
        insp_name = 'rack #1, "bay A" (insp).jpeg'

        csv_text = generate_csv_report(
            detection_result=self.sample_result,
            reference_filename=ref_name,
            inspection_filename=insp_name,
            inspection_id="INSP-2026-001",
            analysis_timestamp="2026-12-12T05:00:00Z",
        )
        rows = list(csv.DictReader(io.StringIO(csv_text)))

        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["Project Name"], PROJECT_NAME)
        self.assertEqual(row["Inspection ID"], "INSP-2026-001")
        self.assertEqual(row["Reference Image Filename"], ref_name)
        self.assertEqual(row["Inspection Image Filename"], insp_name)
        self.assertEqual(row["Analysis Timestamp"], "2026-12-12T05:00:00Z")
        self.assertEqual(row["Anomaly Score"], "24.5123")
        self.assertEqual(row["SSIM Score"], "0.941234")
        self.assertEqual(row["Number of Suspicious Regions"], "2")
        self.assertEqual(row["Final Inspection Status"], "REVIEW REQUIRED")

    def test_json_report_handles_missing_optional_and_nonfinite_fields(self) -> None:
        minimal_result = {
            "success": True,
            "status": "NORMAL",
            "anomaly_score": float("nan"),
            "similarity_score": 0.998765,
            "anomaly_count": 0,
        }
        json_text = generate_json_report(
            detection_result=minimal_result,
            reference_filename="ref.png",
            inspection_filename="insp.jpg",
        )
        payload = json.loads(json_text)

        self.assertEqual(payload["project_name"], PROJECT_NAME)
        self.assertIsNone(payload["inspection_id"])
        self.assertIsNone(payload["anomaly_score"])
        self.assertEqual(payload["ssim_score"], 0.998765)
        self.assertEqual(payload["suspicious_regions_count"], 0)
        self.assertEqual(payload["final_inspection_status"], "NORMAL")
        self.assertRegex(payload["analysis_timestamp"], r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")

    def test_build_report_payload_rejects_failed_or_incomplete_inputs(self) -> None:
        with self.assertRaises(ReportGenerationError):
            build_report_payload(
                {"success": False, "error": "Alignment failed"},
                reference_filename="ref.png",
                inspection_filename="insp.png",
            )

        with self.assertRaises(ReportGenerationError):
            build_report_payload(
                self.sample_result,
                reference_filename="",
                inspection_filename="insp.png",
            )

    def test_filename_sanitization_and_timestamp_consistency(self) -> None:
        self.assertEqual(
            sanitize_filename_component("rack:01/bay*A?.png"),
            "rack_01_bay_A",
        )
        fname = build_report_filename(
            "json",
            inspection_id="INSP:01/A?",
            analysis_timestamp="2026-12-12T10:30:00+05:30",
        )
        self.assertTrue(fname.endswith(".json"))
        self.assertNotIn("/", fname)
        self.assertNotIn(":", fname)
        self.assertNotIn("?", fname)
        self.assertEqual(
            format_analysis_timestamp("2026-12-12T10:30:00+05:30"),
            "2026-12-12T05:00:00Z",
        )


if __name__ == "__main__":
    unittest.main()
