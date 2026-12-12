"""Inspection report generation module for ServerRack Vision AI (Phase 05).

Generates valid CSV and JSON inspection reports from Member 01's
``detect_anomalies()`` output without modifying detection logic or scores.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional

PROJECT_NAME: str = "ServerRack Vision AI"
TIMESTAMP_FORMAT: str = "%Y-%m-%dT%H:%M:%SZ"

CSV_FIELDNAMES: tuple[str, ...] = (
    "Project Name",
    "Inspection ID",
    "Reference Image Filename",
    "Inspection Image Filename",
    "Analysis Timestamp",
    "Anomaly Score",
    "SSIM Score",
    "Number of Suspicious Regions",
    "Final Inspection Status",
    "Anomaly Area (%)",
    "Status Description",
)


class ReportGenerationError(ValueError):
    """Raised when an inspection report cannot be generated from provided inputs."""


def _clean_optional_str(value: Any) -> Optional[str]:
    """Return a stripped non-empty string or None."""
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def _finite_float_or_none(value: Any) -> Optional[float]:
    """Return a finite float or None without fabricating missing metrics."""
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _non_negative_int_or_none(value: Any) -> Optional[int]:
    """Return a non-negative integer or None."""
    if value is None or isinstance(value, bool):
        return None
    try:
        num = int(value)
    except (TypeError, ValueError):
        return None
    return num if num >= 0 else None


def format_analysis_timestamp(timestamp: Optional[str] = None) -> str:
    """Return a consistent UTC ISO-8601 timestamp string (``YYYY-MM-DDTHH:MM:SSZ``)."""
    if timestamp is None or not str(timestamp).strip():
        return datetime.now(timezone.utc).strftime(TIMESTAMP_FORMAT)

    raw = str(timestamp).strip()
    try:
        normalized = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
        parsed = datetime.fromisoformat(normalized)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        else:
            parsed = parsed.astimezone(timezone.utc)
        return parsed.strftime(TIMESTAMP_FORMAT)
    except ValueError:
        return raw


def sanitize_filename_component(value: str, fallback: str = "report") -> str:
    """Sanitize arbitrary text/filenames into a cross-platform safe filename stem."""
    raw = str(value or "").strip()
    if not raw:
        return fallback
    base = re.sub(r"\.(?:png|jpe?g|bmp|webp|tiff?|csv|json)$", "", raw, flags=re.IGNORECASE)
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._-")
    return cleaned or fallback


def build_report_filename(
    report_format: str,
    inspection_id: Optional[str] = None,
    analysis_timestamp: Optional[str] = None,
    inspection_filename: Optional[str] = None,
) -> str:
    """Build a meaningful, filesystem-safe filename for a downloadable report."""
    ext = report_format.strip().lower().lstrip(".")
    if ext not in ("csv", "json"):
        raise ReportGenerationError(f"Unsupported report format: {report_format!r}.")

    parts = ["serverrack_inspection"]
    clean_id = sanitize_filename_component(inspection_id or "", fallback="")
    if clean_id:
        parts.append(clean_id)
    elif inspection_filename:
        parts.append(sanitize_filename_component(inspection_filename, fallback="rack"))

    ts = format_analysis_timestamp(analysis_timestamp)
    ts_token = sanitize_filename_component(ts.replace(":", "").replace("-", ""), fallback="")
    if ts_token:
        parts.append(ts_token)

    return f"{'_'.join(parts)}.{ext}"


def build_report_payload(
    detection_result: Mapping[str, Any],
    reference_filename: str,
    inspection_filename: str,
    inspection_id: Optional[str] = None,
    analysis_timestamp: Optional[str] = None,
    project_name: str = PROJECT_NAME,
) -> dict[str, Any]:
    """Validate inspection outputs and construct a normalized report payload."""
    if not isinstance(detection_result, Mapping):
        raise ReportGenerationError("Inspection result must be a mapping/dictionary.")

    if not detection_result.get("success", False):
        err = detection_result.get("error") or "Inspection did not complete successfully."
        raise ReportGenerationError(f"Cannot generate report for failed inspection: {err}")

    ref_name = _clean_optional_str(reference_filename)
    insp_name = _clean_optional_str(inspection_filename)
    if not ref_name or not insp_name:
        raise ReportGenerationError(
            "Both reference_filename and inspection_filename are required to generate a report."
        )

    clean_project = _clean_optional_str(project_name) or PROJECT_NAME
    clean_id = _clean_optional_str(inspection_id)
    clean_timestamp = format_analysis_timestamp(analysis_timestamp)

    anomaly_score = _finite_float_or_none(detection_result.get("anomaly_score"))
    ssim_score = _finite_float_or_none(detection_result.get("similarity_score"))
    region_count = _non_negative_int_or_none(detection_result.get("anomaly_count"))
    area_pct = _finite_float_or_none(detection_result.get("anomaly_area_percentage"))
    status = _clean_optional_str(detection_result.get("status")) or "UNKNOWN"
    status_desc = _clean_optional_str(detection_result.get("status_description"))

    raw_boxes = detection_result.get("bounding_boxes")
    bounding_boxes = list(raw_boxes) if isinstance(raw_boxes, list) else []

    raw_warnings = detection_result.get("warnings")
    warnings = [str(w) for w in raw_warnings] if isinstance(raw_warnings, list) else []

    return {
        "project_name": clean_project,
        "inspection_id": clean_id,
        "reference_image_filename": ref_name,
        "inspection_image_filename": insp_name,
        "analysis_timestamp": clean_timestamp,
        "anomaly_score": round(anomaly_score, 4) if anomaly_score is not None else None,
        "ssim_score": round(ssim_score, 6) if ssim_score is not None else None,
        "suspicious_regions_count": region_count,
        "final_inspection_status": status,
        "anomaly_area_percentage": round(area_pct, 4) if area_pct is not None else None,
        "status_description": status_desc,
        "bounding_boxes": bounding_boxes,
        "warnings": warnings,
    }


def generate_csv_report(
    detection_result: Mapping[str, Any],
    reference_filename: str,
    inspection_filename: str,
    inspection_id: Optional[str] = None,
    analysis_timestamp: Optional[str] = None,
    project_name: str = PROJECT_NAME,
) -> str:
    """Generate a valid UTF-8 CSV inspection report string."""
    payload = build_report_payload(
        detection_result=detection_result,
        reference_filename=reference_filename,
        inspection_filename=inspection_filename,
        inspection_id=inspection_id,
        analysis_timestamp=analysis_timestamp,
        project_name=project_name,
    )

    row = {
        "Project Name": payload["project_name"],
        "Inspection ID": payload["inspection_id"] or "N/A",
        "Reference Image Filename": payload["reference_image_filename"],
        "Inspection Image Filename": payload["inspection_image_filename"],
        "Analysis Timestamp": payload["analysis_timestamp"],
        "Anomaly Score": (
            f"{payload['anomaly_score']:.4f}"
            if payload["anomaly_score"] is not None
            else "N/A"
        ),
        "SSIM Score": (
            f"{payload['ssim_score']:.6f}"
            if payload["ssim_score"] is not None
            else "N/A"
        ),
        "Number of Suspicious Regions": (
            str(payload["suspicious_regions_count"])
            if payload["suspicious_regions_count"] is not None
            else "N/A"
        ),
        "Final Inspection Status": payload["final_inspection_status"],
        "Anomaly Area (%)": (
            f"{payload['anomaly_area_percentage']:.4f}"
            if payload["anomaly_area_percentage"] is not None
            else "N/A"
        ),
        "Status Description": payload["status_description"] or "N/A",
    }

    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(CSV_FIELDNAMES))
    writer.writeheader()
    writer.writerow(row)
    return buffer.getvalue()


def generate_json_report(
    detection_result: Mapping[str, Any],
    reference_filename: str,
    inspection_filename: str,
    inspection_id: Optional[str] = None,
    analysis_timestamp: Optional[str] = None,
    project_name: str = PROJECT_NAME,
) -> str:
    """Generate a valid RFC-8259 JSON inspection report string."""
    payload = build_report_payload(
        detection_result=detection_result,
        reference_filename=reference_filename,
        inspection_filename=inspection_filename,
        inspection_id=inspection_id,
        analysis_timestamp=analysis_timestamp,
        project_name=project_name,
    )
    return json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
