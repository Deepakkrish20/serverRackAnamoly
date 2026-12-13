"""ServerRack Vision AI — Streamlit Dashboard (Member 02: Phase 04 & Phase 05)."""

from __future__ import annotations

import html
import io
import math
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import streamlit as st
import numpy as np
from PIL import Image, UnidentifiedImageError

ALLOWED_IMAGE_EXTENSIONS: tuple[str, ...] = (".png", ".jpg", ".jpeg")
ALLOWED_IMAGE_FORMATS: tuple[str, ...] = ("PNG", "JPEG")

_REF_SLOT = "reference"
_INSP_SLOT = "inspection"


class ImageUploadValidationError(ValueError):
    """Raised when an uploaded image fails format, emptiness, or integrity validation."""


class ImagePreviewError(ValueError):
    """Raised when a validated image cannot be decoded for preview display."""


@dataclass(frozen=True)
class PreparedDownloadReports:
    """Generated CSV and JSON report payloads ready for Streamlit download buttons."""

    csv_bytes: bytes
    csv_filename: str
    json_bytes: bytes
    json_filename: str


@dataclass(frozen=True)
class UploadedImageRecord:
    """Validated uploaded image payload preserved across Streamlit reruns."""

    filename: str
    image_bytes: bytes
    image_format: str
    width: int
    height: int
    size_kb: float


@dataclass(frozen=True)
class ParsedDetectionResult:
    """Structured view of Member 01's ``detect_anomalies()`` output contract."""

    success: bool
    status: Optional[str]
    status_description: Optional[str]
    anomaly_score: Optional[float]
    similarity_score: Optional[float]
    anomaly_area_percentage: Optional[float]
    anomaly_count: Optional[int]
    bounding_boxes: list[dict[str, Any]]
    difference_image: Any
    ssim_heatmap: Any
    anomaly_heatmap: Any
    anomaly_mask: Any
    highlighted_image: Any
    side_by_side_comparison: Any
    score_breakdown: Optional[dict[str, Any]]
    preprocessing_metrics: Optional[dict[str, Any]]
    alignment_metrics: Optional[dict[str, Any]]
    warnings: list[str]
    error: Optional[str]


def _safe_float(value: Any) -> Optional[float]:
    """Convert numeric values to finite float safely without fabricating defaults."""
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return num


def _safe_int(value: Any) -> Optional[int]:
    """Convert integer-like values to int safely without fabricating defaults."""
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def parse_detection_result(raw_result: dict[str, Any]) -> ParsedDetectionResult:
    """Parse Member 01's ``detect_anomalies`` return dictionary safely.

    Preserves exact values returned by Member 01 without altering scoring or SSIM.
    """
    if not isinstance(raw_result, dict):
        raise ValueError("Detection result must be a dictionary.")

    boxes = raw_result.get("bounding_boxes")
    clean_boxes = list(boxes) if isinstance(boxes, list) else []

    warnings_raw = raw_result.get("warnings")
    clean_warnings = [str(w) for w in warnings_raw] if isinstance(warnings_raw, list) else []

    status_val = raw_result.get("status")
    status_str = str(status_val) if status_val is not None else None

    desc_val = raw_result.get("status_description")
    desc_str = str(desc_val) if desc_val is not None else None

    error_val = raw_result.get("error")
    error_str = str(error_val) if error_val is not None else None

    return ParsedDetectionResult(
        success=bool(raw_result.get("success", False)),
        status=status_str,
        status_description=desc_str,
        anomaly_score=_safe_float(raw_result.get("anomaly_score")),
        similarity_score=_safe_float(raw_result.get("similarity_score")),
        anomaly_area_percentage=_safe_float(raw_result.get("anomaly_area_percentage")),
        anomaly_count=_safe_int(raw_result.get("anomaly_count")),
        bounding_boxes=clean_boxes,
        difference_image=raw_result.get("difference_image"),
        ssim_heatmap=raw_result.get("ssim_heatmap"),
        anomaly_heatmap=raw_result.get("anomaly_heatmap"),
        anomaly_mask=raw_result.get("anomaly_mask"),
        highlighted_image=raw_result.get("highlighted_image"),
        side_by_side_comparison=raw_result.get("side_by_side_comparison"),
        score_breakdown=(
            raw_result.get("score_breakdown")
            if isinstance(raw_result.get("score_breakdown"), dict)
            else None
        ),
        preprocessing_metrics=(
            raw_result.get("preprocessing_metrics")
            if isinstance(raw_result.get("preprocessing_metrics"), dict)
            else None
        ),
        alignment_metrics=(
            raw_result.get("alignment_metrics")
            if isinstance(raw_result.get("alignment_metrics"), dict)
            else None
        ),
        warnings=clean_warnings,
        error=error_str,
    )


def validate_uploaded_image(
    file_bytes: bytes,
    filename: str,
) -> UploadedImageRecord:
    """Validate an uploaded PNG/JPG/JPEG image without preprocessing or modifying its bytes.

    Args:
        file_bytes: Raw bytes from the uploaded image file.
        filename: Original uploaded filename.

    Returns:
        An ``UploadedImageRecord`` with validated metadata and original bytes.

    Raises:
        ImageUploadValidationError: If the file is missing, empty, has an unsupported
            extension/format, or cannot be decoded as a valid image.
    """
    clean_name = (filename or "").strip()
    if not clean_name:
        raise ImageUploadValidationError("Uploaded file is missing a valid filename.")

    suffix = Path(clean_name).suffix.lower()
    if suffix not in ALLOWED_IMAGE_EXTENSIONS:
        raise ImageUploadValidationError(
            f"Unsupported file extension '{suffix or 'none'}' for '{clean_name}'. "
            "Please upload a PNG, JPG, or JPEG image."
        )

    if not isinstance(file_bytes, (bytes, bytearray)) or len(file_bytes) == 0:
        raise ImageUploadValidationError(
            f"The uploaded file '{clean_name}' is empty. Please select a valid image file."
        )

    raw_bytes = bytes(file_bytes)
    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe_img:
            detected_format = (probe_img.format or "").upper()
            probe_img.verify()

        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.load()
            width, height = img.size
            if not detected_format:
                detected_format = (img.format or "").upper()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImageUploadValidationError(
            f"Invalid or corrupted image file '{clean_name}': could not decode image data."
        ) from exc

    if detected_format not in ALLOWED_IMAGE_FORMATS:
        raise ImageUploadValidationError(
            f"Invalid image format '{detected_format or 'unknown'}' inside '{clean_name}'. "
            "Only valid PNG, JPG, and JPEG images are supported."
        )

    if width <= 0 or height <= 0:
        raise ImageUploadValidationError(
            f"Image '{clean_name}' has invalid dimensions ({width} x {height})."
        )

    return UploadedImageRecord(
        filename=clean_name,
        image_bytes=raw_bytes,
        image_format=detected_format,
        width=int(width),
        height=int(height),
        size_kb=round(len(raw_bytes) / 1024.0, 1),
    )


def load_preview_image(record: UploadedImageRecord) -> Image.Image:
    """Decode an ``UploadedImageRecord`` for preview without altering its stored bytes.

    Raises:
        ImagePreviewError: If the stored image bytes cannot be decoded for display.
    """
    if record is None or not record.image_bytes:
        raise ImagePreviewError("No image data available to preview.")

    try:
        with Image.open(io.BytesIO(record.image_bytes)) as img:
            img.load()
            return img.copy()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImagePreviewError(
            f"Unable to generate preview for '{record.filename}': {exc}"
        ) from exc


def _clear_inspection_state() -> None:
    """Clear stored inspection results and errors when inputs change or reset."""
    st.session_state["inspection_status"] = "idle"
    st.session_state["inspection_result"] = None
    st.session_state["parsed_inspection_result"] = None
    st.session_state["inspection_error"] = None
    st.session_state["inspection_metadata"] = None


def _init_upload_session_state() -> None:
    """Initialize session-state keys used to preserve uploaded images and inspection state."""
    for slot in (_REF_SLOT, _INSP_SLOT):
        st.session_state.setdefault(f"{slot}_image_record", None)
        st.session_state.setdefault(f"{slot}_upload_error", None)
        st.session_state.setdefault(f"{slot}_upload_signature", None)
        st.session_state.setdefault(f"{slot}_uploader_had_file", False)

    st.session_state.setdefault("dashboard_mode", "Image Upload Inspection")
    st.session_state.setdefault("inspection_status", "idle")
    st.session_state.setdefault("inspection_result", None)
    st.session_state.setdefault("parsed_inspection_result", None)
    st.session_state.setdefault("inspection_error", None)
    st.session_state.setdefault("inspection_metadata", None)
    st.session_state.setdefault("live_monitor", None)
    st.session_state.setdefault("live_camera_error", None)
    st.session_state.setdefault("live_reference_upload_sig", None)


def _sync_uploaded_slot(slot: str, uploaded_file: Any) -> None:
    """Validate and synchronize a single upload slot with ``st.session_state``."""
    record_key = f"{slot}_image_record"
    error_key = f"{slot}_upload_error"
    sig_key = f"{slot}_upload_signature"
    had_file_key = f"{slot}_uploader_had_file"

    if uploaded_file is None:
        if st.session_state.get(had_file_key, False):
            st.session_state[record_key] = None
            st.session_state[error_key] = None
            st.session_state[sig_key] = None
            st.session_state[had_file_key] = False
            _clear_inspection_state()
        return

    st.session_state[had_file_key] = True
    file_id = getattr(uploaded_file, "file_id", None)
    file_name = getattr(uploaded_file, "name", "")
    file_size = getattr(uploaded_file, "size", None)
    signature = (file_id, file_name, file_size)

    if st.session_state.get(sig_key) == signature and (
        st.session_state.get(record_key) is not None
        or st.session_state.get(error_key) is not None
    ):
        return

    st.session_state[sig_key] = signature
    _clear_inspection_state()
    try:
        raw_bytes = uploaded_file.getvalue()
        record = validate_uploaded_image(raw_bytes, file_name)
        st.session_state[record_key] = record
        st.session_state[error_key] = None
    except ImageUploadValidationError as exc:
        st.session_state[record_key] = None
        st.session_state[error_key] = str(exc)
    except Exception as exc:  # pragma: no cover - defensive UI boundary
        st.session_state[record_key] = None
        st.session_state[error_key] = (
            f"Unable to read uploaded file '{file_name or 'unknown'}': {exc}"
        )


def run_inspection(
    ref_record: Optional[UploadedImageRecord],
    insp_record: Optional[UploadedImageRecord],
    detector_fn: Optional[Callable[[bytes, bytes], dict[str, Any]]] = None,
) -> tuple[bool, Optional[dict[str, Any]], dict[str, Any], Optional[str]]:
    """Validate uploaded images and execute Member 01's anomaly detection engine.

    Args:
        ref_record: Validated reference image record.
        insp_record: Validated inspection image record.
        detector_fn: Optional detection callable (defaults to ``modules.detect_anomalies``).

    Returns:
        Tuple of ``(success, result_dict, metadata_dict, error_message)``.
    """
    if ref_record is None or insp_record is None:
        msg = _get_missing_upload_message(ref_record, insp_record) or (
            "Both Reference and Inspection images are required."
        )
        return False, None, {}, msg

    try:
        validated_ref = validate_uploaded_image(ref_record.image_bytes, ref_record.filename)
        validated_insp = validate_uploaded_image(insp_record.image_bytes, insp_record.filename)
    except ImageUploadValidationError as exc:
        return False, None, {}, f"Upload validation failed before inspection: {exc}"

    now_utc = datetime.now(timezone.utc)
    metadata: dict[str, Any] = {
        "inspection_id": f"INSP-{now_utc.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6].upper()}",
        "timestamp": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "reference_filename": validated_ref.filename,
        "inspection_filename": validated_insp.filename,
    }

    try:
        if detector_fn is None:
            from modules import detect_anomalies

            detector_fn = detect_anomalies

        result = detector_fn(validated_ref.image_bytes, validated_insp.image_bytes)
    except ImportError as exc:
        return (
            False,
            None,
            metadata,
            f"Computer vision engine dependency is unavailable: {exc}",
        )
    except Exception as exc:
        return (
            False,
            None,
            metadata,
            f"Unexpected error while running anomaly detection: {exc}",
        )

    if not isinstance(result, dict):
        return (
            False,
            None,
            metadata,
            "Detection engine returned an unexpected response format.",
        )

    if not result.get("success", False):
        error_detail = result.get("error") or "Inspection did not complete successfully."
        return False, result, metadata, str(error_detail)

    return True, result, metadata, None


def _configure_page() -> None:
    """Configure Streamlit page metadata and adaptive Light/Dark enterprise styling."""
    st.set_page_config(
        page_title="ServerRack Vision AI",
        page_icon="🖥️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
            :root {
                --sr-surface: var(--secondary-background-color, rgba(148, 163, 184, 0.08));
                --sr-canvas: var(--background-color, transparent);
                --sr-ink: var(--text-color, inherit);
                --sr-accent: var(--primary-color, #2563eb);
                --sr-border: color-mix(in srgb, var(--sr-ink) 13%, transparent);
                --sr-border-strong: color-mix(in srgb, var(--sr-ink) 22%, transparent);
                --sr-muted: color-mix(in srgb, var(--sr-ink) 66%, transparent);
                --sr-soft-fill: color-mix(in srgb, var(--sr-ink) 4%, transparent);
                --sr-accent-soft: color-mix(in srgb, var(--sr-accent) 12%, transparent);
                --sr-accent-border: color-mix(in srgb, var(--sr-accent) 34%, transparent);
                --sr-accent-ink: color-mix(in srgb, var(--sr-accent) 82%, var(--sr-ink));
                --sr-ok-soft: color-mix(in srgb, #10b981 14%, transparent);
                --sr-ok-border: color-mix(in srgb, #10b981 38%, transparent);
                --sr-ok-ink: color-mix(in srgb, #10b981 68%, var(--sr-ink));
                --sr-warn-soft: color-mix(in srgb, #f59e0b 15%, transparent);
                --sr-warn-border: color-mix(in srgb, #f59e0b 40%, transparent);
                --sr-warn-ink: color-mix(in srgb, #d97706 68%, var(--sr-ink));
                --sr-err-soft: color-mix(in srgb, #ef4444 14%, transparent);
                --sr-err-border: color-mix(in srgb, #ef4444 38%, transparent);
                --sr-err-ink: color-mix(in srgb, #ef4444 70%, var(--sr-ink));
                --sr-shadow-sm: 0 1px 3px color-mix(in srgb, var(--sr-ink) 7%, transparent);
                --sr-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
            }
            [data-testid="stMainBlockContainer"],
            .block-container {
                padding-top: 2.35rem;
                padding-bottom: 3rem;
                padding-left: 2rem;
                padding-right: 2rem;
                max-width: 1280px;
                box-sizing: border-box;
            }
            /* Ensure cards and columns align cleanly without clipping */
            [data-testid="stHorizontalBlock"],
            [data-testid="stColumn"],
            [data-testid="stVerticalBlockBorderWrapper"] {
                box-sizing: border-box;
                max-width: 100%;
            }
            /* Subtle elevated surface for bordered containers across Light & Dark */
            [data-testid="stVerticalBlockBorderWrapper"] > div {
                border-color: var(--sr-border) !important;
                border-radius: 10px !important;
                box-shadow: var(--sr-shadow-sm);
            }
            /* Hero header bar */
            .sr-hero {
                box-sizing: border-box;
                width: 100%;
                display: flex;
                flex-wrap: wrap;
                justify-content: space-between;
                align-items: center;
                gap: 1rem;
                padding: 1.3rem 1.5rem;
                border-radius: 12px;
                border: 1px solid var(--sr-border);
                background: linear-gradient(
                    135deg,
                    color-mix(in srgb, var(--sr-accent) 11%, var(--sr-surface)) 0%,
                    var(--sr-surface) 100%
                );
                box-shadow: var(--sr-shadow-sm);
                margin-top: 0.2rem;
                margin-bottom: 1.15rem;
            }
            .sr-hero-eyebrow {
                font-size: 0.72rem;
                font-weight: 700;
                letter-spacing: 0.1em;
                text-transform: uppercase;
                color: var(--sr-accent-ink);
                margin-bottom: 0.28rem;
            }
            .sr-hero-title {
                font-size: 1.72rem;
                font-weight: 750;
                letter-spacing: -0.02em;
                line-height: 1.18;
                margin: 0 0 0.35rem 0;
            }
            .sr-hero-subtitle {
                font-size: 0.91rem;
                color: var(--sr-muted);
                margin: 0;
                max-width: 760px;
                line-height: 1.48;
            }
            /* Status pills */
            .sr-pill {
                display: inline-flex;
                align-items: center;
                gap: 0.45rem;
                padding: 0.4rem 0.9rem;
                border-radius: 999px;
                font-size: 0.78rem;
                font-weight: 650;
                letter-spacing: 0.015em;
                border: 1px solid transparent;
                white-space: nowrap;
                font-variant-numeric: tabular-nums;
            }
            .sr-pill-idle {
                background: var(--sr-soft-fill);
                border-color: var(--sr-border-strong);
                color: var(--sr-muted);
            }
            .sr-pill-ready {
                background: var(--sr-accent-soft);
                border-color: var(--sr-accent-border);
                color: var(--sr-accent-ink);
            }
            .sr-pill-ok {
                background: var(--sr-ok-soft);
                border-color: var(--sr-ok-border);
                color: var(--sr-ok-ink);
            }
            .sr-pill-warn {
                background: var(--sr-warn-soft);
                border-color: var(--sr-warn-border);
                color: var(--sr-warn-ink);
            }
            .sr-pill-err {
                background: var(--sr-err-soft);
                border-color: var(--sr-err-border);
                color: var(--sr-err-ink);
            }
            /* Section headings */
            .sr-section-heading {
                display: flex;
                align-items: center;
                gap: 0.62rem;
                margin: 0.65rem 0 0.75rem 0;
            }
            .sr-step-tag {
                display: inline-flex;
                align-items: center;
                justify-content: center;
                padding: 0.2rem 0.56rem;
                border-radius: 6px;
                font-size: 0.71rem;
                font-weight: 750;
                font-family: var(--sr-mono);
                letter-spacing: 0.05em;
                background: var(--sr-accent-soft);
                color: var(--sr-accent-ink);
                border: 1px solid var(--sr-accent-border);
            }
            .sr-section-title {
                font-size: 1.16rem;
                font-weight: 700;
                letter-spacing: -0.01em;
                margin: 0;
            }
            /* Telemetry & file metadata chips */
            .sr-meta-row {
                display: flex;
                flex-wrap: wrap;
                gap: 0.42rem;
                margin-top: 0.25rem;
                margin-bottom: 0.5rem;
                width: 100%;
                box-sizing: border-box;
            }
            .sr-meta-chip {
                font-size: 0.74rem;
                font-family: var(--sr-mono);
                font-variant-numeric: tabular-nums;
                padding: 0.2rem 0.54rem;
                border-radius: 6px;
                background: var(--sr-soft-fill);
                border: 1px solid var(--sr-border);
                color: var(--sr-ink);
            }
            /* Dashed modern empty-state box inside bordered st.container */
            .sr-empty-box {
                box-sizing: border-box;
                width: 100%;
                display: flex;
                flex-direction: column;
                align-items: center;
                justify-content: center;
                gap: 0.55rem;
                border-radius: 9px;
                border: 1px dashed var(--sr-border-strong);
                padding: 1.55rem 1.1rem;
                text-align: center;
                font-size: 0.87rem;
                line-height: 1.45;
                color: var(--sr-muted);
                background: var(--sr-soft-fill);
            }
            .sr-empty-icon {
                width: 28px;
                height: 28px;
                color: var(--sr-accent-ink);
                opacity: 0.78;
            }
            /* Static sidebar application shell */
            .sr-brand-box {
                box-sizing: border-box;
                width: 100%;
                padding: 0.85rem 0.95rem;
                border-radius: 10px;
                border: 1px solid var(--sr-accent-border);
                background: linear-gradient(
                    135deg,
                    var(--sr-accent-soft) 0%,
                    var(--sr-soft-fill) 100%
                );
                margin-bottom: 0.9rem;
            }
            .sr-brand-title {
                font-size: 1.04rem;
                font-weight: 750;
                letter-spacing: -0.01em;
                margin: 0;
            }
            .sr-brand-sub {
                font-size: 0.76rem;
                color: var(--sr-muted);
                margin-top: 0.18rem;
            }
            .sr-sidebar-label {
                font-size: 0.7rem;
                font-weight: 750;
                text-transform: uppercase;
                letter-spacing: 0.09em;
                color: var(--sr-muted);
                margin: 0.8rem 0 0.42rem 0;
            }
            .sr-sidebar-card {
                box-sizing: border-box;
                width: 100%;
                padding: 0.68rem 0.85rem;
                border-radius: 10px;
                border: 1px solid var(--sr-border);
                background: var(--sr-surface);
                box-shadow: var(--sr-shadow-sm);
                margin-bottom: 0.85rem;
            }
            .sr-sidebar-item {
                display: flex;
                justify-content: space-between;
                align-items: center;
                font-size: 0.82rem;
                padding: 0.24rem 0;
            }
            .sr-nav-list {
                display: flex;
                flex-direction: column;
                gap: 0.36rem;
                margin-bottom: 0.85rem;
                width: 100%;
                box-sizing: border-box;
            }
            .sr-nav-item {
                box-sizing: border-box;
                width: 100%;
                display: flex;
                align-items: center;
                justify-content: space-between;
                padding: 0.48rem 0.7rem;
                border-radius: 8px;
                border: 1px solid var(--sr-border);
                background: var(--sr-surface);
                font-size: 0.82rem;
                font-weight: 500;
                user-select: none;
            }
            .sr-nav-item-active {
                border-color: var(--sr-accent-border);
                background: var(--sr-accent-soft);
            }
            .sr-nav-item-done {
                border-color: var(--sr-ok-border);
                background: var(--sr-ok-soft);
            }
            .sr-nav-left {
                display: flex;
                align-items: center;
                gap: 0.5rem;
            }
            .sr-nav-num {
                font-size: 0.69rem;
                font-family: var(--sr-mono);
                font-weight: 700;
                padding: 0.1rem 0.38rem;
                border-radius: 4px;
                background: var(--sr-soft-fill);
                border: 1px solid var(--sr-border);
            }
            .sr-nav-state {
                font-size: 0.7rem;
                font-weight: 650;
                color: var(--sr-muted);
            }
            /* Sleek Streamlit alerts & clean telemetry typography */
            [data-testid="stAlert"] {
                border-radius: 10px !important;
                border-left-width: 4px !important;
                box-shadow: var(--sr-shadow-sm);
            }
            [data-testid="stImage"] img {
                border-radius: 8px;
                border: 1px solid var(--sr-border);
            }
            [data-testid="stMetric"] {
                padding: 0.25rem 0.15rem;
            }
            [data-testid="stMetricLabel"] {
                font-size: 0.81rem;
                font-weight: 600;
                color: var(--sr-muted);
            }
            [data-testid="stMetricValue"] {
                font-size: 1.52rem;
                font-weight: 750;
                font-variant-numeric: tabular-nums;
                letter-spacing: -0.02em;
            }
            /* Clean monospace formatting for inline code timestamps/IDs */
            .stMarkdown code {
                font-family: var(--sr-mono);
                font-size: 0.84em;
                padding: 0.12rem 0.38rem;
                border-radius: 5px;
                border: 1px solid var(--sr-border);
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_empty_state(message: str, icon: str = "image") -> None:
    """Render a modern dashed empty-state box with an adaptive SVG icon."""
    svg_paths = {
        "image": (
            '<rect x="3" y="5" width="18" height="14" rx="2" ry="2"></rect>'
            '<circle cx="8.5" cy="10" r="1.5"></circle>'
            '<polyline points="21 15 16 10 5 19"></polyline>'
        ),
        "camera": (
            '<path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"></path>'
            '<circle cx="12" cy="13" r="4"></circle>'
        ),
        "baseline": (
            '<path d="M12 2L2 7l10 5 10-5-10-5z"></path>'
            '<path d="M2 17l10 5 10-5"></path>'
            '<path d="M2 12l10 5 10-5"></path>'
        ),
    }
    inner_svg = svg_paths.get(icon, svg_paths["image"])
    st.markdown(
        f'<div class="sr-empty-box">'
        f'<svg class="sr-empty-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        f'stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">{inner_svg}</svg>'
        f"<span>{html.escape(message)}</span>"
        f"</div>",
        unsafe_allow_html=True,
    )


def _render_section_heading(anchor_id: str, step_label: str, title: str) -> None:
    """Render a consistent numbered section heading with an anchor link."""
    safe_anchor = html.escape(anchor_id, quote=True)
    safe_step = html.escape(step_label)
    safe_title = html.escape(title)
    st.markdown(
        f'<a id="{safe_anchor}"></a>'
        f'<div class="sr-section-heading">'
        f'<span class="sr-step-tag">{safe_step}</span>'
        f'<h2 class="sr-section-title">{safe_title}</h2>'
        f"</div>",
        unsafe_allow_html=True,
    )


def _render_file_meta_chips(record: UploadedImageRecord) -> None:
    """Render compact metadata chips for a validated uploaded image."""
    safe_name = html.escape(record.filename)
    safe_fmt = html.escape(record.image_format)
    st.markdown(
        f'<div class="sr-meta-row">'
        f'<span class="sr-meta-chip"><strong>File:</strong> {safe_name}</span>'
        f'<span class="sr-meta-chip"><strong>Format:</strong> {safe_fmt}</span>'
        f'<span class="sr-meta-chip"><strong>Size:</strong> {record.width} &times; {record.height} px</span>'
        f'<span class="sr-meta-chip">{record.size_kb:.1f} KB</span>'
        f"</div>",
        unsafe_allow_html=True,
    )


def _get_header_badge_info(
    ref_record: Optional[UploadedImageRecord],
    insp_record: Optional[UploadedImageRecord],
    mode: str = "Image Upload Inspection",
) -> tuple[str, str]:
    """Return CSS class and label for the top workflow status pill."""
    if mode == "Live Camera Monitoring":
        monitor = st.session_state.get("live_monitor")
        if monitor is not None and monitor.is_running:
            state = monitor.get_state()
            snap = state.latest_snapshot
            if snap is not None:
                if snap.confirmed_alert:
                    return "sr-pill-err", f"Live Alert · {snap.effective_status}"
                if snap.effective_status == "NORMAL":
                    return "sr-pill-ok", "Live Monitoring · NORMAL"
                if snap.effective_status in ("ALIGNMENT FAILED", "ERROR"):
                    return "sr-pill-err", f"Live · {snap.effective_status}"
                return "sr-pill-warn", f"Live · {snap.effective_status}"
            if state.is_warming_up:
                return "sr-pill-ready", "Live · Warming Up & Capturing Baseline"
            if state.reference_bgr is not None:
                return "sr-pill-ready", "Live Camera Active · Analyzing"
            return "sr-pill-ready", "Live Camera Active · Set Reference"
        return "sr-pill-idle", "Live Camera Standby"

    status = st.session_state.get("inspection_status", "idle")
    parsed: Optional[ParsedDetectionResult] = st.session_state.get("parsed_inspection_result")
    if status == "completed" and parsed is not None and parsed.success:
        status_text = (parsed.status or "COMPLETED").upper()
        if status_text == "NORMAL":
            return "sr-pill-ok", "Inspection Complete · NORMAL"
        if status_text == "REVIEW REQUIRED":
            return "sr-pill-warn", "Inspection Complete · REVIEW REQUIRED"
        if status_text == "HIGH ANOMALY":
            return "sr-pill-err", "Inspection Complete · HIGH ANOMALY"
        return "sr-pill-ok", "Inspection Complete"
    if status == "failed":
        return "sr-pill-err", "Inspection Failed"
    if ref_record is not None and insp_record is not None:
        return "sr-pill-ready", "Images Ready · Start Inspection"
    return "sr-pill-idle", "Awaiting Rack Images"


def _render_sidebar(
    ref_record: Optional[UploadedImageRecord],
    insp_record: Optional[UploadedImageRecord],
    mode: str = "Image Upload Inspection",
) -> None:
    """Render a static, application-style left sidebar with live pipeline progress."""
    if mode == "Live Camera Monitoring":
        monitor = st.session_state.get("live_monitor")
        state = monitor.get_state() if monitor is not None else None
        cam_running = bool(state and state.is_running)
        has_ref = bool(state and state.reference_bgr is not None)
        snap = state.latest_snapshot if state is not None else None
        live_status = snap.effective_status if snap is not None else "Standby"

        live_steps = [
            ("01", "Camera Feed", "Active" if cam_running else "Stopped", "done" if cam_running else "active"),
            ("02", "Reference Baseline", "Set" if has_ref else "Pending", "done" if has_ref else ("active" if cam_running else "idle")),
            ("03", "Auto Inspection", live_status if snap else ("Running" if (cam_running and has_ref) else "Idle"), "done" if (snap and snap.effective_status == "NORMAL") else ("active" if (cam_running and has_ref) else "idle")),
            ("04", "Report Export", "Ready" if (snap and snap.result and snap.result.get("success")) else "Locked", "done" if (snap and snap.result and snap.result.get("success")) else "idle"),
        ]
        live_nav_html = []
        for num, label, state_text, state_kind in live_steps:
            cls = "sr-nav-item"
            if state_kind == "done":
                cls += " sr-nav-item-done"
            elif state_kind == "active":
                cls += " sr-nav-item-active"
            live_nav_html.append(
                f'<div class="{cls}">'
                f'<span class="sr-nav-left"><span class="sr-nav-num">{html.escape(num)}</span>'
                f'<span>{html.escape(label)}</span></span>'
                f'<span class="sr-nav-state">{html.escape(state_text)}</span>'
                f"</div>"
            )

        with st.sidebar:
            st.markdown(
                """
                <div class="sr-brand-box">
                    <div class="sr-brand-title">ServerRack Vision AI</div>
                    <div class="sr-brand-sub">Data Centre Inspection Console</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown('<div class="sr-sidebar-label">Live Session</div>', unsafe_allow_html=True)
            st.markdown(
                f"""
                <div class="sr-sidebar-card">
                    <div class="sr-sidebar-item"><span>Mode</span><strong>Live Camera</strong></div>
                    <div class="sr-sidebar-item"><span>Stream</span><strong>{"Running" if cam_running else "Stopped"}</strong></div>
                    <div class="sr-sidebar-item"><span>Baseline</span><strong>{"Captured" if has_ref else "Unset"}</strong></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown('<div class="sr-sidebar-label">Live Pipeline</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="sr-nav-list">{"".join(live_nav_html)}</div>', unsafe_allow_html=True)
            st.markdown('<div class="sr-sidebar-label">Live Guide</div>', unsafe_allow_html=True)
            st.caption(
                "1. Click **Start Automatic Monitoring** (camera opens and captures baseline automatically after warm-up).\n\n"
                "2. Periodic inspections run continuously in the background without video lag.\n\n"
                "3. Confirmed alerts automatically save CSV, JSON, and PNG snapshots to `output/`.\n\n"
                "4. Click **Stop Monitoring** when finished."
            )
            st.divider()
            st.caption("Supports **Light** & **Dark** themes via `⋮ → Settings → Theme`.")
        return

    status = st.session_state.get("inspection_status", "idle")
    both_ready = ref_record is not None and insp_record is not None
    completed = status == "completed"
    failed = status == "failed"

    ref_badge = "Loaded" if ref_record is not None else "Pending"
    insp_badge = "Loaded" if insp_record is not None else "Pending"
    run_badge = {
        "completed": "Completed",
        "failed": "Failed",
        "running": "Running",
    }.get(status, "Idle")

    pipeline_steps = [
        ("01", "Image Upload", "Done" if both_ready else "Active", "done" if both_ready else "active"),
        ("02", "Image Preview", "Done" if both_ready else "Waiting", "done" if both_ready else "idle"),
        (
            "03",
            "Inspection Control",
            "Done" if completed else ("Ready" if both_ready else "Locked"),
            "done" if completed else ("active" if both_ready else "idle"),
        ),
        (
            "04",
            "Processing Status",
            "Done" if completed else ("Error" if failed else "Idle"),
            "done" if completed else "idle",
        ),
        ("05", "Analysis Results", "Ready" if completed else "Pending", "done" if completed else "idle"),
        ("06", "Report Export", "Ready" if completed else "Locked", "done" if completed else "idle"),
    ]

    nav_rows_html = []
    for num, label, state_text, state_kind in pipeline_steps:
        cls = "sr-nav-item"
        if state_kind == "done":
            cls += " sr-nav-item-done"
        elif state_kind == "active":
            cls += " sr-nav-item-active"
        nav_rows_html.append(
            f'<div class="{cls}">'
            f'<span class="sr-nav-left"><span class="sr-nav-num">{html.escape(num)}</span>'
            f'<span>{html.escape(label)}</span></span>'
            f'<span class="sr-nav-state">{html.escape(state_text)}</span>'
            f"</div>"
        )

    with st.sidebar:
        st.markdown(
            """
            <div class="sr-brand-box">
                <div class="sr-brand-title">ServerRack Vision AI</div>
                <div class="sr-brand-sub">Data Centre Inspection Console</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="sr-sidebar-label">Session Status</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="sr-sidebar-card">
                <div class="sr-sidebar-item"><span>Reference Image</span><strong>{html.escape(ref_badge)}</strong></div>
                <div class="sr-sidebar-item"><span>Inspection Image</span><strong>{html.escape(insp_badge)}</strong></div>
                <div class="sr-sidebar-item"><span>Analysis Run</span><strong>{html.escape(run_badge)}</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="sr-sidebar-label">Inspection Pipeline</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="sr-nav-list">{"".join(nav_rows_html)}</div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="sr-sidebar-label">Operator Guide</div>', unsafe_allow_html=True)
        st.caption(
            "1. Upload Reference & Inspection rack images (PNG, JPG, JPEG).\n\n"
            "2. Verify both previews match the target rack.\n\n"
            "3. Click **Start Inspection** to run analysis.\n\n"
            "4. Review anomaly metrics and export CSV/JSON reports."
        )
        st.divider()
        st.caption("Supports **Light** & **Dark** themes via `⋮ → Settings → Theme`.")


def _render_header(
    ref_record: Optional[UploadedImageRecord],
    insp_record: Optional[UploadedImageRecord],
    mode: str = "Image Upload Inspection",
) -> None:
    """Render styled application hero header and live status badge."""
    pill_class, pill_text = _get_header_badge_info(ref_record, insp_record, mode=mode)
    st.markdown(
        f"""
        <div class="sr-hero">
            <div>
                <div class="sr-hero-eyebrow">Data Centre Operations &middot; Visual Inspection</div>
                <h1 class="sr-hero-title">ServerRack Vision AI</h1>
                <p class="sr-hero-subtitle">
                    Compare a baseline <strong>Reference</strong> server rack image against a current
                    <strong>Inspection</strong> image to localize visual changes, review SSIM &amp; anomaly
                    metrics, and export structured inspection reports.
                </p>
            </div>
            <div>
                <span class="sr-pill {pill_class}">{html.escape(pill_text)}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_upload_slot_status(slot: str, label: str) -> None:
    """Display filename, metadata chips, or validation error for an upload slot."""
    record: Optional[UploadedImageRecord] = st.session_state.get(f"{slot}_image_record")
    error_msg: Optional[str] = st.session_state.get(f"{slot}_upload_error")

    if error_msg:
        st.error(error_msg)
    elif record is not None:
        _render_file_meta_chips(record)
        st.success(f"{label} validated: `{record.filename}`")
    else:
        st.caption(f"No {label.lower()} uploaded yet. Accepted formats: PNG, JPG, JPEG.")


def _render_upload_section() -> tuple[Optional[UploadedImageRecord], Optional[UploadedImageRecord]]:
    """Render Reference and Inspection image upload cards side by side."""
    _render_section_heading("upload-images", "STEP 01", "Image Upload")
    col_ref, col_insp = st.columns(2, gap="medium")

    with col_ref:
        with st.container(border=True):
            st.markdown("#### Reference Image Upload")
            st.caption("Baseline server rack image captured in normal operating condition.")
            ref_file = st.file_uploader(
                "Reference Server Rack Image",
                type=["png", "jpg", "jpeg"],
                key="reference_image_uploader",
                label_visibility="collapsed",
                help="Supported formats: PNG, JPG, JPEG.",
            )
            _sync_uploaded_slot(_REF_SLOT, ref_file)
            _render_upload_slot_status(_REF_SLOT, "Reference image")

    with col_insp:
        with st.container(border=True):
            st.markdown("#### Inspection Image Upload")
            st.caption("Current server rack image to inspect against the reference baseline.")
            insp_file = st.file_uploader(
                "Inspection Server Rack Image",
                type=["png", "jpg", "jpeg"],
                key="inspection_image_uploader",
                label_visibility="collapsed",
                help="Supported formats: PNG, JPG, JPEG.",
            )
            _sync_uploaded_slot(_INSP_SLOT, insp_file)
            _render_upload_slot_status(_INSP_SLOT, "Inspection image")

    return (
        st.session_state.get(f"{_REF_SLOT}_image_record"),
        st.session_state.get(f"{_INSP_SLOT}_image_record"),
    )


def _render_single_preview(
    title: str,
    record: Optional[UploadedImageRecord],
    empty_message: str,
) -> None:
    """Render one bordered image preview card preserving aspect ratio and error safety."""
    with st.container(border=True):
        st.markdown(f"#### {title}")
        if record is None:
            _render_empty_state(empty_message, icon="image")
            return

        _render_file_meta_chips(record)
        try:
            preview_img = load_preview_image(record)
            st.image(
                preview_img,
                caption=f"{record.filename} ({record.width} × {record.height} px)",
                use_container_width=True,
            )
        except ImagePreviewError as exc:
            st.error(str(exc))
        except Exception as exc:  # pragma: no cover - defensive UI boundary
            st.error(f"Unexpected error previewing '{record.filename}': {exc}")


def _render_preview_section(
    ref_record: Optional[UploadedImageRecord],
    insp_record: Optional[UploadedImageRecord],
) -> None:
    """Render side-by-side previews of the uploaded Reference and Inspection images."""
    _render_section_heading("image-preview", "STEP 02", "Image Preview")
    col_ref, col_insp = st.columns(2, gap="medium")
    with col_ref:
        _render_single_preview(
            title="Reference Server Rack",
            record=ref_record,
            empty_message="Reference image preview will appear here once a valid image is uploaded.",
        )
    with col_insp:
        _render_single_preview(
            title="Inspection Server Rack",
            record=insp_record,
            empty_message="Inspection image preview will appear here once a valid image is uploaded.",
        )


def _get_missing_upload_message(
    ref_record: Optional[UploadedImageRecord],
    insp_record: Optional[UploadedImageRecord],
) -> Optional[str]:
    """Return a clear message if either required upload is missing or invalid."""
    missing: list[str] = []
    if ref_record is None:
        missing.append("Reference Server Rack Image")
    if insp_record is None:
        missing.append("Inspection Server Rack Image")
    if not missing:
        return None
    if len(missing) == 2:
        return "Both the Reference Server Rack Image and Inspection Server Rack Image are required before starting inspection."
    return f"Please upload a valid {missing[0]} before starting inspection."


def _render_inspection_controls(
    ref_record: Optional[UploadedImageRecord],
    insp_record: Optional[UploadedImageRecord],
) -> bool:
    """Render the Start Inspection button inside a structured operations bar."""
    _render_section_heading("inspection-controls", "STEP 03", "Start Inspection")

    missing_msg = _get_missing_upload_message(ref_record, insp_record)
    ready_for_inspection = missing_msg is None

    with st.container(border=True):
        col_btn, col_hint = st.columns([1, 3], vertical_alignment="center", gap="medium")
        with col_btn:
            clicked = st.button(
                "Start Inspection",
                type="primary",
                disabled=not ready_for_inspection,
                use_container_width=True,
                key="start_inspection_button",
            )
        with col_hint:
            if ready_for_inspection:
                st.markdown(
                    f"**Ready for analysis:** `{insp_record.filename}` "
                    f"will be aligned and compared against `{ref_record.filename}`."
                )
            else:
                st.warning(missing_msg)

    return bool(clicked and ready_for_inspection)


def _execute_inspection_flow(
    ref_record: Optional[UploadedImageRecord],
    insp_record: Optional[UploadedImageRecord],
) -> None:
    """Execute inspection with visual processing status and store results safely."""
    st.session_state["inspection_status"] = "running"
    with st.spinner("Running image preprocessing, alignment, and anomaly detection..."):
        success, result, metadata, error_msg = run_inspection(ref_record, insp_record)

    st.session_state["inspection_metadata"] = metadata
    if success and result is not None:
        st.session_state["inspection_status"] = "completed"
        st.session_state["inspection_result"] = result
        st.session_state["parsed_inspection_result"] = parse_detection_result(result)
        st.session_state["inspection_error"] = None
    else:
        st.session_state["inspection_status"] = "failed"
        st.session_state["inspection_result"] = result
        st.session_state["parsed_inspection_result"] = (
            parse_detection_result(result) if isinstance(result, dict) else None
        )
        st.session_state["inspection_error"] = error_msg or "Inspection failed."


def _render_processing_status_section(
    ready_for_inspection: bool,
) -> None:
    """Render the Processing Status card reflecting current execution state."""
    _render_section_heading("processing-status", "STEP 04", "Processing Status")

    status = st.session_state.get("inspection_status", "idle")
    metadata = st.session_state.get("inspection_metadata") or {}
    result = st.session_state.get("inspection_result")
    error_msg = st.session_state.get("inspection_error")

    with st.container(border=True):
        if status == "completed" and isinstance(result, dict):
            inspection_id = metadata.get("inspection_id", "N/A")
            timestamp = metadata.get("timestamp", "N/A")
            st.success(
                f"Inspection completed successfully — **ID:** `{inspection_id}` | "
                f"**Timestamp (UTC):** `{timestamp}`"
            )
            for warning_text in result.get("warnings") or []:
                st.warning(warning_text)
        elif status == "failed":
            st.error(f"Inspection failed: {error_msg or 'Unknown error.'}")
            if isinstance(result, dict):
                for warning_text in result.get("warnings") or []:
                    st.warning(warning_text)
        elif not ready_for_inspection:
            st.info("Waiting for valid Reference and Inspection images.")
        else:
            st.info("Ready — Click **Start Inspection** to run anomaly detection.")


def prepare_display_image(
    image_array: Any,
    is_bgr: bool = False,
) -> Optional[np.ndarray]:
    """Validate and convert an OpenCV/NumPy visualization array for Streamlit display.

    Returns ``None`` if the output is missing or invalid so the UI handles it safely.
    """
    if not isinstance(image_array, np.ndarray) or image_array.size == 0:
        return None
    if image_array.ndim not in (2, 3):
        return None

    arr = image_array
    if np.issubdtype(arr.dtype, np.floating):
        if not np.all(np.isfinite(arr)):
            return None
        arr_min = float(np.min(arr))
        arr_max = float(np.max(arr))
        if arr_min >= 0.0 and arr_max <= 1.0:
            arr = np.round(arr * 255.0).astype(np.uint8)
        else:
            arr = np.clip(np.round(arr), 0, 255).astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    if arr.ndim == 2:
        return arr

    if arr.ndim == 3 and arr.shape[2] == 1:
        return arr[:, :, 0]

    if arr.ndim == 3 and arr.shape[2] in (3, 4):
        if is_bgr:
            try:
                from modules.image_preprocessing import bgr_to_rgb

                return bgr_to_rgb(arr)
            except ImportError:
                return arr[:, :, [2, 1, 0]].copy()
        return arr

    return None


def _render_visualization_card(
    title: str,
    caption: str,
    image_data: Any,
    is_bgr: bool = False,
    is_pil_record: bool = False,
) -> None:
    """Render one framed visualization panel with clear heading, aspect ratio, and error safety."""
    with st.container(border=True):
        st.markdown(f"**{title}**")
        if is_pil_record:
            if image_data is None:
                st.warning(f"{title} is not available.")
                return
            try:
                pil_img = load_preview_image(image_data)
                st.image(pil_img, caption=caption, use_container_width=True)
            except Exception as exc:
                st.warning(f"Unable to display {title}: {exc}")
            return

        display_arr = prepare_display_image(image_data, is_bgr=is_bgr)
        if display_arr is None:
            st.warning(f"{title} output is missing or unavailable.")
            return
        st.image(display_arr, caption=caption, clamp=True, use_container_width=True)


def _render_visualizations_section(
    parsed: ParsedDetectionResult,
    ref_record: Optional[UploadedImageRecord],
    insp_record: Optional[UploadedImageRecord],
) -> None:
    """Render the six required inspection images and Member 01 visualizations neatly."""
    head_c1, head_c2 = st.columns([2, 1], vertical_alignment="center")
    with head_c1:
        st.subheader("Visual Inspection Outputs")
    with head_c2:
        view_mode = st.radio(
            "Gallery Layout",
            options=["Grid View (All 6)", "Tabbed View"],
            horizontal=True,
            label_visibility="collapsed",
            key="visual_gallery_layout",
        )

    ref_caption = f"Reference: {ref_record.filename}" if ref_record is not None else "Reference Image"
    insp_caption = (
        f"Inspection: {insp_record.filename}" if insp_record is not None else "Inspection Image"
    )

    if view_mode == "Tabbed View":
        tab_inputs, tab_diff, tab_mask = st.tabs(
            ["1–2 · Input Pair", "3–4 · Difference & Heatmap", "5–6 · Mask & Highlights"]
        )
        with tab_inputs:
            c1, c2 = st.columns(2, gap="medium")
            with c1:
                _render_visualization_card("1. Reference Image", ref_caption, ref_record, is_pil_record=True)
            with c2:
                _render_visualization_card("2. Inspection Image", insp_caption, insp_record, is_pil_record=True)
        with tab_diff:
            c1, c2 = st.columns(2, gap="medium")
            with c1:
                _render_visualization_card(
                    "3. Difference Image",
                    "Grayscale pixel-level absolute difference map",
                    parsed.difference_image,
                    is_bgr=False,
                )
            with c2:
                _render_visualization_card(
                    "4. Anomaly Heatmap",
                    "Combined SSIM + pixel difference anomaly heatmap",
                    parsed.anomaly_heatmap,
                    is_bgr=True,
                )
        with tab_mask:
            c1, c2 = st.columns(2, gap="medium")
            with c1:
                _render_visualization_card(
                    "5. Binary Anomaly Mask",
                    "Thresholded and cleaned binary anomaly mask",
                    parsed.anomaly_mask,
                    is_bgr=False,
                )
            with c2:
                _render_visualization_card(
                    "6. Highlighted Suspicious Regions",
                    "Inspection frame with localized suspicious region bounding boxes",
                    parsed.highlighted_image,
                    is_bgr=True,
                )
        return

    row1_c1, row1_c2 = st.columns(2, gap="medium")
    with row1_c1:
        _render_visualization_card(
            title="1. Reference Image",
            caption=ref_caption,
            image_data=ref_record,
            is_pil_record=True,
        )
    with row1_c2:
        _render_visualization_card(
            title="2. Inspection Image",
            caption=insp_caption,
            image_data=insp_record,
            is_pil_record=True,
        )

    row2_c1, row2_c2 = st.columns(2, gap="medium")
    with row2_c1:
        _render_visualization_card(
            title="3. Difference Image",
            caption="Grayscale pixel-level absolute difference map",
            image_data=parsed.difference_image,
            is_bgr=False,
        )
    with row2_c2:
        _render_visualization_card(
            title="4. Anomaly Heatmap",
            caption="Combined SSIM + pixel difference anomaly heatmap",
            image_data=parsed.anomaly_heatmap,
            is_bgr=True,
        )

    row3_c1, row3_c2 = st.columns(2, gap="medium")
    with row3_c1:
        _render_visualization_card(
            title="5. Binary Anomaly Mask",
            caption="Thresholded and cleaned binary anomaly mask",
            image_data=parsed.anomaly_mask,
            is_bgr=False,
        )
    with row3_c2:
        _render_visualization_card(
            title="6. Highlighted Suspicious Regions",
            caption="Inspection frame with localized suspicious region bounding boxes",
            image_data=parsed.highlighted_image,
            is_bgr=True,
        )


_DEFAULT_STATUS_DESCRIPTIONS: dict[str, str] = {
    "NORMAL": "No significant visual anomalies detected.",
    "REVIEW REQUIRED": "Potential visual differences detected.",
    "HIGH ANOMALY": "Significant visual differences detected.",
}


def format_anomaly_metrics(parsed: ParsedDetectionResult) -> dict[str, str]:
    """Format Member 01's returned metrics safely for Streamlit metric cards.

    Never recalculates SSIM, anomaly scores, or status thresholds.
    """
    anomaly_score_str = (
        f"{parsed.anomaly_score:.2f} / 100"
        if parsed.anomaly_score is not None and math.isfinite(parsed.anomaly_score)
        else "N/A"
    )
    ssim_score_str = (
        f"{parsed.similarity_score:.4f}"
        if parsed.similarity_score is not None and math.isfinite(parsed.similarity_score)
        else "N/A"
    )
    region_count_str = (
        str(parsed.anomaly_count)
        if parsed.anomaly_count is not None and parsed.anomaly_count >= 0
        else "N/A"
    )

    raw_status = (parsed.status or "").strip()
    final_status = raw_status if raw_status else "UNKNOWN"

    raw_desc = (parsed.status_description or "").strip()
    status_description = raw_desc or _DEFAULT_STATUS_DESCRIPTIONS.get(
        final_status, "Inspection status details unavailable."
    )

    return {
        "anomaly_score": anomaly_score_str,
        "ssim_score": ssim_score_str,
        "suspicious_regions": region_count_str,
        "final_status": final_status,
        "status_description": status_description,
    }


def _render_metrics_section(parsed: ParsedDetectionResult) -> None:
    """Render Member 01's anomaly metrics inside bordered KPI cards."""
    st.subheader("Inspection Metrics Summary")
    formatted = format_anomaly_metrics(parsed)

    c1, c2, c3, c4 = st.columns(4, gap="medium")
    with c1:
        with st.container(border=True):
            st.metric("Anomaly Score", formatted["anomaly_score"])
    with c2:
        with st.container(border=True):
            st.metric("SSIM Score", formatted["ssim_score"])
    with c3:
        with st.container(border=True):
            st.metric("Suspicious Regions", formatted["suspicious_regions"])
    with c4:
        with st.container(border=True):
            st.metric("Final Inspection Status", formatted["final_status"])

    status_upper = formatted["final_status"].upper()
    desc = formatted["status_description"]
    if status_upper == "NORMAL":
        st.success(f"**Status — {formatted['final_status']}:** {desc}")
    elif status_upper == "REVIEW REQUIRED":
        st.warning(f"**Status — {formatted['final_status']}:** {desc}")
    elif status_upper == "HIGH ANOMALY":
        st.error(f"**Status — {formatted['final_status']}:** {desc}")
    else:
        st.info(f"**Status — {formatted['final_status']}:** {desc}")

    if parsed.bounding_boxes:
        with st.expander(
            f"Localized Suspicious Regions ({len(parsed.bounding_boxes)})",
            expanded=False,
        ):
            st.dataframe(parsed.bounding_boxes, use_container_width=True, hide_index=True)


def _render_analysis_results_section(
    ref_record: Optional[UploadedImageRecord],
    insp_record: Optional[UploadedImageRecord],
) -> None:
    """Render the Analysis Results section with metric cards and visual outputs."""
    _render_section_heading("analysis-results", "STEP 05", "Analysis Results")
    status = st.session_state.get("inspection_status", "idle")
    parsed: Optional[ParsedDetectionResult] = st.session_state.get(
        "parsed_inspection_result"
    )

    if status == "completed" and parsed is not None and parsed.success:
        _render_metrics_section(parsed)
        st.markdown("")
        _render_visualizations_section(parsed, ref_record, insp_record)
    elif status == "failed":
        with st.container(border=True):
            st.warning("No analysis results available because the last inspection failed.")
    else:
        with st.container(border=True):
            st.markdown(
                '<div class="sr-empty-box">'
                "Anomaly metrics and visual outputs (difference image, anomaly heatmap, "
                "binary mask, and highlighted suspicious regions) will appear here after inspection."
                "</div>",
                unsafe_allow_html=True,
            )


def prepare_download_reports(
    raw_result: Optional[dict[str, Any]],
    metadata: Optional[dict[str, Any]],
    ref_record: Optional[UploadedImageRecord],
    insp_record: Optional[UploadedImageRecord],
) -> tuple[Optional[PreparedDownloadReports], Optional[str]]:
    """Generate CSV and JSON report bytes and filenames from a completed inspection.

    Returns:
        Tuple of ``(PreparedDownloadReports | None, error_message | None)``.
    """
    if not isinstance(raw_result, dict) or not raw_result.get("success", False):
        return None, "Reports can only be generated after a successful inspection."

    meta = metadata or {}
    ref_filename = meta.get("reference_filename") or (
        ref_record.filename if ref_record is not None else ""
    )
    insp_filename = meta.get("inspection_filename") or (
        insp_record.filename if insp_record is not None else ""
    )
    inspection_id = meta.get("inspection_id")
    analysis_timestamp = meta.get("timestamp")

    try:
        from modules.report_generation import (
            ReportGenerationError,
            build_report_filename,
            generate_csv_report,
            generate_json_report,
        )

        csv_text = generate_csv_report(
            detection_result=raw_result,
            reference_filename=ref_filename,
            inspection_filename=insp_filename,
            inspection_id=inspection_id,
            analysis_timestamp=analysis_timestamp,
        )
        json_text = generate_json_report(
            detection_result=raw_result,
            reference_filename=ref_filename,
            inspection_filename=insp_filename,
            inspection_id=inspection_id,
            analysis_timestamp=analysis_timestamp,
        )
        csv_filename = build_report_filename(
            "csv",
            inspection_id=inspection_id,
            analysis_timestamp=analysis_timestamp,
            inspection_filename=insp_filename,
        )
        json_filename = build_report_filename(
            "json",
            inspection_id=inspection_id,
            analysis_timestamp=analysis_timestamp,
            inspection_filename=insp_filename,
        )
        return (
            PreparedDownloadReports(
                csv_bytes=csv_text.encode("utf-8"),
                csv_filename=csv_filename,
                json_bytes=json_text.encode("utf-8"),
                json_filename=json_filename,
            ),
            None,
        )
    except ReportGenerationError as exc:
        return None, str(exc)
    except Exception as exc:  # pragma: no cover - defensive UI boundary
        return None, f"Unexpected error generating reports: {exc}"


def _render_report_download_section(
    ref_record: Optional[UploadedImageRecord],
    insp_record: Optional[UploadedImageRecord],
) -> None:
    """Render CSV and JSON download buttons inside a bordered export card."""
    _render_section_heading("report-download", "STEP 06", "Report Download")

    status = st.session_state.get("inspection_status", "idle")
    raw_result = st.session_state.get("inspection_result")
    metadata = st.session_state.get("inspection_metadata")

    with st.container(border=True):
        if status != "completed" or not isinstance(raw_result, dict) or not raw_result.get("success", False):
            col_csv, col_json = st.columns(2, gap="medium")
            with col_csv:
                st.button(
                    "Download CSV Report",
                    disabled=True,
                    use_container_width=True,
                    key="download_csv_disabled",
                )
            with col_json:
                st.button(
                    "Download JSON Report",
                    disabled=True,
                    use_container_width=True,
                    key="download_json_disabled",
                )
            st.caption("Report downloads become available only after a successful inspection.")
            return

        reports, err = prepare_download_reports(
            raw_result=raw_result,
            metadata=metadata,
            ref_record=ref_record,
            insp_record=insp_record,
        )
        if err or reports is None:
            st.error(f"Unable to prepare downloadable reports: {err or 'Unknown error.'}")
            return

        meta = metadata or {}
        st.caption(
            f"Export structured inspection report for **ID:** `{meta.get('inspection_id', 'N/A')}` "
            f"| **Timestamp (UTC):** `{meta.get('timestamp', 'N/A')}`"
        )
        col_csv, col_json = st.columns(2, gap="medium")
        with col_csv:
            st.download_button(
                label="Download CSV Report",
                data=reports.csv_bytes,
                file_name=reports.csv_filename,
                mime="text/csv",
                type="primary",
                use_container_width=True,
                key="download_csv_report",
            )
            st.caption(f"File: `{reports.csv_filename}`")

        with col_json:
            st.download_button(
                label="Download JSON Report",
                data=reports.json_bytes,
                file_name=reports.json_filename,
                mime="application/json",
                use_container_width=True,
                key="download_json_report",
            )
            st.caption(f"File: `{reports.json_filename}`")


def _stop_live_monitor() -> None:
    """Stop and clear any active live camera monitor cleanly."""
    monitor = st.session_state.get("live_monitor")
    if monitor is not None:
        try:
            monitor.stop()
        except Exception:
            pass
    st.session_state["live_monitor"] = None


def _render_live_monitor_body(monitor: Any) -> None:
    """Render live camera feed, baseline preview, KPIs, visuals, and report export."""
    state = monitor.get_state()

    if state.stream_error:
        st.error(f"Camera stream error: {state.stream_error}")

    _render_section_heading("live-feeds", "STEP 02", "Live Stream & Reference Baseline")
    col_live, col_ref = st.columns(2, gap="medium")

    with col_live:
        with st.container(border=True):
            st.markdown("#### Live Camera Feed")
            if state.latest_preview_bgr is not None:
                st.markdown(
                    f'<div class="sr-meta-row">'
                    f'<span class="sr-meta-chip"><strong>Status:</strong> {"Active" if state.is_running else "Stopped"}</span>'
                    f'<span class="sr-meta-chip"><strong>FPS:</strong> {state.fps:.1f}</span>'
                    f'<span class="sr-meta-chip"><strong>Frame:</strong> #{state.frame_index}</span>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
                live_rgb = prepare_display_image(state.latest_preview_bgr, is_bgr=True)
                if live_rgb is not None:
                    st.image(live_rgb, caption="Live Rack Camera", use_container_width=True)
            else:
                msg = (
                    "Warming up camera feed..."
                    if state.is_running
                    else "Click Start Automatic Monitoring to begin live video monitoring."
                )
                _render_empty_state(msg, icon="camera")

    with col_ref:
        with st.container(border=True):
            st.markdown("#### Reference Baseline")
            if state.reference_bgr is not None:
                rh, rw = state.reference_bgr.shape[:2]
                src_label = state.baseline_source or "Baseline"
                st.markdown(
                    f'<div class="sr-meta-row">'
                    f'<span class="sr-meta-chip"><strong>Source:</strong> {html.escape(src_label)}</span>'
                    f'<span class="sr-meta-chip"><strong>Size:</strong> {rw} &times; {rh} px</span>'
                    f'<span class="sr-meta-chip"><strong>Captured (UTC):</strong> {html.escape(state.reference_captured_utc or "N/A")}</span>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
                if state.baseline_warning:
                    st.warning(state.baseline_warning)
                ref_rgb = prepare_display_image(state.reference_bgr, is_bgr=True)
                if ref_rgb is not None:
                    st.image(ref_rgb, caption="Normal Condition Baseline", use_container_width=True)
            else:
                empty_ref_msg = (
                    "Warming up camera auto-exposure — baseline will be captured automatically in ~1–2s..."
                    if state.is_warming_up
                    else "No baseline set. Click Start Automatic Monitoring (auto-captures baseline) or upload a reference image."
                )
                _render_empty_state(empty_ref_msg, icon="baseline")

    st.markdown("")
    _render_section_heading("live-results", "STEP 03", "Automated Live Analysis")
    snap = state.latest_snapshot

    if snap is None:
        with st.container(border=True):
            if not state.is_running:
                st.info("Click **Start Automatic Monitoring** to open the camera, capture a baseline, and begin continuous inspection.")
            elif state.is_warming_up:
                st.info("Camera active — warming up auto-exposure and automatically capturing Reference Baseline...")
            elif state.reference_bgr is None:
                st.info("Camera is active — click **Re-Capture Baseline** (or upload a baseline) to begin checks.")
            else:
                st.info("Baseline set — running first automatic inspection pass...")
        return

    if snap.error or not snap.result or not snap.result.get("success", False):
        with st.container(border=True):
            st.error(f"Live Inspection ({snap.effective_status}): {snap.error or 'Unsuccessful'}")
            st.caption(f"Last check: `{snap.timestamp_utc}` | Frame #{snap.frame_index} | Latency: `{snap.latency_ms:.0f} ms`")
        return

    parsed = parse_detection_result(snap.result)
    formatted = format_anomaly_metrics(parsed)

    c1, c2, c3, c4, c5 = st.columns(5, gap="medium")
    with c1:
        with st.container(border=True):
            st.metric("Anomaly Score", formatted["anomaly_score"])
    with c2:
        with st.container(border=True):
            st.metric("SSIM Score", formatted["ssim_score"])
    with c3:
        with st.container(border=True):
            st.metric("Suspicious Regions", formatted["suspicious_regions"])
    with c4:
        with st.container(border=True):
            st.metric("Inspection Status", formatted["final_status"])
    with c5:
        with st.container(border=True):
            st.metric("Check Latency", f"{snap.latency_ms:.0f} ms")

    if snap.confirmed_alert:
        st.error(f"**CONFIRMED ALERT:** {snap.alert_message}")
    elif snap.alert_message:
        st.warning(snap.alert_message)
    else:
        st.success(f"**Status — {formatted['final_status']}:** {formatted['status_description']} (ID: `{snap.inspection_id}`)")

    if parsed.bounding_boxes:
        with st.expander(f"Localized Suspicious Regions ({len(parsed.bounding_boxes)})", expanded=False):
            st.dataframe(parsed.bounding_boxes, use_container_width=True, hide_index=True)

    r1_c1, r1_c2 = st.columns(2, gap="medium")
    with r1_c1:
        _render_visualization_card(
            "Highlighted Live Frame",
            "Live inspection frame with bounding boxes",
            parsed.highlighted_image,
            is_bgr=True,
        )
    with r1_c2:
        _render_visualization_card(
            "Live Anomaly Heatmap",
            "Combined SSIM + pixel difference heatmap",
            parsed.anomaly_heatmap,
            is_bgr=True,
        )

    r2_c1, r2_c2 = st.columns(2, gap="medium")
    with r2_c1:
        _render_visualization_card(
            "Difference Image",
            "Grayscale pixel-level absolute difference",
            parsed.difference_image,
            is_bgr=False,
        )
    with r2_c2:
        _render_visualization_card(
            "Binary Anomaly Mask",
            "Cleaned binary mask of suspicious changes",
            parsed.anomaly_mask,
            is_bgr=False,
        )

    st.markdown("")
    _render_section_heading("live-export", "STEP 04", "Live Reports & Auto-Saved Alerts")
    with st.container(border=True):
        live_meta = {
            "inspection_id": snap.inspection_id,
            "timestamp": snap.timestamp_utc,
            "reference_filename": "live_reference_baseline.png",
            "inspection_filename": f"live_frame_{snap.frame_index}.png",
        }
        reports, rep_err = prepare_download_reports(
            raw_result=snap.result,
            metadata=live_meta,
            ref_record=None,
            insp_record=None,
        )
        if rep_err or reports is None:
            st.warning(f"Report preparation unavailable: {rep_err}")
        else:
            col_csv, col_json = st.columns(2, gap="medium")
            with col_csv:
                st.download_button(
                    label="Download Live CSV Report",
                    data=reports.csv_bytes,
                    file_name=reports.csv_filename,
                    mime="text/csv",
                    type="primary",
                    use_container_width=True,
                    key="live_download_csv",
                )
            with col_json:
                st.download_button(
                    label="Download Live JSON Report",
                    data=reports.json_bytes,
                    file_name=reports.json_filename,
                    mime="application/json",
                    use_container_width=True,
                    key="live_download_json",
                )

        if state.saved_alerts_history:
            st.markdown("##### Auto-Saved Alert History (`output/`)")
            alert_rows = [
                {
                    "Inspection ID": a.inspection_id,
                    "Timestamp (UTC)": a.timestamp_utc,
                    "Status": a.status,
                    "Anomaly Score": f"{a.anomaly_score:.2f}",
                    "CSV Report": a.csv_path,
                    "JSON Report": a.json_path,
                }
                for a in state.saved_alerts_history
            ]
            st.dataframe(alert_rows, use_container_width=True, hide_index=True)


def _render_live_camera_mode() -> None:
    """Render Live Camera Monitoring controls and lag-free auto-refreshing viewport."""
    from modules.live_camera import (
        LiveCameraConfig,
        LiveCameraError,
        LiveInspectionMonitor,
        parse_camera_source,
    )

    default_baseline_path = Path("dataset") / "normal" / "live_baseline.png"

    _render_section_heading("live-controls", "STEP 01", "Automatic Camera Setup & Controls")
    monitor: Optional[LiveInspectionMonitor] = st.session_state.get("live_monitor")
    is_running = bool(monitor is not None and monitor.is_running)

    with st.container(border=True):
        c_src, c_val, c_int, c_conf = st.columns([1.3, 1.5, 1.1, 1.1], gap="medium")
        with c_src:
            src_type = st.selectbox(
                "Camera Type",
                options=["Laptop / USB Webcam", "IP / RTSP Stream URL"],
                disabled=is_running,
                key="live_src_type",
            )
        with c_val:
            if src_type == "Laptop / USB Webcam":
                raw_source = str(
                    st.selectbox(
                        "Webcam Index",
                        options=[0, 1, 2],
                        index=0,
                        disabled=is_running,
                        key="live_webcam_idx",
                    )
                )
            else:
                raw_source = st.text_input(
                    "Stream URL (RTSP / HTTP)",
                    value="rtsp://",
                    disabled=is_running,
                    key="live_rtsp_url",
                )
        with c_int:
            interval_sec = st.slider(
                "Check Interval (sec)",
                min_value=1.0,
                max_value=10.0,
                value=2.5,
                step=0.5,
                key="live_interval_sec",
            )
        with c_conf:
            confirm_frames = st.slider(
                "Confirm Frames",
                min_value=1,
                max_value=5,
                value=2,
                step=1,
                help="Consecutive anomaly checks required before triggering a confirmed alert.",
                key="live_confirm_frames",
            )

        a1, a2, a3 = st.columns(3, gap="medium")
        with a1:
            auto_capture = st.toggle(
                "Auto-Capture Baseline on Start",
                value=True,
                help="Automatically captures a warm-up-adjusted reference frame when monitoring starts.",
                key="live_auto_capture",
            )
        with a2:
            auto_save_alerts = st.toggle(
                "Auto-Save Alert Reports (output/)",
                value=True,
                help="Automatically exports CSV, JSON, and highlighted PNG when an alert is confirmed.",
                key="live_auto_save_alerts",
            )
        with a3:
            use_saved_baseline = st.toggle(
                "Load Saved Baseline if Available",
                value=False,
                disabled=is_running,
                help=f"Loads `{default_baseline_path}` on start instead of auto-capturing.",
                key="live_use_saved_baseline",
            )

        if monitor is not None:
            monitor.update_schedule_config(
                inspection_interval_sec=float(interval_sec),
                confirmation_frames=int(confirm_frames),
                auto_capture_baseline=bool(auto_capture),
                auto_save_alert_reports=bool(auto_save_alerts),
            )

        b1, b2, b3, b4 = st.columns(4, gap="medium")
        with b1:
            start_clicked = st.button(
                "Start Automatic Monitoring",
                type="primary",
                disabled=is_running,
                use_container_width=True,
                key="live_start_btn",
            )
        with b2:
            stop_clicked = st.button(
                "Stop Monitoring",
                disabled=not is_running,
                use_container_width=True,
                key="live_stop_btn",
            )
        with b3:
            capture_ref_clicked = st.button(
                "Re-Capture Baseline",
                disabled=not is_running,
                use_container_width=True,
                key="live_capture_ref_btn",
            )
        with b4:
            save_ref_clicked = st.button(
                "Save Baseline to Disk",
                disabled=(monitor is None or monitor.get_state().reference_bgr is None),
                use_container_width=True,
                key="live_save_ref_btn",
            )

        with st.expander("Optional: Upload or Clear Reference Baseline", expanded=False):
            ref_upload = st.file_uploader(
                "Upload Baseline Reference Image",
                type=["png", "jpg", "jpeg"],
                key="live_ref_uploader",
            )
            if ref_upload is not None:
                sig = (getattr(ref_upload, "file_id", None), ref_upload.name, ref_upload.size)
                if st.session_state.get("live_reference_upload_sig") != sig:
                    try:
                        rec = validate_uploaded_image(ref_upload.getvalue(), ref_upload.name)
                        pil_img = load_preview_image(rec)
                        rgb_arr = np.array(pil_img.convert("RGB"))
                        bgr_arr = rgb_arr[:, :, [2, 1, 0]].copy()
                        if monitor is None:
                            parsed_src = parse_camera_source(raw_source)
                            monitor = LiveInspectionMonitor(
                                LiveCameraConfig(
                                    source=parsed_src,
                                    inspection_interval_sec=float(interval_sec),
                                    confirmation_frames=int(confirm_frames),
                                    auto_capture_baseline=bool(auto_capture),
                                    baseline_save_path=default_baseline_path,
                                    auto_load_saved_baseline=bool(use_saved_baseline),
                                    auto_save_alert_reports=bool(auto_save_alerts),
                                )
                            )
                            st.session_state["live_monitor"] = monitor
                        monitor.set_reference_frame(bgr_arr, baseline_source="Uploaded")
                        st.session_state["live_reference_upload_sig"] = sig
                        st.success(f"Uploaded baseline `{rec.filename}` set for live comparison.")
                    except Exception as exc:
                        st.error(f"Invalid baseline image: {exc}")

            if st.button(
                "Clear Current Baseline",
                disabled=(monitor is None),
                key="live_clear_ref_btn",
            ):
                if monitor is not None:
                    monitor.clear_reference_frame()
                    st.session_state["live_reference_upload_sig"] = None
                    st.info("Reference baseline cleared.")

    if start_clicked:
        st.session_state["live_camera_error"] = None
        try:
            parsed_src = parse_camera_source(raw_source)
            existing_ref = None
            existing_src = None
            if monitor is not None:
                cur_state = monitor.get_state()
                existing_ref = cur_state.reference_bgr
                existing_src = cur_state.baseline_source
                monitor.stop()
            new_cfg = LiveCameraConfig(
                source=parsed_src,
                inspection_interval_sec=float(interval_sec),
                confirmation_frames=int(confirm_frames),
                auto_capture_baseline=bool(auto_capture),
                baseline_save_path=default_baseline_path,
                auto_load_saved_baseline=bool(use_saved_baseline),
                auto_save_alert_reports=bool(auto_save_alerts),
            )
            monitor = LiveInspectionMonitor(new_cfg)
            if existing_ref is not None and not use_saved_baseline:
                monitor.set_reference_frame(
                    existing_ref, baseline_source=existing_src or "Manual Capture"
                )
            monitor.start()
            st.session_state["live_monitor"] = monitor
            st.rerun()
        except LiveCameraError as exc:
            st.session_state["live_camera_error"] = str(exc)
        except Exception as exc:
            st.session_state["live_camera_error"] = f"Failed to start live camera: {exc}"

    if stop_clicked and monitor is not None:
        monitor.stop()
        st.rerun()

    if capture_ref_clicked and monitor is not None:
        try:
            monitor.capture_reference_from_stream(baseline_source="Manual Capture")
            st.success("Reference baseline re-captured from live camera.")
        except LiveCameraError as exc:
            st.warning(str(exc))

    if save_ref_clicked and monitor is not None:
        try:
            saved_to = monitor.save_reference_baseline(default_baseline_path)
            st.success(f"Baseline saved to `{saved_to}`.")
        except LiveCameraError as exc:
            st.warning(str(exc))

    if st.session_state.get("live_camera_error"):
        st.error(st.session_state["live_camera_error"])

    if monitor is None:
        with st.container(border=True):
            _render_empty_state(
                "Select a webcam or stream source above and click Start Automatic Monitoring — "
                "the camera will warm up, capture a baseline automatically, and monitor continuously.",
                icon="camera",
            )
        return

    if monitor.is_running:
        @st.fragment(run_every=0.35)
        def _live_viewport_fragment() -> None:
            _render_live_monitor_body(monitor)

        _live_viewport_fragment()
    else:
        _render_live_monitor_body(monitor)


def main() -> None:
    """Entry point for the ServerRack Vision AI dashboard."""
    _configure_page()
    _init_upload_session_state()

    header_slot = st.empty()

    mode = st.segmented_control(
        "Inspection Mode",
        options=["Image Upload Inspection", "Live Camera Monitoring"],
        selection_mode="single",
        required=True,
        key="dashboard_mode",
        label_visibility="collapsed",
    )

    if mode != "Live Camera Monitoring":
        _stop_live_monitor()
        ref_record, insp_record = _render_upload_section()
        st.markdown("")
        _render_preview_section(ref_record, insp_record)
        st.markdown("")
        inspection_triggered = _render_inspection_controls(ref_record, insp_record)
        if inspection_triggered:
            _execute_inspection_flow(ref_record, insp_record)

        with header_slot:
            _render_header(ref_record, insp_record, mode=mode)
        _render_sidebar(ref_record, insp_record, mode=mode)

        st.markdown("")
        _render_processing_status_section(
            ready_for_inspection=(ref_record is not None and insp_record is not None),
        )
        st.markdown("")
        _render_analysis_results_section(ref_record, insp_record)
        st.markdown("")
        _render_report_download_section(ref_record, insp_record)
    else:
        with header_slot:
            _render_header(None, None, mode=mode)
        _render_sidebar(None, None, mode=mode)
        _render_live_camera_mode()


if __name__ == "__main__":
    main()
