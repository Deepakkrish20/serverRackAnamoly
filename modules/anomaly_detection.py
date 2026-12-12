"""Anomaly detection analysis primitives for ServerRack Vision AI.

Phase 03 – Module 01 (Structural Similarity / SSIM):
    Compares a normal-condition reference image against an aligned inspection image
    using ``skimage.metrics.structural_similarity`` to compute an overall SSIM score,
    a normalized local structural difference map, and comparison metadata.

Phase 03 – Module 02 (Pixel-Level Difference Analysis):
    Computes absolute pixel differences via ``cv2.absdiff()``, grayscale difference
    maps, Gaussian noise reduction, configurable intensity thresholding, binary
    difference masks, intensity normalization, and descriptive difference statistics.

Expected image format:
    - NumPy arrays representing 2D grayscale ``(H, W)`` or 3D BGR/BGRA
      ``(H, W, 3|4)`` images with identical height and width.
    - Integer ``uint8`` arrays in ``[0, 255]`` (standard OpenCV format from Phase 02)
      or finite floating-point arrays in ``[0.0, 1.0]`` / ``[0.0, 255.0]``.

Score & difference map ranges:
    - Overall SSIM score: ``[-1.0, 1.0]``, where ``1.0`` indicates identical
      structure and lower values indicate greater structural divergence.
    - Normalized SSIM difference map (float32): ``[0.0, 1.0]``, computed as
      ``1.0 - clip(ssim_map, 0.0, 1.0)`` where ``0.0`` means no structural difference.
    - Normalized pixel difference map (float32): ``[0.0, 1.0]``, computed as
      ``smoothed_gray_diff / 255.0``.
    - Binary difference mask (uint8): ``{0, 255}`` where ``255`` marks pixels
      exceeding the configured difference threshold.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, Optional, Sequence, Tuple, Type, Union

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from modules.image_alignment import AlignmentConfig, AlignmentResult, align_inspection_image
from modules.image_preprocessing import (
    ImageValidationError,
    PreprocessedImageResult,
    PreprocessingConfig,
    apply_gaussian_blur,
    bgr_to_grayscale,
    preprocess_from_source,
    preprocess_image,
    standardize_color_format,
    validate_image_array,
)
from modules.visualization import generate_visual_outputs


class AnomalyDetectionError(ValueError):
    """Base error for Module 01/02 comparison and validation failures."""


class SSIMComparisonError(AnomalyDetectionError):
    """Raised when SSIM inputs fail validation, dimension matching, or alignment checks."""


class PixelDifferenceError(AnomalyDetectionError):
    """Raised when pixel-level difference inputs or threshold parameters are invalid."""


class AnomalyMaskError(AnomalyDetectionError):
    """Raised when difference map combination, morphology, or contour extraction fails."""


class AnomalyScoringError(AnomalyDetectionError):
    """Raised when anomaly scoring parameters or inputs are invalid."""


STATUS_DESCRIPTIONS: dict[str, str] = {
    "NORMAL": "No significant visual anomalies detected.",
    "REVIEW REQUIRED": "Potential visual differences detected.",
    "HIGH ANOMALY": "Significant visual differences detected.",
}


@dataclass(frozen=True)
class SSIMComparisonInfo:
    """Processed comparison metadata returned alongside SSIM results."""

    image_width: int
    image_height: int
    win_size: int
    gaussian_weights: bool
    input_dtype_reference: str
    input_dtype_inspection: str
    ssim_min: float
    ssim_max: float
    difference_mean: float
    difference_max: float
    aligned_input_verified: Optional[bool] = None


@dataclass
class SSIMComparisonResult:
    """Output container for structural similarity analysis."""

    ssim_score: float
    raw_ssim_map: np.ndarray
    difference_map: np.ndarray
    difference_map_uint8: np.ndarray
    info: SSIMComparisonInfo


@dataclass(frozen=True)
class PixelDifferenceStats:
    """Descriptive intensity and mask coverage statistics for pixel difference maps."""

    image_width: int
    image_height: int
    mean_difference: float
    std_difference: float
    min_difference: int
    max_difference: int
    normalized_mean: float
    normalized_max: float
    changed_pixel_count: int
    changed_pixel_percentage: float
    threshold_used: int
    threshold_method: str
    gaussian_kernel_size: Optional[int]
    aligned_input_verified: Optional[bool] = None


@dataclass
class PixelDifferenceMapResult:
    """Intermediate output from ``calculate_pixel_difference`` before thresholding."""

    abs_diff_image: np.ndarray
    raw_gray_diff_image: np.ndarray
    gray_diff_image: np.ndarray
    normalized_diff_image: np.ndarray
    gaussian_kernel_size: Optional[int]


@dataclass
class PixelDifferenceResult:
    """Complete output bundle for pixel-level difference analysis and masking."""

    abs_diff_image: np.ndarray
    raw_gray_diff_image: np.ndarray
    gray_diff_image: np.ndarray
    normalized_diff_image: np.ndarray
    binary_mask: np.ndarray
    stats: PixelDifferenceStats


@dataclass(frozen=True)
class SuspiciousRegion:
    """Geometry of a localized suspicious visual region (not a confirmed failure)."""

    region_id: int
    x: int
    y: int
    width: int
    height: int
    contour_area: float
    percentage_of_image_area: float
    contour: np.ndarray


@dataclass
class AnomalyLocalizationConfig:
    """Configurable parameters for Module 03 difference fusion, cleanup, and filtering."""

    ssim_win_size: int = 7
    pixel_gaussian_kernel: Optional[int] = 3
    ssim_weight: float = 0.6
    pixel_weight: float = 0.4
    mask_threshold: int = 55
    threshold_method: Literal["binary", "otsu"] = "binary"
    morph_kernel_size: int = 3
    opening_iterations: int = 1
    closing_iterations: int = 2
    erosion_iterations: int = 0
    dilation_iterations: int = 1
    min_contour_area: float = 120.0

    def validate(self) -> None:
        """Validate Module 03 configuration parameters."""
        if self.ssim_weight < 0.0 or self.pixel_weight < 0.0:
            raise AnomalyMaskError("ssim_weight and pixel_weight must be non-negative.")
        if self.ssim_weight + self.pixel_weight <= 0.0:
            raise AnomalyMaskError("At least one of ssim_weight or pixel_weight must be > 0.")
        if (
            not isinstance(self.morph_kernel_size, int)
            or self.morph_kernel_size < 3
            or self.morph_kernel_size % 2 == 0
        ):
            raise AnomalyMaskError(
                f"morph_kernel_size must be an odd integer >= 3, got {self.morph_kernel_size!r}."
            )
        for name, val in (
            ("opening_iterations", self.opening_iterations),
            ("closing_iterations", self.closing_iterations),
            ("erosion_iterations", self.erosion_iterations),
            ("dilation_iterations", self.dilation_iterations),
        ):
            if not isinstance(val, int) or isinstance(val, bool) or val < 0:
                raise AnomalyMaskError(f"{name} must be a non-negative integer, got {val!r}.")
        if self.min_contour_area < 0.0:
            raise AnomalyMaskError("min_contour_area must be >= 0.0.")


@dataclass
class CombinedDifferenceResult:
    """Combined normalized difference representation from SSIM and pixel maps."""

    combined_map: np.ndarray
    combined_map_uint8: np.ndarray
    ssim_weight_normalized: float
    pixel_weight_normalized: float


@dataclass
class AnomalyMaskResult:
    """Thresholded and morphologically cleaned binary anomaly mask."""

    raw_binary_mask: np.ndarray
    anomaly_mask: np.ndarray
    effective_threshold: int
    threshold_method: str


@dataclass
class AnomalyLocalizationResult:
    """End-to-end Module 03 output containing masks and localized suspicious regions."""

    ssim_result: SSIMComparisonResult
    pixel_diff_result: PixelDifferenceResult
    combined_map: np.ndarray
    combined_map_uint8: np.ndarray
    raw_binary_mask: np.ndarray
    anomaly_mask: np.ndarray
    effective_threshold: int
    all_regions: list[SuspiciousRegion]
    suspicious_regions: list[SuspiciousRegion]
    image_width: int
    image_height: int
    total_suspicious_area: float
    total_suspicious_area_percentage: float


@dataclass
class AnomalyScoringConfig:
    """Configurable weights, scaling bounds, and status thresholds for anomaly scoring.

    Note:
        The resulting score (0..100) measures visual difference severity and must
        NOT be interpreted as a probability of equipment failure.
    """

    ssim_weight: float = 0.30
    pixel_weight: float = 0.20
    area_weight: float = 0.30
    local_structural_weight: float = 0.20
    pixel_intensity_scale: float = 0.25
    area_saturation_percentage: float = 20.0
    review_threshold: float = 10.0
    high_anomaly_threshold: float = 35.0

    def validate(self) -> None:
        """Validate scoring weights, scaling factors, and category thresholds."""
        weights = (
            self.ssim_weight,
            self.pixel_weight,
            self.area_weight,
            self.local_structural_weight,
        )
        if any(w < 0.0 for w in weights):
            raise AnomalyScoringError("All scoring weights must be non-negative.")
        if sum(weights) <= 0.0:
            raise AnomalyScoringError("At least one scoring weight must be > 0.")
        if self.pixel_intensity_scale <= 0.0:
            raise AnomalyScoringError("pixel_intensity_scale must be > 0.")
        if self.area_saturation_percentage <= 0.0:
            raise AnomalyScoringError("area_saturation_percentage must be > 0.")
        if not (0.0 < self.review_threshold < self.high_anomaly_threshold <= 100.0):
            raise AnomalyScoringError(
                "Thresholds must satisfy 0 < review_threshold < high_anomaly_threshold <= 100."
            )


@dataclass(frozen=True)
class AnomalyScoreBreakdown:
    """Transparent component breakdown behind the normalized 0..100 anomaly score."""

    ssim_dissimilarity_component: float
    pixel_intensity_component: float
    anomalous_area_component: float
    local_structural_component: float
    weighted_score: float


@dataclass
class AnomalyInspectionResult:
    """Complete structured output from Modules 01–04 for downstream reporting and UI."""

    status: str
    status_description: str
    anomaly_score: float
    similarity_score: float
    anomaly_area_percentage: float
    anomaly_count: int
    bounding_boxes: list[dict[str, float | int]]
    suspicious_regions: list[SuspiciousRegion]
    heatmap: np.ndarray
    ssim_heatmap: np.ndarray
    pixel_difference_visualization: np.ndarray
    binary_mask: np.ndarray
    binary_mask_visualization: np.ndarray
    highlighted_inspection_image: np.ndarray
    side_by_side_comparison: np.ndarray
    score_breakdown: AnomalyScoreBreakdown
    warnings: list[str]
    errors: list[str]


@dataclass
class AnomalyDetectionConfig:
    """Unified configuration for the end-to-end Phase 02 + Phase 03 detection pipeline."""

    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    alignment: AlignmentConfig = field(default_factory=AlignmentConfig)
    localization: AnomalyLocalizationConfig = field(
        default_factory=AnomalyLocalizationConfig
    )
    scoring: AnomalyScoringConfig = field(default_factory=AnomalyScoringConfig)
    allow_unaligned_fallback: bool = False
    overlay_heatmap: bool = False

    def validate(self) -> None:
        """Validate all sub-stage pipeline configurations."""
        self.preprocessing.validate()
        self.alignment.validate()
        self.localization.validate()
        self.scoring.validate()

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> "AnomalyDetectionConfig":
        """Build an ``AnomalyDetectionConfig`` from a flat or nested dictionary."""
        if not isinstance(raw, dict):
            raise AnomalyDetectionError(
                f"config must be AnomalyDetectionConfig, dict, or None; got {type(raw).__name__}."
            )
        prep = raw.get("preprocessing")
        align = raw.get("alignment")
        loc = raw.get("localization")
        score = raw.get("scoring")
        return cls(
            preprocessing=(
                prep
                if isinstance(prep, PreprocessingConfig)
                else PreprocessingConfig(**(prep or {}))
            ),
            alignment=(
                align
                if isinstance(align, AlignmentConfig)
                else AlignmentConfig(**(align or {}))
            ),
            localization=(
                loc
                if isinstance(loc, AnomalyLocalizationConfig)
                else AnomalyLocalizationConfig(**(loc or {}))
            ),
            scoring=(
                score
                if isinstance(score, AnomalyScoringConfig)
                else AnomalyScoringConfig(**(score or {}))
            ),
            allow_unaligned_fallback=bool(raw.get("allow_unaligned_fallback", False)),
            overlay_heatmap=bool(raw.get("overlay_heatmap", False)),
        )


def _validate_and_normalize_uint8(
    image: Optional[np.ndarray],
    role_name: str,
    min_dim: int,
    error_cls: Type[AnomalyDetectionError],
) -> Tuple[np.ndarray, str]:
    """Validate array structure, dtype, and finite numeric bounds, returning uint8."""
    try:
        validate_image_array(image, min_width=min_dim, min_height=min_dim)
    except ImageValidationError as exc:
        raise error_cls(f"Invalid {role_name} image: {exc}") from exc

    assert image is not None  # guaranteed by validate_image_array
    original_dtype = str(image.dtype)

    if np.issubdtype(image.dtype, np.bool_) or np.issubdtype(image.dtype, np.complexfloating):
        raise error_cls(
            f"Unsupported dtype '{original_dtype}' for {role_name} image; expected uint8 or float."
        )

    if np.issubdtype(image.dtype, np.floating):
        if not np.all(np.isfinite(image)):
            raise error_cls(
                f"{role_name.capitalize()} image contains non-finite values (NaN or Inf)."
            )
        img_min = float(np.min(image))
        img_max = float(np.max(image))
        if img_min < 0.0 or img_max > 255.0:
            raise error_cls(
                f"Floating-point {role_name} image values [{img_min:.3f}, {img_max:.3f}] "
                f"must lie within [0.0, 1.0] or [0.0, 255.0]."
            )
        if img_max <= 1.0:
            return np.round(image * 255.0).astype(np.uint8), original_dtype
        return np.round(image).astype(np.uint8), original_dtype

    if image.dtype != np.uint8:
        if not np.issubdtype(image.dtype, np.integer):
            raise error_cls(f"Unsupported dtype '{original_dtype}' for {role_name} image.")
        img_min = int(np.min(image))
        img_max = int(np.max(image))
        if img_min < 0 or img_max > 255:
            raise error_cls(
                f"Integer {role_name} image values [{img_min}, {img_max}] exceed 8-bit range [0, 255]."
            )
        return image.astype(np.uint8), original_dtype

    return image, original_dtype


def _validate_image_pair(
    reference_image: Optional[np.ndarray],
    inspection_image: Optional[np.ndarray],
    min_dim: int,
    as_grayscale: bool,
    error_cls: Type[AnomalyDetectionError],
) -> Tuple[np.ndarray, np.ndarray, str, str]:
    """Validate two images, ensure identical spatial shape, and standardize format."""
    ref_u8, ref_dtype = _validate_and_normalize_uint8(
        reference_image, role_name="reference", min_dim=min_dim, error_cls=error_cls
    )
    insp_u8, insp_dtype = _validate_and_normalize_uint8(
        inspection_image, role_name="inspection", min_dim=min_dim, error_cls=error_cls
    )

    if as_grayscale:
        ref_out = bgr_to_grayscale(ref_u8)
        insp_out = bgr_to_grayscale(insp_u8)
    else:
        ref_out = standardize_color_format(ref_u8, "BGR")
        insp_out = standardize_color_format(insp_u8, "BGR")

    if ref_out.shape[:2] != insp_out.shape[:2]:
        ref_h, ref_w = ref_out.shape[:2]
        insp_h, insp_w = insp_out.shape[:2]
        raise error_cls(
            f"Image dimension mismatch: reference is {ref_w}x{ref_h}, "
            f"inspection is {insp_w}x{insp_h}. Align or resize images to identical dimensions first."
        )

    return ref_out, insp_out, ref_dtype, insp_dtype


def generate_ssim_difference_map(
    reference_image: np.ndarray,
    inspection_image: np.ndarray,
    win_size: int = 7,
    gaussian_weights: bool = False,
    aligned_input_verified: Optional[bool] = None,
) -> SSIMComparisonResult:
    """Compute overall SSIM score and a normalized local structural difference map.

    Args:
        reference_image: Normal-condition reference image (2D gray or 3/4-channel BGR/BGRA).
        inspection_image: Inspection image with identical spatial dimensions to ``reference_image``.
        win_size: Odd side length of the sliding SSIM window (must be <= min(height, width)).
        gaussian_weights: If True, weight each window with a Gaussian kernel instead of uniform.
        aligned_input_verified: Optional flag propagated from Phase 02 alignment validation.

    Returns:
        ``SSIMComparisonResult`` containing the overall SSIM score in ``[-1.0, 1.0]``,
        raw SSIM map, normalized float32 difference map in ``[0.0, 1.0]``, uint8
        difference map in ``[0, 255]``, and ``SSIMComparisonInfo`` metadata.
    """
    if not isinstance(win_size, int) or win_size < 3 or win_size % 2 == 0:
        raise SSIMComparisonError(f"win_size must be an odd integer >= 3, got {win_size!r}.")

    ref_gray, insp_gray, ref_dtype, insp_dtype = _validate_image_pair(
        reference_image,
        inspection_image,
        min_dim=win_size,
        as_grayscale=True,
        error_cls=SSIMComparisonError,
    )

    score, ssim_map = structural_similarity(
        ref_gray,
        insp_gray,
        win_size=win_size,
        gaussian_weights=gaussian_weights,
        data_range=255,
        full=True,
    )

    raw_ssim_f32 = ssim_map.astype(np.float32, copy=False)
    diff_float = (1.0 - np.clip(raw_ssim_f32, 0.0, 1.0)).astype(np.float32)
    diff_uint8 = np.round(diff_float * 255.0).astype(np.uint8)

    height, width = ref_gray.shape
    info = SSIMComparisonInfo(
        image_width=int(width),
        image_height=int(height),
        win_size=int(win_size),
        gaussian_weights=bool(gaussian_weights),
        input_dtype_reference=ref_dtype,
        input_dtype_inspection=insp_dtype,
        ssim_min=float(np.min(raw_ssim_f32)),
        ssim_max=float(np.max(raw_ssim_f32)),
        difference_mean=float(np.mean(diff_float)),
        difference_max=float(np.max(diff_float)),
        aligned_input_verified=aligned_input_verified,
    )

    return SSIMComparisonResult(
        ssim_score=float(score),
        raw_ssim_map=raw_ssim_f32,
        difference_map=diff_float,
        difference_map_uint8=diff_uint8,
        info=info,
    )


def calculate_ssim(
    reference_image: np.ndarray,
    inspection_image: np.ndarray,
    win_size: int = 7,
    gaussian_weights: bool = False,
) -> float:
    """Calculate the overall Structural Similarity Index (SSIM) in ``[-1.0, 1.0]``.

    Args:
        reference_image: Normal-condition reference image (grayscale or BGR/BGRA).
        inspection_image: Inspection image with identical height and width.
        win_size: Odd sliding-window size (default ``7``).
        gaussian_weights: Whether to apply Gaussian spatial weighting in SSIM.

    Returns:
        Scalar SSIM score where ``1.0`` represents identical structural content.
    """
    result = generate_ssim_difference_map(
        reference_image=reference_image,
        inspection_image=inspection_image,
        win_size=win_size,
        gaussian_weights=gaussian_weights,
    )
    return result.ssim_score


def _verify_phase2_inputs(
    reference_result: PreprocessedImageResult,
    alignment_result: AlignmentResult,
    allow_unaligned_fallback: bool,
    error_cls: Type[AnomalyDetectionError],
    operation_label: str,
) -> bool:
    """Validate Phase 02 bundle types and alignment status before comparison."""
    if not isinstance(reference_result, PreprocessedImageResult):
        raise error_cls(
            "reference_result must be a PreprocessedImageResult from Phase 02."
        )
    if not isinstance(alignment_result, AlignmentResult):
        raise error_cls(
            "alignment_result must be an AlignmentResult from Phase 02."
        )

    is_aligned = bool(alignment_result.metrics.aligned_successfully)
    if not is_aligned and not allow_unaligned_fallback:
        reason = alignment_result.metrics.failure_reason or "Alignment was unsuccessful."
        raise error_cls(
            f"Cannot perform {operation_label} on unaligned fallback image: {reason}"
        )
    return is_aligned


def compare_phase2_outputs(
    reference_result: PreprocessedImageResult,
    alignment_result: AlignmentResult,
    win_size: int = 7,
    gaussian_weights: bool = False,
    allow_unaligned_fallback: bool = False,
) -> SSIMComparisonResult:
    """Run SSIM structural comparison directly on Phase 02 preprocessing and alignment outputs."""
    is_aligned = _verify_phase2_inputs(
        reference_result,
        alignment_result,
        allow_unaligned_fallback=allow_unaligned_fallback,
        error_cls=SSIMComparisonError,
        operation_label="SSIM comparison",
    )

    return generate_ssim_difference_map(
        reference_image=reference_result.processed_gray,
        inspection_image=alignment_result.aligned_gray,
        win_size=win_size,
        gaussian_weights=gaussian_weights,
        aligned_input_verified=is_aligned,
    )


def calculate_pixel_difference(
    reference_image: np.ndarray,
    inspection_image: np.ndarray,
    gaussian_kernel_size: Optional[int] = 3,
) -> PixelDifferenceMapResult:
    """Compute absolute BGR difference, grayscale difference, and normalized map.

    Uses ``cv2.absdiff`` in 3-channel BGR space first so color-only differences
    (such as LED indicator color changes) are preserved before grayscale reduction,
    then optionally applies Phase 02 Gaussian smoothing to suppress sensor noise.

    Args:
        reference_image: Normal-condition reference image (grayscale or BGR/BGRA).
        inspection_image: Inspection image with identical height and width.
        gaussian_kernel_size: Odd kernel size ``>= 3`` for Gaussian smoothing of the
            grayscale difference map, or ``None`` to skip smoothing.

    Returns:
        ``PixelDifferenceMapResult`` containing absolute BGR difference, raw and
        smoothed grayscale difference maps (``uint8``), and normalized float32 map
        in ``[0.0, 1.0]``.
    """
    if gaussian_kernel_size is not None:
        if (
            not isinstance(gaussian_kernel_size, int)
            or gaussian_kernel_size < 3
            or gaussian_kernel_size % 2 == 0
        ):
            raise PixelDifferenceError(
                f"gaussian_kernel_size must be an odd integer >= 3 or None, got {gaussian_kernel_size!r}."
            )

    ref_bgr, insp_bgr, _, _ = _validate_image_pair(
        reference_image,
        inspection_image,
        min_dim=16,
        as_grayscale=False,
        error_cls=PixelDifferenceError,
    )

    abs_diff_bgr = cv2.absdiff(ref_bgr, insp_bgr)
    raw_gray_diff = bgr_to_grayscale(abs_diff_bgr)

    if gaussian_kernel_size is not None:
        smoothed_gray_diff = apply_gaussian_blur(
            raw_gray_diff, kernel_size=gaussian_kernel_size
        )
    else:
        smoothed_gray_diff = raw_gray_diff.copy()

    normalized_diff = (smoothed_gray_diff.astype(np.float32) / 255.0).astype(np.float32)

    return PixelDifferenceMapResult(
        abs_diff_image=abs_diff_bgr,
        raw_gray_diff_image=raw_gray_diff,
        gray_diff_image=smoothed_gray_diff,
        normalized_diff_image=normalized_diff,
        gaussian_kernel_size=gaussian_kernel_size,
    )


def apply_difference_threshold(
    difference_image: np.ndarray,
    threshold: int = 25,
    method: Literal["binary", "otsu"] = "binary",
    max_value: int = 255,
) -> Tuple[np.ndarray, int]:
    """Convert a grayscale difference map into a binary difference mask ``{0, 255}``.

    Thresholding limitations:
        - ``"binary"`` uses a fixed intensity cutoff in ``[0, 255]``; small
          thresholds (< 15) are sensitive to lighting drift and sensor noise, while
          large thresholds (> 60) may miss subtle changes.
        - ``"otsu"`` automatically selects a threshold separating foreground from
          background, which can over-segment low-level noise if no major physical
          difference is present (guarded here when the map is completely uniform).

    Args:
        difference_image: 2D grayscale ``uint8`` difference map (or BGR convertible to gray).
        threshold: Cutoff intensity in ``[0, 255]`` used when ``method="binary"``.
        method: Thresholding strategy (``"binary"`` or ``"otsu"``).
        max_value: Foreground pixel value in ``[1, 255]`` (default ``255``).

    Returns:
        Tuple of ``(binary_mask, effective_threshold)``.
    """
    if method not in ("binary", "otsu"):
        raise PixelDifferenceError(
            f"Unsupported threshold method {method!r}; expected 'binary' or 'otsu'."
        )
    if not isinstance(threshold, int) or isinstance(threshold, bool) or not 0 <= threshold <= 255:
        raise PixelDifferenceError(
            f"threshold must be an integer in [0, 255], got {threshold!r}."
        )
    if not isinstance(max_value, int) or isinstance(max_value, bool) or not 1 <= max_value <= 255:
        raise PixelDifferenceError(
            f"max_value must be an integer in [1, 255], got {max_value!r}."
        )

    diff_u8, _ = _validate_and_normalize_uint8(
        difference_image, role_name="difference", min_dim=1, error_cls=PixelDifferenceError
    )
    gray_diff = bgr_to_grayscale(diff_u8)

    if method == "otsu":
        if int(np.max(gray_diff)) == int(np.min(gray_diff)):
            return np.zeros_like(gray_diff, dtype=np.uint8), int(np.max(gray_diff))
        otsu_thresh, mask = cv2.threshold(
            gray_diff, 0, max_value, cv2.THRESH_BINARY | cv2.THRESH_OTSU
        )
        return mask, int(round(otsu_thresh))

    _, mask = cv2.threshold(gray_diff, threshold, max_value, cv2.THRESH_BINARY)
    return mask, int(threshold)


def generate_difference_mask(
    reference_image: np.ndarray,
    inspection_image: np.ndarray,
    threshold: int = 25,
    method: Literal["binary", "otsu"] = "binary",
    gaussian_kernel_size: Optional[int] = 3,
    aligned_input_verified: Optional[bool] = None,
) -> PixelDifferenceResult:
    """Compute pixel-level differences, binary mask, and descriptive intensity statistics.

    Args:
        reference_image: Normal-condition reference image (grayscale or BGR/BGRA).
        inspection_image: Inspection image with identical height and width.
        threshold: Intensity cutoff in ``[0, 255]`` for ``method="binary"``.
        method: Thresholding strategy (``"binary"`` or ``"otsu"``).
        gaussian_kernel_size: Odd kernel size ``>= 3`` for noise smoothing, or ``None``.
        aligned_input_verified: Optional Phase 02 alignment verification status.

    Returns:
        ``PixelDifferenceResult`` containing absolute BGR difference, raw/smoothed
        grayscale difference images, normalized float32 map, binary mask, and
        ``PixelDifferenceStats``.
    """
    diff_maps = calculate_pixel_difference(
        reference_image=reference_image,
        inspection_image=inspection_image,
        gaussian_kernel_size=gaussian_kernel_size,
    )
    binary_mask, effective_thresh = apply_difference_threshold(
        difference_image=diff_maps.gray_diff_image,
        threshold=threshold,
        method=method,
    )

    gray = diff_maps.gray_diff_image
    height, width = gray.shape
    total_pixels = max(height * width, 1)
    changed_pixels = int(np.count_nonzero(binary_mask))

    stats = PixelDifferenceStats(
        image_width=int(width),
        image_height=int(height),
        mean_difference=float(np.mean(gray)),
        std_difference=float(np.std(gray)),
        min_difference=int(np.min(gray)),
        max_difference=int(np.max(gray)),
        normalized_mean=float(np.mean(diff_maps.normalized_diff_image)),
        normalized_max=float(np.max(diff_maps.normalized_diff_image)),
        changed_pixel_count=changed_pixels,
        changed_pixel_percentage=(changed_pixels / float(total_pixels)) * 100.0,
        threshold_used=effective_thresh,
        threshold_method=method,
        gaussian_kernel_size=gaussian_kernel_size,
        aligned_input_verified=aligned_input_verified,
    )

    return PixelDifferenceResult(
        abs_diff_image=diff_maps.abs_diff_image,
        raw_gray_diff_image=diff_maps.raw_gray_diff_image,
        gray_diff_image=diff_maps.gray_diff_image,
        normalized_diff_image=diff_maps.normalized_diff_image,
        binary_mask=binary_mask,
        stats=stats,
    )


def generate_difference_mask_from_phase2(
    reference_result: PreprocessedImageResult,
    alignment_result: AlignmentResult,
    threshold: int = 25,
    method: Literal["binary", "otsu"] = "binary",
    gaussian_kernel_size: Optional[int] = 3,
    allow_unaligned_fallback: bool = False,
) -> PixelDifferenceResult:
    """Run pixel-level difference analysis directly on Phase 02 BGR outputs.

    Uses ``reference_result.processed_bgr`` and ``alignment_result.aligned_bgr`` so
    color-channel differences are preserved alongside structural intensity changes.
    """
    is_aligned = _verify_phase2_inputs(
        reference_result,
        alignment_result,
        allow_unaligned_fallback=allow_unaligned_fallback,
        error_cls=PixelDifferenceError,
        operation_label="pixel difference analysis",
    )

    return generate_difference_mask(
        reference_image=reference_result.processed_bgr,
        inspection_image=alignment_result.aligned_bgr,
        threshold=threshold,
        method=method,
        gaussian_kernel_size=gaussian_kernel_size,
        aligned_input_verified=is_aligned,
    )


def _normalize_2d_difference_map(
    diff_map: Optional[np.ndarray],
    name: str,
) -> np.ndarray:
    """Validate a 2D difference map and return a float32 array normalized to [0.0, 1.0]."""
    if diff_map is None or not isinstance(diff_map, np.ndarray) or diff_map.size == 0:
        raise AnomalyMaskError(f"{name} map is empty or None.")
    if diff_map.ndim != 2:
        raise AnomalyMaskError(f"{name} map must be 2D, got {diff_map.ndim}D.")
    if not np.issubdtype(diff_map.dtype, np.number) or np.issubdtype(diff_map.dtype, np.bool_):
        raise AnomalyMaskError(f"Unsupported dtype '{diff_map.dtype}' for {name} map.")

    arr = diff_map.astype(np.float32, copy=False)
    if not np.all(np.isfinite(arr)):
        raise AnomalyMaskError(f"{name} map contains non-finite values (NaN or Inf).")

    arr_min = float(np.min(arr))
    arr_max = float(np.max(arr))
    if np.issubdtype(diff_map.dtype, np.floating) and arr_min >= 0.0 and arr_max <= 1.0:
        return arr.copy()
    if arr_min >= 0.0 and arr_max <= 255.0:
        return (arr / 255.0).astype(np.float32)

    raise AnomalyMaskError(
        f"{name} map values [{arr_min:.3f}, {arr_max:.3f}] must be in [0.0, 1.0] or [0, 255]."
    )


def combine_difference_maps(
    ssim_difference_map: np.ndarray,
    pixel_difference_map: np.ndarray,
    ssim_weight: float = 0.6,
    pixel_weight: float = 0.4,
) -> CombinedDifferenceResult:
    """Combine normalized SSIM and pixel-level difference maps with configurable weights.

    Inputs may be float32 maps in ``[0.0, 1.0]`` or uint8 maps in ``[0, 255]``.
    Weights are normalized automatically so identical images remain ``0.0`` and the
    combined map stays bounded in ``[0.0, 1.0]`` (and ``[0, 255]`` uint8).
    """
    if ssim_weight < 0.0 or pixel_weight < 0.0:
        raise AnomalyMaskError("ssim_weight and pixel_weight must be non-negative.")
    weight_sum = float(ssim_weight + pixel_weight)
    if weight_sum <= 0.0:
        raise AnomalyMaskError("At least one of ssim_weight or pixel_weight must be > 0.")

    ssim_norm = _normalize_2d_difference_map(ssim_difference_map, "SSIM difference")
    pixel_norm = _normalize_2d_difference_map(pixel_difference_map, "pixel difference")

    if ssim_norm.shape != pixel_norm.shape:
        sh, sw = ssim_norm.shape
        ph, pw = pixel_norm.shape
        raise AnomalyMaskError(
            f"Difference map shape mismatch: SSIM is {sw}x{sh}, pixel map is {pw}x{ph}."
        )

    w_ssim = float(ssim_weight) / weight_sum
    w_pixel = float(pixel_weight) / weight_sum
    combined = np.clip(w_ssim * ssim_norm + w_pixel * pixel_norm, 0.0, 1.0).astype(np.float32)
    combined_u8 = np.round(combined * 255.0).astype(np.uint8)

    return CombinedDifferenceResult(
        combined_map=combined,
        combined_map_uint8=combined_u8,
        ssim_weight_normalized=w_ssim,
        pixel_weight_normalized=w_pixel,
    )


def generate_anomaly_mask(
    combined_map: np.ndarray,
    threshold: int = 40,
    method: Literal["binary", "otsu"] = "binary",
    morph_kernel_size: int = 3,
    opening_iterations: int = 1,
    closing_iterations: int = 2,
    erosion_iterations: int = 0,
    dilation_iterations: int = 1,
) -> AnomalyMaskResult:
    """Threshold a combined difference map and clean it using morphological operations.

    Applies configurable opening (noise removal), optional erosion, closing (hole
    filling), and optional dilation to preserve meaningful changed regions while
    suppressing isolated noise speckles.
    """
    if (
        not isinstance(morph_kernel_size, int)
        or isinstance(morph_kernel_size, bool)
        or morph_kernel_size < 3
        or morph_kernel_size % 2 == 0
    ):
        raise AnomalyMaskError(
            f"morph_kernel_size must be an odd integer >= 3, got {morph_kernel_size!r}."
        )
    for name, val in (
        ("opening_iterations", opening_iterations),
        ("closing_iterations", closing_iterations),
        ("erosion_iterations", erosion_iterations),
        ("dilation_iterations", dilation_iterations),
    ):
        if not isinstance(val, int) or isinstance(val, bool) or val < 0:
            raise AnomalyMaskError(f"{name} must be a non-negative integer, got {val!r}.")

    norm_map = _normalize_2d_difference_map(combined_map, "combined anomaly")
    map_u8 = np.round(norm_map * 255.0).astype(np.uint8)

    try:
        raw_mask, effective_thresh = apply_difference_threshold(
            difference_image=map_u8,
            threshold=threshold,
            method=method,
        )
    except PixelDifferenceError as exc:
        raise AnomalyMaskError(str(exc)) from exc

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (morph_kernel_size, morph_kernel_size)
    )
    cleaned = raw_mask.copy()

    if opening_iterations > 0:
        cleaned = cv2.morphologyEx(
            cleaned, cv2.MORPH_OPEN, kernel, iterations=opening_iterations
        )
    if erosion_iterations > 0:
        cleaned = cv2.erode(cleaned, kernel, iterations=erosion_iterations)
    if closing_iterations > 0:
        cleaned = cv2.morphologyEx(
            cleaned, cv2.MORPH_CLOSE, kernel, iterations=closing_iterations
        )
    if dilation_iterations > 0:
        cleaned = cv2.dilate(cleaned, kernel, iterations=dilation_iterations)

    return AnomalyMaskResult(
        raw_binary_mask=raw_mask,
        anomaly_mask=cleaned,
        effective_threshold=effective_thresh,
        threshold_method=method,
    )


def detect_anomaly_contours(binary_mask: np.ndarray) -> list[SuspiciousRegion]:
    """Detect external contours in a binary anomaly mask and compute region geometry.

    Each detected region represents a localized visual change candidate and must not
    be interpreted directly as a confirmed hardware failure.
    """
    mask_u8, _ = _validate_and_normalize_uint8(
        binary_mask, role_name="binary mask", min_dim=1, error_cls=AnomalyMaskError
    )
    if mask_u8.ndim != 2:
        raise AnomalyMaskError(
            f"binary_mask must be a 2D single-channel image, got shape {mask_u8.shape}."
        )

    height, width = mask_u8.shape
    image_area = float(max(height * width, 1))
    binary_u8 = np.where(mask_u8 > 0, 255, 0).astype(np.uint8)

    contours, _ = cv2.findContours(
        binary_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    regions: list[SuspiciousRegion] = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = float(cv2.contourArea(contour))
        pct_area = (area / image_area) * 100.0
        regions.append(
            SuspiciousRegion(
                region_id=0,
                x=int(x),
                y=int(y),
                width=int(w),
                height=int(h),
                contour_area=area,
                percentage_of_image_area=pct_area,
                contour=contour,
            )
        )

    regions.sort(key=lambda r: r.contour_area, reverse=True)
    return [replace(r, region_id=idx + 1) for idx, r in enumerate(regions)]


def filter_anomaly_regions(
    regions: Sequence[SuspiciousRegion],
    min_area: float = 100.0,
) -> list[SuspiciousRegion]:
    """Filter candidate suspicious regions by minimum contour area and re-index IDs."""
    if min_area < 0.0:
        raise AnomalyMaskError(f"min_area must be >= 0.0, got {min_area!r}.")

    kept = [
        r
        for r in regions
        if r.contour_area >= min_area and r.width > 0 and r.height > 0
    ]
    kept.sort(key=lambda r: r.contour_area, reverse=True)
    return [replace(r, region_id=idx + 1) for idx, r in enumerate(kept)]


def detect_suspicious_regions(
    reference_image: np.ndarray,
    inspection_image: np.ndarray,
    config: Optional[AnomalyLocalizationConfig] = None,
    aligned_input_verified: Optional[bool] = None,
) -> AnomalyLocalizationResult:
    """Run Module 01 (SSIM) + Module 02 (pixel diff) + Module 03 mask and contour localization."""
    cfg = config if config is not None else AnomalyLocalizationConfig()
    cfg.validate()

    ssim_res = generate_ssim_difference_map(
        reference_image=reference_image,
        inspection_image=inspection_image,
        win_size=cfg.ssim_win_size,
        aligned_input_verified=aligned_input_verified,
    )
    pixel_res = generate_difference_mask(
        reference_image=reference_image,
        inspection_image=inspection_image,
        threshold=cfg.mask_threshold,
        method=cfg.threshold_method,
        gaussian_kernel_size=cfg.pixel_gaussian_kernel,
        aligned_input_verified=aligned_input_verified,
    )

    combined_res = combine_difference_maps(
        ssim_difference_map=ssim_res.difference_map,
        pixel_difference_map=pixel_res.normalized_diff_image,
        ssim_weight=cfg.ssim_weight,
        pixel_weight=cfg.pixel_weight,
    )
    mask_res = generate_anomaly_mask(
        combined_map=combined_res.combined_map,
        threshold=cfg.mask_threshold,
        method=cfg.threshold_method,
        morph_kernel_size=cfg.morph_kernel_size,
        opening_iterations=cfg.opening_iterations,
        closing_iterations=cfg.closing_iterations,
        erosion_iterations=cfg.erosion_iterations,
        dilation_iterations=cfg.dilation_iterations,
    )

    all_regions = detect_anomaly_contours(mask_res.anomaly_mask)
    filtered_regions = filter_anomaly_regions(all_regions, min_area=cfg.min_contour_area)

    height, width = mask_res.anomaly_mask.shape
    image_area = float(max(height * width, 1))
    total_area = float(sum(r.contour_area for r in filtered_regions))

    return AnomalyLocalizationResult(
        ssim_result=ssim_res,
        pixel_diff_result=pixel_res,
        combined_map=combined_res.combined_map,
        combined_map_uint8=combined_res.combined_map_uint8,
        raw_binary_mask=mask_res.raw_binary_mask,
        anomaly_mask=mask_res.anomaly_mask,
        effective_threshold=mask_res.effective_threshold,
        all_regions=all_regions,
        suspicious_regions=filtered_regions,
        image_width=int(width),
        image_height=int(height),
        total_suspicious_area=total_area,
        total_suspicious_area_percentage=(total_area / image_area) * 100.0,
    )


def detect_suspicious_regions_from_phase2(
    reference_result: PreprocessedImageResult,
    alignment_result: AlignmentResult,
    config: Optional[AnomalyLocalizationConfig] = None,
    allow_unaligned_fallback: bool = False,
) -> AnomalyLocalizationResult:
    """Run Module 03 localization directly on Phase 02 BGR outputs."""
    is_aligned = _verify_phase2_inputs(
        reference_result,
        alignment_result,
        allow_unaligned_fallback=allow_unaligned_fallback,
        error_cls=AnomalyMaskError,
        operation_label="suspicious region localization",
    )

    return detect_suspicious_regions(
        reference_image=reference_result.processed_bgr,
        inspection_image=alignment_result.aligned_bgr,
        config=config,
        aligned_input_verified=is_aligned,
    )


def _classify_anomaly_status(score: float, cfg: AnomalyScoringConfig) -> Tuple[str, str]:
    """Map a 0..100 visual anomaly score to a configured status category."""
    if score >= cfg.high_anomaly_threshold:
        status = "HIGH ANOMALY"
    elif score >= cfg.review_threshold:
        status = "REVIEW REQUIRED"
    else:
        status = "NORMAL"
    return status, STATUS_DESCRIPTIONS[status]


def calculate_anomaly_score(
    localization_result: AnomalyLocalizationResult,
    config: Optional[AnomalyScoringConfig] = None,
) -> Tuple[float, str, str, AnomalyScoreBreakdown]:
    """Compute an explainable 0..100 visual anomaly score from Module 01–03 outputs.

    Formula:
        Each normalized signal in ``[0.0, 1.0]`` is combined using normalized weights:
        - ``S_ssim = 1.0 - clip(ssim_score, 0.0, 1.0)``
        - ``S_pixel = clip(pixel_normalized_mean / pixel_intensity_scale, 0.0, 1.0)``
        - ``S_area = clip(total_suspicious_area_percentage / area_saturation_percentage, 0.0, 1.0)``
        - ``S_local = mean(ssim_diff[anomaly_mask > 0])`` when filtered regions exist, else ``0.0``
        ``score = 100.0 * (w_ssim*S_ssim + w_pixel*S_pixel + w_area*S_area + w_local*S_local)``
    """
    if not isinstance(localization_result, AnomalyLocalizationResult):
        raise AnomalyScoringError(
            "localization_result must be an AnomalyLocalizationResult from Module 03."
        )

    cfg = config if config is not None else AnomalyScoringConfig()
    cfg.validate()

    s_ssim = float(
        np.clip(1.0 - np.clip(localization_result.ssim_result.ssim_score, 0.0, 1.0), 0.0, 1.0)
    )
    s_pixel = float(
        np.clip(
            localization_result.pixel_diff_result.stats.normalized_mean
            / cfg.pixel_intensity_scale,
            0.0,
            1.0,
        )
    )
    s_area = float(
        np.clip(
            localization_result.total_suspicious_area_percentage
            / cfg.area_saturation_percentage,
            0.0,
            1.0,
        )
    )

    mask_bool = localization_result.anomaly_mask > 0
    if localization_result.suspicious_regions and np.any(mask_bool):
        s_local = float(
            np.clip(
                np.mean(localization_result.ssim_result.difference_map[mask_bool]),
                0.0,
                1.0,
            )
        )
    else:
        s_local = 0.0

    w_total = float(
        cfg.ssim_weight + cfg.pixel_weight + cfg.area_weight + cfg.local_structural_weight
    )
    weighted = (
        (cfg.ssim_weight / w_total) * s_ssim
        + (cfg.pixel_weight / w_total) * s_pixel
        + (cfg.area_weight / w_total) * s_area
        + (cfg.local_structural_weight / w_total) * s_local
    )
    score = float(np.clip(weighted * 100.0, 0.0, 100.0))

    status, description = _classify_anomaly_status(score, cfg)
    breakdown = AnomalyScoreBreakdown(
        ssim_dissimilarity_component=s_ssim,
        pixel_intensity_component=s_pixel,
        anomalous_area_component=s_area,
        local_structural_component=s_local,
        weighted_score=score,
    )
    return score, status, description, breakdown


def _serialize_bounding_boxes(
    regions: Sequence[SuspiciousRegion],
) -> list[dict[str, float | int]]:
    """Convert SuspiciousRegion objects into JSON-friendly dictionaries."""
    return [
        {
            "region_id": r.region_id,
            "x": r.x,
            "y": r.y,
            "width": r.width,
            "height": r.height,
            "contour_area": round(r.contour_area, 2),
            "percentage_of_image_area": round(r.percentage_of_image_area, 4),
        }
        for r in regions
    ]


def evaluate_anomaly_inspection(
    reference_image: np.ndarray,
    inspection_image: np.ndarray,
    localization_config: Optional[AnomalyLocalizationConfig] = None,
    scoring_config: Optional[AnomalyScoringConfig] = None,
    aligned_input_verified: Optional[bool] = None,
    overlay_heatmap: bool = False,
) -> AnomalyInspectionResult:
    """Execute Modules 01–04 to score visual differences and generate visual outputs."""
    loc_res = detect_suspicious_regions(
        reference_image=reference_image,
        inspection_image=inspection_image,
        config=localization_config,
        aligned_input_verified=aligned_input_verified,
    )
    score, status, description, breakdown = calculate_anomaly_score(
        loc_res, config=scoring_config
    )

    visuals = generate_visual_outputs(
        reference_image=reference_image,
        inspection_image=inspection_image,
        ssim_difference_map=loc_res.ssim_result.difference_map,
        pixel_difference_map=loc_res.pixel_diff_result.gray_diff_image,
        combined_difference_map=loc_res.combined_map,
        binary_mask=loc_res.anomaly_mask,
        regions=loc_res.suspicious_regions,
        overlay_heatmap=overlay_heatmap,
    )

    warnings: list[str] = []
    if aligned_input_verified is False:
        warnings.append(
            "Inspection image was evaluated using an unaligned fallback; spatial differences may reflect camera misalignment."
        )

    return AnomalyInspectionResult(
        status=status,
        status_description=description,
        anomaly_score=score,
        similarity_score=loc_res.ssim_result.ssim_score,
        anomaly_area_percentage=loc_res.total_suspicious_area_percentage,
        anomaly_count=len(loc_res.suspicious_regions),
        bounding_boxes=_serialize_bounding_boxes(loc_res.suspicious_regions),
        suspicious_regions=loc_res.suspicious_regions,
        heatmap=visuals.combined_heatmap,
        ssim_heatmap=visuals.ssim_heatmap,
        pixel_difference_visualization=visuals.pixel_diff_visualization,
        binary_mask=loc_res.anomaly_mask,
        binary_mask_visualization=visuals.binary_mask_visualization,
        highlighted_inspection_image=visuals.highlighted_inspection,
        side_by_side_comparison=visuals.side_by_side_comparison,
        score_breakdown=breakdown,
        warnings=warnings,
        errors=[],
    )


def evaluate_anomaly_inspection_from_phase2(
    reference_result: PreprocessedImageResult,
    alignment_result: AlignmentResult,
    localization_config: Optional[AnomalyLocalizationConfig] = None,
    scoring_config: Optional[AnomalyScoringConfig] = None,
    allow_unaligned_fallback: bool = False,
    overlay_heatmap: bool = False,
) -> AnomalyInspectionResult:
    """Execute Modules 01–04 directly on Phase 02 preprocessing and alignment outputs."""
    is_aligned = _verify_phase2_inputs(
        reference_result,
        alignment_result,
        allow_unaligned_fallback=allow_unaligned_fallback,
        error_cls=AnomalyScoringError,
        operation_label="anomaly scoring and visualization",
    )

    return evaluate_anomaly_inspection(
        reference_image=reference_result.processed_bgr,
        inspection_image=alignment_result.aligned_bgr,
        localization_config=localization_config,
        scoring_config=scoring_config,
        aligned_input_verified=is_aligned,
        overlay_heatmap=overlay_heatmap,
    )


def _empty_detection_contract(
    error_message: str,
    warnings: Optional[list[str]] = None,
    preprocessing_metrics: Optional[dict[str, Any]] = None,
    alignment_metrics: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Return a consistent failure dictionary conforming to the Module 05 contract."""
    return {
        "success": False,
        "status": None,
        "status_description": None,
        "anomaly_score": 0.0,
        "similarity_score": 0.0,
        "anomaly_area_percentage": 0.0,
        "anomaly_count": 0,
        "bounding_boxes": [],
        "difference_image": None,
        "ssim_heatmap": None,
        "anomaly_heatmap": None,
        "anomaly_mask": None,
        "highlighted_image": None,
        "side_by_side_comparison": None,
        "score_breakdown": None,
        "preprocessing_metrics": preprocessing_metrics,
        "alignment_metrics": alignment_metrics,
        "warnings": list(warnings or []),
        "error": error_message,
    }


def _preprocess_any_source(
    source: Union[str, Path, bytes, np.ndarray],
    prep_cfg: PreprocessingConfig,
) -> PreprocessedImageResult:
    """Route file paths, raw image bytes, or NumPy arrays through Phase 02 preprocessing."""
    if isinstance(source, np.ndarray):
        return preprocess_image(source, config=prep_cfg)
    if isinstance(source, (str, Path, bytes, bytearray)):
        return preprocess_from_source(source, config=prep_cfg)
    raise ImageValidationError(
        f"Unsupported image input type '{type(source).__name__}'. "
        "Expected file path, bytes, or numpy.ndarray."
    )


def detect_anomalies(
    reference_image: Union[str, Path, bytes, np.ndarray],
    inspection_image: Union[str, Path, bytes, np.ndarray],
    config: Optional[Union[AnomalyDetectionConfig, dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Run the complete Phase 02 + Phase 03 anomaly detection pipeline.

    Pipeline steps:
        1. Validate inputs and configurations.
        2. Preprocess reference and inspection images (Phase 02).
        3. Align inspection image to reference frame via ORB + RANSAC (Phase 02).
        4. Compute SSIM similarity and local difference map (Module 01).
        5. Compute BGR/grayscale pixel-level differences (Module 02).
        6. Combine difference maps, clean noise, and localize contours (Module 03).
        7. Compute explainable 0..100 visual anomaly score and status (Module 04).
        8. Generate heatmaps, binary mask, and bounding-box highlights (Module 04).
        9. Return a structured, Streamlit-independent result dictionary.

    Args:
        reference_image: File path, encoded JPG/PNG bytes, or NumPy array (2D/3D/4D).
        inspection_image: File path, encoded JPG/PNG bytes, or NumPy array (2D/3D/4D).
        config: Optional ``AnomalyDetectionConfig`` or configuration dictionary.

    Returns:
        Dictionary matching the Module 05 output contract.
    """
    warnings: list[str] = []

    try:
        if config is None:
            cfg = AnomalyDetectionConfig()
        elif isinstance(config, AnomalyDetectionConfig):
            cfg = config
        elif isinstance(config, dict):
            cfg = AnomalyDetectionConfig.from_mapping(config)
        else:
            raise AnomalyDetectionError(
                f"Invalid config type: {type(config).__name__}."
            )
        cfg.validate()
    except (AnomalyDetectionError, ValueError, TypeError) as exc:
        return _empty_detection_contract(f"Configuration error: {exc}")

    try:
        ref_prep = _preprocess_any_source(reference_image, cfg.preprocessing)
        insp_prep = _preprocess_any_source(inspection_image, cfg.preprocessing)
    except (ImageValidationError, ValueError) as exc:
        return _empty_detection_contract(f"Input validation failed: {exc}")

    prep_metrics_dict = {
        "reference": {
            "original_size": (
                ref_prep.metrics.original_width,
                ref_prep.metrics.original_height,
            ),
            "processed_size": (
                ref_prep.metrics.processed_width,
                ref_prep.metrics.processed_height,
            ),
            "original_brightness": round(ref_prep.metrics.original_brightness, 2),
            "processed_brightness": round(ref_prep.metrics.processed_brightness, 2),
        },
        "inspection": {
            "original_size": (
                insp_prep.metrics.original_width,
                insp_prep.metrics.original_height,
            ),
            "processed_size": (
                insp_prep.metrics.processed_width,
                insp_prep.metrics.processed_height,
            ),
            "original_brightness": round(insp_prep.metrics.original_brightness, 2),
            "processed_brightness": round(insp_prep.metrics.processed_brightness, 2),
        },
    }

    try:
        align_res = align_inspection_image(
            ref_prep.processed_bgr, insp_prep.processed_bgr, config=cfg.alignment
        )
    except (ImageValidationError, ValueError) as exc:
        return _empty_detection_contract(
            f"Alignment execution failed: {exc}",
            preprocessing_metrics=prep_metrics_dict,
        )

    am = align_res.metrics
    align_metrics_dict = {
        "aligned_successfully": am.aligned_successfully,
        "alignment_status": am.alignment_status,
        "reference_keypoints": am.reference_keypoints,
        "inspection_keypoints": am.inspection_keypoints,
        "matched_features": am.matched_features,
        "ransac_inliers": am.ransac_inliers,
        "inlier_ratio": round(am.inlier_ratio, 4),
        "valid_canvas_coverage": round(am.valid_canvas_coverage, 4),
        "estimated_rotation_deg": (
            round(am.estimated_rotation_deg, 2)
            if am.estimated_rotation_deg is not None
            else None
        ),
        "failure_reason": am.failure_reason,
    }

    if not am.aligned_successfully and not cfg.allow_unaligned_fallback:
        reason = am.failure_reason or "Registration failed safety checks."
        return _empty_detection_contract(
            error_message=f"Image alignment failed: {reason}",
            warnings=[
                "Inspection aborted because alignment could not be verified. "
                "Set allow_unaligned_fallback=True to inspect unaligned imagery."
            ],
            preprocessing_metrics=prep_metrics_dict,
            alignment_metrics=align_metrics_dict,
        )

    try:
        loc_res = detect_suspicious_regions_from_phase2(
            reference_result=ref_prep,
            alignment_result=align_res,
            config=cfg.localization,
            allow_unaligned_fallback=cfg.allow_unaligned_fallback,
        )
        score, status, status_desc, breakdown = calculate_anomaly_score(
            loc_res, config=cfg.scoring
        )
        visuals = generate_visual_outputs(
            reference_image=ref_prep.processed_bgr,
            inspection_image=align_res.aligned_bgr,
            ssim_difference_map=loc_res.ssim_result.difference_map,
            pixel_difference_map=loc_res.pixel_diff_result.gray_diff_image,
            combined_difference_map=loc_res.combined_map,
            binary_mask=loc_res.anomaly_mask,
            regions=loc_res.suspicious_regions,
            overlay_heatmap=cfg.overlay_heatmap,
        )
    except AnomalyDetectionError as exc:
        return _empty_detection_contract(
            error_message=f"Anomaly analysis failed: {exc}",
            warnings=warnings,
            preprocessing_metrics=prep_metrics_dict,
            alignment_metrics=align_metrics_dict,
        )

    if not am.aligned_successfully:
        warnings.append(
            f"Unaligned fallback used ({am.failure_reason or 'alignment failed'}); "
            "detected differences may include camera misalignment."
        )

    return {
        "success": True,
        "status": status,
        "status_description": status_desc,
        "anomaly_score": round(score, 4),
        "similarity_score": round(loc_res.ssim_result.ssim_score, 6),
        "anomaly_area_percentage": round(loc_res.total_suspicious_area_percentage, 4),
        "anomaly_count": len(loc_res.suspicious_regions),
        "bounding_boxes": _serialize_bounding_boxes(loc_res.suspicious_regions),
        "difference_image": loc_res.pixel_diff_result.gray_diff_image,
        "ssim_heatmap": visuals.ssim_heatmap,
        "anomaly_heatmap": visuals.combined_heatmap,
        "anomaly_mask": loc_res.anomaly_mask,
        "highlighted_image": visuals.highlighted_inspection,
        "side_by_side_comparison": visuals.side_by_side_comparison,
        "score_breakdown": {
            "ssim_dissimilarity": round(breakdown.ssim_dissimilarity_component, 4),
            "pixel_intensity": round(breakdown.pixel_intensity_component, 4),
            "anomalous_area": round(breakdown.anomalous_area_component, 4),
            "local_structural": round(breakdown.local_structural_component, 4),
            "weighted_score": round(breakdown.weighted_score, 4),
        },
        "preprocessing_metrics": prep_metrics_dict,
        "alignment_metrics": align_metrics_dict,
        "warnings": warnings,
        "error": None,
    }
