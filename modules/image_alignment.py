"""Feature-based image alignment and registration module for ServerRack Vision AI.

Implements ORB keypoint detection, Hamming-distance k-NN matching with Lowe's
ratio test, RANSAC homography estimation, strict geometric and coverage
safeguards, quantitative registration metrics, and controlled unaligned fallback.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from modules.image_preprocessing import (
    bgr_to_grayscale,
    resize_preserve_aspect_ratio,
    standardize_color_format,
    validate_image_array,
)


@dataclass
class AlignmentConfig:
    """Configuration and safety thresholds for ORB + RANSAC image registration."""

    n_features: int = 1500
    orb_scale_factor: float = 1.2
    orb_n_levels: int = 8
    orb_fast_threshold: int = 20
    lowe_ratio_threshold: float = 0.75
    ransac_reproj_threshold: float = 5.0
    min_keypoints: int = 20
    min_matches: int = 10
    min_inliers: int = 8
    min_inlier_ratio: float = 0.25
    min_scale: float = 0.35
    max_scale: float = 2.85
    max_aspect_distortion: float = 2.2
    max_rotation_deg: float = 30.0
    max_perspective_norm: float = 0.35
    min_area_ratio: float = 0.30
    max_area_ratio: float = 3.00
    min_canvas_coverage: float = 0.50

    def validate(self) -> None:
        """Validate alignment configuration parameters."""
        if self.n_features < 50:
            raise ValueError("n_features must be at least 50.")
        if not 0.1 <= self.lowe_ratio_threshold <= 0.99:
            raise ValueError("lowe_ratio_threshold must be in [0.1, 0.99].")
        if self.ransac_reproj_threshold <= 0.0:
            raise ValueError("ransac_reproj_threshold must be > 0.")
        if self.min_inliers < 4:
            raise ValueError("min_inliers must be at least 4 for homography estimation.")
        if not 0.0 < self.min_inlier_ratio <= 1.0:
            raise ValueError("min_inlier_ratio must be in (0.0, 1.0].")
        if not 0.0 < self.min_canvas_coverage <= 1.0:
            raise ValueError("min_canvas_coverage must be in (0.0, 1.0].")


@dataclass(frozen=True)
class AlignmentMetrics:
    """Quantitative metrics and outcome status for image registration."""

    reference_keypoints: int
    inspection_keypoints: int
    matched_features: int
    ransac_inliers: int
    inlier_ratio: float
    valid_canvas_coverage: float
    estimated_rotation_deg: Optional[float]
    alignment_status: str
    aligned_successfully: bool
    is_fallback: bool
    failure_reason: Optional[str] = None


@dataclass
class AlignmentResult:
    """Output bundle of image registration containing aligned image, matrix, and metrics."""

    aligned_bgr: np.ndarray
    aligned_gray: np.ndarray
    homography_matrix: Optional[np.ndarray]
    metrics: AlignmentMetrics
    config_used: AlignmentConfig = field(default_factory=AlignmentConfig)


def _create_fallback_image(
    inspection_bgr: np.ndarray,
    ref_width: int,
    ref_height: int,
) -> np.ndarray:
    """Create a controlled unaligned fallback matching the reference canvas size."""
    return resize_preserve_aspect_ratio(
        inspection_bgr,
        target_width=ref_width,
        target_height=ref_height,
        pad_to_target=True,
    )


def _failure_result(
    inspection_bgr: np.ndarray,
    ref_width: int,
    ref_height: int,
    ref_kp_count: int,
    insp_kp_count: int,
    matched_count: int,
    inlier_count: int,
    inlier_ratio: float,
    coverage: float,
    reason: str,
    cfg: AlignmentConfig,
    homography: Optional[np.ndarray] = None,
    rotation_deg: Optional[float] = None,
) -> AlignmentResult:
    """Build a standardized AlignmentResult when registration fails safeguards."""
    fallback_bgr = _create_fallback_image(inspection_bgr, ref_width, ref_height)
    fallback_gray = bgr_to_grayscale(fallback_bgr)
    metrics = AlignmentMetrics(
        reference_keypoints=ref_kp_count,
        inspection_keypoints=insp_kp_count,
        matched_features=matched_count,
        ransac_inliers=inlier_count,
        inlier_ratio=inlier_ratio,
        valid_canvas_coverage=coverage,
        estimated_rotation_deg=rotation_deg,
        alignment_status="UNALIGNED (Fallback)",
        aligned_successfully=False,
        is_fallback=True,
        failure_reason=reason,
    )
    return AlignmentResult(
        aligned_bgr=fallback_bgr,
        aligned_gray=fallback_gray,
        homography_matrix=homography,
        metrics=metrics,
        config_used=cfg,
    )


def _polygon_area(points: np.ndarray) -> float:
    """Compute unsigned area of a 2D polygon using the shoelace formula."""
    x = points[:, 0]
    y = points[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _is_convex_quad(points: np.ndarray) -> bool:
    """Verify that 4 ordered 2D points form a strictly convex, non-self-intersecting quad."""
    if points.shape != (4, 2):
        return False
    signs = []
    for i in range(4):
        p0 = points[i]
        p1 = points[(i + 1) % 4]
        p2 = points[(i + 2) % 4]
        cross = (p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0])
        if abs(cross) < 1e-6:
            return False
        signs.append(cross > 0)
    return all(signs) or not any(signs)


def _validate_homography_geometry(
    homography: Optional[np.ndarray],
    insp_shape: Tuple[int, int],
    ref_shape: Tuple[int, int],
    cfg: AlignmentConfig,
) -> Tuple[bool, Optional[str], float, Optional[float]]:
    """Validate homography stability, scale/shear bounds, perspective, and cropping.

    Returns:
        Tuple of ``(is_valid, failure_reason, canvas_coverage, estimated_rotation_deg)``.
    """
    if homography is None or homography.shape != (3, 3):
        return False, "RANSAC failed to produce a valid 3x3 homography matrix.", 0.0, None
    if not np.all(np.isfinite(homography)):
        return False, "Homography matrix contains non-finite values (NaN or Inf).", 0.0, None
    if abs(homography[2, 2]) < 1e-9:
        return False, "Homography matrix is degenerate (H[2,2] near zero).", 0.0, None

    h_norm = homography / homography[2, 2]

    # Analyze the upper-left 2x2 linear component (scale, rotation, shear)
    linear = h_norm[:2, :2]
    det_2x2 = float(np.linalg.det(linear))
    if det_2x2 <= 1e-4:
        return (
            False,
            f"Invalid homography: non-positive or degenerate 2x2 determinant ({det_2x2:.4f}).",
            0.0,
            None,
        )

    insp_h, insp_w = insp_shape
    ref_h, ref_w = ref_shape
    expected_scale = float(np.sqrt((ref_w * ref_h) / max(float(insp_w * insp_h), 1.0)))

    singular_values = np.linalg.svd(linear, compute_uv=False)
    s_max, s_min = float(singular_values[0]), float(singular_values[1])
    rel_s_min = s_min / expected_scale
    rel_s_max = s_max / expected_scale
    if rel_s_min < cfg.min_scale or rel_s_max > cfg.max_scale:
        return (
            False,
            f"Excessive scale change detected (relative scale [{rel_s_min:.2f}, {rel_s_max:.2f}] "
            f"outside [{cfg.min_scale:.2f}, {cfg.max_scale:.2f}]).",
            0.0,
            None,
        )

    aspect_distortion = s_max / max(s_min, 1e-9)
    if aspect_distortion > cfg.max_aspect_distortion:
        return (
            False,
            f"Excessive anisotropic shear/stretch detected (ratio {aspect_distortion:.2f} "
            f"> {cfg.max_aspect_distortion:.2f}).",
            0.0,
            None,
        )

    # Estimate in-plane rotation angle from normalized linear part
    rotation_deg = float(np.degrees(np.arctan2(linear[1, 0], linear[0, 0])))
    if abs(rotation_deg) > cfg.max_rotation_deg:
        return (
            False,
            f"Excessive rotation detected ({rotation_deg:.1f} deg exceeds "
            f"limit of +/-{cfg.max_rotation_deg:.1f} deg).",
            0.0,
            rotation_deg,
        )

    # Resolution-normalized perspective distortion check
    persp_x = abs(h_norm[2, 0]) * insp_w
    persp_y = abs(h_norm[2, 1]) * insp_h
    if persp_x > cfg.max_perspective_norm or persp_y > cfg.max_perspective_norm:
        return (
            False,
            f"Excessive perspective tilt detected (normalized projective terms "
            f"px={persp_x:.2f}, py={persp_y:.2f} > {cfg.max_perspective_norm:.2f}).",
            0.0,
            rotation_deg,
        )

    # Project inspection corners into reference coordinates
    corners = np.array(
        [[0.0, 0.0], [float(insp_w), 0.0], [float(insp_w), float(insp_h)], [0.0, float(insp_h)]],
        dtype=np.float64,
    )
    ones = np.ones((4, 1), dtype=np.float64)
    corners_h = np.hstack([corners, ones])
    projected_h = (h_norm @ corners_h.T).T

    if np.any(projected_h[:, 2] <= 1e-3):
        return (
            False,
            "Homography projects image corners across or behind the camera plane.",
            0.0,
            rotation_deg,
        )

    projected = projected_h[:, :2] / projected_h[:, 2:3]
    if not _is_convex_quad(projected):
        return (
            False,
            "Homography produces a non-convex or self-intersecting corner projection.",
            0.0,
            rotation_deg,
        )

    proj_area = _polygon_area(projected)
    ref_area = float(ref_w * ref_h)
    area_ratio = proj_area / max(ref_area, 1.0)
    if area_ratio < cfg.min_area_ratio or area_ratio > cfg.max_area_ratio:
        return (
            False,
            f"Projected region area ratio ({area_ratio:.2f}) is outside safe bounds "
            f"[{cfg.min_area_ratio:.2f}, {cfg.max_area_ratio:.2f}].",
            0.0,
            rotation_deg,
        )

    # Check valid canvas coverage (boundary & cropping safeguard)
    mask = np.full((insp_h, insp_w), 255, dtype=np.uint8)
    warped_mask = cv2.warpPerspective(
        mask,
        h_norm,
        (ref_w, ref_h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    coverage = float(np.count_nonzero(warped_mask)) / max(ref_area, 1.0)
    if coverage < cfg.min_canvas_coverage:
        return (
            False,
            f"Severe boundary cropping or misalignment: valid image coverage is "
            f"{coverage * 100.0:.1f}% (minimum required {cfg.min_canvas_coverage * 100.0:.1f}%).",
            coverage,
            rotation_deg,
        )

    return True, None, coverage, rotation_deg


def detect_and_match_orb(
    reference_gray: np.ndarray,
    inspection_gray: np.ndarray,
    cfg: AlignmentConfig,
) -> Tuple[
    Sequence[cv2.KeyPoint],
    Sequence[cv2.KeyPoint],
    list[cv2.DMatch],
]:
    """Detect ORB keypoints/descriptors and apply k-NN matching with Lowe's ratio test."""
    orb = cv2.ORB_create(
        nfeatures=cfg.n_features,
        scaleFactor=cfg.orb_scale_factor,
        nlevels=cfg.orb_n_levels,
        fastThreshold=cfg.orb_fast_threshold,
    )
    kp_ref, des_ref = orb.detectAndCompute(reference_gray, None)
    kp_insp, des_insp = orb.detectAndCompute(inspection_gray, None)

    kp_ref = kp_ref or ()
    kp_insp = kp_insp or ()

    if des_ref is None or des_insp is None or len(des_ref) < 2 or len(des_insp) < 2:
        return kp_ref, kp_insp, []

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    knn_matches = matcher.knnMatch(des_insp, des_ref, k=2)

    good_matches: list[cv2.DMatch] = []
    for pair in knn_matches:
        if len(pair) < 2:
            continue
        best, second_best = pair[0], pair[1]
        if best.distance < cfg.lowe_ratio_threshold * second_best.distance:
            good_matches.append(best)

    return kp_ref, kp_insp, good_matches


def align_inspection_image(
    reference_image: np.ndarray,
    inspection_image: np.ndarray,
    config: Optional[AlignmentConfig] = None,
) -> AlignmentResult:
    """Align an inspection image to a reference image using ORB + RANSAC homography.

    Never assumes registration succeeded merely because a homography was returned.
    Applies feature-count, RANSAC inlier, geometric stability, perspective, and
    canvas-coverage safeguards. If any safeguard fails, returns a controlled
    unaligned fallback marked with ``aligned_successfully=False`` and a clear
    ``failure_reason``.
    """
    cfg = config if config is not None else AlignmentConfig()
    cfg.validate()

    validate_image_array(reference_image, min_width=16, min_height=16)
    validate_image_array(inspection_image, min_width=16, min_height=16)

    ref_bgr = standardize_color_format(reference_image, "BGR")
    insp_bgr = standardize_color_format(inspection_image, "BGR")

    ref_gray = bgr_to_grayscale(ref_bgr)
    insp_gray = bgr_to_grayscale(insp_bgr)

    ref_h, ref_w = ref_gray.shape[:2]
    insp_h, insp_w = insp_gray.shape[:2]

    kp_ref, kp_insp, good_matches = detect_and_match_orb(ref_gray, insp_gray, cfg)
    ref_kp_count = len(kp_ref)
    insp_kp_count = len(kp_insp)
    matched_count = len(good_matches)

    if ref_kp_count < cfg.min_keypoints:
        return _failure_result(
            insp_bgr,
            ref_w,
            ref_h,
            ref_kp_count,
            insp_kp_count,
            matched_count,
            0,
            0.0,
            0.0,
            f"Insufficient visual features in reference image ({ref_kp_count} keypoints "
            f"< {cfg.min_keypoints} required).",
            cfg,
        )

    if insp_kp_count < cfg.min_keypoints:
        return _failure_result(
            insp_bgr,
            ref_w,
            ref_h,
            ref_kp_count,
            insp_kp_count,
            matched_count,
            0,
            0.0,
            0.0,
            f"Insufficient visual features in inspection image ({insp_kp_count} keypoints "
            f"< {cfg.min_keypoints} required).",
            cfg,
        )

    if matched_count < cfg.min_matches:
        return _failure_result(
            insp_bgr,
            ref_w,
            ref_h,
            ref_kp_count,
            insp_kp_count,
            matched_count,
            0,
            0.0,
            0.0,
            f"Insufficient matched features after Lowe's ratio test ({matched_count} matches "
            f"< {cfg.min_matches} required).",
            cfg,
        )

    src_pts = np.float32([kp_insp[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_ref[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    homography, inlier_mask = cv2.findHomography(
        src_pts,
        dst_pts,
        method=cv2.RANSAC,
        ransacReprojThreshold=cfg.ransac_reproj_threshold,
    )

    inlier_count = int(inlier_mask.ravel().sum()) if inlier_mask is not None else 0
    inlier_ratio = float(inlier_count) / float(matched_count) if matched_count > 0 else 0.0

    if inlier_count < cfg.min_inliers:
        return _failure_result(
            insp_bgr,
            ref_w,
            ref_h,
            ref_kp_count,
            insp_kp_count,
            matched_count,
            inlier_count,
            inlier_ratio,
            0.0,
            f"Insufficient RANSAC inliers ({inlier_count} inliers < {cfg.min_inliers} required).",
            cfg,
            homography=homography,
        )

    if inlier_ratio < cfg.min_inlier_ratio:
        return _failure_result(
            insp_bgr,
            ref_w,
            ref_h,
            ref_kp_count,
            insp_kp_count,
            matched_count,
            inlier_count,
            inlier_ratio,
            0.0,
            f"RANSAC inlier ratio too low ({inlier_ratio * 100.0:.1f}% "
            f"< {cfg.min_inlier_ratio * 100.0:.1f}% required); alignment is unreliable.",
            cfg,
            homography=homography,
        )

    is_valid, reason, coverage, rotation_deg = _validate_homography_geometry(
        homography=homography,
        insp_shape=(insp_h, insp_w),
        ref_shape=(ref_h, ref_w),
        cfg=cfg,
    )
    if not is_valid:
        return _failure_result(
            insp_bgr,
            ref_w,
            ref_h,
            ref_kp_count,
            insp_kp_count,
            matched_count,
            inlier_count,
            inlier_ratio,
            coverage,
            reason or "Homography failed geometric validation.",
            cfg,
            homography=homography,
            rotation_deg=rotation_deg,
        )

    h_norm = homography / homography[2, 2]
    aligned_bgr = cv2.warpPerspective(
        insp_bgr,
        h_norm,
        (ref_w, ref_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    aligned_gray = bgr_to_grayscale(aligned_bgr)

    metrics = AlignmentMetrics(
        reference_keypoints=ref_kp_count,
        inspection_keypoints=insp_kp_count,
        matched_features=matched_count,
        ransac_inliers=inlier_count,
        inlier_ratio=inlier_ratio,
        valid_canvas_coverage=coverage,
        estimated_rotation_deg=rotation_deg,
        alignment_status="ALIGNED",
        aligned_successfully=True,
        is_fallback=False,
        failure_reason=None,
    )

    return AlignmentResult(
        aligned_bgr=aligned_bgr,
        aligned_gray=aligned_gray,
        homography_matrix=h_norm,
        metrics=metrics,
        config_used=cfg,
    )
