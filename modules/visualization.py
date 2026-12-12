"""Visual output generation module for ServerRack Vision AI (Phase 03 – Module 04).

Generates consistent, non-destructive OpenCV/NumPy visualizations for SSIM
difference heatmaps, pixel-difference maps, combined anomaly heatmaps, binary
anomaly masks, bounding-box inspection overlays, and side-by-side comparisons.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence, Tuple

import cv2
import numpy as np

from modules.image_preprocessing import (
    ImageValidationError,
    bgr_to_grayscale,
    standardize_color_format,
    validate_image_array,
)


class VisualizationError(ValueError):
    """Raised when visualization inputs are missing, malformed, or incompatible."""


@dataclass
class VisualizationBundle:
    """Collection of generated visual outputs for an inspection comparison."""

    ssim_heatmap: np.ndarray
    pixel_diff_visualization: np.ndarray
    combined_heatmap: np.ndarray
    binary_mask_visualization: np.ndarray
    highlighted_inspection: np.ndarray
    side_by_side_comparison: np.ndarray


def _to_uint8_intensity_map(map_array: Optional[np.ndarray], name: str) -> np.ndarray:
    """Convert a 2D float [0, 1] or uint8 [0, 255] difference map to 2D uint8."""
    if map_array is None or not isinstance(map_array, np.ndarray) or map_array.size == 0:
        raise VisualizationError(f"{name} is empty or None.")
    if map_array.ndim == 3:
        if map_array.shape[2] in (3, 4):
            return bgr_to_grayscale(standardize_color_format(map_array, "BGR"))
        if map_array.shape[2] == 1:
            map_array = map_array[:, :, 0]
        else:
            raise VisualizationError(
                f"{name} has unsupported channel count ({map_array.shape[2]})."
            )
    elif map_array.ndim != 2:
        raise VisualizationError(f"{name} must be 2D or 3D, got {map_array.ndim}D.")

    if np.issubdtype(map_array.dtype, np.floating):
        if not np.all(np.isfinite(map_array)):
            raise VisualizationError(f"{name} contains non-finite values (NaN or Inf).")
        arr_min = float(np.min(map_array))
        arr_max = float(np.max(map_array))
        if arr_min >= 0.0 and arr_max <= 1.0:
            return np.round(map_array * 255.0).astype(np.uint8)
        if arr_min >= 0.0 and arr_max <= 255.0:
            return np.round(map_array).astype(np.uint8)
        raise VisualizationError(
            f"{name} float values [{arr_min:.3f}, {arr_max:.3f}] must be in [0, 1] or [0, 255]."
        )

    return np.clip(map_array, 0, 255).astype(np.uint8)


def _apply_colormap(map_array: Optional[np.ndarray], name: str, colormap: int) -> np.ndarray:
    """Convert a 2D difference map into a 3-channel BGR OpenCV colormap image."""
    u8_map = _to_uint8_intensity_map(map_array, name=name)
    return cv2.applyColorMap(u8_map, colormap)


def create_ssim_heatmap(
    ssim_difference_map: np.ndarray,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """Generate a BGR color heatmap from an SSIM difference map."""
    return _apply_colormap(ssim_difference_map, name="ssim_difference_map", colormap=colormap)


def create_pixel_difference_visualization(
    pixel_difference_map: np.ndarray,
    colormap: int = cv2.COLORMAP_INFERNO,
) -> np.ndarray:
    """Generate a high-contrast BGR visualization of a pixel-level difference map."""
    return _apply_colormap(
        pixel_difference_map, name="pixel_difference_map", colormap=colormap
    )


def create_combined_anomaly_heatmap(
    combined_difference_map: np.ndarray,
    base_image: Optional[np.ndarray] = None,
    alpha: float = 0.45,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """Generate a combined anomaly heatmap, optionally blended over a base image copy."""
    if not 0.0 <= alpha <= 1.0:
        raise VisualizationError(f"alpha must be in [0.0, 1.0], got {alpha!r}.")

    heatmap = _apply_colormap(
        combined_difference_map, name="combined_difference_map", colormap=colormap
    )
    if base_image is None:
        return heatmap

    try:
        validate_image_array(base_image, min_width=1, min_height=1)
    except ImageValidationError as exc:
        raise VisualizationError(f"Invalid base_image: {exc}") from exc

    base_bgr = standardize_color_format(base_image, "BGR")
    if base_bgr.shape[:2] != heatmap.shape[:2]:
        raise VisualizationError(
            f"base_image dimensions {base_bgr.shape[1]}x{base_bgr.shape[0]} do not match "
            f"heatmap dimensions {heatmap.shape[1]}x{heatmap.shape[0]}."
        )
    return cv2.addWeighted(base_bgr, 1.0 - alpha, heatmap, alpha, 0.0)


def create_binary_mask_visualization(binary_mask: np.ndarray) -> np.ndarray:
    """Convert a 2D binary anomaly mask into a 3-channel BGR visualization copy."""
    u8_mask = _to_uint8_intensity_map(binary_mask, name="binary_mask")
    binary_u8 = np.where(u8_mask > 0, 255, 0).astype(np.uint8)
    return cv2.cvtColor(binary_u8, cv2.COLOR_GRAY2BGR)


def draw_suspicious_regions(
    inspection_image: np.ndarray,
    regions: Sequence[Any],
    box_color: Tuple[int, int, int] = (0, 0, 255),
    text_color: Tuple[int, int, int] = (255, 255, 255),
    thickness: int = 2,
    draw_contours: bool = False,
) -> np.ndarray:
    """Draw labeled bounding boxes (and optional contours) on a copy of inspection_image.

    Never mutates ``inspection_image``.
    """
    try:
        validate_image_array(inspection_image, min_width=1, min_height=1)
    except ImageValidationError as exc:
        raise VisualizationError(f"Invalid inspection_image: {exc}") from exc

    canvas = standardize_color_format(inspection_image, "BGR")
    height, width = canvas.shape[:2]

    for idx, region in enumerate(regions, start=1):
        rid = getattr(region, "region_id", idx)
        x = int(getattr(region, "x"))
        y = int(getattr(region, "y"))
        w = int(getattr(region, "width"))
        h = int(getattr(region, "height"))
        pct = float(getattr(region, "percentage_of_image_area", 0.0))

        x1 = max(0, min(width - 1, x))
        y1 = max(0, min(height - 1, y))
        x2 = max(x1 + 1, min(width - 1, x + w))
        y2 = max(y1 + 1, min(height - 1, y + h))

        if draw_contours and getattr(region, "contour", None) is not None:
            cv2.drawContours(canvas, [region.contour], -1, (0, 215, 255), 1)

        cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, thickness)

        label = f"#{rid} ({pct:.2f}%)"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.45
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, 1)
        label_y = y1 - 6 if y1 - th - 10 >= 0 else min(height - 4, y1 + th + 10)
        bg_top = max(0, label_y - th - 4)
        bg_bottom = min(height, label_y + baseline)
        bg_right = min(width, x1 + tw + 8)

        cv2.rectangle(canvas, (x1, bg_top), (bg_right, bg_bottom), box_color, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 4, max(th, label_y - 2)),
            font,
            font_scale,
            text_color,
            1,
            cv2.LINE_AA,
        )

    return canvas


def create_side_by_side_comparison(
    reference_image: np.ndarray,
    inspection_image: np.ndarray,
    left_label: str = "Reference (Normal)",
    right_label: str = "Inspection (Highlighted)",
    gap_px: int = 16,
    header_height: int = 34,
) -> np.ndarray:
    """Create a labeled side-by-side BGR comparison canvas without mutating inputs."""
    try:
        validate_image_array(reference_image, min_width=1, min_height=1)
        validate_image_array(inspection_image, min_width=1, min_height=1)
    except ImageValidationError as exc:
        raise VisualizationError(f"Invalid input image for comparison: {exc}") from exc

    ref_bgr = standardize_color_format(reference_image, "BGR")
    insp_bgr = standardize_color_format(inspection_image, "BGR")

    ref_h, ref_w = ref_bgr.shape[:2]
    insp_h, insp_w = insp_bgr.shape[:2]

    if insp_h != ref_h:
        scale = ref_h / float(insp_h)
        new_w = max(1, int(round(insp_w * scale)))
        insp_bgr = cv2.resize(
            insp_bgr,
            (new_w, ref_h),
            interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC,
        )
        insp_w = new_w

    total_w = ref_w + gap_px + insp_w
    total_h = header_height + ref_h
    canvas = np.full((total_h, total_w, 3), (28, 30, 34), dtype=np.uint8)

    canvas[header_height:, 0:ref_w] = ref_bgr
    canvas[header_height:, ref_w + gap_px : total_w] = insp_bgr

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(
        canvas, left_label, (10, 23), font, 0.6, (235, 240, 245), 1, cv2.LINE_AA
    )
    cv2.putText(
        canvas,
        right_label,
        (ref_w + gap_px + 10, 23),
        font,
        0.6,
        (235, 240, 245),
        1,
        cv2.LINE_AA,
    )
    return canvas


def generate_visual_outputs(
    reference_image: np.ndarray,
    inspection_image: np.ndarray,
    ssim_difference_map: np.ndarray,
    pixel_difference_map: np.ndarray,
    combined_difference_map: np.ndarray,
    binary_mask: np.ndarray,
    regions: Sequence[Any],
    overlay_heatmap: bool = False,
) -> VisualizationBundle:
    """Generate the full suite of Module 04 visualizations from comparison outputs."""
    ssim_hm = create_ssim_heatmap(ssim_difference_map)
    pixel_vis = create_pixel_difference_visualization(pixel_difference_map)
    combined_hm = create_combined_anomaly_heatmap(
        combined_difference_map,
        base_image=inspection_image if overlay_heatmap else None,
    )
    mask_vis = create_binary_mask_visualization(binary_mask)
    highlighted = draw_suspicious_regions(inspection_image, regions)
    side_by_side = create_side_by_side_comparison(reference_image, highlighted)

    return VisualizationBundle(
        ssim_heatmap=ssim_hm,
        pixel_diff_visualization=pixel_vis,
        combined_heatmap=combined_hm,
        binary_mask_visualization=mask_vis,
        highlighted_inspection=highlighted,
        side_by_side_comparison=side_by_side,
    )
