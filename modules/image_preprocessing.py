"""Image validation, standardization, and preprocessing module for ServerRack Vision AI.

Provides reusable, independently testable functions for loading JPG/JPEG/PNG images,
validating dimensions and readability, preserving aspect ratios during resizing,
reducing noise with configurable filters, normalizing brightness/contrast (including
LAB-space CLAHE), and exposing original vs. processed image metrics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional, Tuple, Union

import cv2
import numpy as np

SUPPORTED_EXTENSIONS: Tuple[str, ...] = (".jpg", ".jpeg", ".png")

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_JPEG_SIGNATURE = b"\xff\xd8\xff"


class ImageValidationError(ValueError):
    """Raised when an image fails format, readability, or dimension validation."""


@dataclass
class PreprocessingConfig:
    """Configuration parameters for image validation and preprocessing."""

    min_width: int = 64
    min_height: int = 64
    target_max_width: int = 1280
    target_max_height: int = 960
    allow_upscale: bool = False
    pad_to_target: bool = False
    noise_filter: Literal["none", "gaussian", "median", "both"] = "gaussian"
    gaussian_kernel_size: int = 3
    gaussian_sigma: float = 0.0
    median_kernel_size: int = 3
    apply_contrast_norm: bool = False
    contrast_norm_strength: float = 0.5
    use_clahe: bool = True
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: Tuple[int, int] = (8, 8)

    def validate(self) -> None:
        """Validate preprocessing configuration bounds."""
        if self.min_width < 1 or self.min_height < 1:
            raise ValueError("min_width and min_height must be positive integers.")
        if self.target_max_width < self.min_width or self.target_max_height < self.min_height:
            raise ValueError(
                "target_max_width and target_max_height must be >= min_width and min_height."
            )
        if self.noise_filter not in ("none", "gaussian", "median", "both"):
            raise ValueError(f"Unsupported noise_filter: {self.noise_filter!r}")
        _validate_odd_kernel(self.gaussian_kernel_size, "gaussian_kernel_size")
        _validate_odd_kernel(self.median_kernel_size, "median_kernel_size")
        if not 0.0 <= self.contrast_norm_strength <= 1.0:
            raise ValueError("contrast_norm_strength must be between 0.0 and 1.0.")
        if self.clahe_clip_limit <= 0.0:
            raise ValueError("clahe_clip_limit must be greater than 0.")
        gx, gy = self.clahe_tile_grid_size
        if gx < 1 or gy < 1:
            raise ValueError("clahe_tile_grid_size dimensions must be >= 1.")


@dataclass(frozen=True)
class PreprocessingMetrics:
    """Quantitative quality and geometry metrics captured during preprocessing."""

    original_width: int
    original_height: int
    original_channels: int
    processed_width: int
    processed_height: int
    original_brightness: float
    processed_brightness: float
    original_contrast_std: float
    processed_contrast_std: float
    aspect_ratio_original: float
    aspect_ratio_processed: float


@dataclass
class PreprocessedImageResult:
    """Container holding original, processed BGR, grayscale images, and metrics."""

    original_bgr: np.ndarray
    processed_bgr: np.ndarray
    processed_gray: np.ndarray
    metrics: PreprocessingMetrics
    config_used: PreprocessingConfig = field(default_factory=PreprocessingConfig)


def _validate_odd_kernel(kernel_size: int, name: str) -> None:
    """Ensure filter kernel sizes are odd integers >= 3."""
    if not isinstance(kernel_size, int) or kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError(f"{name} must be an odd integer >= 3, got {kernel_size!r}.")


def validate_file_extension(filename: Union[str, Path]) -> str:
    """Validate that a filename or path has a supported image extension."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ImageValidationError(
            f"Unsupported image format '{ext or 'unknown'}'. "
            f"Supported formats are: {', '.join(SUPPORTED_EXTENSIONS)}."
        )
    return ext


def _has_supported_signature(raw_bytes: bytes) -> bool:
    """Check whether raw bytes start with a JPEG or PNG magic header."""
    return raw_bytes.startswith(_JPEG_SIGNATURE) or raw_bytes.startswith(_PNG_SIGNATURE)


def validate_image_array(
    image: Optional[np.ndarray],
    min_width: int = 64,
    min_height: int = 64,
) -> Tuple[int, int, int]:
    """Validate an image NumPy array for emptiness, dimensions, and channel count.

    Returns:
        Tuple of ``(height, width, channels)``.
    """
    if image is None:
        raise ImageValidationError("Image data is empty (None).")
    if not isinstance(image, np.ndarray):
        raise ImageValidationError(
            f"Expected numpy.ndarray for image data, got {type(image).__name__}."
        )
    if image.size == 0:
        raise ImageValidationError("Image array is empty (zero elements).")
    if image.ndim not in (2, 3):
        raise ImageValidationError(
            f"Invalid image array dimensions: expected 2D or 3D array, got {image.ndim}D."
        )

    height, width = image.shape[:2]
    channels = 1 if image.ndim == 2 else image.shape[2]

    if channels not in (1, 3, 4):
        raise ImageValidationError(
            f"Unsupported channel count ({channels}). Expected 1 (grayscale), 3 (BGR), or 4 (BGRA)."
        )
    if height < min_height or width < min_width:
        raise ImageValidationError(
            f"Image dimensions ({width}x{height}) are below the minimum required "
            f"dimensions ({min_width}x{min_height})."
        )
    return int(height), int(width), int(channels)


def load_image_from_bytes(
    raw_bytes: bytes,
    filename: Optional[str] = None,
    min_width: int = 64,
    min_height: int = 64,
) -> np.ndarray:
    """Decode and validate an image from raw bytes (JPG, JPEG, or PNG)."""
    if filename is not None:
        validate_file_extension(filename)

    if not raw_bytes:
        raise ImageValidationError("Image file is empty (0 bytes).")

    if not _has_supported_signature(raw_bytes):
        raise ImageValidationError(
            "Invalid or unsupported image content. Only valid JPG, JPEG, and PNG files are supported."
        )

    buffer = np.frombuffer(raw_bytes, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ImageValidationError(
            "Failed to decode image bytes. The file may be corrupted or incomplete."
        )

    validate_image_array(image, min_width=min_width, min_height=min_height)
    return image


def load_image_from_path(
    file_path: Union[str, Path],
    min_width: int = 64,
    min_height: int = 64,
) -> np.ndarray:
    """Load and validate an image from a local file path using OpenCV."""
    path = Path(file_path)
    if not path.exists():
        raise ImageValidationError(f"Image file not found: '{path}'.")
    if not path.is_file():
        raise ImageValidationError(f"Path is not a file: '{path}'.")

    validate_file_extension(path)

    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise ImageValidationError(f"Unable to read image file '{path}': {exc}") from exc

    return load_image_from_bytes(
        raw_bytes,
        filename=path.name,
        min_width=min_width,
        min_height=min_height,
    )


def standardize_color_format(
    image: np.ndarray,
    target_format: Literal["BGR", "RGB"] = "BGR",
) -> np.ndarray:
    """Convert grayscale, BGR, or BGRA images into a consistent 3-channel color format.

    Always returns a fresh copy so the input array is never mutated in place.
    """
    validate_image_array(image, min_width=1, min_height=1)

    if image.dtype != np.uint8:
        image_u8 = np.clip(image, 0, 255).astype(np.uint8)
    else:
        image_u8 = image

    if image_u8.ndim == 2:
        bgr = cv2.cvtColor(image_u8, cv2.COLOR_GRAY2BGR)
    elif image_u8.shape[2] == 1:
        bgr = cv2.cvtColor(image_u8[:, :, 0], cv2.COLOR_GRAY2BGR)
    elif image_u8.shape[2] == 4:
        bgr = cv2.cvtColor(image_u8, cv2.COLOR_BGRA2BGR)
    else:
        bgr = image_u8.copy()

    if target_format == "RGB":
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if target_format == "BGR":
        return bgr
    raise ValueError(f"Unsupported target_format: {target_format!r}")


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """Convert a 3-channel BGR image to RGB for display or Pillow compatibility."""
    return cv2.cvtColor(standardize_color_format(image, "BGR"), cv2.COLOR_BGR2RGB)


def bgr_to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert an image into a single-channel 8-bit grayscale array."""
    if image.ndim == 2:
        return image.astype(np.uint8, copy=True)
    if image.ndim == 3 and image.shape[2] == 1:
        return image[:, :, 0].astype(np.uint8, copy=True)
    bgr = standardize_color_format(image, "BGR")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def resize_preserve_aspect_ratio(
    image: np.ndarray,
    target_width: int,
    target_height: int,
    pad_to_target: bool = False,
    pad_color: Tuple[int, int, int] = (0, 0, 0),
    allow_upscale: bool = True,
) -> np.ndarray:
    """Resize an image to fit within target dimensions while preserving aspect ratio.

    Uses ``cv2.INTER_AREA`` when downscaling to suppress aliasing on dense rack textures
    and ``cv2.INTER_CUBIC`` when upscaling. When ``allow_upscale`` is False, images
    already fitting inside ``(target_width, target_height)`` retain their size unless
    ``pad_to_target`` is True.
    """
    if target_width < 1 or target_height < 1:
        raise ValueError("target_width and target_height must be positive integers.")

    h, w = image.shape[:2]
    scale = min(target_width / float(w), target_height / float(h))
    if not allow_upscale and scale > 1.0:
        scale = 1.0
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    if new_w == w and new_h == h:
        resized = image.copy()
    else:
        interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        resized = cv2.resize(image, (new_w, new_h), interpolation=interpolation)

    if not pad_to_target:
        return resized

    if resized.ndim == 2:
        canvas = np.zeros((target_height, target_width), dtype=resized.dtype)
        y_off = (target_height - new_h) // 2
        x_off = (target_width - new_w) // 2
        canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized
        return canvas

    canvas = np.full(
        (target_height, target_width, resized.shape[2]),
        pad_color[: resized.shape[2]],
        dtype=resized.dtype,
    )
    y_off = (target_height - new_h) // 2
    x_off = (target_width - new_w) // 2
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized
    return canvas


def apply_gaussian_blur(
    image: np.ndarray,
    kernel_size: int = 3,
    sigma_x: float = 0.0,
) -> np.ndarray:
    """Apply Gaussian smoothing with an odd positive kernel size."""
    _validate_odd_kernel(kernel_size, "kernel_size")
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), sigmaX=sigma_x)


def apply_median_blur(
    image: np.ndarray,
    kernel_size: int = 3,
) -> np.ndarray:
    """Apply Median filtering to suppress salt-and-pepper sensor noise."""
    _validate_odd_kernel(kernel_size, "kernel_size")
    return cv2.medianBlur(image, kernel_size)


def calculate_brightness_stats(image: np.ndarray) -> dict[str, float]:
    """Compute grayscale luminance statistics (mean, std, min, max)."""
    gray = bgr_to_grayscale(image)
    return {
        "mean": float(np.mean(gray)),
        "std": float(np.std(gray)),
        "min": float(np.min(gray)),
        "max": float(np.max(gray)),
    }


def apply_contrast_normalization(
    image: np.ndarray,
    strength: float = 0.5,
    low_percentile: float = 1.0,
    high_percentile: float = 99.0,
) -> np.ndarray:
    """Apply controlled percentile contrast normalization on image luminance.

    Operates on the L channel in LAB space for color images so color balance is preserved,
    blending the stretched luminance with the original according to ``strength`` (0..1).
    """
    if not 0.0 <= strength <= 1.0:
        raise ValueError("strength must be between 0.0 and 1.0.")
    if strength == 0.0:
        return image.copy()

    def _stretch_channel(channel: np.ndarray) -> np.ndarray:
        lo = float(np.percentile(channel, low_percentile))
        hi = float(np.percentile(channel, high_percentile))
        if hi - lo < 1e-3:
            return channel.copy()
        scaled = np.clip((channel.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0.0, 255.0)
        blended = (1.0 - strength) * channel.astype(np.float32) + strength * scaled
        return np.clip(blended, 0, 255).astype(np.uint8)

    if image.ndim == 2:
        return _stretch_channel(image)

    bgr = standardize_color_format(image, "BGR")
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    l_norm = _stretch_channel(l_chan)
    merged = cv2.merge((l_norm, a_chan, b_chan))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def apply_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply CLAHE local contrast enhancement on luminance without distorting hue."""
    if clip_limit <= 0.0:
        raise ValueError("clip_limit must be greater than 0.")
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)

    if image.ndim == 2:
        return clahe.apply(image)

    bgr = standardize_color_format(image, "BGR")
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    l_enhanced = clahe.apply(l_chan)
    merged = cv2.merge((l_enhanced, a_chan, b_chan))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def preprocess_image(
    image: np.ndarray,
    config: Optional[PreprocessingConfig] = None,
) -> PreprocessedImageResult:
    """Run validation, color standardization, resizing, denoising, and contrast processing.

    Does not mutate the input image. Returns original and processed arrays with metrics.
    """
    cfg = config if config is not None else PreprocessingConfig()
    cfg.validate()

    orig_h, orig_w, orig_c = validate_image_array(
        image, min_width=cfg.min_width, min_height=cfg.min_height
    )
    original_bgr = standardize_color_format(image, "BGR")
    orig_stats = calculate_brightness_stats(original_bgr)

    # Step 1: Aspect-ratio-preserving resize
    working = resize_preserve_aspect_ratio(
        original_bgr,
        target_width=cfg.target_max_width,
        target_height=cfg.target_max_height,
        pad_to_target=cfg.pad_to_target,
        allow_upscale=cfg.allow_upscale,
    )

    # Step 2: Configurable noise reduction
    if cfg.noise_filter in ("gaussian", "both"):
        working = apply_gaussian_blur(
            working, kernel_size=cfg.gaussian_kernel_size, sigma_x=cfg.gaussian_sigma
        )
    if cfg.noise_filter in ("median", "both"):
        working = apply_median_blur(working, kernel_size=cfg.median_kernel_size)

    # Step 3: Controlled brightness/contrast normalization
    if cfg.apply_contrast_norm:
        working = apply_contrast_normalization(working, strength=cfg.contrast_norm_strength)

    if cfg.use_clahe:
        working = apply_clahe(
            working,
            clip_limit=cfg.clahe_clip_limit,
            tile_grid_size=cfg.clahe_tile_grid_size,
        )

    processed_gray = bgr_to_grayscale(working)
    proc_h, proc_w = working.shape[:2]
    proc_stats = calculate_brightness_stats(working)

    metrics = PreprocessingMetrics(
        original_width=orig_w,
        original_height=orig_h,
        original_channels=orig_c,
        processed_width=proc_w,
        processed_height=proc_h,
        original_brightness=orig_stats["mean"],
        processed_brightness=proc_stats["mean"],
        original_contrast_std=orig_stats["std"],
        processed_contrast_std=proc_stats["std"],
        aspect_ratio_original=orig_w / float(orig_h),
        aspect_ratio_processed=proc_w / float(proc_h),
    )

    return PreprocessedImageResult(
        original_bgr=original_bgr,
        processed_bgr=working,
        processed_gray=processed_gray,
        metrics=metrics,
        config_used=cfg,
    )


def preprocess_from_source(
    source: Union[str, Path, bytes],
    filename: Optional[str] = None,
    config: Optional[PreprocessingConfig] = None,
) -> PreprocessedImageResult:
    """Load, validate, and preprocess an image from a file path or raw bytes."""
    cfg = config if config is not None else PreprocessingConfig()
    cfg.validate()

    if isinstance(source, (bytes, bytearray)):
        raw_img = load_image_from_bytes(
            bytes(source),
            filename=filename,
            min_width=cfg.min_width,
            min_height=cfg.min_height,
        )
    elif isinstance(source, (str, Path)):
        raw_img = load_image_from_path(
            source,
            min_width=cfg.min_width,
            min_height=cfg.min_height,
        )
    else:
        raise ImageValidationError(
            f"Unsupported image source type: {type(source).__name__}."
        )

    return preprocess_image(raw_img, config=cfg)


def preprocess_image_pair(
    reference_image: np.ndarray,
    inspection_image: np.ndarray,
    config: Optional[PreprocessingConfig] = None,
) -> Tuple[PreprocessedImageResult, PreprocessedImageResult]:
    """Preprocess both reference and inspection images using identical settings."""
    cfg = config if config is not None else PreprocessingConfig()
    ref_result = preprocess_image(reference_image, config=cfg)
    insp_result = preprocess_image(inspection_image, config=cfg)
    return ref_result, insp_result
