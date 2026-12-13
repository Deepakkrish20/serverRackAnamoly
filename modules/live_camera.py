"""Thread-safe, lag-free live camera capture and fully automated inspection monitor.

Decouples OpenCV frame acquisition (capture thread) from periodic anomaly
analysis (worker thread) so live video previews stay responsive without UI
blocking or OpenCV frame-buffer lag. Supports automatic camera warm-up baseline
capture, saved baseline loading, consecutive-frame alert confirmation, and
automatic CSV/JSON/PNG alert report saving. Zero dependency on Streamlit.
"""

from __future__ import annotations

import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional, Tuple, Union

import cv2
import numpy as np

from modules.anomaly_detection import AnomalyDetectionConfig, detect_anomalies
from modules.image_alignment import AlignmentConfig
from modules.image_preprocessing import (
    PreprocessingConfig,
    calculate_brightness_stats,
    load_image_from_path,
    resize_preserve_aspect_ratio,
    standardize_color_format,
    validate_image_array,
)
from modules.report_generation import (
    build_report_filename,
    generate_csv_report,
    generate_json_report,
)


class LiveCameraError(RuntimeError):
    """Raised when a live camera source cannot be opened, read, or configured."""


@dataclass
class LiveCameraConfig:
    """Configuration for lag-free live camera streaming and automated inspection."""

    source: Union[int, str] = 0
    inspection_interval_sec: float = 2.5
    confirmation_frames: int = 2
    preview_max_width: int = 640
    preview_max_height: int = 480
    analysis_max_width: int = 640
    analysis_max_height: int = 480
    orb_n_features: int = 900
    allow_unaligned_fallback: bool = False
    use_dshow_on_windows: bool = True
    max_consecutive_read_failures: int = 15
    auto_capture_baseline: bool = True
    warmup_delay_sec: float = 1.2
    min_auto_baseline_brightness: float = 12.0
    baseline_save_path: Optional[Union[str, Path]] = None
    auto_load_saved_baseline: bool = False
    auto_save_alert_reports: bool = True
    alert_output_dir: Union[str, Path] = Path("output")
    alert_save_cooldown_sec: float = 30.0

    def validate(self) -> None:
        """Validate live camera, warm-up, and automated reporting parameters."""
        if isinstance(self.source, bool):
            raise LiveCameraError("Camera source cannot be a boolean.")
        if isinstance(self.source, int) and self.source < 0:
            raise LiveCameraError(f"Camera index must be >= 0, got {self.source}.")
        if isinstance(self.source, str) and not self.source.strip():
            raise LiveCameraError("Camera stream URL/path cannot be empty.")
        if not 0.5 <= self.inspection_interval_sec <= 60.0:
            raise LiveCameraError(
                f"inspection_interval_sec must be in [0.5, 60.0], got {self.inspection_interval_sec}."
            )
        if not 1 <= self.confirmation_frames <= 10:
            raise LiveCameraError(
                f"confirmation_frames must be in [1, 10], got {self.confirmation_frames}."
            )
        if self.preview_max_width < 128 or self.preview_max_height < 128:
            raise LiveCameraError("Preview dimensions must be at least 128x128.")
        if self.analysis_max_width < 128 or self.analysis_max_height < 128:
            raise LiveCameraError("Analysis dimensions must be at least 128x128.")
        if self.orb_n_features < 100:
            raise LiveCameraError("orb_n_features must be at least 100.")
        if self.max_consecutive_read_failures < 1:
            raise LiveCameraError("max_consecutive_read_failures must be >= 1.")
        if not 0.0 <= self.warmup_delay_sec <= 15.0:
            raise LiveCameraError("warmup_delay_sec must be in [0.0, 15.0].")
        if not 0.0 <= self.min_auto_baseline_brightness <= 255.0:
            raise LiveCameraError("min_auto_baseline_brightness must be in [0.0, 255.0].")
        if self.alert_save_cooldown_sec < 0.0:
            raise LiveCameraError("alert_save_cooldown_sec must be >= 0.0.")


@dataclass(frozen=True)
class AutoSavedAlertRecord:
    """Metadata for an automatically persisted alert report and snapshot."""

    inspection_id: str
    timestamp_utc: str
    status: str
    anomaly_score: float
    csv_path: str
    json_path: str
    image_path: Optional[str]


@dataclass(frozen=True)
class LiveInspectionSnapshot:
    """Immutable snapshot of the most recent automated live inspection pass."""

    inspection_id: str
    timestamp_utc: str
    frame_index: int
    result: Optional[dict[str, Any]]
    consecutive_anomaly_count: int
    confirmed_alert: bool
    effective_status: str
    alert_message: Optional[str]
    latency_ms: float
    error: Optional[str]
    saved_report_paths: Tuple[str, ...] = ()


@dataclass(frozen=True)
class LiveMonitorState:
    """Thread-safe view of camera stream status, frames, and latest inspection."""

    is_running: bool
    is_warming_up: bool
    stream_error: Optional[str]
    fps: float
    frame_index: int
    latest_preview_bgr: Optional[np.ndarray]
    reference_bgr: Optional[np.ndarray]
    reference_captured_utc: Optional[str]
    baseline_source: Optional[str]
    baseline_warning: Optional[str]
    latest_snapshot: Optional[LiveInspectionSnapshot]
    saved_alerts_history: Tuple[AutoSavedAlertRecord, ...] = field(default_factory=tuple)


def parse_camera_source(raw_source: Union[int, str]) -> Union[int, str]:
    """Normalize a camera source string or integer into a VideoCapture target."""
    if isinstance(raw_source, int) and not isinstance(raw_source, bool):
        return raw_source
    if isinstance(raw_source, str):
        stripped = raw_source.strip()
        if not stripped:
            raise LiveCameraError("Camera source cannot be empty.")
        if stripped.isdigit():
            return int(stripped)
        return stripped
    raise LiveCameraError(f"Unsupported camera source type: {type(raw_source).__name__}.")


def build_live_detection_config(live_cfg: LiveCameraConfig) -> AnomalyDetectionConfig:
    """Build a lightweight Phase 02 + 03 detection config tuned for low-latency live frames."""
    live_cfg.validate()
    prep_cfg = PreprocessingConfig(
        target_max_width=live_cfg.analysis_max_width,
        target_max_height=live_cfg.analysis_max_height,
        allow_upscale=False,
        noise_filter="gaussian",
        gaussian_kernel_size=3,
        use_clahe=True,
    )
    align_cfg = AlignmentConfig(n_features=live_cfg.orb_n_features)
    return AnomalyDetectionConfig(
        preprocessing=prep_cfg,
        alignment=align_cfg,
        allow_unaligned_fallback=live_cfg.allow_unaligned_fallback,
    )


def _default_capture_factory(
    source: Union[int, str],
    use_dshow_on_windows: bool = True,
) -> Any:
    """Open an OpenCV VideoCapture with low-buffer settings and Windows DSHOW support."""
    if isinstance(source, int) and use_dshow_on_windows and sys.platform.startswith("win"):
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        if cap is not None and cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap
        if cap is not None:
            cap.release()

    cap = cv2.VideoCapture(source)
    if cap is not None and cap.isOpened():
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


class LiveCameraStream:
    """Background OpenCV capture thread retaining only the freshest video frame."""

    def __init__(
        self,
        source: Union[int, str] = 0,
        use_dshow_on_windows: bool = True,
        max_consecutive_read_failures: int = 15,
        capture_factory: Optional[Callable[[Union[int, str]], Any]] = None,
    ) -> None:
        self.source = parse_camera_source(source)
        self.use_dshow_on_windows = use_dshow_on_windows
        self.max_consecutive_read_failures = max_consecutive_read_failures
        self._capture_factory = capture_factory or (
            lambda src: _default_capture_factory(src, use_dshow_on_windows)
        )

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._capture: Any = None

        self._running = False
        self._latest_frame: Optional[np.ndarray] = None
        self._frame_index = 0
        self._fps = 0.0
        self._error: Optional[str] = None

    @property
    def is_running(self) -> bool:
        """Return True while the capture thread is actively running."""
        with self._lock:
            return self._running

    @property
    def error(self) -> Optional[str]:
        """Return the last capture error message, if any."""
        with self._lock:
            return self._error

    def start(self) -> None:
        """Open the camera source and start the background capture loop."""
        with self._lock:
            if self._running:
                return
            self._error = None
            self._stop_event.clear()

        cap = self._capture_factory(self.source)
        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            raise LiveCameraError(
                f"Unable to open camera source {self.source!r}. "
                "Verify the webcam is connected and not used by another application."
            )

        with self._lock:
            self._capture = cap
            self._latest_frame = None
            self._frame_index = 0
            self._fps = 0.0
            self._running = True

        self._thread = threading.Thread(
            target=self._capture_loop,
            name="ServerRackLiveCapture",
            daemon=True,
        )
        self._thread.start()

    def _capture_loop(self) -> None:
        """Continuously drain camera frames and keep only the latest valid BGR image."""
        consecutive_failures = 0
        fps_window_start = time.monotonic()
        fps_window_frames = 0

        try:
            while not self._stop_event.is_set():
                cap = self._capture
                if cap is None:
                    break

                ok, frame = cap.read()
                if not ok or frame is None or frame.size == 0:
                    consecutive_failures += 1
                    if consecutive_failures >= self.max_consecutive_read_failures:
                        with self._lock:
                            self._error = (
                                f"Camera source {self.source!r} stopped delivering frames."
                            )
                        break
                    time.sleep(0.02)
                    continue

                consecutive_failures = 0
                bgr_frame = standardize_color_format(frame, "BGR")
                fps_window_frames += 1
                now = time.monotonic()
                elapsed = now - fps_window_start

                with self._lock:
                    self._latest_frame = bgr_frame
                    self._frame_index += 1
                    if elapsed >= 1.0:
                        self._fps = fps_window_frames / elapsed
                        fps_window_start = now
                        fps_window_frames = 0
        except Exception as exc:  # pragma: no cover - hardware/driver safety boundary
            with self._lock:
                self._error = f"Camera capture error: {exc}"
        finally:
            self._release_resources()

    def _release_resources(self) -> None:
        """Release the OpenCV capture handle safely."""
        with self._lock:
            cap = self._capture
            self._capture = None
            self._running = False
        if cap is not None:
            try:
                cap.release()
            except Exception:  # pragma: no cover - driver cleanup boundary
                pass

    def get_latest_frame(
        self,
        max_width: Optional[int] = None,
        max_height: Optional[int] = None,
    ) -> Tuple[Optional[np.ndarray], int, float, Optional[str]]:
        """Return ``(latest_frame_copy, frame_index, fps, error)`` without blocking."""
        with self._lock:
            frame = None if self._latest_frame is None else self._latest_frame.copy()
            idx = self._frame_index
            fps = self._fps
            err = self._error

        if frame is not None and max_width is not None and max_height is not None:
            frame = resize_preserve_aspect_ratio(
                frame,
                target_width=max_width,
                target_height=max_height,
                allow_upscale=False,
            )
        return frame, idx, fps, err

    def stop(self, timeout_sec: float = 2.0) -> None:
        """Stop the capture thread and release the camera device."""
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout_sec)
        self._thread = None
        self._release_resources()


class LiveInspectionMonitor:
    """Coordinates live capture, automated baseline setup, inspection, and alert saving."""

    def __init__(
        self,
        config: Optional[LiveCameraConfig] = None,
        detector_fn: Optional[
            Callable[[np.ndarray, np.ndarray, AnomalyDetectionConfig], dict[str, Any]]
        ] = None,
        capture_factory: Optional[Callable[[Union[int, str]], Any]] = None,
    ) -> None:
        self.config = config if config is not None else LiveCameraConfig()
        self.config.validate()

        self._detector_fn = detector_fn or (
            lambda ref, insp, cfg: detect_anomalies(ref, insp, config=cfg)
        )
        self._detection_config = build_live_detection_config(self.config)
        self._stream = LiveCameraStream(
            source=self.config.source,
            use_dshow_on_windows=self.config.use_dshow_on_windows,
            max_consecutive_read_failures=self.config.max_consecutive_read_failures,
            capture_factory=capture_factory,
        )

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None

        self._reference_bgr: Optional[np.ndarray] = None
        self._reference_captured_utc: Optional[str] = None
        self._baseline_source: Optional[str] = None
        self._baseline_warning: Optional[str] = None
        self._latest_snapshot: Optional[LiveInspectionSnapshot] = None
        self._last_analyzed_frame_idx = -1
        self._consecutive_anomaly_count = 0
        self._start_monotonic = 0.0
        self._last_alert_save_monotonic = -1e9
        self._saved_alerts_history: list[AutoSavedAlertRecord] = []

    @property
    def is_running(self) -> bool:
        """Return True if the live stream and analyzer are active."""
        return self._stream.is_running

    def update_schedule_config(
        self,
        inspection_interval_sec: float,
        confirmation_frames: int,
        allow_unaligned_fallback: bool = False,
        auto_capture_baseline: Optional[bool] = None,
        auto_save_alert_reports: Optional[bool] = None,
    ) -> None:
        """Update live inspection schedule and automation settings safely."""
        with self._lock:
            cur = self.config
        updated = LiveCameraConfig(
            source=cur.source,
            inspection_interval_sec=inspection_interval_sec,
            confirmation_frames=confirmation_frames,
            preview_max_width=cur.preview_max_width,
            preview_max_height=cur.preview_max_height,
            analysis_max_width=cur.analysis_max_width,
            analysis_max_height=cur.analysis_max_height,
            orb_n_features=cur.orb_n_features,
            allow_unaligned_fallback=allow_unaligned_fallback,
            use_dshow_on_windows=cur.use_dshow_on_windows,
            max_consecutive_read_failures=cur.max_consecutive_read_failures,
            auto_capture_baseline=(
                cur.auto_capture_baseline
                if auto_capture_baseline is None
                else auto_capture_baseline
            ),
            warmup_delay_sec=cur.warmup_delay_sec,
            min_auto_baseline_brightness=cur.min_auto_baseline_brightness,
            baseline_save_path=cur.baseline_save_path,
            auto_load_saved_baseline=cur.auto_load_saved_baseline,
            auto_save_alert_reports=(
                cur.auto_save_alert_reports
                if auto_save_alert_reports is None
                else auto_save_alert_reports
            ),
            alert_output_dir=cur.alert_output_dir,
            alert_save_cooldown_sec=cur.alert_save_cooldown_sec,
        )
        updated.validate()
        det_cfg = build_live_detection_config(updated)
        with self._lock:
            self.config = updated
            self._detection_config = det_cfg
        self._wake_event.set()

    def start(self) -> None:
        """Start the camera stream, optionally load saved baseline, and launch analyzer."""
        self._stop_event.clear()
        self._wake_event.clear()

        with self._lock:
            should_load = (
                self._reference_bgr is None
                and self.config.auto_load_saved_baseline
                and self.config.baseline_save_path is not None
            )
            baseline_path = self.config.baseline_save_path

        if should_load and baseline_path is not None:
            path_obj = Path(baseline_path)
            if path_obj.exists() and path_obj.is_file():
                try:
                    self.load_reference_baseline(path_obj)
                except Exception as exc:
                    with self._lock:
                        self._baseline_warning = f"Saved baseline load skipped: {exc}"

        self._stream.start()
        with self._lock:
            self._start_monotonic = time.monotonic()
            if self._worker_thread is None or not self._worker_thread.is_alive():
                self._worker_thread = threading.Thread(
                    target=self._analysis_loop,
                    name="ServerRackLiveAnalyzer",
                    daemon=True,
                )
                self._worker_thread.start()

    def stop(self) -> None:
        """Stop background inspection and release the camera stream."""
        self._stop_event.set()
        self._wake_event.set()
        worker = self._worker_thread
        if worker is not None and worker.is_alive():
            worker.join(timeout=2.5)
        self._worker_thread = None
        self._stream.stop()

    def set_reference_frame(
        self,
        frame_bgr: np.ndarray,
        baseline_source: str = "Manual Capture",
        warning: Optional[str] = None,
    ) -> np.ndarray:
        """Store a validated copy of a baseline reference frame and reset counters."""
        validate_image_array(frame_bgr, min_width=64, min_height=64)
        standardized = resize_preserve_aspect_ratio(
            standardize_color_format(frame_bgr, "BGR"),
            target_width=self.config.analysis_max_width,
            target_height=self.config.analysis_max_height,
            allow_upscale=False,
        )
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self._lock:
            self._reference_bgr = standardized
            self._reference_captured_utc = now_utc
            self._baseline_source = baseline_source
            self._baseline_warning = warning
            self._latest_snapshot = None
            self._last_analyzed_frame_idx = -1
            self._consecutive_anomaly_count = 0
        self._wake_event.set()
        return standardized.copy()

    def capture_reference_from_stream(
        self,
        baseline_source: str = "Manual Capture",
    ) -> np.ndarray:
        """Capture the freshest live frame as the baseline reference image."""
        frame, _, _, stream_err = self._stream.get_latest_frame(
            max_width=self.config.analysis_max_width,
            max_height=self.config.analysis_max_height,
        )
        if frame is None:
            raise LiveCameraError(
                stream_err or "No live camera frame is available yet. Wait a moment and retry."
            )
        brightness = calculate_brightness_stats(frame)["mean"]
        warning = (
            "Captured baseline is very dark; ensure adequate room lighting if alignment fails."
            if brightness < self.config.min_auto_baseline_brightness
            else None
        )
        return self.set_reference_frame(frame, baseline_source=baseline_source, warning=warning)

    def save_reference_baseline(self, path: Optional[Union[str, Path]] = None) -> Path:
        """Persist the current baseline reference frame to disk as PNG."""
        with self._lock:
            ref_copy = None if self._reference_bgr is None else self._reference_bgr.copy()
            target = path or self.config.baseline_save_path or Path("dataset/normal/live_baseline.png")
        if ref_copy is None:
            raise LiveCameraError("No reference baseline image is available to save.")

        out_path = Path(target)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ok, encoded = cv2.imencode(".png", ref_copy)
        if not ok:
            raise LiveCameraError("Failed to encode reference baseline as PNG.")
        out_path.write_bytes(encoded.tobytes())
        return out_path

    def load_reference_baseline(self, path: Union[str, Path]) -> np.ndarray:
        """Load a saved baseline image from disk and set it as the active reference."""
        loaded = load_image_from_path(path, min_width=64, min_height=64)
        return self.set_reference_frame(loaded, baseline_source="Saved Baseline")

    def clear_reference_frame(self) -> None:
        """Clear the baseline reference image and reset live inspection state."""
        with self._lock:
            self._reference_bgr = None
            self._reference_captured_utc = None
            self._baseline_source = None
            self._baseline_warning = None
            self._latest_snapshot = None
            self._last_analyzed_frame_idx = -1
            self._consecutive_anomaly_count = 0

    def trigger_immediate_inspection(self) -> Optional[LiveInspectionSnapshot]:
        """Run one synchronous inspection pass immediately on the freshest frame."""
        return self._run_single_inspection_step()

    def _maybe_auto_capture_baseline(self) -> bool:
        """Auto-capture the initial baseline after camera warm-up if enabled."""
        with self._lock:
            if self._reference_bgr is not None or not self.config.auto_capture_baseline:
                return False
            warmup_delay = self.config.warmup_delay_sec
            min_bright = self.config.min_auto_baseline_brightness
            elapsed = time.monotonic() - self._start_monotonic
            max_w = self.config.analysis_max_width
            max_h = self.config.analysis_max_height

        if elapsed < warmup_delay:
            return False

        frame, _, _, _ = self._stream.get_latest_frame(max_width=max_w, max_height=max_h)
        if frame is None:
            return False

        brightness = calculate_brightness_stats(frame)["mean"]
        # Give auto-exposure an extra 1.8s grace window if the first frames start dark
        if brightness < min_bright and elapsed < (warmup_delay + 1.8):
            return False

        warning = (
            "Auto-captured baseline appears very dark; turn on room lights if alignment fails."
            if brightness < min_bright
            else None
        )
        self.set_reference_frame(frame, baseline_source="Auto-Captured", warning=warning)
        return True

    def _persist_alert_artifacts(
        self,
        inspection_id: str,
        timestamp_utc: str,
        frame_index: int,
        result: dict[str, Any],
    ) -> Tuple[str, ...]:
        """Save CSV, JSON, and highlighted PNG snapshot for a confirmed live alert."""
        with self._lock:
            cfg = self.config
            now = time.monotonic()
            if not cfg.auto_save_alert_reports:
                return ()
            if now - self._last_alert_save_monotonic < cfg.alert_save_cooldown_sec:
                return ()
            out_dir = Path(cfg.alert_output_dir)

        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            ref_name = "live_reference_baseline.png"
            insp_name = f"live_frame_{frame_index}.png"

            csv_name = build_report_filename(
                "csv",
                inspection_id=inspection_id,
                analysis_timestamp=timestamp_utc,
                inspection_filename=insp_name,
            )
            json_name = build_report_filename(
                "json",
                inspection_id=inspection_id,
                analysis_timestamp=timestamp_utc,
                inspection_filename=insp_name,
            )

            csv_text = generate_csv_report(
                detection_result=result,
                reference_filename=ref_name,
                inspection_filename=insp_name,
                inspection_id=inspection_id,
                analysis_timestamp=timestamp_utc,
            )
            json_text = generate_json_report(
                detection_result=result,
                reference_filename=ref_name,
                inspection_filename=insp_name,
                inspection_id=inspection_id,
                analysis_timestamp=timestamp_utc,
            )

            csv_path = out_dir / csv_name
            json_path = out_dir / json_name
            csv_path.write_text(csv_text, encoding="utf-8")
            json_path.write_text(json_text, encoding="utf-8")

            saved_paths = [str(csv_path), str(json_path)]
            img_path_str: Optional[str] = None
            highlighted = result.get("highlighted_image")
            if isinstance(highlighted, np.ndarray) and highlighted.size > 0:
                img_name = csv_name.removesuffix(".csv") + "_highlighted.png"
                img_path = out_dir / img_name
                ok, encoded = cv2.imencode(".png", highlighted)
                if ok:
                    img_path.write_bytes(encoded.tobytes())
                    img_path_str = str(img_path)
                    saved_paths.append(img_path_str)

            record = AutoSavedAlertRecord(
                inspection_id=inspection_id,
                timestamp_utc=timestamp_utc,
                status=str(result.get("status") or "UNKNOWN"),
                anomaly_score=float(result.get("anomaly_score") or 0.0),
                csv_path=str(csv_path),
                json_path=str(json_path),
                image_path=img_path_str,
            )
            with self._lock:
                self._last_alert_save_monotonic = time.monotonic()
                self._saved_alerts_history.insert(0, record)
                self._saved_alerts_history = self._saved_alerts_history[:25]

            return tuple(saved_paths)
        except Exception:  # pragma: no cover - defensive disk write guard
            return ()

    def _run_single_inspection_step(self) -> Optional[LiveInspectionSnapshot]:
        """Execute one inspection pass if reference and new live frame are available."""
        with self._lock:
            ref_bgr = None if self._reference_bgr is None else self._reference_bgr.copy()
            det_cfg = self._detection_config
            confirm_target = self.config.confirmation_frames
            last_idx = self._last_analyzed_frame_idx

        live_frame, frame_idx, _, _ = self._stream.get_latest_frame(
            max_width=det_cfg.preprocessing.target_max_width,
            max_height=det_cfg.preprocessing.target_max_height,
        )
        if ref_bgr is None or live_frame is None or frame_idx <= last_idx:
            return None

        t0 = time.perf_counter()
        raw_error: Optional[str] = None
        result: Optional[dict[str, Any]] = None
        try:
            result = self._detector_fn(ref_bgr, live_frame, det_cfg)
        except Exception as exc:  # pragma: no cover - defensive worker guard
            raw_error = f"Live detection error: {exc}"
        latency_ms = (time.perf_counter() - t0) * 1000.0

        now_utc = datetime.now(timezone.utc)
        inspection_id = (
            f"LIVE-{now_utc.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6].upper()}"
        )
        timestamp_str = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")

        with self._lock:
            self._last_analyzed_frame_idx = frame_idx

            if raw_error is not None or not isinstance(result, dict):
                self._consecutive_anomaly_count = 0
                snapshot = LiveInspectionSnapshot(
                    inspection_id=inspection_id,
                    timestamp_utc=timestamp_str,
                    frame_index=frame_idx,
                    result=result if isinstance(result, dict) else None,
                    consecutive_anomaly_count=0,
                    confirmed_alert=False,
                    effective_status="ERROR",
                    alert_message=raw_error or "Detection engine returned invalid data.",
                    latency_ms=latency_ms,
                    error=raw_error or "Detection engine returned invalid data.",
                )
                self._latest_snapshot = snapshot
                return snapshot

            if not result.get("success", False):
                err_msg = str(result.get("error") or "Live inspection failed.")
                eff_status = (
                    "ALIGNMENT FAILED" if "alignment" in err_msg.lower() else "ERROR"
                )
                self._consecutive_anomaly_count = 0
                snapshot = LiveInspectionSnapshot(
                    inspection_id=inspection_id,
                    timestamp_utc=timestamp_str,
                    frame_index=frame_idx,
                    result=result,
                    consecutive_anomaly_count=0,
                    confirmed_alert=False,
                    effective_status=eff_status,
                    alert_message=err_msg,
                    latency_ms=latency_ms,
                    error=err_msg,
                )
                self._latest_snapshot = snapshot
                return snapshot

            status = str(result.get("status") or "NORMAL").upper()
            if status in ("REVIEW REQUIRED", "HIGH ANOMALY"):
                self._consecutive_anomaly_count += 1
            else:
                self._consecutive_anomaly_count = 0

            streak = self._consecutive_anomaly_count
            confirmed = streak >= confirm_target

        saved_paths: Tuple[str, ...] = ()
        if confirmed:
            saved_paths = self._persist_alert_artifacts(
                inspection_id=inspection_id,
                timestamp_utc=timestamp_str,
                frame_index=frame_idx,
                result=result,
            )

        if status in ("REVIEW REQUIRED", "HIGH ANOMALY") and not confirmed:
            alert_msg: Optional[str] = (
                f"Pending confirmation ({streak}/{confirm_target} consecutive frames): {status}."
            )
        elif confirmed:
            saved_note = f" | Auto-saved {len(saved_paths)} alert file(s)." if saved_paths else ""
            alert_msg = (
                f"Confirmed {status} across {streak} consecutive frames "
                f"(Score: {float(result.get('anomaly_score') or 0.0):.2f} / 100){saved_note}"
            )
        else:
            alert_msg = None

        snapshot = LiveInspectionSnapshot(
            inspection_id=inspection_id,
            timestamp_utc=timestamp_str,
            frame_index=frame_idx,
            result=result,
            consecutive_anomaly_count=streak,
            confirmed_alert=confirmed,
            effective_status=status,
            alert_message=alert_msg,
            latency_ms=latency_ms,
            error=None,
            saved_report_paths=saved_paths,
        )
        with self._lock:
            self._latest_snapshot = snapshot
        return snapshot

    def _analysis_loop(self) -> None:
        """Warm up baseline automatically and run periodic background anomaly checks."""
        last_run = 0.0
        while not self._stop_event.is_set() and self._stream.is_running:
            if self._maybe_auto_capture_baseline():
                last_run = 0.0  # run initial baseline vs live check right away

            with self._lock:
                interval = self.config.inspection_interval_sec
                has_ref = self._reference_bgr is not None

            now = time.monotonic()
            if has_ref and (now - last_run >= interval or self._wake_event.is_set()):
                self._wake_event.clear()
                snap = self._run_single_inspection_step()
                if snap is not None:
                    last_run = time.monotonic()

            self._wake_event.wait(timeout=min(0.15, interval / 4.0))

    def get_state(self) -> LiveMonitorState:
        """Return an atomic snapshot of live stream state and latest analysis."""
        preview, frame_idx, fps, stream_err = self._stream.get_latest_frame(
            max_width=self.config.preview_max_width,
            max_height=self.config.preview_max_height,
        )
        with self._lock:
            ref_copy = None if self._reference_bgr is None else self._reference_bgr.copy()
            ref_ts = self._reference_captured_utc
            b_src = self._baseline_source
            b_warn = self._baseline_warning
            snapshot = self._latest_snapshot
            running = self._stream.is_running
            warming = (
                running
                and self._reference_bgr is None
                and self.config.auto_capture_baseline
            )
            history = tuple(self._saved_alerts_history)

        return LiveMonitorState(
            is_running=running,
            is_warming_up=warming,
            stream_error=stream_err,
            fps=fps,
            frame_index=frame_idx,
            latest_preview_bgr=preview,
            reference_bgr=ref_copy,
            reference_captured_utc=ref_ts,
            baseline_source=b_src,
            baseline_warning=b_warn,
            latest_snapshot=snapshot,
            saved_alerts_history=history,
        )
