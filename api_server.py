"""Thin Starlette HTTP/MJPEG bridge exposing ServerRack Vision AI modules to React.

Wraps the existing Phase 02–05 Python modules (``modules.anomaly_detection``,
``modules.live_camera``, ``modules.report_generation``) without modifying any
backend computer-vision logic.
"""

from __future__ import annotations

import asyncio
import base64
from contextlib import asynccontextmanager
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from modules import detect_anomalies
from modules.image_preprocessing import (
    ImageValidationError,
    load_image_from_bytes,
)
from modules.live_camera import (
    LiveCameraConfig,
    LiveCameraError,
    LiveInspectionMonitor,
    parse_camera_source,
)
from modules.report_generation import (
    ReportGenerationError,
    build_report_filename,
    generate_csv_report,
    generate_json_report,
)

_DEFAULT_BASELINE_PATH = Path("dataset") / "normal" / "live_baseline.png"
_FRONTEND_DIST_DIR = Path(__file__).resolve().parent / "frontend" / "dist"


class _LiveMonitorManager:
    """Thread-safe lifecycle holder for the active LiveInspectionMonitor."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._monitor: Optional[LiveInspectionMonitor] = None
        self._last_error: Optional[str] = None

    def get(self) -> Optional[LiveInspectionMonitor]:
        with self._lock:
            return self._monitor

    def get_last_error(self) -> Optional[str]:
        with self._lock:
            return self._last_error

    def set_error(self, msg: Optional[str]) -> None:
        with self._lock:
            self._last_error = msg

    def start(self, cfg: LiveCameraConfig) -> LiveInspectionMonitor:
        with self._lock:
            existing_ref = None
            existing_src = None
            if self._monitor is not None:
                cur_state = self._monitor.get_state()
                existing_ref = cur_state.reference_bgr
                existing_src = cur_state.baseline_source
                self._monitor.stop()

            monitor = LiveInspectionMonitor(cfg)
            if existing_ref is not None and not cfg.auto_load_saved_baseline:
                monitor.set_reference_frame(
                    existing_ref, baseline_source=existing_src or "Manual Capture"
                )
            monitor.start()
            self._monitor = monitor
            self._last_error = None
            return monitor

    def ensure_monitor(self, cfg: LiveCameraConfig) -> LiveInspectionMonitor:
        with self._lock:
            if self._monitor is None:
                self._monitor = LiveInspectionMonitor(cfg)
            return self._monitor

    def stop(self) -> None:
        with self._lock:
            if self._monitor is not None:
                self._monitor.stop()


_LIVE_MANAGER = _LiveMonitorManager()


def _encode_image_data_url(
    image: Any,
    ext: str = ".png",
    jpeg_quality: int = 82,
) -> Optional[str]:
    """Encode a 2D/3D NumPy image array as a base64 data URL without mutating it."""
    if not isinstance(image, np.ndarray) or image.size == 0 or image.ndim not in (2, 3):
        return None

    arr = image
    if np.issubdtype(arr.dtype, np.floating):
        if not np.all(np.isfinite(arr)):
            return None
        arr_min, arr_max = float(np.min(arr)), float(np.max(arr))
        if arr_min >= 0.0 and arr_max <= 1.0:
            arr = np.round(arr * 255.0).astype(np.uint8)
        else:
            arr = np.clip(np.round(arr), 0, 255).astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality] if ext == ".jpg" else []
    ok, buf = cv2.imencode(ext, arr, params)
    if not ok:
        return None
    mime = "image/jpeg" if ext == ".jpg" else "image/png"
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _serialize_detection_result(
    raw: dict[str, Any],
    inspection_id: str,
    timestamp_utc: str,
    reference_filename: str,
    inspection_filename: str,
    include_reports: bool = True,
) -> dict[str, Any]:
    """Convert ``detect_anomalies()`` dictionary into JSON-safe payload for React."""
    success = bool(raw.get("success", False))
    visuals = {
        "difference_image": _encode_image_data_url(raw.get("difference_image"), ".png"),
        "ssim_heatmap": _encode_image_data_url(raw.get("ssim_heatmap"), ".png"),
        "anomaly_heatmap": _encode_image_data_url(raw.get("anomaly_heatmap"), ".png"),
        "anomaly_mask": _encode_image_data_url(raw.get("anomaly_mask"), ".png"),
        "highlighted_image": _encode_image_data_url(raw.get("highlighted_image"), ".png"),
        "side_by_side_comparison": _encode_image_data_url(
            raw.get("side_by_side_comparison"), ".png"
        ),
    }

    reports: Optional[dict[str, str]] = None
    if success and include_reports:
        try:
            csv_text = generate_csv_report(
                detection_result=raw,
                reference_filename=reference_filename,
                inspection_filename=inspection_filename,
                inspection_id=inspection_id,
                analysis_timestamp=timestamp_utc,
            )
            json_text = generate_json_report(
                detection_result=raw,
                reference_filename=reference_filename,
                inspection_filename=inspection_filename,
                inspection_id=inspection_id,
                analysis_timestamp=timestamp_utc,
            )
            reports = {
                "csv_filename": build_report_filename(
                    "csv",
                    inspection_id=inspection_id,
                    analysis_timestamp=timestamp_utc,
                    inspection_filename=inspection_filename,
                ),
                "csv_content": csv_text,
                "json_filename": build_report_filename(
                    "json",
                    inspection_id=inspection_id,
                    analysis_timestamp=timestamp_utc,
                    inspection_filename=inspection_filename,
                ),
                "json_content": json_text,
            }
        except ReportGenerationError:
            reports = None

    return {
        "success": success,
        "inspection_id": inspection_id,
        "timestamp_utc": timestamp_utc,
        "reference_filename": reference_filename,
        "inspection_filename": inspection_filename,
        "status": raw.get("status"),
        "status_description": raw.get("status_description"),
        "anomaly_score": raw.get("anomaly_score"),
        "similarity_score": raw.get("similarity_score"),
        "anomaly_area_percentage": raw.get("anomaly_area_percentage"),
        "anomaly_count": raw.get("anomaly_count"),
        "bounding_boxes": raw.get("bounding_boxes") or [],
        "score_breakdown": raw.get("score_breakdown"),
        "preprocessing_metrics": raw.get("preprocessing_metrics"),
        "alignment_metrics": raw.get("alignment_metrics"),
        "visuals": visuals,
        "reports": reports,
        "warnings": raw.get("warnings") or [],
        "error": raw.get("error"),
    }


async def health_endpoint(_: Request) -> JSONResponse:
    """Health check endpoint for frontend connectivity."""
    return JSONResponse({"status": "ok", "service": "ServerRack Vision AI API"})


async def inspect_endpoint(request: Request) -> JSONResponse:
    """Validate uploaded images and run ``modules.detect_anomalies()``."""
    try:
        form = await request.form()
    except Exception as exc:
        return JSONResponse({"success": False, "error": f"Invalid form payload: {exc}"}, status_code=400)

    ref_file = form.get("reference")
    insp_file = form.get("inspection")
    if ref_file is None or insp_file is None:
        return JSONResponse(
            {
                "success": False,
                "error": "Both 'reference' and 'inspection' image files are required.",
            },
            status_code=400,
        )

    ref_name = getattr(ref_file, "filename", "reference.png") or "reference.png"
    insp_name = getattr(insp_file, "filename", "inspection.png") or "inspection.png"
    ref_bytes = await ref_file.read()
    insp_bytes = await insp_file.read()

    if not ref_bytes or not insp_bytes:
        return JSONResponse(
            {"success": False, "error": "Uploaded image files must not be empty."},
            status_code=400,
        )

    now_utc = datetime.now(timezone.utc)
    inspection_id = (
        f"INSP-{now_utc.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6].upper()}"
    )
    timestamp_utc = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")

    raw_result = await asyncio.to_thread(detect_anomalies, ref_bytes, insp_bytes)
    payload = _serialize_detection_result(
        raw=raw_result,
        inspection_id=inspection_id,
        timestamp_utc=timestamp_utc,
        reference_filename=ref_name,
        inspection_filename=insp_name,
        include_reports=True,
    )
    status_code = 200 if payload["success"] else 422
    return JSONResponse(payload, status_code=status_code)


async def live_start_endpoint(request: Request) -> JSONResponse:
    """Start automatic live camera monitoring using ``LiveInspectionMonitor``."""
    try:
        body = await request.json()
    except Exception:
        body = {}

    try:
        parsed_source = parse_camera_source(body.get("source", 0))
        cfg = LiveCameraConfig(
            source=parsed_source,
            inspection_interval_sec=float(body.get("inspection_interval_sec", 2.5)),
            confirmation_frames=int(body.get("confirmation_frames", 2)),
            auto_capture_baseline=bool(body.get("auto_capture_baseline", True)),
            baseline_save_path=_DEFAULT_BASELINE_PATH,
            auto_load_saved_baseline=bool(body.get("auto_load_saved_baseline", False)),
            auto_save_alert_reports=bool(body.get("auto_save_alert_reports", True)),
        )
        cfg.validate()
        await asyncio.to_thread(_LIVE_MANAGER.start, cfg)
        return JSONResponse({"success": True, "message": "Live monitoring started."})
    except (LiveCameraError, ValueError, TypeError) as exc:
        _LIVE_MANAGER.set_error(str(exc))
        return JSONResponse({"success": False, "error": str(exc)}, status_code=400)


async def live_stop_endpoint(_: Request) -> JSONResponse:
    """Stop active live camera monitoring cleanly."""
    await asyncio.to_thread(_LIVE_MANAGER.stop)
    return JSONResponse({"success": True, "message": "Live monitoring stopped."})


async def live_config_endpoint(request: Request) -> JSONResponse:
    """Update schedule and automation flags on the active monitor."""
    monitor = _LIVE_MANAGER.get()
    if monitor is None:
        return JSONResponse({"success": True, "updated": False})

    try:
        body = await request.json()
        monitor.update_schedule_config(
            inspection_interval_sec=float(body.get("inspection_interval_sec", 2.5)),
            confirmation_frames=int(body.get("confirmation_frames", 2)),
            auto_capture_baseline=body.get("auto_capture_baseline"),
            auto_save_alert_reports=body.get("auto_save_alert_reports"),
        )
        return JSONResponse({"success": True, "updated": True})
    except (LiveCameraError, ValueError, TypeError) as exc:
        return JSONResponse({"success": False, "error": str(exc)}, status_code=400)


async def live_capture_baseline_endpoint(_: Request) -> JSONResponse:
    """Manually re-capture reference baseline from live camera."""
    monitor = _LIVE_MANAGER.get()
    if monitor is None or not monitor.is_running:
        return JSONResponse(
            {"success": False, "error": "Camera stream is not running."},
            status_code=400,
        )
    try:
        await asyncio.to_thread(monitor.capture_reference_from_stream, "Manual Capture")
        return JSONResponse({"success": True, "message": "Baseline captured."})
    except LiveCameraError as exc:
        return JSONResponse({"success": False, "error": str(exc)}, status_code=400)


async def live_save_baseline_endpoint(_: Request) -> JSONResponse:
    """Save active live baseline to ``dataset/normal/live_baseline.png``."""
    monitor = _LIVE_MANAGER.get()
    if monitor is None:
        return JSONResponse(
            {"success": False, "error": "No active baseline to save."},
            status_code=400,
        )
    try:
        saved_path = await asyncio.to_thread(
            monitor.save_reference_baseline, _DEFAULT_BASELINE_PATH
        )
        return JSONResponse({"success": True, "path": str(saved_path)})
    except LiveCameraError as exc:
        return JSONResponse({"success": False, "error": str(exc)}, status_code=400)


async def live_upload_baseline_endpoint(request: Request) -> JSONResponse:
    """Upload a baseline image file for live camera comparison."""
    form = await request.form()
    file_item = form.get("baseline")
    if file_item is None:
        return JSONResponse(
            {"success": False, "error": "Baseline file is required."}, status_code=400
        )

    raw_bytes = await file_item.read()
    filename = getattr(file_item, "filename", "baseline.png") or "baseline.png"
    try:
        img = await asyncio.to_thread(load_image_from_bytes, raw_bytes, filename)
        monitor = _LIVE_MANAGER.ensure_monitor(
            LiveCameraConfig(baseline_save_path=_DEFAULT_BASELINE_PATH)
        )
        await asyncio.to_thread(monitor.set_reference_frame, img, "Uploaded")
        return JSONResponse({"success": True, "filename": filename})
    except (ImageValidationError, LiveCameraError, ValueError) as exc:
        return JSONResponse({"success": False, "error": str(exc)}, status_code=400)


async def live_clear_baseline_endpoint(_: Request) -> JSONResponse:
    """Clear current live baseline."""
    monitor = _LIVE_MANAGER.get()
    if monitor is not None:
        monitor.clear_reference_frame()
    return JSONResponse({"success": True})


async def live_state_endpoint(_: Request) -> JSONResponse:
    """Return latest live camera state, reference preview, metrics, and alert history."""
    monitor = _LIVE_MANAGER.get()
    if monitor is None:
        return JSONResponse(
            {
                "is_running": False,
                "is_warming_up": False,
                "stream_error": _LIVE_MANAGER.get_last_error(),
                "fps": 0.0,
                "frame_index": 0,
                "preview_image": None,
                "reference_image": None,
                "reference_size": None,
                "reference_captured_utc": None,
                "baseline_source": None,
                "baseline_warning": None,
                "snapshot": None,
                "saved_alerts_history": [],
            }
        )

    state = monitor.get_state()
    ref_size = (
        {"width": int(state.reference_bgr.shape[1]), "height": int(state.reference_bgr.shape[0])}
        if state.reference_bgr is not None
        else None
    )

    snap_payload: Optional[dict[str, Any]] = None
    if state.latest_snapshot is not None:
        s = state.latest_snapshot
        serialized_res = (
            _serialize_detection_result(
                raw=s.result,
                inspection_id=s.inspection_id,
                timestamp_utc=s.timestamp_utc,
                reference_filename="live_reference_baseline.png",
                inspection_filename=f"live_frame_{s.frame_index}.png",
                include_reports=True,
            )
            if isinstance(s.result, dict)
            else None
        )
        snap_payload = {
            "inspection_id": s.inspection_id,
            "timestamp_utc": s.timestamp_utc,
            "frame_index": s.frame_index,
            "consecutive_anomaly_count": s.consecutive_anomaly_count,
            "confirmed_alert": s.confirmed_alert,
            "effective_status": s.effective_status,
            "alert_message": s.alert_message,
            "latency_ms": round(s.latency_ms, 1),
            "error": s.error,
            "saved_report_paths": list(s.saved_report_paths),
            "result": serialized_res,
        }

    alerts_payload = [
        {
            "inspection_id": a.inspection_id,
            "timestamp_utc": a.timestamp_utc,
            "status": a.status,
            "anomaly_score": round(a.anomaly_score, 2),
            "csv_path": a.csv_path,
            "json_path": a.json_path,
            "image_path": a.image_path,
        }
        for a in state.saved_alerts_history
    ]

    return JSONResponse(
        {
            "is_running": state.is_running,
            "is_warming_up": state.is_warming_up,
            "stream_error": state.stream_error or _LIVE_MANAGER.get_last_error(),
            "fps": round(state.fps, 1),
            "frame_index": state.frame_index,
            "preview_image": _encode_image_data_url(state.latest_preview_bgr, ".jpg", 78),
            "reference_image": _encode_image_data_url(state.reference_bgr, ".jpg", 85),
            "reference_size": ref_size,
            "reference_captured_utc": state.reference_captured_utc,
            "baseline_source": state.baseline_source,
            "baseline_warning": state.baseline_warning,
            "snapshot": snap_payload,
            "saved_alerts_history": alerts_payload,
        }
    )


async def live_mjpeg_endpoint(_: Request) -> Response:
    """Stream live camera frames as smooth MJPEG for zero-lag React <img> playback."""
    monitor = _LIVE_MANAGER.get()
    if monitor is None or not monitor.is_running:
        return JSONResponse(
            {"success": False, "error": "Live stream is not running."}, status_code=404
        )

    async def _frame_generator():
        while True:
            cur = _LIVE_MANAGER.get()
            if cur is None or not cur.is_running:
                break
            state = cur.get_state()
            if state.latest_preview_bgr is not None:
                ok, buf = cv2.imencode(
                    ".jpg", state.latest_preview_bgr, [cv2.IMWRITE_JPEG_QUALITY, 80]
                )
                if ok:
                    frame_bytes = buf.tobytes()
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(frame_bytes)}\r\n\r\n".encode("ascii")
                        + frame_bytes
                        + b"\r\n"
                    )
            await asyncio.sleep(0.06)

    return StreamingResponse(
        _frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


def create_app() -> Starlette:
    """Create the Starlette ASGI application serving API routes and React dist if built."""
    routes: list[Any] = [
        Route("/api/health", health_endpoint, methods=["GET"]),
        Route("/api/inspect", inspect_endpoint, methods=["POST"]),
        Route("/api/live/start", live_start_endpoint, methods=["POST"]),
        Route("/api/live/stop", live_stop_endpoint, methods=["POST"]),
        Route("/api/live/config", live_config_endpoint, methods=["POST"]),
        Route("/api/live/capture-baseline", live_capture_baseline_endpoint, methods=["POST"]),
        Route("/api/live/save-baseline", live_save_baseline_endpoint, methods=["POST"]),
        Route("/api/live/upload-baseline", live_upload_baseline_endpoint, methods=["POST"]),
        Route("/api/live/clear-baseline", live_clear_baseline_endpoint, methods=["POST"]),
        Route("/api/live/state", live_state_endpoint, methods=["GET"]),
        Route("/api/live/stream.mjpeg", live_mjpeg_endpoint, methods=["GET"]),
    ]

    if _FRONTEND_DIST_DIR.exists() and _FRONTEND_DIST_DIR.is_dir():
        routes.append(
            Mount("/", app=StaticFiles(directory=str(_FRONTEND_DIST_DIR), html=True), name="spa")
        )

    middleware = [
        Middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_methods=["*"],
            allow_headers=["*"],
        )
    ]

    @asynccontextmanager
    async def _lifespan(_app: Starlette):
        yield
        _LIVE_MANAGER.stop()

    return Starlette(
        routes=routes,
        middleware=middleware,
        lifespan=_lifespan,
    )


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
