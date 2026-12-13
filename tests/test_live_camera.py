"""Unit and integration tests for lag-free Live Camera Monitoring.

Uses a deterministic in-memory fake OpenCV VideoCapture so camera capture,
frame freshness, background inspection, consecutive-frame alert confirmation,
and real detect_anomalies() integration are verified without physical hardware.
"""

from __future__ import annotations

import ast
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from modules.live_camera import (
    LiveCameraConfig,
    LiveCameraError,
    LiveCameraStream,
    LiveInspectionMonitor,
    parse_camera_source,
)


def _make_rack_frame(width: int = 480, height: int = 360, add_change: bool = False) -> np.ndarray:
    """Create a synthetic server-rack BGR frame for deterministic live tests."""
    rng = np.random.default_rng(303)
    img = np.full((height, width, 3), 36, dtype=np.uint8)
    cv2.rectangle(img, (18, 14), (width - 18, height - 14), (115, 120, 130), 2)
    bays = [
        (36, 32, width - 36, 92, "NODE-01", 6),
        (36, 104, width - 36, 164, "NODE-02", 8),
        (36, 176, width - 36, 236, "SWCH-03", 10),
        (36, 248, width - 36, 308, "STOR-04", 5),
    ]
    for idx, (x0, y0, x1, y1, label, ports) in enumerate(bays):
        cv2.rectangle(img, (x0, y0), (x1, y1), (64, 68, 76), -1)
        cv2.rectangle(img, (x0, y0), (x1, y1), (170, 175, 182), 1)
        cv2.putText(
            img, label, (x0 + 10, y0 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 240), 1
        )
        step = max(14, (x1 - x0 - 130) // ports)
        for p in range(ports):
            px = x0 + 95 + p * step
            py = y0 + 12 + (p % 2) * 14
            cv2.rectangle(img, (px, py), (px + 10, py + 10), (20, 22, 26), -1)
            cv2.rectangle(img, (px, py), (px + 10, py + 10), (145, 150, 160), 1)
        cv2.circle(img, (x1 - 20, y0 + 20), 4, (45, 210, 80), -1)
        cv2.line(
            img,
            (x0 + 110 + idx * 25, y1 - 6),
            (x0 + 175 + idx * 30, y0 + 6),
            (170 - idx * 15, 95 + idx * 20, 205),
            2,
        )

    if add_change:
        cv2.rectangle(img, (130, 110), (330, 158), (235, 235, 240), -1)

    noise = rng.integers(-4, 5, size=img.shape, dtype=np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


class _FakeVideoCapture:
    """Thread-safe fake cv2.VideoCapture for deterministic camera testing."""

    def __init__(self, initial_frame: np.ndarray, opened: bool = True, fail_reads: bool = False) -> None:
        self._lock = threading.Lock()
        self._frame = initial_frame.copy()
        self._opened = opened
        self._fail_reads = fail_reads
        self.released = False
        self.props: dict[int, Any] = {}

    def isOpened(self) -> bool:
        return self._opened and not self.released

    def set(self, prop_id: int, value: Any) -> bool:
        self.props[prop_id] = value
        return True

    def set_frame(self, new_frame: np.ndarray) -> None:
        with self._lock:
            self._frame = new_frame.copy()

    def set_fail_reads(self, fail: bool) -> None:
        with self._lock:
            self._fail_reads = fail

    def read(self) -> tuple[bool, Any]:
        time.sleep(0.01)
        with self._lock:
            if not self._opened or self.released or self._fail_reads:
                return False, None
            return True, self._frame.copy()

    def release(self) -> None:
        self.released = True


class TestLiveCameraMonitoring(unittest.TestCase):
    """Verify thread-safe capture, config validation, real engine checks, and cleanup."""

    def test_01_config_validation_and_source_parsing(self) -> None:
        self.assertEqual(parse_camera_source(0), 0)
        self.assertEqual(parse_camera_source("1"), 1)
        self.assertEqual(parse_camera_source("rtsp://cam.local/stream"), "rtsp://cam.local/stream")

        with self.assertRaises(LiveCameraError):
            parse_camera_source("   ")
        with self.assertRaises(LiveCameraError):
            LiveCameraConfig(source=-1).validate()
        with self.assertRaises(LiveCameraError):
            LiveCameraConfig(inspection_interval_sec=0.1).validate()
        with self.assertRaises(LiveCameraError):
            LiveCameraConfig(confirmation_frames=0).validate()

    def test_02_stream_open_failure_and_clean_release(self) -> None:
        ref = _make_rack_frame()
        closed_cap = _FakeVideoCapture(ref, opened=False)
        bad_stream = LiveCameraStream(source=0, capture_factory=lambda _: closed_cap)
        with self.assertRaises(LiveCameraError):
            bad_stream.start()
        self.assertTrue(closed_cap.released)

        cap = _FakeVideoCapture(ref, opened=True)
        stream = LiveCameraStream(source=0, capture_factory=lambda _: cap)
        stream.start()
        try:
            deadline = time.monotonic() + 1.5
            frame = None
            idx = 0
            while time.monotonic() < deadline:
                frame, idx, _, _ = stream.get_latest_frame(max_width=320, max_height=240)
                if frame is not None:
                    break
                time.sleep(0.02)
            self.assertIsNotNone(frame)
            self.assertEqual(frame.shape[:2], (240, 320))
            self.assertGreaterEqual(idx, 1)
        finally:
            stream.stop()

        self.assertFalse(stream.is_running)
        self.assertTrue(cap.released)

    def test_03_stream_handles_disconnect_cleanly(self) -> None:
        ref = _make_rack_frame()
        cap = _FakeVideoCapture(ref, opened=True, fail_reads=True)
        stream = LiveCameraStream(
            source=0,
            max_consecutive_read_failures=3,
            capture_factory=lambda _: cap,
        )
        stream.start()
        try:
            deadline = time.monotonic() + 1.5
            while stream.is_running and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertFalse(stream.is_running)
            self.assertIsNotNone(stream.error)
            self.assertTrue(cap.released)
        finally:
            stream.stop()

    def test_04_monitor_real_engine_confirmation_and_recovery(self) -> None:
        normal_frame = _make_rack_frame(add_change=False)
        anomaly_frame = _make_rack_frame(add_change=True)
        cap = _FakeVideoCapture(normal_frame, opened=True)

        cfg = LiveCameraConfig(
            source=0,
            inspection_interval_sec=0.5,
            confirmation_frames=2,
            analysis_max_width=480,
            analysis_max_height=360,
        )
        monitor = LiveInspectionMonitor(config=cfg, capture_factory=lambda _: cap)
        monitor.start()
        try:
            # Wait for first frame before capturing reference
            deadline = time.monotonic() + 1.5
            while monitor.get_state().latest_preview_bgr is None and time.monotonic() < deadline:
                time.sleep(0.02)

            ref_captured = monitor.capture_reference_from_stream()
            self.assertEqual(ref_captured.shape[:2], (360, 480))

            # Pass 1: Normal scene -> NORMAL, no alert
            snap1 = monitor.trigger_immediate_inspection()
            self.assertIsNotNone(snap1)
            self.assertEqual(snap1.effective_status, "NORMAL")
            self.assertFalse(snap1.confirmed_alert)
            self.assertEqual(snap1.consecutive_anomaly_count, 0)

            # Inject anomaly -> 1st detection pending confirmation (1/2)
            cap.set_frame(anomaly_frame)
            time.sleep(0.05)
            snap2 = monitor.trigger_immediate_inspection()
            self.assertIsNotNone(snap2)
            self.assertIn(snap2.effective_status, ("REVIEW REQUIRED", "HIGH ANOMALY"))
            self.assertEqual(snap2.consecutive_anomaly_count, 1)
            self.assertFalse(snap2.confirmed_alert)

            # Wait for next frame index -> 2nd consecutive anomaly confirms alert (2/2)
            time.sleep(0.05)
            snap3 = monitor.trigger_immediate_inspection()
            self.assertIsNotNone(snap3)
            self.assertEqual(snap3.consecutive_anomaly_count, 2)
            self.assertTrue(snap3.confirmed_alert)
            self.assertIn("Confirmed", snap3.alert_message or "")

            # Recover back to normal -> streak resets to 0
            cap.set_frame(normal_frame)
            time.sleep(0.05)
            snap4 = monitor.trigger_immediate_inspection()
            self.assertIsNotNone(snap4)
            self.assertEqual(snap4.effective_status, "NORMAL")
            self.assertEqual(snap4.consecutive_anomaly_count, 0)
            self.assertFalse(snap4.confirmed_alert)
        finally:
            monitor.stop()

        self.assertFalse(monitor.is_running)
        self.assertTrue(cap.released)

    def test_05_live_camera_module_is_streamlit_independent(self) -> None:
        source_path = Path(__file__).resolve().parents[1] / "modules" / "live_camera.py"
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
        imported_roots = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported_roots.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_roots.add(node.module.split(".")[0])
        self.assertNotIn("streamlit", imported_roots)

    def test_06_full_automatic_baseline_inspection_and_alert_export(self) -> None:
        """Auto-captures baseline on start, inspects automatically, and saves alert reports."""
        normal_frame = _make_rack_frame(add_change=False)
        anomaly_frame = _make_rack_frame(add_change=True)
        cap = _FakeVideoCapture(normal_frame, opened=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "alert_out"
            baseline_file = Path(tmpdir) / "baseline.png"

            cfg = LiveCameraConfig(
                source=0,
                inspection_interval_sec=0.5,
                confirmation_frames=2,
                analysis_max_width=480,
                analysis_max_height=360,
                auto_capture_baseline=True,
                warmup_delay_sec=0.05,
                baseline_save_path=baseline_file,
                auto_save_alert_reports=True,
                alert_output_dir=out_dir,
                alert_save_cooldown_sec=30.0,
            )
            monitor = LiveInspectionMonitor(config=cfg, capture_factory=lambda _: cap)
            monitor.start()
            try:
                # 1. Wait for automatic baseline capture + first automatic NORMAL snapshot
                deadline = time.monotonic() + 4.0
                state = monitor.get_state()
                while time.monotonic() < deadline:
                    state = monitor.get_state()
                    if (
                        state.reference_bgr is not None
                        and state.latest_snapshot is not None
                        and state.latest_snapshot.effective_status == "NORMAL"
                    ):
                        break
                    time.sleep(0.05)

                self.assertIsNotNone(state.reference_bgr)
                self.assertEqual(state.baseline_source, "Auto-Captured")
                self.assertIsNotNone(state.latest_snapshot)
                self.assertEqual(state.latest_snapshot.effective_status, "NORMAL")
                self.assertEqual(len(state.saved_alerts_history), 0)

                # Save baseline to disk and verify reload
                saved_baseline = monitor.save_reference_baseline(baseline_file)
                self.assertTrue(saved_baseline.exists())

                # 2. Switch live feed to anomalous frame and wait for auto confirmation + auto export
                cap.set_frame(anomaly_frame)
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    state = monitor.get_state()
                    if state.saved_alerts_history:
                        break
                    time.sleep(0.05)

                self.assertEqual(len(state.saved_alerts_history), 1)
                alert_rec = state.saved_alerts_history[0]
                self.assertTrue(Path(alert_rec.csv_path).exists())
                self.assertTrue(Path(alert_rec.json_path).exists())
                self.assertIsNotNone(alert_rec.image_path)
                self.assertTrue(Path(alert_rec.image_path).exists())
                payload = json.loads(Path(alert_rec.json_path).read_text(encoding="utf-8"))
                self.assertIn(
                    payload["final_inspection_status"], ("REVIEW REQUIRED", "HIGH ANOMALY")
                )
            finally:
                monitor.stop()

            # 3. Verify auto_load_saved_baseline loads saved baseline immediately on start
            cap2 = _FakeVideoCapture(normal_frame, opened=True)
            cfg_reload = LiveCameraConfig(
                source=0,
                inspection_interval_sec=0.5,
                confirmation_frames=1,
                analysis_max_width=480,
                analysis_max_height=360,
                auto_capture_baseline=False,
                baseline_save_path=baseline_file,
                auto_load_saved_baseline=True,
            )
            mon2 = LiveInspectionMonitor(config=cfg_reload, capture_factory=lambda _: cap2)
            mon2.start()
            try:
                st2 = mon2.get_state()
                self.assertIsNotNone(st2.reference_bgr)
                self.assertEqual(st2.baseline_source, "Saved Baseline")
            finally:
                mon2.stop()


if __name__ == "__main__":
    unittest.main()
