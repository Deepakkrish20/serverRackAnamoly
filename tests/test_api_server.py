"""Integration tests for the React UI API bridge (api_server.py)."""

import http.client
import json
import socket
import sys
import threading
import time
import unittest
from pathlib import Path

import cv2
import numpy as np
import uvicorn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api_server import create_app


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _make_synthetic_rack_png(altered: bool = False) -> bytes:
    """Create a synthetic server rack image with crisp ORB features encoded as PNG."""
    rng = np.random.default_rng(42)
    img = np.full((360, 480, 3), 26, dtype=np.uint8)

    cv2.rectangle(img, (40, 20), (440, 340), (70, 76, 88), 3)
    for idx in range(6):
        y0 = 36 + idx * 48
        y1 = y0 + 38
        cv2.rectangle(img, (55, y0), (425, y1), (48, 54, 64), -1)
        cv2.rectangle(img, (55, y0), (425, y1), (120, 130, 145), 1)
        for slot in range(12):
            sx = 70 + slot * 20
            cv2.rectangle(img, (sx, y0 + 8), (sx + 12, y1 - 8), (18, 22, 28), -1)
            cv2.circle(img, (sx + 6, y0 + 19), 2, (40, 210, 120), -1)
        cv2.putText(
            img,
            f"SRV-{idx + 1:02d}",
            (330, y0 + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (220, 226, 235),
            1,
            cv2.LINE_AA,
        )

    noise = rng.integers(0, 6, size=img.shape, dtype=np.uint8)
    img = cv2.add(img, noise)

    if altered:
        cv2.rectangle(img, (105, 130), (245, 215), (215, 45, 45), -1)
        cv2.rectangle(img, (115, 140), (235, 205), (255, 230, 60), 2)

    ok, encoded = cv2.imencode(".png", img)
    assert ok, "Failed to encode synthetic PNG"
    return encoded.tobytes()


def _encode_multipart(files: dict[str, tuple[str, bytes, str]]) -> tuple[bytes, str]:
    boundary = "----ServerRackVisionBoundary7d9f2a"
    chunks: list[bytes] = []
    for field, (filename, content, content_type) in files.items():
        chunks.append(f"--{boundary}\r\n".encode("utf-8"))
        chunks.append(
            f'Content-Disposition: form-data; name="{field}"; filename="{filename}"\r\n'.encode("utf-8")
        )
        chunks.append(f"Content-Type: {content_type}\r\n\r\n".encode("utf-8"))
        chunks.append(content)
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


class ApiServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.port = _find_free_port()
        cls.app = create_app()
        config = uvicorn.Config(cls.app, host="127.0.0.1", port=cls.port, log_level="error")
        cls.server = uvicorn.Server(config)
        cls.thread = threading.Thread(target=cls.server.run, daemon=True)
        cls.thread.start()

        deadline = time.time() + 5.0
        while time.time() < deadline:
            try:
                conn = http.client.HTTPConnection("127.0.0.1", cls.port, timeout=1.0)
                conn.request("GET", "/api/health")
                resp = conn.getresponse()
                resp.read()
                conn.close()
                if resp.status == 200:
                    break
            except OSError:
                time.sleep(0.05)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.should_exit = True
        cls.thread.join(timeout=3.0)

    def _get(self, path: str) -> tuple[int, bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5.0)
        conn.request("GET", path)
        resp = conn.getresponse()
        body = resp.read()
        status = resp.status
        conn.close()
        return status, body

    def _post_files(self, path: str, files: dict[str, tuple[str, bytes, str]]) -> tuple[int, dict]:
        body, content_type = _encode_multipart(files)
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10.0)
        conn.request(
            "POST",
            path,
            body=body,
            headers={"Content-Type": content_type},
        )
        resp = conn.getresponse()
        raw = resp.read()
        status = resp.status
        conn.close()
        return status, json.loads(raw.decode("utf-8"))

    def test_health_endpoint(self) -> None:
        status, body = self._get("/api/health")
        self.assertEqual(status, 200)
        payload = json.loads(body.decode("utf-8"))
        self.assertEqual(payload.get("status"), "ok")

    def test_root_serves_react_bundle(self) -> None:
        status, body = self._get("/")
        self.assertEqual(status, 200)
        self.assertIn("ServerRack Vision AI", body.decode("utf-8"))

    def test_inspect_identical_images(self) -> None:
        ref_bytes = _make_synthetic_rack_png(altered=False)
        status, data = self._post_files(
            "/api/inspect",
            {
                "reference": ("ref.png", ref_bytes, "image/png"),
                "inspection": ("insp.png", ref_bytes, "image/png"),
            },
        )
        self.assertEqual(status, 200)
        self.assertTrue(data["success"])
        self.assertEqual(data["status"], "NORMAL")
        self.assertLess(data["anomaly_score"], 5.0)
        self.assertGreater(data["similarity_score"], 0.98)
        self.assertIn("highlighted_image", data["visuals"])
        self.assertIn("csv_content", data["reports"])
        self.assertIn("json_content", data["reports"])

    def test_inspect_altered_image_detects_anomaly(self) -> None:
        ref_bytes = _make_synthetic_rack_png(altered=False)
        insp_bytes = _make_synthetic_rack_png(altered=True)
        status, data = self._post_files(
            "/api/inspect",
            {
                "reference": ("ref.png", ref_bytes, "image/png"),
                "inspection": ("insp.png", insp_bytes, "image/png"),
            },
        )
        self.assertEqual(status, 200)
        self.assertTrue(data["success"])
        self.assertIn(data["status"], {"REVIEW REQUIRED", "HIGH ANOMALY"})
        self.assertGreater(data["anomaly_count"], 0)
        self.assertGreater(len(data["bounding_boxes"]), 0)

    def test_inspect_invalid_file_returns_clean_error(self) -> None:
        status, data = self._post_files(
            "/api/inspect",
            {
                "reference": ("bad.txt", b"not-an-image", "text/plain"),
                "inspection": ("bad2.txt", b"still-not-an-image", "text/plain"),
            },
        )
        self.assertEqual(status, 422)
        self.assertFalse(data["success"])
        self.assertTrue(data.get("error"))

    def test_live_state_endpoint(self) -> None:
        status, body = self._get("/api/live/state")
        self.assertEqual(status, 200)
        data = json.loads(body.decode("utf-8"))
        self.assertIn("is_running", data)
        self.assertIn("saved_alerts_history", data)


if __name__ == "__main__":
    unittest.main()
