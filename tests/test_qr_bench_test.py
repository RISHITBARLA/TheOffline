"""Automated tests for safe manual QR_BENCH_TEST (zero MAVLink, zero arming)."""

from __future__ import annotations

import ast
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from core.config_loader import load_settings
from tools.qr_bench_test import run_qr_bench_test
from vision.qr_scanner import QRScanner


def _make_qr_bgr(payload: str, size: int = 360) -> np.ndarray | None:
    try:
        import qrcode  # type: ignore

        qr = qrcode.QRCode(border=4)
        qr.add_data(payload)
        qr.make(fit=True)
        pil = qr.make_image(fill_color="black", back_color="white").convert("RGB")
        arr = np.array(pil)
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        return cv2.resize(bgr, (size, size), interpolation=cv2.INTER_NEAREST)
    except Exception:
        return None


def test_qr_bench_test_has_no_mavlink_or_arming_imports() -> None:
    src = Path("tools/qr_bench_test.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "pymavlink" not in alias.name
                assert "flight." not in alias.name
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert "pymavlink" not in mod
            assert not mod.startswith("flight")


def test_qr_bench_test_saves_originals_ranks_best_and_decodes_real_qr() -> None:
    qr_img = _make_qr_bgr("DRONE_TEST_001")
    if qr_img is None:
        pytest.skip("qrcode library not installed in this environment")

    settings = load_settings("config/settings.json")
    sc = QRScanner(settings.vision)
    # Mix blurred images with sharp originals to verify best-image ranking + fallback
    blur = cv2.GaussianBlur(qr_img, (21, 21), 8.0)
    frames = [blur, qr_img, blur, qr_img, qr_img, qr_img]

    with tempfile.TemporaryDirectory() as tmp:
        report = run_qr_bench_test(
            output_root=tmp,
            count=6,
            interval_ms=50,
            expected_payload="DRONE_TEST_001",
            scanner=sc,
            frames_override=frames,
        )
        assert report["mavlink_commands_issued"] == 0
        assert report["armed"] is False
        assert report["captured_count"] == 6
        assert report["decoded_payload"] == "DRONE_TEST_001"
        assert report["expected_match"] is True
        assert report["verification_status"] in ("SUCCESS_VERIFIED", "SUCCESS_SINGLE_IMAGE")

        orig_files = sorted(Path(report["original_dir"]).glob("qr_*.jpg"))
        assert len(orig_files) == 6
        report_file = Path(report["session_dir"]) / "results" / "report.json"
        assert report_file.is_file()
        loaded = json.loads(report_file.read_text(encoding="utf-8"))
        assert loaded["decoded_payload"] == "DRONE_TEST_001"


def test_qr_bench_test_reports_failure_honestly_on_blank_frames() -> None:
    settings = load_settings("config/settings.json")
    sc = QRScanner(settings.vision)
    blank = [np.full((240, 320, 3), 230, np.uint8) for _ in range(5)]

    with tempfile.TemporaryDirectory() as tmp:
        report = run_qr_bench_test(
            output_root=tmp,
            count=5,
            interval_ms=50,
            expected_payload="DRONE_TEST_001",
            scanner=sc,
            frames_override=blank,
        )
        assert report["decoded_payload"] is None
        assert report["expected_match"] is None
        assert report["captured_count"] == 5
        assert report["bench_status"] == "DECODING_FAILED"
        assert report["verification_status"] in ("QR_NOT_FOUND", "QR_DETECTED_NOT_DECODED")


def test_qr_bench_test_calls_start_stream_and_decodes_from_camera() -> None:
    qr_img = _make_qr_bgr("DRONE_TEST_001")
    if qr_img is None:
        pytest.skip("qrcode library not installed in this environment")

    class _FakeFrame:
        def __init__(self, img: np.ndarray) -> None:
            self.image = img
            self.main_y = None
            self.width = img.shape[1]
            self.height = img.shape[0]
            self.stream_mode = "lores"
            self.exposure_time_us = 2500
            self.analogue_gain = 1.5
            self.sharpness = 200.0

    class _FakeFastCamera:
        def __init__(self, img: np.ndarray) -> None:
            self._img = img
            self.is_open = True
            self.is_streaming = False
            self.start_calls = 0
            self.stop_calls = 0

        def start_stream(self) -> None:
            self.start_calls += 1
            self.is_streaming = True

        def stop_stream(self) -> None:
            self.stop_calls += 1
            self.is_streaming = False

        def get_latest(self, timeout_s: float = 0.1):
            return _FakeFrame(self._img) if self.is_streaming else None

        def get_latest_frame(self, timeout_s: float = 0.2):
            return _FakeFrame(self._img) if self.is_streaming else None

        def get_status(self) -> dict:
            return {"is_open": self.is_open, "is_streaming": self.is_streaming, "measured_fps": 30.0}

    cam = _FakeFastCamera(qr_img)
    settings = load_settings("config/settings.json")
    sc = QRScanner(settings.vision)
    with tempfile.TemporaryDirectory() as tmp:
        report = run_qr_bench_test(
            output_root=tmp,
            count=6,
            interval_ms=50,
            expected_payload="DRONE_TEST_001",
            camera=cam,
            scanner=sc,
        )
        assert cam.start_calls == 1
        assert report["bench_status"] == "SUCCESS"
        assert report["captured_count"] == 6
        assert report["decoded_payload"] == "DRONE_TEST_001"
        assert report["expected_match"] is True
        assert all(r["reopen_verified"] for r in report["capture_records"])


def test_qr_bench_test_reports_frame_timeout_when_camera_returns_none() -> None:
    class _EmptyCam:
        is_open = True
        is_streaming = False

        def start_stream(self) -> None:
            self.is_streaming = True

        def get_latest(self, timeout_s: float = 0.1):
            return None

        def get_latest_frame(self, timeout_s: float = 0.2):
            return None

        def get_status(self) -> dict:
            return {"is_open": True, "is_streaming": True, "measured_fps": 0.0}

    settings = load_settings("config/settings.json")
    sc = QRScanner(settings.vision)
    with tempfile.TemporaryDirectory() as tmp:
        report = run_qr_bench_test(output_root=tmp, count=3, interval_ms=50, camera=_EmptyCam(), scanner=sc)
        assert report["bench_status"] == "FRAME_TIMEOUT"
        assert report["captured_count"] == 0
        assert report["decoded_payload"] is None
