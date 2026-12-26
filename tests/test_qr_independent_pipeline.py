"""Comprehensive 10-case automated test suite for the independent QR pipeline."""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import pytest

from core.config_loader import load_settings
from tools import qr_bench_test
from vision.qr_scanner import QRScanner


def _make_qr(payload: str, size: int = 320) -> np.ndarray | None:
    try:
        import qrcode  # type: ignore

        qr = qrcode.QRCode(border=4)
        qr.add_data(payload)
        qr.make(fit=True)
        arr = np.array(qr.make_image(fill_color="black", back_color="white").convert("RGB"))
        return cv2.resize(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), (size, size), interpolation=cv2.INTER_NEAREST)
    except Exception:
        return None


def _scanner() -> QRScanner:
    return QRScanner(load_settings("config/settings.json").vision)


def test_1_known_payload_12() -> None:
    im = _make_qr("12")
    if im is None:
        pytest.skip("qrcode missing")
    res = _scanner().scan_frame(im)
    assert res is not None and res.payload == "12"


def test_2_unrelated_payload_not_hardcoded() -> None:
    im = _make_qr("SKYCON_XYZ_99")
    if im is None:
        pytest.skip("qrcode missing")
    res = _scanner().scan_frame(im)
    assert res is not None and res.payload == "SKYCON_XYZ_99"


def test_3_perspective_distorted_qr() -> None:
    im = _make_qr("PERSP_TEST_42", 360)
    if im is None:
        pytest.skip("qrcode missing")
    h, w = im.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[50, 40], [w - 50, 40], [w - 10, h - 90], [10, h - 90]])
    warped = cv2.warpPerspective(im, cv2.getPerspectiveTransform(src, dst), (w, h), borderValue=(255, 255, 255))
    res = _scanner().scan_frame(warped)
    assert res is not None and res.payload == "PERSP_TEST_42"


def test_4_low_contrast_qr() -> None:
    im = _make_qr("LOW_CONTRAST_7")
    if im is None:
        pytest.skip("qrcode missing")
    lc = cv2.convertScaleAbs(im, alpha=0.35, beta=90)
    res = _scanner().scan_frame(lc)
    assert res is not None and res.payload == "LOW_CONTRAST_7"


def test_5_rotated_qr() -> None:
    im = _make_qr("ROT_90_OK")
    if im is None:
        pytest.skip("qrcode missing")
    rot = cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE)
    res = _scanner().scan_frame(rot)
    assert res is not None and res.payload == "ROT_90_OK"


def test_6_inverted_qr() -> None:
    im = _make_qr("INVERTED_OK")
    if im is None:
        pytest.skip("qrcode missing")
    inv = cv2.bitwise_not(im)
    res = _scanner().scan_frame(inv)
    assert res is not None and res.payload == "INVERTED_OK"


def test_7_invalid_empty_image() -> None:
    assert _scanner().scan_frame(np.zeros((0, 0, 3), dtype=np.uint8)) is None


def test_8_image_without_qr() -> None:
    blank = np.full((240, 320, 3), 220, dtype=np.uint8)
    assert _scanner().scan_frame(blank) is None


def test_9_heavily_obscured_qr_returns_none_not_invented() -> None:
    im = _make_qr("OBSCURED_TEST")
    if im is None:
        pytest.skip("qrcode missing")
    # Cover 75% of the QR including two finder patterns
    damaged = im.copy()
    damaged[:240, :240] = 255
    assert _scanner().scan_frame(damaged) is None


def test_10_replay_mode_never_opens_camera_and_decodes_real_pi_session_006() -> None:
    s006 = Path("results/pi_session_006/session_006/qr_capture/original")
    if not s006.is_dir():
        pytest.skip("session_006 archive not present locally")
    with tempfile.TemporaryDirectory() as tmp:
        with mock.patch.object(qr_bench_test, "create_camera", side_effect=AssertionError("camera MUST NOT open in replay mode")):
            rc = qr_bench_test.main(["--from-dir", str(s006), "--count", "6", "--expected", "12", "--output-root", tmp])
        assert rc == 0
