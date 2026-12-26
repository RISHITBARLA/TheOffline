"""Unit tests for Phase 2 burst QR capture, quality assessment, selective enhancement & async verification."""

from __future__ import annotations

import json
import tempfile
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from core.config_loader import load_settings
from vision.qr_burst_pipeline import (
    STATUS_AMBIGUOUS_RESULT,
    STATUS_PROCESSING_FAILED,
    STATUS_PROCESSING_TIMEOUT,
    STATUS_QR_DETECTED_NOT_DECODED,
    STATUS_QR_NOT_FOUND,
    STATUS_SUCCESS_SINGLE_IMAGE,
    STATUS_SUCCESS_VERIFIED,
    BackgroundQrBatchWorker,
    BurstCaptureWriter,
    BurstFrameItem,
    FrameDecodeRecord,
    assess_qr_image_quality,
    select_enhancements,
    verify_burst_results,
)
from vision.qr_scanner import QRDecodeResult, QRScanner


def _load_sample_qr(code: str = "42", size: int = 200) -> np.ndarray:
    kit = Path("TheOffline_QR_Kit.zip")
    if kit.is_file():
        with zipfile.ZipFile(kit) as zf:
            img = cv2.imdecode(np.frombuffer(zf.read(f"cards/{code}.png"), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    enc = cv2.QRCodeEncoder_create().encode(code)
    return cv2.resize(enc, (size, size), interpolation=cv2.INTER_NEAREST)


def test_quality_assessment_ranks_clear_above_blurred_and_flags_issues() -> None:
    qr = _load_sample_qr("42", 180)
    clear = np.full((320, 320), 140, dtype=np.uint8)
    clear[70:250, 70:250] = qr
    blurred = cv2.GaussianBlur(clear, (17, 17), 5.0)
    dark = (clear.astype(np.float32) * 0.25).astype(np.uint8)
    glare = np.clip(clear.astype(np.float32) + 120.0, 0, 255).astype(np.uint8)

    q_clear = assess_qr_image_quality(clear, (70, 70, 180, 180), 0.90)
    q_blur = assess_qr_image_quality(blurred, (70, 70, 180, 180), 0.90)
    q_dark = assess_qr_image_quality(dark, (70, 70, 180, 180), 0.90)
    q_glare = assess_qr_image_quality(glare, (70, 70, 180, 180), 0.90)

    assert q_clear.quality_score > q_blur.quality_score
    assert "blur" in q_blur.issues
    assert "underexposed" in q_dark.issues
    assert "glare" in q_glare.issues

    # Selective enhancement picks targeted transforms based on issues
    enh_dark = dict(select_enhancements(dark[70:250, 70:250], q_dark))
    assert "clahe" in enh_dark and "adaptive" in enh_dark
    enh_blur = dict(select_enhancements(blurred[70:250, 70:250], q_blur))
    assert "sharpen" in enh_blur


def test_verify_burst_results_policies() -> None:
    def _rec(img_id: str, payload: str | None, detected: bool = True, dec: str | None = "zxingcpp") -> FrameDecodeRecord:
        return FrameDecodeRecord(
            image_id=img_id,
            qr_detected=detected,
            detection_confidence=0.9 if detected else 0.0,
            qr_bbox=(10, 10, 80, 80) if detected else None,
            quality={"quality_score": 80.0},
            decoded_payload=payload,
            decoder_name=dec if payload else None,
            variant_used="original" if payload else None,
            variants_tried=["original"],
            elapsed_ms=5.0,
        )

    # 1) >= 2 independent images agree -> SUCCESS_VERIFIED
    s_ok = verify_burst_results(
        "m1", "c1", [_rec("i1", "42"), _rec("i2", "42"), _rec("i3", None)],
        total_captured=5, processing_time_ms=10.0, min_verified_images=2,
    )
    assert s_ok.verification_status == STATUS_SUCCESS_VERIFIED
    assert s_ok.decoded_payload == "42"
    assert s_ok.supporting_image_ids == ("i1", "i2")

    # 2) Same image_id repeated (simulating multiple variants of 1 photo) -> STILL SUCCESS_SINGLE_IMAGE!
    s_dup = verify_burst_results(
        "m1", "c2", [_rec("i1", "42"), _rec("i1", "42"), _rec("i2", None)],
        total_captured=5, processing_time_ms=10.0, min_verified_images=2,
    )
    assert s_dup.verification_status == STATUS_SUCCESS_SINGLE_IMAGE
    assert len(s_dup.supporting_image_ids) == 1

    # 3) Conflicting payloads -> AMBIGUOUS_RESULT (never silently pick one!)
    s_amb = verify_burst_results(
        "m1", "c3", [_rec("i1", "42"), _rec("i2", "09")],
        total_captured=5, processing_time_ms=10.0,
    )
    assert s_amb.verification_status == STATUS_AMBIGUOUS_RESULT
    assert s_amb.decoded_payload is None
    assert s_amb.conflicting_payloads == ("09", "42")

    # 4) Detected but not decoded
    s_det = verify_burst_results(
        "m1", "c4", [_rec("i1", None, detected=True), _rec("i2", None, detected=False)],
        total_captured=2, processing_time_ms=10.0,
    )
    assert s_det.verification_status == STATUS_QR_DETECTED_NOT_DECODED

    # 5) Not found
    s_none = verify_burst_results(
        "m1", "c5", [_rec("i1", None, detected=False)],
        total_captured=1, processing_time_ms=10.0,
    )
    assert s_none.verification_status == STATUS_QR_NOT_FOUND

    # 6) Timeout
    s_to = verify_burst_results(
        "m1", "c6", [_rec("i1", None, detected=True)],
        total_captured=5, processing_time_ms=12000.0, timed_out=True,
    )
    assert s_to.verification_status == STATUS_PROCESSING_TIMEOUT


def test_background_worker_saves_originals_verifies_and_handles_overflow() -> None:
    s = load_settings("config/settings.json")
    scanner = QRScanner(s.vision)
    qr = _load_sample_qr("09", 180)
    good = np.full((320, 320), 140, dtype=np.uint8)
    good[70:250, 70:250] = qr
    bad = np.full((320, 320), 140, dtype=np.uint8)

    with tempfile.TemporaryDirectory() as tmp:
        writer = BurstCaptureWriter(Path(tmp), reserve_bytes=0)
        worker = BackgroundQrBatchWorker(
            scanner,
            locator_fn=lambda img: [((60, 60, 200, 200), 0.92)],
            writer=writer,
            max_queue_size=1,
            batch_timeout_s=5.0,
            min_verified_images=2,
        )
        worker.start()
        try:
            items = [
                BurstFrameItem(f"image_{i:03d}", "mission_001", 100.0 + i * 0.1, good if i in (1, 2, 4, 5) else bad,
                               metadata={"altitude_m": 2.2, "gps": [17.283, 78.553]})
                for i in range(1, 7)
            ]
            assert worker.submit_burst("mission_001", "burst_001", items) is True
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and worker.last_summary is None:
                time.sleep(0.05)
            summary = worker.last_summary
            assert summary is not None
            assert summary.verification_status == STATUS_SUCCESS_VERIFIED
            assert summary.decoded_payload == "09"
            assert len(summary.supporting_image_ids) >= 2
            # Verify structured folders & untouched original files
            orig_dir = Path(tmp) / "mission_001" / "qr_capture" / "original"
            res_json = Path(tmp) / "mission_001" / "qr_capture" / "results" / "burst_001.json"
            assert len(list(orig_dir.glob("*.jpg"))) == 6
            assert len(list(orig_dir.glob("*.json"))) == 6
            assert res_json.is_file()
            saved = json.loads(res_json.read_text(encoding="utf-8"))
            assert saved["verification_status"] == STATUS_SUCCESS_VERIFIED
            assert saved["decoded_payload"] == "09"
        finally:
            worker.stop()


def test_background_worker_isolates_exceptions_and_reports_failed() -> None:
    class _BrokenScanner:
        def scan_frame(self, *args, **kwargs):
            raise RuntimeError("boom")

    worker = BackgroundQrBatchWorker(_BrokenScanner(), max_queue_size=2)  # type: ignore[arg-type]
    worker.start()
    try:
        item = BurstFrameItem("img_001", "mission_err", 1.0, np.zeros((100, 100), dtype=np.uint8))
        assert worker.submit_burst("mission_err", "burst_err", [item]) is True
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and worker.get_status()["verification_status"] in ("IDLE", "QUEUED", "PROCESSING"):
            time.sleep(0.05)
        st = worker.get_status()
        assert st["verification_status"] == STATUS_PROCESSING_FAILED
        assert "boom" in (st["failure_reason"] or "")
    finally:
        worker.stop()
