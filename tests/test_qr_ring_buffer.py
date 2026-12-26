"""Automated tests for the 30-slot CircularQrPhotoBuffer and Phase 2 automatic worker handoff."""

from __future__ import annotations

import tempfile
import threading
import time
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import pytest

from vision.qr_burst_pipeline import (
    BackgroundQrBatchWorker,
    BurstFrameItem,
    CircularQrPhotoBuffer,
    QR_BUFFER_CAPACITY,
    STATUS_SUCCESS_VERIFIED,
)
from vision.qr_scanner import QRDecodeResult


def _make_img(seed: int) -> np.ndarray:
    img = np.full((64, 64, 3), seed % 255, dtype=np.uint8)
    cv2.putText(img, str(seed), (4, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255 - (seed % 255), 0, 128), 2)
    return img


def test_ring_buffer_exact_30_slot_replacement_sequence() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        buf = CircularQrPhotoBuffer(tmp, capacity=QR_BUFFER_CAPACITY)
        buf.start_session("mission_001", "session_001")

        metas = {}
        for seq in range(1, 69):
            m = buf.write_photo(_make_img(seq), timestamp_mono=float(seq))
            assert m is not None
            metas[seq] = m

        # Exact required slot & replacement mapping
        assert metas[1].slot_number == 1 and metas[1].filename == "photo_01.jpg" and metas[1].replaced_sequence is None
        assert metas[30].slot_number == 30 and metas[30].filename == "photo_30.jpg" and metas[30].replaced_sequence is None
        assert metas[31].slot_number == 1 and metas[31].replaced_sequence == 1
        assert metas[32].slot_number == 2 and metas[32].replaced_sequence == 2
        assert metas[38].slot_number == 8 and metas[38].replaced_sequence == 8
        assert metas[60].slot_number == 30 and metas[60].replaced_sequence == 30
        assert metas[61].slot_number == 1 and metas[61].replaced_sequence == 31
        assert metas[68].slot_number == 8 and metas[68].replaced_sequence == 38

        # Never more than 30 active JPEG files
        jpgs = sorted(Path(tmp).glob("photo_*.jpg"))
        assert len(jpgs) == 30
        st = buf.get_status()
        assert st["buffer_capacity"] == 30
        assert st["buffer_count"] == 30
        assert st["global_sequence"] == 68
        assert st["latest_slot"] == 8
        assert st["replaced_slot"] == 8
        assert st["replaced_sequence"] == 38


def test_failed_write_preserves_existing_valid_slot() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        buf = CircularQrPhotoBuffer(tmp, capacity=3)
        buf.start_session("m1", "s1")
        m1 = buf.write_photo(_make_img(1))
        assert m1 is not None
        orig_bytes = Path(m1.file_path).read_bytes()

        # Invalid/empty frame must fail cleanly and NOT alter slot 01
        bad = buf.write_photo(np.zeros((0, 0, 3), dtype=np.uint8))
        assert bad is None
        assert Path(m1.file_path).read_bytes() == orig_bytes
        assert buf.get_status()["global_sequence"] == 1


def test_concurrent_reader_never_sees_partial_jpeg() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        buf = CircularQrPhotoBuffer(tmp, capacity=5)
        buf.start_session("m1", "s1")
        stop = threading.Event()
        errors: list[str] = []

        def writer() -> None:
            for i in range(1, 25):
                m = buf.write_photo(_make_img(i))
                if m is None:
                    errors.append(f"write failed {i}")
            stop.set()

        def reader() -> None:
            while not stop.is_set():
                snap = buf.read_snapshot(1)
                if snap is not None:
                    meta, img = snap
                    if img is None or img.shape != (64, 64, 3):
                        errors.append(f"corrupt read {meta.sequence_number}")
                time.sleep(0.002)

        t_w = threading.Thread(target=writer)
        t_r = threading.Thread(target=reader)
        t_r.start()
        t_w.start()
        t_w.join(timeout=5.0)
        t_r.join(timeout=5.0)
        assert not errors


def test_ring_buffer_feeds_background_worker_and_verifies_payload() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        buf = CircularQrPhotoBuffer(Path(tmp) / "ring", capacity=30)
        buf.start_session("mission_001", "cap_001")
        for i in range(1, 5):
            assert buf.write_photo(_make_img(i)) is not None

        fake_scanner = mock.MagicMock()
        fake_scanner.scan_frame.return_value = QRDecodeResult(
            payload="42",
            decoder="zxingcpp",
            variant="gray",
            bbox=(10, 10, 40, 40),
            decode_time_ms=2.0,
        )
        worker = BackgroundQrBatchWorker(scanner=fake_scanner, min_verified_images=2)
        worker.start()
        try:
            items = []
            for meta in buf.list_slots():
                snap = buf.read_snapshot(meta.slot_number)
                assert snap is not None
                items.append(
                    BurstFrameItem(
                        image_id=f"seq_{meta.sequence_number:03d}_slot_{meta.slot_number:02d}",
                        mission_id=meta.mission_id,
                        timestamp_mono=meta.timestamp_mono,
                        image=snap[1],
                        metadata=meta.to_dict(),
                    )
                )
            assert worker.submit_burst("mission_001", "cap_001", items)
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                st = worker.get_status()
                if st.get("verification_status") == STATUS_SUCCESS_VERIFIED:
                    break
                time.sleep(0.05)
            st = worker.get_status()
            assert st["verification_status"] == STATUS_SUCCESS_VERIFIED
            assert st["decoded_payload"] == "42"
        finally:
            worker.stop()
