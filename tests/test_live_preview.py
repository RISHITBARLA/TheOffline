"""Unit tests for Stage 4 local live MJPEG preview and QR overlay tool."""

from __future__ import annotations

import unittest
from unittest import mock

from core.config_loader import load_settings
from tools.live_preview import PreviewPipeline, annotate_preview_frame
from vision.box_detection import BoxCandidate, ConfirmedBoxResult
from vision.camera import CapturedFrame
from vision.qr_scanner import QRDecodeResult


class FakePreviewImage:
    """Minimal image array stand-in supporting .shape and .copy()."""

    def __init__(self, width: int = 640, height: int = 480) -> None:
        self.shape = (height, width, 3)

    def copy(self) -> "FakePreviewImage":
        return FakePreviewImage(self.shape[1], self.shape[0])


class LivePreviewTest(unittest.TestCase):
    """Verify preview frame annotation and full-res still scan endpoint logic."""

    def test_annotate_preview_frame_draws_qr_overlay_and_banner(self) -> None:
        fake_cv2 = mock.MagicMock()
        img = FakePreviewImage(640, 480)
        qr = QRDecodeResult(
            payload="BOX-42",
            decoder="pyzbar",
            variant="gray",
            bbox=(100, 120, 80, 80),
            polygon=[(100, 120), (180, 120), (180, 200), (100, 200)],
            decode_time_ms=14.2,
        )

        with mock.patch("tools.live_preview.cv2", fake_cv2):
            out = annotate_preview_frame(
                img,
                qr_result=qr,
                stream_fps=15.0,
                qr_scan_ms=14.2,
                exposure_us=4000,
                analogue_gain=2.0,
            )

        self.assertIsInstance(out, FakePreviewImage)
        # 2 crosshair lines + 4 polygon edges = 6 line calls
        self.assertEqual(fake_cv2.line.call_count, 6)
        self.assertEqual(fake_cv2.putText.call_count, 2)

    def test_annotate_preview_frame_draws_box_and_a3_overlay(self) -> None:
        fake_cv2 = mock.MagicMock()
        img = FakePreviewImage(640, 480)
        box_state = ConfirmedBoxResult(
            confirmed=True,
            hits=3,
            window_size=5,
            seen_in_current_frame=True,
            candidate=BoxCandidate(
                bbox=(150, 120, 200, 160),
                center_px=(250.0, 200.0),
                confidence=0.92,
                source="classical_a3_box",
                a3_sheet_bbox=(190, 150, 90, 64),
            ),
        )
        with mock.patch("tools.live_preview.cv2", fake_cv2):
            annotate_preview_frame(
                img,
                qr_result=None,
                stream_fps=15.0,
                box_state=box_state,
                offset_label="fwd=+0.20m right=-0.15m @3.0m",
            )
        # 1 banner bar + 1 outer box + 1 A3 sheet = 3 rectangle calls
        self.assertEqual(fake_cv2.rectangle.call_count, 3)
        self.assertEqual(fake_cv2.putText.call_count, 2)

    def test_pipeline_scan_full_res_still_returns_json_dict(self) -> None:
        settings = load_settings("config/settings.json")
        fake_cam = mock.MagicMock()
        fake_cam.capture_full_res_still.return_value = CapturedFrame(
            image=FakePreviewImage(4056, 3040),
            timestamp_mono=10.0,
            width=4056,
            height=3040,
            stream_mode="full_still",
        )
        fake_scanner = mock.MagicMock()
        fake_scanner.scan_frame.return_value = QRDecodeResult(
            payload="STILL-99",
            decoder="pyzbar",
            variant="clahe",
            bbox=(500, 500, 200, 200),
            decode_time_ms=42.5,
        )

        pipeline = PreviewPipeline(fake_cam, fake_scanner)
        result = pipeline.scan_full_res_still()
        self.assertTrue(result["decoded"])
        self.assertEqual(result["payload"], "STILL-99")
        self.assertEqual(result["width"], 4056)
        self.assertEqual(result["height"], 3040)


if __name__ == "__main__":
    unittest.main()
