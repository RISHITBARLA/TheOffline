"""Unit tests for Task 6 offline annotated RunRecorder and review_run tool."""

from __future__ import annotations

import dataclasses
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from core.config_loader import load_settings
from navigation.boundary_manager import BoundaryDefinition, BoundaryManager
from navigation.coverage_map import CoverageMap
from navigation.geo import GeoOrigin, LocalPointNE, local_ne_to_gps
from tools.review_run import export_html_player, list_runs, load_run_records, summarize_run
from vision.box_detection import BoxCandidate, ConfirmedBoxResult
from vision.recorder import RecordedFrameData, RunRecorder, cv2 as recorder_cv2


class _FakeImage:
    def __init__(self, width: int = 640, height: int = 480) -> None:
        self.shape = (height, width, 3)

    def copy(self) -> "_FakeImage":
        return _FakeImage(self.shape[1], self.shape[0])


class RunRecorderAndReviewTest(unittest.TestCase):
    """Verify non-blocking queue drops, annotated overlays, SD run dirs, and laptop review."""

    def setUp(self) -> None:
        self.settings = load_settings("config/settings.json")
        origin = GeoOrigin(12.9716, 77.5946)
        corners = [
            local_ne_to_gps(n, e, origin)
            for n, e in ((0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (0.0, 20.0))
        ]
        bdef = BoundaryDefinition(shape="polygon", polygon_vertices_gps=tuple(corners))
        bm = BoundaryManager(bdef, margin_m=2.0, origin=origin)
        nav_cfg = dataclasses.replace(self.settings.navigation, coverage_cell_size_m=4.0)
        self.cmap = CoverageMap(bm, self.settings.camera, nav_cfg)
        self.cmap.mark_observed(6.0, 6.0, altitude_m=5.0)

    def test_recorder_writes_sequential_run_overlays_and_metadata(self) -> None:
        fake_cv2 = mock.MagicMock()
        fake_cv2.FONT_HERSHEY_SIMPLEX = 0
        with tempfile.TemporaryDirectory() as tmp:
            log_cfg = dataclasses.replace(self.settings.logging, log_dir=Path(tmp) / "logs")
            mis_cfg = dataclasses.replace(
                self.settings.mission,
                recorder_fps=30.0,
                recorder_format="jpeg",
                recorder_queue_size=4,
            )

            def writer(path: Path, _img: object, _q: int) -> bool:
                path.write_bytes(b"\xff\xd8\xff\xe0FAKEJPEG")
                return True

            rec = RunRecorder(
                log_cfg,
                mis_cfg,
                reserve_voltage_v=self.settings.safety.min_battery_voltage_v,
                cv2_mod=fake_cv2,
                frame_writer=writer,
            )
            run_dir = rec.start()
            self.assertIsNotNone(run_dir)
            assert run_dir is not None
            self.assertEqual(run_dir.name, "run_0001")

            box_state = ConfirmedBoxResult(
                confirmed=True,
                hits=3,
                window_size=5,
                seen_in_current_frame=True,
                candidate=BoxCandidate(
                    bbox=(100, 120, 140, 100),
                    center_px=(170.0, 170.0),
                    confidence=0.88,
                    source="classical_a3_box",
                    a3_sheet_bbox=(120, 135, 80, 56),
                ),
            )
            cov_snap = self.cmap.grid_snapshot(LocalPointNE(6.0, 6.0))
            t0 = time.monotonic()
            ok = rec.enqueue(
                RecordedFrameData(
                    image=_FakeImage(),
                    timestamp_mono=t0,
                    mission_state="MISSION_COMPLETE",
                    altitude_m=5.2,
                    battery_v=11.75,
                    battery_pct=82,
                    box_state=box_state,
                    decoded_qr_text="COMP:42",
                    two_digit_code="42",
                    coverage=cov_snap,
                    ground_offset_label="fwd=+0.1m right=-0.2m",
                )
            )
            self.assertTrue(ok)
            rec.close()

            self.assertEqual(rec.written_frames, 1)
            self.assertEqual(rec.dropped_frames, 0)
            self.assertTrue((run_dir / "frames" / "frame_000001.jpg").is_file())

            # Verify HUD text calls include all required fields
            put_texts = [call.args[1] for call in fake_cv2.putText.call_args_list]
            joined = " || ".join(put_texts)
            self.assertIn("STATE:MISSION_COMPLETE", joined)
            self.assertIn("ALT:5.2m", joined)
            self.assertIn("BATT:11.75V(82%)", joined)
            self.assertIn("conf=0.88", joined)
            self.assertIn("QR:COMP:42 -> CODE:42", joined)
            self.assertIn("COV ", joined)

            # Verify review_run list, summary, and offline HTML export
            runs = list_runs(log_cfg.log_dir / "runs")
            self.assertEqual([r.name for r in runs], ["run_0001"])
            rows = load_run_records(run_dir)
            self.assertEqual(len(rows), 1)
            summary = summarize_run(run_dir)
            self.assertEqual(summary["two_digit_code"], "42")
            self.assertEqual(summary["decoded_qr_text"], "COMP:42")
            self.assertEqual(summary["first_box_confirmed_frame"], 1)

            html_path = export_html_player(run_dir, Path(tmp) / "player.html")
            html_text = html_path.read_text(encoding="utf-8")
            self.assertIn("data:image/jpeg;base64,", html_text)
            self.assertIn("COMP:42", html_text)

    def test_recorder_bounded_queue_drops_frames_without_blocking(self) -> None:
        fake_cv2 = mock.MagicMock()
        fake_cv2.FONT_HERSHEY_SIMPLEX = 0
        started_writing = threading.Event()
        release_writer = threading.Event()

        def slow_writer(path: Path, _img: object, _q: int) -> bool:
            started_writing.set()
            release_writer.wait(timeout=2.0)
            path.write_bytes(b"JPG")
            return True

        with tempfile.TemporaryDirectory() as tmp:
            log_cfg = dataclasses.replace(self.settings.logging, log_dir=Path(tmp) / "logs")
            mis_cfg = dataclasses.replace(
                self.settings.mission,
                recorder_fps=100.0,
                recorder_format="jpeg",
                recorder_queue_size=2,
            )
            rec = RunRecorder(log_cfg, mis_cfg, cv2_mod=fake_cv2, frame_writer=slow_writer)
            rec.start()
            try:
                t0 = time.monotonic()
                rec.enqueue(RecordedFrameData(image=_FakeImage(), timestamp_mono=t0, mission_state="SEARCHING"))
                self.assertTrue(started_writing.wait(timeout=1.0))

                # Flood queue with 8 frames while writer is blocked -> must NOT block and must drop overflow
                enqueue_t0 = time.monotonic()
                for idx in range(1, 9):
                    rec.enqueue(
                        RecordedFrameData(
                            image=_FakeImage(),
                            timestamp_mono=t0 + idx * 0.02,
                            mission_state="SEARCHING",
                        )
                    )
                self.assertLess(time.monotonic() - enqueue_t0, 0.2)
                self.assertGreater(rec.dropped_frames, 0)
            finally:
                release_writer.set()
                rec.close()

            info = json.loads((rec.run_dir / "run_info.json").read_text(encoding="utf-8"))
            self.assertGreater(info["dropped_frames"], 0)

    @unittest.skipIf(recorder_cv2 is None, "OpenCV/NumPy available on Raspberry Pi")
    def test_real_cv2_jpeg_record_and_review(self) -> None:
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            log_cfg = dataclasses.replace(self.settings.logging, log_dir=Path(tmp) / "logs")
            mis_cfg = dataclasses.replace(self.settings.mission, recorder_fps=20.0, recorder_format="jpeg")
            rec = RunRecorder(log_cfg, mis_cfg, reserve_voltage_v=self.settings.safety.min_battery_voltage_v)
            run_dir = rec.start()
            assert run_dir is not None
            img = np.zeros((480, 640, 3), dtype=np.uint8)
            img[:] = (40, 80, 40)
            cov_snap = self.cmap.grid_snapshot(LocalPointNE(6.0, 6.0))
            t0 = time.monotonic()
            for i in range(3):
                rec.enqueue(
                    RecordedFrameData(
                        image=img,
                        timestamp_mono=t0 + i * 0.1,
                        mission_state="SEARCHING",
                        altitude_m=6.0,
                        battery_v=11.6,
                        coverage=cov_snap,
                    )
                )
            rec.close()

            self.assertEqual(rec.written_frames, 3)
            out_html = export_html_player(run_dir, Path(tmp) / "real_review.html")
            self.assertTrue(out_html.is_file())


if __name__ == "__main__":
    unittest.main()
