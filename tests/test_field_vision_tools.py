"""Unit tests for Task 8 outdoor vision capture (field_capture) and CSV evaluation (detector_eval)."""

from __future__ import annotations

import csv
import dataclasses
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from core.config_loader import load_settings
from flight.telemetry import TelemetryStore
from tests.test_pixhawk_and_telemetry import FakeMavMsg
from tools.detector_eval import (
    bbox_iou,
    cv2 as eval_cv2,
    evaluate_dataset,
    format_eval_report,
    load_labels_csv,
)
from tools.field_capture import allocate_session_dir, capture_field_session
from vision.box_detection import BoxCandidate, ClassicalBoxDetector
from vision.camera import CapturedFrame


class _FakeImg:
    def __init__(self, w: int = 640, h: int = 480) -> None:
        self.shape = (h, w, 3)


class FieldVisionToolsTest(unittest.TestCase):
    """Verify field_capture session recording and detector_eval CSV reporting."""

    def setUp(self) -> None:
        self.settings = load_settings("config/settings.json")

    def test_field_capture_saves_lores_stills_metadata_and_labels_template(self) -> None:
        fake_cam = mock.MagicMock()
        t0 = time.monotonic()
        frames = [
            CapturedFrame(_FakeImg(640, 480), t0 + 0.1, 640, 480, "lores", {"ExposureTime": 4000, "AnalogueGain": 2.0}),
            CapturedFrame(_FakeImg(640, 480), t0 + 0.2, 640, 480, "lores", {"ExposureTime": 4000, "AnalogueGain": 2.0}),
            CapturedFrame(_FakeImg(640, 480), t0 + 0.3, 640, 480, "lores", {"ExposureTime": 4000, "AnalogueGain": 2.0}),
        ]
        idx = {"i": 0}

        def next_frame(timeout_s: float = 0.5) -> CapturedFrame:
            del timeout_s
            cur = frames[min(idx["i"], len(frames) - 1)]
            idx["i"] += 1
            return cur

        fake_cam.get_latest_frame.side_effect = next_frame
        fake_cam.capture_full_res_still.return_value = CapturedFrame(
            _FakeImg(4056, 3040), t0 + 0.25, 4056, 3040, "full_still", {}
        )

        store = TelemetryStore(target_system=1)
        store.handle_message(
            FakeMavMsg(
                "GLOBAL_POSITION_INT",
                time_boot_ms=5000,
                lat=129716000,
                lon=775946000,
                alt=900000,
                relative_alt=4500,
                vx=0,
                vy=0,
                vz=0,
                hdg=0,
            )
        )

        det = mock.MagicMock()
        det.is_calibrated = False
        det.detect.return_value = [
            BoxCandidate(
                bbox=(200, 150, 120, 100),
                center_px=(260.0, 200.0),
                confidence=0.86,
                source="classical_a3_box",
                a3_sheet_bbox=(220, 170, 80, 56),
            )
        ]

        with tempfile.TemporaryDirectory() as tmp:
            sess_dir = allocate_session_dir(Path(tmp) / "field_captures")
            self.assertEqual(sess_dir.name, "session_0001")

            def fake_save(_frame: CapturedFrame, path: Path, jpeg_quality: int = 95) -> Path:
                del jpeg_quality
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"JPG")
                return path

            with mock.patch("tools.field_capture.save_frame", side_effect=fake_save):
                summary = capture_field_session(
                    camera=fake_cam,
                    settings=self.settings,
                    session_dir=sess_dir,
                    duration_s=0.35,
                    save_hz=20.0,
                    still_every=2,
                    surface="grass",
                    default_label="1",
                    telemetry=store,
                    detector=det,
                )

            self.assertGreaterEqual(summary.lores_count, 2)
            self.assertGreaterEqual(summary.still_count, 1)
            self.assertEqual(summary.detected_frames, summary.lores_count)

            meta_lines = [
                json.loads(line)
                for line in summary.metadata_jsonl.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            lores_rows = [r for r in meta_lines if r["type"] == "lores"]
            still_rows = [r for r in meta_lines if r["type"] == "still"]
            self.assertEqual(len(lores_rows), summary.lores_count)
            self.assertEqual(len(still_rows), summary.still_count)
            self.assertAlmostEqual(lores_rows[0]["altitude_m"], 4.5, places=2)
            self.assertEqual(lores_rows[0]["surface"], "grass")

            with summary.labels_csv.open("r", encoding="utf-8") as fp:
                csv_rows = list(csv.DictReader(fp))
            self.assertEqual(len(csv_rows), summary.lores_count)
            self.assertEqual(csv_rows[0]["has_box"], "1")
            self.assertEqual(csv_rows[0]["surface"], "grass")

            prefixed_dir = Path(tmp) / "sand_brown_s01"
            with mock.patch("tools.field_capture.save_frame", side_effect=fake_save):
                capture_field_session(
                    camera=fake_cam,
                    settings=self.settings,
                    session_dir=prefixed_dir,
                    duration_s=0.12,
                    save_hz=20.0,
                    still_every=0,
                    surface="sand",
                    file_prefix="sand_brown_s01",
                    detector=det,
                )
            self.assertTrue((prefixed_dir / "lores" / "sand_brown_s01_f00001.jpg").is_file())

    def test_detector_eval_confusion_surface_breakdown_and_iou(self) -> None:
        self.assertAlmostEqual(bbox_iou((0, 0, 10, 10), (5, 0, 10, 10)), 50.0 / 150.0, places=5)

        with tempfile.TemporaryDirectory() as tmp:
            img_dir = Path(tmp) / "images"
            img_dir.mkdir()
            for fname in ("g_pos_hit.jpg", "g_pos_miss.jpg", "c_neg_ok.jpg", "c_neg_fp.jpg", "unlabeled.jpg"):
                (img_dir / fname).write_bytes(b"IMG")

            labels_csv = Path(tmp) / "labels.csv"
            labels_csv.write_text(
                "filename,has_box,x,y,w,h,surface,distance_m\n"
                "g_pos_hit.jpg,1,100,100,120,100,grass,3.5\n"
                "g_pos_miss.jpg,1,100,100,120,100,grass,6\n"
                "c_neg_ok.jpg,0,,,, ,concrete\n"
                "c_neg_fp.jpg,0,,,, ,concrete\n"
                "unlabeled.jpg,,,,, ,grass\n",
                encoding="utf-8",
            )

            rows, skipped = load_labels_csv(labels_csv)
            self.assertEqual(len(rows), 4)
            self.assertEqual(skipped, 1)

            def fake_detect(img: object) -> list[BoxCandidate]:
                name = str(img)
                if "g_pos_hit" in name:
                    return [BoxCandidate((105, 102, 110, 95), (160.0, 150.0), 0.90, "classical_a3_box")]
                if "c_neg_fp" in name:
                    return [BoxCandidate((20, 20, 80, 60), (60.0, 50.0), 0.65, "classical_a3")]
                return []

            det = mock.MagicMock()
            det.detect.side_effect = fake_detect

            summary = evaluate_dataset(
                images_dir=img_dir,
                labels=rows,
                detector=det,
                unlabeled_skipped=skipped,
                image_loader=lambda path_str: path_str,
            )
            self.assertEqual(summary.overall.tp, 1)
            self.assertEqual(summary.overall.fn, 1)
            self.assertEqual(summary.overall.fp, 1)
            self.assertEqual(summary.overall.tn, 1)
            self.assertAlmostEqual(summary.overall.precision, 0.5, places=4)
            self.assertAlmostEqual(summary.overall.recall, 0.5, places=4)
            self.assertEqual(summary.by_surface["grass"].tp, 1)
            self.assertEqual(summary.by_surface["grass"].fn, 1)
            self.assertEqual(summary.by_distance["[2,4) m"].recall, 1)
            self.assertEqual(summary.by_distance["[6,8) m"].fn, 1)
            self.assertEqual(summary.by_surface["concrete"].fp, 1)
            self.assertEqual(summary.by_surface["concrete"].tn, 1)
            self.assertEqual(summary.missed_frames, ("g_pos_miss.jpg",))
            self.assertTrue(any("c_neg_fp.jpg" in s for s in summary.false_positive_frames))

            report_txt = format_eval_report(summary)
            self.assertIn("grass", report_txt)
            self.assertIn("concrete", report_txt)
            self.assertIn("g_pos_miss.jpg", report_txt)

    @unittest.skipIf(eval_cv2 is None, "OpenCV/NumPy available on Raspberry Pi")
    def test_real_opencv_grass_and_concrete_eval(self) -> None:
        import numpy as np

        cv_m = eval_cv2
        assert cv_m is not None
        with tempfile.TemporaryDirectory() as tmp:
            img_dir = Path(tmp) / "imgs"
            img_dir.mkdir()

            # Grass positive with brown box + white A3 paper + dark QR texture
            grass_pos = np.full((480, 640, 3), (55, 115, 45), dtype=np.uint8)
            cv_m.rectangle(grass_pos, (220, 150), (420, 310), (65, 95, 130), -1)
            cv_m.rectangle(grass_pos, (275, 195), (365, 258), (245, 245, 245), -1)
            for r in range(205, 250, 8):
                for c in range(290, 350, 8):
                    if ((r + c) // 8) % 2 == 0:
                        cv_m.rectangle(grass_pos, (c, r), (c + 5, r + 5), (20, 20, 20), -1)
            cv_m.imwrite(str(img_dir / "grass_box.jpg"), grass_pos)

            # Empty concrete negative (uniform medium gray, no white A3 paper)
            conc_neg = np.full((480, 640, 3), (120, 120, 120), dtype=np.uint8)
            cv_m.imwrite(str(img_dir / "conc_empty.jpg"), conc_neg)

            csv_path = Path(tmp) / "labels.csv"
            csv_path.write_text(
                "filename,has_box,surface\n"
                "grass_box.jpg,1,grass\n"
                "conc_empty.jpg,0,concrete\n",
                encoding="utf-8",
            )
            rows, skipped = load_labels_csv(csv_path)
            detector = ClassicalBoxDetector(self.settings.vision)
            summary = evaluate_dataset(img_dir, rows, detector, unlabeled_skipped=skipped)
            self.assertEqual(summary.overall.tp, 1)
            self.assertEqual(summary.overall.fp, 0)
            self.assertEqual(summary.overall.fn, 0)
            self.assertEqual(summary.overall.tn, 1)


if __name__ == "__main__":
    unittest.main()
