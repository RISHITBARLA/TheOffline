"""Unit tests for Stage 5 box detection, confirmation tracker, ground offset, and benchmark stats."""

from __future__ import annotations

import dataclasses
import math
import unittest

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

from core.config_loader import load_settings
from tools.benchmark import compute_latency_stats, make_synthetic_box_frame
from vision.box_detection import (
    BoxCandidate,
    BoxConfirmationTracker,
    BoxDetectionError,
    ClassicalBoxDetector,
    create_box_detector,
    estimate_ground_offset_m,
)


class BoxDetectionTest(unittest.TestCase):
    """Verify Stage 5 detector factory, confirmation logic, geometry, and OpenCV cues."""

    def setUp(self) -> None:
        self.settings = load_settings("config/settings.json")
        self.cam_cfg = self.settings.camera
        self.vis_cfg = self.settings.vision

    def test_factory_classical_and_yolo_ncnn_placeholder(self) -> None:
        det = create_box_detector(self.vis_cfg)
        self.assertIsInstance(det, ClassicalBoxDetector)

        yolo_cfg = dataclasses.replace(self.vis_cfg, box_detector_backend="yolo_ncnn")
        with self.assertRaises(NotImplementedError):
            create_box_detector(yolo_cfg)

        bad_cfg = dataclasses.replace(self.vis_cfg, box_detector_backend="unknown_net")
        with self.assertRaises(BoxDetectionError):
            create_box_detector(bad_cfg)

    def test_confirmation_tracker_requires_consistent_cluster(self) -> None:
        tracker = BoxConfirmationTracker(required_hits=3, window_size=5, max_center_jump_px=50.0)
        c1 = BoxCandidate(bbox=(100, 100, 80, 60), center_px=(140.0, 130.0), confidence=0.8, source="classical_a3_box")
        c2 = BoxCandidate(bbox=(105, 102, 80, 60), center_px=(145.0, 132.0), confidence=0.85, source="classical_a3_box")
        c3 = BoxCandidate(bbox=(108, 104, 80, 60), center_px=(148.0, 134.0), confidence=0.9, source="classical_a3_box")
        far = BoxCandidate(bbox=(400, 350, 80, 60), center_px=(440.0, 380.0), confidence=0.7, source="classical_a3")

        self.assertFalse(tracker.update([c1]).confirmed)
        self.assertFalse(tracker.update([]).confirmed)  # brief 1-frame miss
        self.assertFalse(tracker.update([c2]).confirmed)
        res4 = tracker.update([c3])
        self.assertTrue(res4.confirmed)
        self.assertEqual(res4.hits, 3)
        self.assertTrue(res4.seen_in_current_frame)

        # Distant detection does not inherit the previous cluster's confirmation
        res_jump = tracker.update([far])
        self.assertFalse(res_jump.confirmed)
        self.assertEqual(res_jump.hits, 1)

    def test_ground_offset_geometry_tilt_and_yaw(self) -> None:
        alt = 5.0
        center = estimate_ground_offset_m(320.0, 240.0, altitude_m=alt, camera_cfg=self.cam_cfg)
        self.assertAlmostEqual(center.forward_m, 0.0, places=6)
        self.assertAlmostEqual(center.right_m, 0.0, places=6)

        # Top-center pixel -> positive forward offset
        top = estimate_ground_offset_m(320.0, 0.0, altitude_m=alt, camera_cfg=self.cam_cfg)
        expected_fwd = alt * math.tan(math.radians(self.cam_cfg.vfov_deg / 2.0))
        self.assertAlmostEqual(top.forward_m, expected_fwd, places=5)
        self.assertAlmostEqual(top.right_m, 0.0, places=6)

        # Right-center pixel -> positive right offset
        right = estimate_ground_offset_m(640.0, 240.0, altitude_m=alt, camera_cfg=self.cam_cfg)
        expected_right = alt * math.tan(math.radians(self.cam_cfg.hfov_deg / 2.0))
        self.assertAlmostEqual(right.right_m, expected_right, places=5)

        # Attitude pitch compensation: nose pitched up +10 deg moves nadir point down in image
        pitch = math.radians(10.0)
        fy = self.cam_cfg.low_res_height / (2.0 * math.tan(math.radians(self.cam_cfg.vfov_deg / 2.0)))
        py_nadir = 240.0 + fy * math.tan(pitch)
        compensated = estimate_ground_offset_m(
            320.0,
            py_nadir,
            altitude_m=alt,
            camera_cfg=self.cam_cfg,
            pitch_rad=pitch,
        )
        self.assertAlmostEqual(compensated.forward_m, 0.0, places=5)

        # Heading yaw=90 deg (facing East): forward offset maps to East
        east_facing = estimate_ground_offset_m(
            320.0,
            0.0,
            altitude_m=alt,
            camera_cfg=self.cam_cfg,
            yaw_rad=math.pi / 2.0,
        )
        self.assertAlmostEqual(east_facing.north_m or 0.0, 0.0, places=5)
        self.assertAlmostEqual(east_facing.east_m or 0.0, expected_fwd, places=5)

    def test_latency_stats_helper(self) -> None:
        stats = compute_latency_stats([10.0, 20.0, 30.0])
        self.assertEqual(stats["count"], 3.0)
        self.assertAlmostEqual(stats["mean_ms"], 20.0, places=5)
        self.assertAlmostEqual(stats["median_ms"], 20.0, places=5)
        self.assertAlmostEqual(stats["fps"], 50.0, places=5)

    @unittest.skipIf(cv2 is None or np is None, "OpenCV/NumPy available on Raspberry Pi")
    def test_classical_detector_finds_synthetic_box_and_a3_cue(self) -> None:
        frame = make_synthetic_box_frame(640, 480)
        detector = ClassicalBoxDetector(self.vis_cfg)
        cands = detector.detect(frame)
        self.assertGreaterEqual(len(cands), 1)
        top = cands[0]
        self.assertEqual(top.source, "classical_a3_box")
        self.assertIsNotNone(top.a3_sheet_bbox)
        self.assertAlmostEqual(top.center_px[0], 320.0, delta=15.0)
        self.assertAlmostEqual(top.center_px[1], 240.0, delta=15.0)


if __name__ == "__main__":
    unittest.main()
