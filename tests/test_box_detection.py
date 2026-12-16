"""Unit tests for Stage 5 box detection, confirmation tracker, ground offset, and benchmark stats."""

from __future__ import annotations

import dataclasses
import json
import math
import sys
import types
import unittest
from unittest import mock

try:
    import cv2
except ImportError:
    cv2 = None

try:
    import numpy as np
except ImportError:
    np = None

import tempfile
from pathlib import Path
from core.config_loader import load_settings
from tools.benchmark import compute_latency_stats, make_synthetic_box_frame
from tools.train_box_detector import train_svm_and_profile
from tools.yolo_pipeline import build_session_splits, infer_session_key
from vision.box_detection import (
    BoxCandidate,
    BoxConfirmationTracker,
    BoxDetectionError,
    ClassicalBoxDetector,
    HybridBoxDetector,
    YoloNcnnBoxDetector,
    altitude_box_pixel_bounds,
    create_box_detector,
    decode_yolo_detections,
    detect_ncnn_blob_names,
    estimate_ground_offset_m,
)


class BoxDetectionTest(unittest.TestCase):
    """Verify Stage 5 detector factory, confirmation logic, geometry, and OpenCV cues."""

    def setUp(self) -> None:
        self.settings = load_settings("config/settings.json")
        self.cam_cfg = self.settings.camera
        self.vis_cfg = self.settings.vision

    def test_factory_classical_and_yolo_ncnn_placeholder(self) -> None:
        classical_cfg = dataclasses.replace(self.vis_cfg, box_detector_backend="classical")
        det = create_box_detector(classical_cfg)
        self.assertIsInstance(det, ClassicalBoxDetector)

        with tempfile.TemporaryDirectory() as empty_dir:
            yolo_cfg = dataclasses.replace(
                self.vis_cfg,
                box_detector_backend="yolo_ncnn",
                box_model_path=Path(empty_dir),
            )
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

    def test_ground_offset_45deg_forward_camera_pitch(self) -> None:
        alt = 4.0
        center45 = estimate_ground_offset_m(
            320.0,
            240.0,
            altitude_m=alt,
            camera_cfg=self.cam_cfg,
            camera_pitch_deg=45.0,
        )
        # Center ray tilted 45 deg forward hits ground exactly alt*tan(45 deg) = alt metres ahead
        self.assertAlmostEqual(center45.forward_m, alt, places=5)
        self.assertAlmostEqual(center45.right_m, 0.0, places=6)

        # Top of image looks further forward; bottom looks closer beneath drone
        upper45 = estimate_ground_offset_m(320.0, 120.0, altitude_m=alt, camera_cfg=self.cam_cfg, camera_pitch_deg=45.0)
        lower45 = estimate_ground_offset_m(320.0, 360.0, altitude_m=alt, camera_cfg=self.cam_cfg, camera_pitch_deg=45.0)
        self.assertGreater(upper45.forward_m, center45.forward_m)
        self.assertLess(lower45.forward_m, center45.forward_m)
        self.assertGreater(lower45.forward_m, 0.0)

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

    def test_yolo_decoder_parses_box_a3_and_applies_nms(self) -> None:
        if np is None:
            self.skipTest("NumPy required for YOLO tensor decoding test")
        # 640x480 letterboxed into 640x640 -> scale=1.0, pad_x=0, pad_y=80
        # Output shape (1, 6, 3): 4 coords (cx, cy, w, h) + 2 classes (0=box, 1=a3_sheet)
        rows = np.array(
            [
                [320.0, 320.0, 180.0, 140.0, 0.91, 0.02],  # box @ (230, 170, 180, 140)
                [322.0, 321.0, 178.0, 138.0, 0.72, 0.01],  # duplicate overlapping box (NMS drops)
                [320.0, 320.0, 80.0, 56.0, 0.05, 0.88],    # nested a3_sheet
            ],
            dtype=np.float32,
        ).T[None, :, :]
        with mock_patch_vision_np(np):
            cands = decode_yolo_detections(
                rows,
                frame_w=640,
                frame_h=480,
                input_size=640,
                scale_ratio=1.0,
                pad_x=0.0,
                pad_y=80.0,
                conf_thresh=0.35,
                iou_thresh=0.45,
            )
        self.assertEqual(len(cands), 1)
        self.assertEqual(cands[0].source, "yolo_onnx")
        self.assertIsNotNone(cands[0].a3_sheet_bbox)
        self.assertAlmostEqual(cands[0].center_px[0], 320.0, delta=2.0)
        self.assertAlmostEqual(cands[0].center_px[1], 240.0, delta=2.0)

    @unittest.skipIf(cv2 is None or np is None, "OpenCV/NumPy available on Raspberry Pi")
    def test_classical_rejects_blank_white_wall_and_loads_trained_profile(self) -> None:
        # Uniform blank white rectangle on gray background (no QR texture) -> must reject
        blank = np.full((480, 640, 3), (110, 110, 110), dtype=np.uint8)
        cv2.rectangle(blank, (180, 140), (420, 320), (245, 245, 245), -1)
        detector = ClassicalBoxDetector(self.vis_cfg)
        self.assertEqual(detector.detect(blank), [])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pos_dir = root / "pos"
            neg_dir = root / "neg"
            model_dir = root / "models"
            pos_dir.mkdir()
            neg_dir.mkdir()
            pos_frame = make_synthetic_box_frame(640, 480)
            cv2.imwrite(str(pos_dir / "box1.jpg"), pos_frame)
            cv2.imwrite(str(pos_dir / "box2.jpg"), pos_frame)
            cv2.imwrite(str(neg_dir / "neg1.jpg"), blank)
            cv2.imwrite(str(neg_dir / "neg2.jpg"), blank)

            summary = train_svm_and_profile(
                [pos_dir / "box1.jpg", pos_dir / "box2.jpg"],
                [neg_dir / "neg1.jpg", neg_dir / "neg2.jpg"],
                model_dir,
            )
            trained_cfg = dataclasses.replace(self.vis_cfg, box_model_path=model_dir)
            trained_det = ClassicalBoxDetector(trained_cfg)
            if hasattr(cv2, "ml"):
                self.assertTrue(summary["svm_trained"])
                self.assertEqual(trained_det.name, "classical_opencv_svm")
            else:
                self.assertFalse(summary["svm_trained"])
            self.assertEqual(trained_det.detect(blank), [])
            self.assertGreaterEqual(len(trained_det.detect(pos_frame)), 1)

    @unittest.skipIf(cv2 is None or np is None, "OpenCV/NumPy available on Raspberry Pi")
    def test_classical_detects_plain_label_free_3d_box_and_rejects_floor_tiles(self) -> None:
        detector = ClassicalBoxDetector(self.vis_cfg)

        # 1. Realistic tiled floor negative (uniform light grey tiles + dark grout seams + minor specks)
        tiles = np.full((480, 640, 3), (185, 185, 185), dtype=np.uint8)
        for y in (120, 280, 440):
            cv2.line(tiles, (0, y), (640, y), (70, 70, 70), 2)
        for x in (140, 320, 500):
            cv2.line(tiles, (x, 0), (x, 480), (70, 70, 70), 2)
        cv2.circle(tiles, (230, 200), 3, (95, 95, 95), -1)
        self.assertEqual(detector.detect(tiles), [])

        # Soft illumination shadow gradient across floor tiles must also return []
        grad_x = np.linspace(-28.0, 22.0, 640, dtype=np.float32)[None, :, None]
        shaded_tiles = np.clip(tiles.astype(np.float32) + grad_x, 0, 255).astype(np.uint8)
        self.assertEqual(detector.detect(shaded_tiles), [])

        # 2. Label-free plain 3D box (top + side shading, NO white A3 sheet, NO brand text) on tiled floor
        for (bx0, by0, bx1, by1, split_y) in ((210, 140, 410, 310, 215), (90, 90, 220, 200, 138)):
            scene = tiles.copy()
            # Top face (lighter cardboard) + front face (shaded cardboard)
            cv2.rectangle(scene, (bx0, by0), (bx1, split_y), (110, 145, 180), -1)
            cv2.rectangle(scene, (bx0, split_y), (bx1, by1), (85, 118, 152), -1)
            cv2.line(scene, (bx0 + 4, (by0 + split_y) // 2), (bx1 - 4, (by0 + split_y) // 2), (45, 65, 85), 2)
            cands = detector.detect(scene)
            self.assertGreaterEqual(len(cands), 1)
            self.assertEqual(cands[0].source, "classical_box_geom")
            cx, cy = cands[0].center_px
            self.assertTrue(bx0 <= cx <= bx1 and by0 <= cy <= by1)

    def test_fuse_suppresses_tiny_background_shipping_label_against_foreground_box(self) -> None:
        detector = ClassicalBoxDetector(self.vis_cfg)
        frame_area = float(640 * 480)
        # Giant foreground box (220x200) vs tiny distant shipping label (35x25 = 875px < 1% of frame)
        fg_box = [((180, 140, 220, 200), 0.70, 44000.0, 1.1)]
        tiny_label = [((540, 120, 35, 25), 0.84, 875.0, 1.4, 38.0, 0.25)]
        fused = detector._fuse_detections(fg_box, tiny_label, frame_area=frame_area)
        self.assertEqual(len(fused), 1)
        self.assertEqual(fused[0].source, "classical_box_geom")
        self.assertEqual(fused[0].bbox, (180, 140, 220, 200))

    def test_detect_ncnn_blob_names_and_altitude_pixel_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            param_path = Path(tmp) / "box_detector.ncnn.param"
            param_path.write_text(
                "7767517\n3 3\n"
                "Input in_layer 0 1 in0 0=416 1=416 2=3\n"
                "Convolution conv0 1 1 in0 feat0 0=16\n"
                "YOLO out_layer 1 1 feat0 out0\n",
                encoding="utf-8",
            )
            self.assertEqual(detect_ncnn_blob_names(param_path), ("in0", "out0"))
            self.assertEqual(
                detect_ncnn_blob_names(param_path, {"input_blob": "images", "output_blob": "output0"}),
                ("images", "output0"),
            )

        b_4m = altitude_box_pixel_bounds(4.0, 640, 480, 55.0, 45.0)
        b_12m = altitude_box_pixel_bounds(12.0, 640, 480, 55.0, 45.0)
        self.assertGreater(b_4m[0], b_12m[0])
        self.assertGreater(b_4m[2], b_12m[2])
        self.assertGreaterEqual(b_12m[0], 8)

    def test_yolo_ncnn_prefers_ncnn_over_onnx_and_falls_back_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            (model_dir / "box_detector.ncnn.param").write_text(
                "7767517\n2 2\nInput in 0 1 in0\nIdentity id 1 1 in0 out0\n",
                encoding="utf-8",
            )
            (model_dir / "box_detector.ncnn.bin").write_bytes(b"fakebin")
            (model_dir / "box_detector.onnx").write_bytes(b"fakeonnx")
            (model_dir / "model_meta.json").write_text(
                json.dumps({"input_size": 416, "ncnn_threads": 3, "a3_class_ids": []}),
                encoding="utf-8",
            )

            created_nets: list[object] = []

            class FakeOpt:
                def __init__(self) -> None:
                    self.use_vulkan_compute = True
                    self.num_threads = 4

            class FakeNet:
                def __init__(self) -> None:
                    self.opt = FakeOpt()
                    self.param_loaded = ""
                    self.model_loaded = ""
                    created_nets.append(self)

                def load_param(self, path: str) -> None:
                    self.param_loaded = path

                def load_model(self, path: str) -> None:
                    self.model_loaded = path

            fake_ncnn = types.SimpleNamespace(Net=FakeNet)
            cfg = dataclasses.replace(
                self.vis_cfg,
                box_detector_backend="yolo_ncnn",
                box_model_path=model_dir,
                detector_multiprocess=False,
            )

            with mock.patch.dict(sys.modules, {"ncnn": fake_ncnn}):
                det = create_box_detector(cfg)
            self.assertIsInstance(det, YoloNcnnBoxDetector)
            self.assertEqual(det.name, "yolo_ncnn")
            self.assertEqual(len(created_nets), 1)
            self.assertEqual(created_nets[0].opt.num_threads, 3)  # type: ignore[attr-defined]
            self.assertFalse(created_nets[0].opt.use_vulkan_compute)  # type: ignore[attr-defined]
            self.assertEqual((det._ncnn_input_blob, det._ncnn_output_blob), ("in0", "out0"))

            # When ncnn import fails cleanly, YoloNcnnBoxDetector falls back to OpenCV DNN ONNX
            fake_cv2 = types.SimpleNamespace(dnn=types.SimpleNamespace(readNetFromONNX=lambda p: ("onnx_net", p)))
            with mock.patch.dict(sys.modules, {"ncnn": None}), mock.patch("vision.box_detection.cv2", fake_cv2):
                fallback_det = YoloNcnnBoxDetector(cfg)
            self.assertEqual(fallback_det.name, "yolo_onnx")

    def test_hybrid_detector_agrees_and_skips_disagreement(self) -> None:
        agree_box = BoxCandidate(
            bbox=(200, 140, 120, 100),
            center_px=(260.0, 190.0),
            confidence=0.80,
            source="yolo_ncnn",
            a3_sheet_bbox=None,
            area_px=12000.0,
            aspect_ratio=1.2,
        )
        false_tile = BoxCandidate(
            bbox=(10, 10, 80, 80),
            center_px=(50.0, 50.0),
            confidence=0.65,
            source="yolo_ncnn",
            a3_sheet_bbox=None,
            area_px=6400.0,
            aspect_ratio=1.0,
        )
        classical_match = BoxCandidate(
            bbox=(206, 145, 114, 96),
            center_px=(263.0, 193.0),
            confidence=0.72,
            source="classical_a3_box",
            a3_sheet_bbox=(230, 165, 55, 40),
            area_px=10944.0,
            aspect_ratio=1.1875,
        )

        class StubDet:
            def __init__(self, out: list[BoxCandidate]) -> None:
                self._out = out

            @property
            def name(self) -> str:
                return "stub"

            def detect(self, image: object) -> list[BoxCandidate]:
                return list(self._out)

        hybrid = HybridBoxDetector(
            self.vis_cfg,
            yolo_detector=StubDet([agree_box, false_tile]),
            classical_detector=StubDet([classical_match]),
            min_agreement_iou=0.25,
        )
        fused = hybrid.detect(object())
        self.assertEqual(len(fused), 1)
        self.assertEqual(fused[0].source, "hybrid_yolo_classical")
        self.assertEqual(fused[0].bbox, agree_box.bbox)
        self.assertEqual(fused[0].a3_sheet_bbox, (230, 165, 55, 40))
        self.assertGreater(fused[0].confidence, agree_box.confidence)

        # Standalone YOLO detection without classical confirmation is skipped
        hybrid_disagree = HybridBoxDetector(
            self.vis_cfg,
            yolo_detector=StubDet([false_tile]),
            classical_detector=StubDet([classical_match]),
        )
        self.assertEqual(hybrid_disagree.detect(object()), [])

    def test_yolo_pipeline_session_split_prevents_leakage(self) -> None:
        self.assertEqual(infer_session_key(Path("tile_brown_s01_f00012.jpg")), "tile_brown_s01")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_img = root / "raw_images"
            raw_lbl = root / "raw_labels"
            raw_img.mkdir()
            raw_lbl.mkdir()

            # 4 positive sessions + 4 negative sessions, 3 frames each
            for sess_idx in range(4):
                for frame_idx in range(3):
                    stem = f"pos_sess{sess_idx}_f{frame_idx:04d}"
                    (raw_img / f"{stem}.jpg").write_bytes(b"jpg")
                    (raw_lbl / f"{stem}.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

            for sess_idx in range(4):
                for frame_idx in range(3):
                    stem = f"neg_sess{sess_idx}_f{frame_idx:04d}"
                    (raw_img / f"{stem}.jpg").write_bytes(b"jpg")
                    (raw_lbl / f"{stem}.txt").write_text("", encoding="utf-8")

            out_ds = root / "dataset"
            stats = build_session_splits(raw_img, raw_lbl, out_ds, val_ratio=0.25, test_ratio=0.25, seed=7)
            self.assertEqual(stats["sessions"], 8)

            seen_sessions_per_split: dict[str, set[str]] = {}
            for split in ("train", "val", "test"):
                imgs = list((out_ds / "images" / split).glob("*.jpg"))
                self.assertGreater(len(imgs), 0)
                seen_sessions_per_split[split] = {infer_session_key(p) for p in imgs}

            # Zero session leakage between any pair of splits
            self.assertEqual(seen_sessions_per_split["train"] & seen_sessions_per_split["val"], set())
            self.assertEqual(seen_sessions_per_split["train"] & seen_sessions_per_split["test"], set())
            self.assertEqual(seen_sessions_per_split["val"] & seen_sessions_per_split["test"], set())


def mock_patch_vision_np(np_mod: object):
    from unittest import mock

    return mock.patch("vision.box_detection.np", np_mod)


if __name__ == "__main__":
    unittest.main()
