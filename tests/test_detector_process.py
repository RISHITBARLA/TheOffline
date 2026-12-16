"""Unit tests for WP2 rectangular 256x320 NCNN detector, DetectorProcess, and Hailo stub."""

from __future__ import annotations

import dataclasses
from pathlib import Path
import tempfile
import unittest

try:
    import cv2
    import numpy as np
except ImportError:  # pragma: no cover
    cv2 = None
    np = None

from core.config_loader import load_settings
from vision.box_detection import HailoBoxDetector, YoloNcnnBoxDetector, create_box_detector
from vision.detector_process import DetectorProcess


class DetectorProcessAndWp2Test(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = load_settings("config/settings.json")
        self.vis_cfg = self.settings.vision

    def test_hailo_backend_stub_raises_clean_not_implemented(self) -> None:
        hailo_cfg = dataclasses.replace(self.vis_cfg, box_detector_backend="hailo")
        with self.assertRaises(NotImplementedError):
            create_box_detector(hailo_cfg)
        with self.assertRaises(NotImplementedError):
            HailoBoxDetector(hailo_cfg)

    def test_detector_process_missing_model_dir_raises_not_implemented(self) -> None:
        with tempfile.TemporaryDirectory() as empty_dir:
            cfg = dataclasses.replace(
                self.vis_cfg,
                box_detector_backend="yolo_ncnn",
                box_model_path=Path(empty_dir),
                detector_multiprocess=True,
            )
            with self.assertRaises(NotImplementedError):
                create_box_detector(cfg)

    @unittest.skipIf(cv2 is None or np is None, "OpenCV/NumPy required")
    def test_rectangular_ncnn_and_detector_process_match_in_process_results(self) -> None:
        model_dir = Path(self.vis_cfg.box_model_path)
        has_model = model_dir.is_dir() and (
            (any(model_dir.glob("*.param")) and any(model_dir.glob("*.bin")))
            or any(model_dir.glob("*.onnx"))
        )
        if not has_model:
            self.skipTest("Trained NCNN/ONNX model not present in models/box_detector/")

        frame = np.full((480, 640, 3), 120, dtype=np.uint8)
        inproc_cfg = dataclasses.replace(self.vis_cfg, box_detector_backend="yolo_ncnn", detector_multiprocess=False)
        mp_cfg = dataclasses.replace(self.vis_cfg, box_detector_backend="yolo_ncnn", detector_multiprocess=True)

        det_in = create_box_detector(inproc_cfg)
        self.assertIsInstance(det_in, YoloNcnnBoxDetector)
        cands_in = det_in.detect(frame)

        det_mp = create_box_detector(mp_cfg)
        self.assertIsInstance(det_mp, DetectorProcess)
        try:
            self.assertTrue(det_mp.name.endswith("_mp"))
            cands_mp = det_mp.detect(frame)
            self.assertEqual(len(cands_mp), len(cands_in))
        finally:
            det_mp.close()


if __name__ == "__main__":
    unittest.main()
