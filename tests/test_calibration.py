"""Unit tests for Task 7 checkerboard camera calibration and calibrated box projection."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from core.config_loader import load_settings
from tools.calibrate_camera import (
    CalibrationOutcome,
    calibrate_from_images,
    cv2 as calib_cv2,
    write_calibration_json,
)
from vision.box_detection import (
    BoxDetectionError,
    CameraCalibration,
    ClassicalBoxDetector,
    estimate_ground_offset_m,
    load_camera_calibration,
)


def _render_synthetic_checkerboard(
    np_mod: object,
    cv2_mod: object,
    width: int,
    height: int,
    cols: int,
    rows: int,
    k_mat: object,
    dist_vec: object,
    rvec: object,
    tvec: object,
) -> object:
    """Project a crisp white-margin synthetic (cols x rows) checkerboard with known camera pose."""
    np_m = np_mod
    cv_m = cv2_mod
    # Board outer grid spans (cols + 1) x (rows + 1) squares; origin shifted by (-1, -1) square for border
    sq = 25.0
    board_w = (cols + 2) * sq
    board_h = (rows + 2) * sq

    tex_scale = 8  # pixels per mm -> crisp high-contrast synthetic pattern
    tw = int(board_w * tex_scale)
    th = int(board_h * tex_scale)
    board = np_m.full((th, tw, 3), 240, dtype=np_m.uint8)
    for r in range(1, rows + 2):
        for c in range(1, cols + 2):
            if (r + c) % 2 == 0:
                x0 = int(c * sq * tex_scale)
                y0 = int(r * sq * tex_scale)
                x1 = int((c + 1) * sq * tex_scale)
                y1 = int((r + 1) * sq * tex_scale)
                board[y0:y1, x0:x1] = (20, 20, 20)

    # Project 4 board corners into distorted camera pixels via cv2.projectPoints, then warpPerspective
    corners_3d = np_m.array(
        [
            [-sq, -sq, 0.0],
            [(cols + 1) * sq, -sq, 0.0],
            [(cols + 1) * sq, (rows + 1) * sq, 0.0],
            [-sq, (rows + 1) * sq, 0.0],
        ],
        dtype=np_m.float32,
    )
    dst_pts, _ = cv_m.projectPoints(corners_3d, rvec, tvec, k_mat, dist_vec)
    src_pts = np_m.array([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]], dtype=np_m.float32)
    homog = cv_m.getPerspectiveTransform(src_pts, dst_pts.reshape(4, 2).astype(np_m.float32))
    out = cv_m.warpPerspective(board, homog, (width, height), borderValue=(110, 120, 110))
    return out


class CameraCalibrationTest(unittest.TestCase):
    """Verify calibration JSON handling, calibrated projection, and OpenCV checkerboard calibration."""

    def test_unpopulated_repo_calib_returns_none_and_bad_json_raises(self) -> None:
        settings = load_settings("config/settings.json")
        self.assertIsNone(load_camera_calibration(settings.project.camera_calib_config))

        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing.json"
            self.assertIsNone(load_camera_calibration(missing))

            bad_path = Path(tmp) / "bad_calib.json"
            bad_path.write_text(
                json.dumps({"image_width": 640, "image_height": 480, "camera_matrix": [[1, 2]], "dist_coeffs": [0, 0, 0, 0]}),
                encoding="utf-8",
            )
            with self.assertRaises(BoxDetectionError):
                load_camera_calibration(bad_path)

    def test_calibrated_projection_uses_intrinsics_cx_cy_and_radial_undistort(self) -> None:
        settings = load_settings("config/settings.json")
        calib = CameraCalibration(
            image_width=640,
            image_height=480,
            camera_matrix=((600.0, 0.0, 340.0), (0.0, 600.0, 230.0), (0.0, 0.0, 1.0)),
            dist_coeffs=(-0.2, 0.04, 0.0, 0.0, 0.0),
        )
        # Pixel right on calibrated principal point (340, 230) must project to (0.0, 0.0) metres
        center_est = estimate_ground_offset_m(
            pixel_x=340.0,
            pixel_y=230.0,
            altitude_m=5.0,
            camera_cfg=settings.camera,
            image_width_px=640,
            image_height_px=480,
            calibration=calib,
            pixel_already_undistorted=False,
        )
        self.assertAlmostEqual(center_est.forward_m, 0.0, places=5)
        self.assertAlmostEqual(center_est.right_m, 0.0, places=5)

        # Scaled resolution check (1280x960 -> 2x intrinsics) + already undistorted ray check
        off_est = estimate_ground_offset_m(
            pixel_x=680.0 + 120.0,  # +120 px right at 2x scale (= +60 px at 640 -> 0.1 * alt)
            pixel_y=460.0 - 240.0,  # -240 px up (= +0.2 * alt forward)
            altitude_m=10.0,
            camera_cfg=settings.camera,
            image_width_px=1280,
            image_height_px=960,
            calibration=calib,
            pixel_already_undistorted=True,
        )
        self.assertAlmostEqual(off_est.right_m, 1.0, places=4)
        self.assertAlmostEqual(off_est.forward_m, 2.0, places=4)

    def test_write_and_load_calibration_roundtrip(self) -> None:
        outcome = CalibrationOutcome(
            image_width=640,
            image_height=480,
            checkerboard_cols=9,
            checkerboard_rows=6,
            square_size_mm=25.0,
            num_images_used=24,
            rms_reprojection_error_px=0.28,
            mean_reprojection_error_px=0.21,
            camera_matrix=((612.5, 0.0, 322.1), (0.0, 613.2, 241.7), (0.0, 0.0, 1.0)),
            dist_coeffs=(-0.15, 0.08, 0.001, -0.002, 0.01),
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_path = write_calibration_json(outcome, Path(tmp) / "camera_calib.json")
            loaded = load_camera_calibration(out_path)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertAlmostEqual(loaded.camera_matrix[0][0], 612.5, places=3)
            self.assertAlmostEqual(loaded.dist_coeffs[0], -0.15, places=4)
            self.assertAlmostEqual(loaded.rms_reprojection_error_px or 0.0, 0.28, places=4)

    @unittest.skipIf(calib_cv2 is None, "OpenCV/NumPy available on Raspberry Pi")
    def test_calibrate_from_20plus_checkerboards_and_detector_undistort(self) -> None:
        import numpy as np

        cv_m = calib_cv2
        assert cv_m is not None
        k_true = np.array([[615.0, 0.0, 320.0], [0.0, 615.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        dist_true = np.zeros((5, 1), dtype=np.float64)

        poses = []
        for idx in range(22):
            tx = -110.0 + (idx % 5 - 2) * 35.0
            ty = -75.0 + ((idx // 5) - 2) * 25.0
            tz = 420.0 + (idx % 4) * 55.0
            rx = ((idx % 3) - 1) * 0.22
            ry = (((idx + 1) % 3) - 1) * 0.22
            rz = ((idx % 5) - 2) * 0.12
            poses.append((np.array([[rx], [ry], [rz]], dtype=np.float64), np.array([[tx], [ty], [tz]], dtype=np.float64)))

        images = [
            _render_synthetic_checkerboard(np, cv_m, 640, 480, 9, 6, k_true, dist_true, rvec, tvec)
            for rvec, tvec in poses
        ]

        outcome = calibrate_from_images(images, target_width=640, target_height=480, cols=9, rows=6, min_images=20)
        self.assertGreaterEqual(outcome.num_images_used, 20)
        self.assertLess(outcome.rms_reprojection_error_px, 1.0)

        with tempfile.TemporaryDirectory() as tmp:
            calib_path = write_calibration_json(outcome, Path(tmp) / "camera_calib.json")
            calib = load_camera_calibration(calib_path)
            self.assertIsNotNone(calib)
            settings = load_settings("config/settings.json")
            detector = ClassicalBoxDetector(settings.vision, calibration=calib)
            self.assertTrue(detector.is_calibrated)
            # Confirm undistorted detector runs cleanly on a 640x480 image
            blank = np.zeros((480, 640, 3), dtype=np.uint8)
            self.assertEqual(detector.detect(blank), [])

        with self.assertRaises(RuntimeError):
            calibrate_from_images(images[:5], target_width=640, target_height=480, cols=9, rows=6, min_images=20)


if __name__ == "__main__":
    unittest.main()
