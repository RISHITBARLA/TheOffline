"""Unit tests for WP1 FastCamera (exposure adaptation, YUV420 decoding, sharpness ring, fallback)."""

from __future__ import annotations

import dataclasses
import time
import unittest
from typing import Any

try:
    import cv2
    import numpy as np
except ImportError:  # pragma: no cover
    cv2 = None
    np = None

from core.config_loader import load_settings
from vision.camera import CapturedFrame, DownwardCamera
from vision.fast_camera import (
    FastCamera,
    GainFirstExposureController,
    build_fallback_profiles,
    compute_sharpness_laplacian,
    crop_main_y,
    create_camera,
    yuv420_to_bgr_and_y,
)


def _make_i420_frame(width: int, height: int, luma_pattern: Any, stride: int | None = None) -> Any:
    """Build a valid I420 (YUV420) buffer matching Picamera2 layout with optional row stride padding."""
    assert np is not None
    row_stride = width if stride is None else stride
    half_h = height // 2
    uv_stride = row_stride // 2
    buf = np.full(((height * 3) // 2, row_stride), 128, dtype=np.uint8)
    buf[:height, :width] = luma_pattern
    # Zero padding bytes if padded, keep U=V=128 (neutral gray)
    if row_stride > width:
        y_bytes = height * row_stride
        flat = buf.reshape(-1)
        flat[y_bytes : y_bytes + 2 * half_h * uv_stride] = 128
    return buf


class _MockRequest:
    def __init__(self, main_buf: Any, lores_buf: Any) -> None:
        self._main = main_buf
        self._lores = lores_buf
        self.released = False

    def make_array(self, name: str) -> Any:
        if name == "lores":
            return self._lores
        if name == "main":
            return self._main
        raise KeyError(name)

    def get_metadata(self) -> dict[str, Any]:
        return {"ExposureTime": 1500, "AnalogueGain": 2.0}

    def release(self) -> None:
        self.released = True


class _MockPicamera2:
    _is_mock_picamera = True

    def __init__(
        self,
        fail_first_n_configs: int = 0,
        frame_generator: Any = None,
    ) -> None:
        self.fail_first_n_configs = fail_first_n_configs
        self.video_configs: list[dict[str, Any]] = []
        self.controls_history: list[dict[str, Any]] = []
        self.started = False
        self.closed = False
        self._frame_gen = frame_generator
        self._capture_idx = 0

    def create_video_configuration(self, **kwargs: Any) -> dict[str, Any]:
        self.video_configs.append(kwargs)
        if len(self.video_configs) <= self.fail_first_n_configs:
            raise RuntimeError("Simulated ISP saturation on primary profile")
        return kwargs

    def create_still_configuration(self, **kwargs: Any) -> dict[str, Any]:
        return kwargs

    def configure(self, _cfg: dict[str, Any]) -> None:
        pass

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.started = False

    def close(self) -> None:
        self.closed = True

    def set_controls(self, ctrl: dict[str, Any]) -> None:
        self.controls_history.append(dict(ctrl))

    def capture_request(self) -> _MockRequest:
        idx = self._capture_idx
        self._capture_idx += 1
        if self._frame_gen is not None:
            return self._frame_gen(idx)
        assert np is not None
        y_lo = np.full((480, 640), 115, dtype=np.uint8)
        y_main = np.full((1520, 2028), 115, dtype=np.uint8)
        return _MockRequest(y_main, _make_i420_frame(640, 480, y_lo))


class FastCameraUnitTest(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = load_settings("config/settings.json")
        self.cam_cfg = self.settings.camera

    def test_gain_first_exposure_controller_freezes_motion_then_caps_at_4000us(self) -> None:
        ctrl = GainFirstExposureController(
            nominal_exposure_us=1500,
            min_exposure_us=200,
            max_exposure_us=4000,
            min_gain=1.0,
            max_gain=16.0,
            target_luma=115.0,
            initial_gain=2.0,
            update_interval_s=0.1,
        )
        t = 10.0
        # Dim scene: must keep exposure pinned at 1500 us while raising gain first
        upd1 = ctrl.update(mean_luma=40.0, now_mono=t)
        self.assertIsNotNone(upd1)
        assert upd1 is not None
        self.assertFalse(upd1["AeEnable"])
        self.assertEqual(upd1["ExposureTime"], 1500)
        self.assertGreater(upd1["AnalogueGain"], 2.0)

        # Very dark sustained scene: gain reaches 16.0 first, only then exposure rises (capped <= 4000 us)
        for i in range(1, 25):
            ctrl.update(mean_luma=8.0, now_mono=t + i * 0.2)
        self.assertAlmostEqual(ctrl.gain, 16.0, places=2)
        self.assertLessEqual(ctrl.exposure_us, 4000)
        self.assertGreater(ctrl.exposure_us, 1500)

        # Bright scene: exposure pulls back down to 1500 us before gain drops, then exposure drops <= 1500 us in bright sun
        for i in range(25, 60):
            ctrl.update(mean_luma=240.0, now_mono=t + i * 0.2)
        self.assertAlmostEqual(ctrl.gain, 1.0, places=2)
        self.assertLessEqual(ctrl.exposure_us, 1500)
        self.assertGreaterEqual(ctrl.exposure_us, 200)

    @unittest.skipIf(cv2 is None or np is None, "OpenCV/NumPy required")
    def test_yuv420_decode_contiguous_and_64byte_padded_stride(self) -> None:
        y = np.tile(np.arange(640, dtype=np.uint8) % 200, (480, 1))
        buf_contig = _make_i420_frame(640, 480, y, stride=640)
        bgr1, y1 = yuv420_to_bgr_and_y(buf_contig, 640, 480)
        self.assertEqual(bgr1.shape, (480, 640, 3))
        self.assertEqual(y1.shape, (480, 640))
        self.assertTrue(np.array_equal(y1, y))

        buf_padded = _make_i420_frame(640, 480, y, stride=704)
        bgr2, y2 = yuv420_to_bgr_and_y(buf_padded, 640, 480)
        self.assertEqual(bgr2.shape, (480, 640, 3))
        self.assertTrue(np.array_equal(y2, y))
        self.assertTrue(np.array_equal(bgr1, bgr2))

    @unittest.skipIf(cv2 is None or np is None, "OpenCV/NumPy required")
    def test_sharpness_laplacian_and_main_y_roi_crop(self) -> None:
        sharp_img = np.zeros((480, 640), dtype=np.uint8)
        for r in range(0, 480, 16):
            for c in range(0, 640, 16):
                if ((r // 16) + (c // 16)) % 2 == 0:
                    sharp_img[r : r + 16, c : c + 16] = 240
        blurred_img = cv2.GaussianBlur(sharp_img, (15, 15), 4.0)
        s_sharp = compute_sharpness_laplacian(sharp_img)
        s_blur = compute_sharpness_laplacian(blurred_img)
        self.assertGreater(s_sharp, s_blur * 5.0)

        main_y = np.zeros((1520, 2028), dtype=np.uint8)
        main_y[300:600, 500:900] = 200
        frm = CapturedFrame(
            image=np.zeros((480, 640, 3), dtype=np.uint8),
            timestamp_mono=1.0,
            width=640,
            height=480,
            stream_mode="fast_test",
            sharpness=s_sharp,
            main_y=main_y,
            main_size=(2028, 1520),
        )
        crop, mbox = crop_main_y(frm, (160, 100, 100, 80), pad_ratio=0.25)
        self.assertIsNotNone(crop)
        self.assertIsNotNone(mbox)
        assert crop is not None and mbox is not None
        self.assertEqual(crop.shape, (mbox[3], mbox[2]))
        self.assertGreater(mbox[2], 350)  # 100 * (2028/640) * 1.5 ~ 475 px

    @unittest.skipIf(cv2 is None or np is None, "OpenCV/NumPy required")
    def test_fast_camera_primary_config_sharpest_ring_and_isp_fallback(self) -> None:
        # 1. Verify primary config & get_sharpest selection across mixed blurry/sharp frames
        sharp_y = np.zeros((480, 640), dtype=np.uint8)
        sharp_y[100:380:8, 100:540:8] = 255
        blur_y = np.full((480, 640), 120, dtype=np.uint8)
        main_y = np.full((1520, 2028), 120, dtype=np.uint8)

        def _gen(idx: int) -> _MockRequest:
            pat = sharp_y if (idx % 4 == 2) else blur_y
            time.sleep(0.005)
            return _MockRequest(main_y, _make_i420_frame(640, 480, pat))

        mock_picam = _MockPicamera2(fail_first_n_configs=0, frame_generator=_gen)
        cam = FastCamera(self.cam_cfg, picamera2_factory=lambda: mock_picam)
        cam.open()
        try:
            self.assertEqual(len(mock_picam.video_configs), 1)
            vcfg = mock_picam.video_configs[0]
            self.assertEqual(vcfg["main"]["size"], (2028, 1520))
            self.assertEqual(vcfg["main"]["format"], "YUV420")
            self.assertEqual(vcfg["lores"], {"size": (640, 480), "format": "YUV420"})
            self.assertEqual(vcfg["raw"], {"size": (2028, 1520)})
            self.assertEqual(vcfg["buffer_count"], 6)
            self.assertFalse(vcfg["controls"]["AeEnable"])
            self.assertEqual(vcfg["controls"]["ExposureTime"], 1500)

            cam.start_stream()
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and cam.get_status()["frames_captured"] < 8:
                time.sleep(0.01)

            sharpest = cam.get_sharpest(window_s=0.5)
            self.assertIsNotNone(sharpest)
            assert sharpest is not None
            self.assertIsNotNone(sharpest.sharpness)
            assert sharpest.sharpness is not None
            self.assertGreater(sharpest.sharpness, 100.0)
            self.assertEqual(sharpest.main_size, (2028, 1520))
            self.assertIsNotNone(sharpest.main_y)

            st = cam.get_status()
            self.assertEqual(st["backend"], "fast")
            self.assertEqual(st["fallback_level"], 0)
            self.assertGreater(st["measured_fps"], 0.0)
        finally:
            cam.close()
            self.assertTrue(mock_picam.closed)

        # 2. Verify automatic startup fallback to 1332x990 when primary profile fails
        mock_fb = _MockPicamera2(fail_first_n_configs=1)
        cam_fb = FastCamera(self.cam_cfg, picamera2_factory=lambda: mock_fb)
        cam_fb.open()
        try:
            st_fb = cam_fb.get_status()
            self.assertEqual(st_fb["fallback_level"], 1)
            self.assertEqual(st_fb["main_size"], [1332, 990])
            self.assertIsNotNone(st_fb["fallback_reason"])
        finally:
            cam_fb.close()

        # 3. Verify create_camera backend switch (fast vs legacy rollback)
        self.assertEqual(len(build_fallback_profiles(self.cam_cfg)), 4)
        self.assertIsInstance(create_camera(dataclasses.replace(self.cam_cfg, backend="fast")), FastCamera)
        self.assertIsInstance(create_camera(dataclasses.replace(self.cam_cfg, backend="legacy")), DownwardCamera)


if __name__ == "__main__":
    unittest.main()
