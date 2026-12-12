"""Unit tests for Stage 3 Picamera2 camera wrapper and diagnostic tool."""

from __future__ import annotations

import contextlib
import dataclasses
import io
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from core.config_loader import ConfigError, load_settings
from tools.camera_test import apply_cli_camera_overrides, parse_args, run_camera_test
from vision.camera import (
    CameraError,
    CapturedFrame,
    DownwardCamera,
    build_camera_controls,
    save_frame,
    select_sensor_output_size,
)


class FakeArray:
    """Minimal array stand-in exposing `.shape` like a NumPy HxWx3 image."""

    def __init__(self, width: int, height: int, channels: int = 3) -> None:
        self.shape = (height, width, channels)


class FakeRequest:
    """Simulates Picamera2 CompletedRequest and tracks release()."""

    def __init__(self, width: int, height: int, metadata: dict[str, object]) -> None:
        self._width = width
        self._height = height
        self._metadata = metadata
        self.released = False

    def make_array(self, stream_name: str) -> FakeArray:
        assert stream_name == "main"
        return FakeArray(self._width, self._height)

    def get_metadata(self) -> dict[str, object]:
        return dict(self._metadata)

    def release(self) -> None:
        self.released = True


class FakePicamera2:
    """In-memory mock mimicking Raspberry Pi Picamera2 API for IMX477."""

    def __init__(self) -> None:
        self.sensor_modes = [
            {"size": (1332, 990), "crop_limits": (696, 528, 2664, 1980), "fps": 120.0},
            {"size": (2028, 1520), "crop_limits": (0, 0, 4056, 3040), "fps": 40.0},
            {"size": (4056, 3040), "crop_limits": (0, 0, 4056, 3040), "fps": 10.0},
        ]
        self.created_video_cfg: dict[str, object] | None = None
        self.created_still_cfg: dict[str, object] | None = None
        self.configured_cfg: dict[str, object] | None = None
        self.controls_history: list[dict[str, object]] = []
        self.requests: list[FakeRequest] = []
        self.started = False
        self.stopped = False
        self.closed = False

    def create_video_configuration(self, **kwargs: object) -> dict[str, object]:
        self.created_video_cfg = dict(kwargs)
        return dict(kwargs)

    def create_still_configuration(self, **kwargs: object) -> dict[str, object]:
        self.created_still_cfg = dict(kwargs)
        return dict(kwargs)

    def configure(self, config: dict[str, object]) -> None:
        self.configured_cfg = config

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def close(self) -> None:
        self.closed = True

    def set_controls(self, controls: dict[str, object]) -> None:
        self.controls_history.append(dict(controls))

    def capture_request(self) -> FakeRequest:
        main = self.created_video_cfg["main"]  # type: ignore[index]
        w, h = main["size"]  # type: ignore[index]
        req = FakeRequest(w, h, {"ExposureTime": 2500, "AnalogueGain": 1.25})
        self.requests.append(req)
        return req

    def switch_mode_and_capture_request(self, still_cfg: dict[str, object]) -> FakeRequest:
        main = still_cfg["main"]  # type: ignore[index]
        w, h = main["size"]  # type: ignore[index]
        req = FakeRequest(w, h, {"ExposureTime": 2500, "AnalogueGain": 1.25})
        self.requests.append(req)
        return req


class CameraTest(unittest.TestCase):
    """Verify Stage 3 camera lifecycle, controls, still switching, and CLI."""

    def setUp(self) -> None:
        self.settings = load_settings("config/settings.json")
        self.cam_cfg = self.settings.camera

    def test_open_selects_full_fov_sensor_mode_and_releases_requests(self) -> None:
        fake = FakePicamera2()
        cam = DownwardCamera(self.cam_cfg, picamera2_factory=lambda: fake)
        cam.open()

        self.assertTrue(cam.is_open)
        self.assertTrue(fake.started)
        self.assertEqual(cam.selected_sensor_size, (2028, 1520))
        assert fake.created_video_cfg is not None
        assert fake.created_still_cfg is not None
        self.assertEqual(fake.created_video_cfg["main"], {"size": (640, 480), "format": "RGB888"})
        self.assertEqual(fake.created_still_cfg["main"], {"size": (4056, 3040), "format": "RGB888"})
        self.assertEqual(fake.created_still_cfg["buffer_count"], 1)

        det = cam.capture_detection_frame()
        self.assertEqual((det.width, det.height), (640, 480))
        self.assertEqual(det.stream_mode, "lores_detection")

        still = cam.capture_full_res_still()
        self.assertEqual((still.width, still.height), (4056, 3040))
        self.assertEqual(still.stream_mode, "full_still")

        self.assertEqual(len(fake.requests), 2)
        self.assertTrue(all(req.released for req in fake.requests))

        cam.close()
        self.assertFalse(cam.is_open)
        self.assertTrue(fake.stopped)
        self.assertTrue(fake.closed)

    def test_sensor_mode_fallback_picks_largest_crop_area(self) -> None:
        fake = FakePicamera2()
        bad_cfg = dataclasses.replace(self.cam_cfg, sensor_output_size=(999, 999))
        chosen = select_sensor_output_size(fake, bad_cfg)
        self.assertEqual(chosen, (2028, 1520))

    def test_manual_exposure_controls_and_validation(self) -> None:
        manual_cfg = dataclasses.replace(
            self.cam_cfg,
            manual_exposure=True,
            exposure_time_us=100000,
            analogue_gain=2.5,
        )
        controls = build_camera_controls(manual_cfg)
        self.assertFalse(controls["AeEnable"])
        self.assertEqual(controls["ExposureTime"], 100000)
        self.assertEqual(controls["AnalogueGain"], 2.5)
        self.assertEqual(controls["FrameDurationLimits"], (100, 100000))

        invalid_cfg = dataclasses.replace(self.cam_cfg, manual_exposure=True, exposure_time_us=None)
        with self.assertRaises(CameraError):
            build_camera_controls(invalid_cfg)

        fake = FakePicamera2()
        cam = DownwardCamera(self.cam_cfg, picamera2_factory=lambda: fake)
        cam.open()
        cam.set_exposure(manual_exposure=True, exposure_time_us=2000, analogue_gain=1.8)
        self.assertEqual(fake.controls_history[-1]["AeEnable"], False)
        self.assertEqual(fake.controls_history[-1]["ExposureTime"], 2000)
        cam.capture_full_res_still()
        # Manual controls are re-applied after mode switch
        self.assertEqual(fake.controls_history[-1]["ExposureTime"], 2000)
        cam.close()

    def test_non_blocking_background_queue_stream(self) -> None:
        fake = FakePicamera2()
        cam = DownwardCamera(self.cam_cfg, picamera2_factory=lambda: fake)
        cam.open()
        cam.start_stream()
        time.sleep(0.05)
        frame = cam.get_latest_frame(timeout_s=0.5)
        self.assertIsNotNone(frame)
        assert frame is not None
        self.assertEqual((frame.width, frame.height), (640, 480))
        cam.stop_stream()
        self.assertFalse(cam.is_streaming)
        cam.close()

    def test_save_frame_and_cli_overrides(self) -> None:
        frame = CapturedFrame(
            image=FakeArray(640, 480),
            timestamp_mono=1.0,
            width=640,
            height=480,
            stream_mode="lores_detection",
        )
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "sub" / "test.jpg"
            saved_calls: list[tuple[str, object, list[int]]] = []

            def fake_writer(path: str, img: object, params: list[int]) -> bool:
                saved_calls.append((path, img, params))
                Path(path).write_bytes(b"fakejpeg")
                return True

            out = save_frame(frame, dest, jpeg_quality=90, writer=fake_writer)
            self.assertEqual(out, dest)
            self.assertEqual(len(saved_calls), 1)
            self.assertEqual(saved_calls[0][2], [1, 90])

        args_bad = parse_args(["--manual-exposure"])
        with self.assertRaises(CameraError):
            apply_cli_camera_overrides(self.cam_cfg, args_bad)

        args_ok = parse_args(["--exposure-us", "3000", "--gain", "1.5"])
        overridden = apply_cli_camera_overrides(self.cam_cfg, args_ok)
        self.assertTrue(overridden.manual_exposure)
        self.assertEqual(overridden.exposure_time_us, 3000)
        self.assertEqual(overridden.analogue_gain, 1.5)

    def test_run_camera_test_end_to_end_with_mocked_cv2(self) -> None:
        fake = FakePicamera2()
        cam = DownwardCamera(self.cam_cfg, picamera2_factory=lambda: fake)
        fake_cv2 = mock.MagicMock()
        fake_cv2.IMWRITE_JPEG_QUALITY = 1
        fake_cv2.imwrite.return_value = True

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "camera_test"
            with mock.patch("vision.camera.cv2", fake_cv2):
                with contextlib.redirect_stdout(io.StringIO()):
                    rc = run_camera_test(
                        camera=cam,
                        cam_cfg=self.cam_cfg,
                        out_dir=out_dir,
                        duration_s=0.05,
                        save_count=2,
                        capture_still=True,
                        threaded=False,
                    )
            cam.close()
            self.assertEqual(rc, 0)
            self.assertGreaterEqual(fake_cv2.imwrite.call_count, 2)

    def test_rejects_bad_sensor_output_size_in_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = Path("config/settings.json").read_text(encoding="utf-8")
            bad = raw.replace("[2028, 1520]", "[2028]")
            cfg_file = root / "settings.json"
            cfg_file.write_text(bad, encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_settings(cfg_file, project_root=root)


if __name__ == "__main__":
    unittest.main()
