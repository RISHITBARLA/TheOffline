"""Picamera2 wrapper for the downward-facing Sony IMX477 camera.

Provides:
- Fast low-resolution detection stream (640x480) for Stage 4/5 vision loops
- On-demand full-resolution still capture (4056x3040) for QR detail/archiving
- Optional manual exposure & gain controls (to prevent motion blur outdoors)
- Non-blocking background capture thread with drop-oldest bounded queue

References:
- Raspberry Pi Picamera2 Manual (stream configurations, RGB888=BGR layout,
  switch_mode_and_capture_request, and ExposureTime/AnalogueGain controls):
  https://datasheets.raspberrypi.com/camera/picamera2-manual.pdf
"""

from __future__ import annotations

import dataclasses
import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

try:
    import cv2
except ImportError:  # pragma: no cover - installed on Raspberry Pi via apt python3-opencv
    cv2 = None

try:
    from picamera2 import Picamera2
except ImportError:  # pragma: no cover - installed on Raspberry Pi via apt python3-picamera2
    Picamera2 = None

try:
    from libcamera import Transform
except ImportError:  # pragma: no cover - installed on Raspberry Pi with libcamera
    Transform = None

from core.config_loader import CameraConfig

LOGGER = logging.getLogger(__name__)


class CameraError(Exception):
    """Raised when camera initialization, configuration, capture, or saving fails."""


@dataclass(frozen=True)
class CapturedFrame:
    """Single captured image frame with monotonic timestamp and camera metadata."""

    image: Any
    timestamp_mono: float
    width: int
    height: int
    stream_mode: str
    metadata: dict[str, Any] = field(default_factory=dict)
    sharpness: float | None = None
    main_y: Any = None
    main_size: tuple[int, int] | None = None
    lores_y: Any = None
    main_y_timestamp_mono: float | None = None
    main_metadata: dict[str, Any] | None = None


def capture_time_mono(metadata: dict[str, Any]) -> float:
    """Translate libcamera boot nanoseconds to the monotonic domain used by telemetry."""
    now = time.monotonic()
    timestamp = metadata.get("SensorTimestamp")
    if isinstance(timestamp, int) and hasattr(time, "CLOCK_BOOTTIME"):
        elapsed_ns = time.clock_gettime_ns(time.CLOCK_BOOTTIME) - timestamp
        return now - elapsed_ns / 1e9
    return now


def _default_picamera2_factory() -> Any:
    if Picamera2 is None:
        raise CameraError(
            "picamera2 is not installed or visible in this Python environment. "
            "On the Raspberry Pi, install `python3-picamera2` via apt and create the venv "
            "with `python3 -m venv --system-site-packages .venv`."
        )
    return Picamera2()


def _build_transform(flip_horizontal: bool, flip_vertical: bool) -> Any | None:
    if Transform is None:
        if flip_horizontal or flip_vertical:
            LOGGER.warning("libcamera.Transform unavailable; camera flip flags ignored.")
        return None
    return Transform(hflip=1 if flip_horizontal else 0, vflip=1 if flip_vertical else 0)


def build_camera_controls(config: CameraConfig) -> dict[str, Any]:
    """Build libcamera/Picamera2 control dict from ``CameraConfig``."""
    frame_duration_us = max(1, int(round(1_000_000.0 / config.fps)))

    if config.manual_exposure:
        if config.exposure_time_us is None or config.exposure_time_us <= 0:
            raise CameraError("manual_exposure=True requires a positive exposure_time_us.")
        if config.analogue_gain is None or config.analogue_gain <= 0:
            raise CameraError("manual_exposure=True requires a positive analogue_gain.")
        max_duration_us = max(frame_duration_us, int(config.exposure_time_us))
        return {
            "AeEnable": False,
            "ExposureTime": int(config.exposure_time_us),
            "AnalogueGain": float(config.analogue_gain),
            "FrameDurationLimits": (100, max_duration_us),
        }

    return {
        "AeEnable": True,
        "FrameDurationLimits": (100, frame_duration_us),
    }


def select_sensor_output_size(picam2: Any, config: CameraConfig) -> tuple[int, int] | None:
    """Choose a sensor readout size that preserves full 4:3 FOV on IMX477."""
    desired = config.sensor_output_size
    modes = getattr(picam2, "sensor_modes", None)

    if not modes:
        return desired

    available_sizes: list[tuple[int, int]] = []
    for mode in modes:
        size = mode.get("size") if isinstance(mode, dict) else None
        if isinstance(size, (tuple, list)) and len(size) == 2:
            available_sizes.append((int(size[0]), int(size[1])))

    if desired is not None:
        if desired in available_sizes:
            return desired
        LOGGER.warning(
            "Configured sensor_output_size %s not found in sensor_modes %s; selecting best full-FOV mode.",
            desired,
            available_sizes,
        )

    # Fallback: pick highest-FPS mode covering the largest sensor crop area.
    best_mode: dict[str, Any] | None = None
    best_score: tuple[int, float] = (-1, -1.0)
    for mode in modes:
        if not isinstance(mode, dict) or "size" not in mode:
            continue
        crop = mode.get("crop_limits")
        crop_area = int(crop[2]) * int(crop[3]) if isinstance(crop, (tuple, list)) and len(crop) == 4 else 0
        fps_val = float(mode.get("fps", 0.0))
        score = (crop_area, fps_val)
        if score > best_score:
            best_score = score
            best_mode = mode

    if best_mode is not None:
        sz = best_mode["size"]
        return (int(sz[0]), int(sz[1]))
    return None


def _extract_image_size(image: Any, fallback_w: int, fallback_h: int) -> tuple[int, int]:
    shape = getattr(image, "shape", None)
    if shape is not None and len(shape) >= 2:
        return int(shape[1]), int(shape[0])
    return fallback_w, fallback_h


class DownwardCamera:
    """Manages Picamera2 low-res detection streaming and full-res still capture."""

    def __init__(
        self,
        config: CameraConfig,
        picamera2_factory: Callable[[], Any] | None = None,
    ) -> None:
        self._config = config
        self._factory = picamera2_factory or _default_picamera2_factory
        self._cam_lock = threading.RLock()
        self._picam2: Any = None
        self._detection_config: Any = None
        self._still_config: Any = None
        self._active_controls: dict[str, Any] = {}
        self._sensor_size: tuple[int, int] | None = None
        self._is_open = False

        self._stream_stop = threading.Event()
        self._stream_thread: threading.Thread | None = None
        self._frame_queue: queue.Queue[CapturedFrame] = queue.Queue(maxsize=max(1, config.frame_queue_size))

    @property
    def is_open(self) -> bool:
        """Return True if the camera is initialized and running."""
        return self._is_open

    @property
    def is_streaming(self) -> bool:
        """Return True while the background capture thread is active."""
        return (
            self._stream_thread is not None
            and self._stream_thread.is_alive()
            and not self._stream_stop.is_set()
        )

    @property
    def selected_sensor_size(self) -> tuple[int, int] | None:
        """Return the active sensor readout resolution chosen during open()."""
        return self._sensor_size

    def __enter__(self) -> DownwardCamera:
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def open(self) -> None:
        """Configure Picamera2 with detection + still profiles and start capture."""
        with self._cam_lock:
            if self._is_open:
                LOGGER.debug("Camera already open; skipping open().")
                return

            try:
                picam2 = self._factory()
                controls = build_camera_controls(self._config)
                transform = _build_transform(
                    self._config.flip_horizontal,
                    self._config.flip_vertical,
                )
                sensor_size = select_sensor_output_size(picam2, self._config)

                det_kwargs: dict[str, Any] = {
                    "main": {
                        "size": (self._config.low_res_width, self._config.low_res_height),
                        "format": self._config.pixel_format,
                    },
                    "buffer_count": self._config.buffer_count,
                    "controls": controls,
                }
                if sensor_size is not None:
                    det_kwargs["sensor"] = {"output_size": sensor_size}
                if transform is not None:
                    det_kwargs["transform"] = transform

                still_kwargs: dict[str, Any] = {
                    "main": {
                        "size": (self._config.still_width, self._config.still_height),
                        "format": self._config.pixel_format,
                    },
                    "buffer_count": self._config.still_buffer_count,
                    "controls": controls,
                }
                if transform is not None:
                    still_kwargs["transform"] = transform

                detection_cfg = picam2.create_video_configuration(**det_kwargs)
                still_cfg = picam2.create_still_configuration(**still_kwargs)

                picam2.configure(detection_cfg)
                picam2.start()
                self._apply_controls_safe(picam2, controls)

                self._picam2 = picam2
                self._detection_config = detection_cfg
                self._still_config = still_cfg
                self._active_controls = controls
                self._sensor_size = sensor_size
                self._is_open = True

                LOGGER.info(
                    "Camera started: detection=%dx%d (%s @ %d fps), still=%dx%d, sensor=%s, manual_exp=%s",
                    self._config.low_res_width,
                    self._config.low_res_height,
                    self._config.pixel_format,
                    self._config.fps,
                    self._config.still_width,
                    self._config.still_height,
                    sensor_size,
                    self._config.manual_exposure,
                )
            except CameraError:
                raise
            except Exception as exc:
                self._cleanup_picam2()
                raise CameraError(f"Failed to initialize Picamera2: {exc}") from exc

    def _apply_controls_safe(self, picam2: Any, controls: dict[str, Any]) -> None:
        if hasattr(picam2, "set_controls"):
            try:
                picam2.set_controls(controls)
            except Exception as exc:
                LOGGER.warning("Picamera2 set_controls(%s) warning: %s", controls, exc)

    def _cleanup_picam2(self) -> None:
        picam2 = self._picam2
        self._picam2 = None
        self._detection_config = None
        self._still_config = None
        self._is_open = False
        if picam2 is not None:
            for fn_name in ("stop", "close"):
                fn = getattr(picam2, fn_name, None)
                if callable(fn):
                    try:
                        fn()
                    except Exception as exc:  # pragma: no cover - defensive cleanup
                        LOGGER.warning("Error during picam2.%s(): %s", fn_name, exc)

    def close(self) -> None:
        """Stop background streaming (if active) and release camera resources."""
        self.stop_stream()
        with self._cam_lock:
            if self._picam2 is not None:
                LOGGER.info("Closing camera...")
            self._cleanup_picam2()

    def _require_open(self) -> Any:
        if not self._is_open or self._picam2 is None:
            raise CameraError("Camera is not open. Call open() first.")
        return self._picam2

    def set_exposure(
        self,
        manual_exposure: bool,
        exposure_time_us: int | None = None,
        analogue_gain: float | None = None,
    ) -> None:
        """Update auto/manual exposure settings cleanly at runtime."""
        updated = dataclasses.replace(
            self._config,
            manual_exposure=manual_exposure,
            exposure_time_us=exposure_time_us if manual_exposure else None,
            analogue_gain=analogue_gain if manual_exposure else None,
        )
        controls = build_camera_controls(updated)
        with self._cam_lock:
            picam2 = self._require_open()
            self._config = updated
            self._active_controls = controls
            self._apply_controls_safe(picam2, controls)
            LOGGER.info("Updated camera exposure controls: %s", controls)

    def capture_detection_frame(self) -> CapturedFrame:
        """Capture one low-resolution (640x480) frame and metadata synchronously."""
        with self._cam_lock:
            picam2 = self._require_open()
            try:
                if hasattr(picam2, "capture_request"):
                    request = picam2.capture_request()
                    try:
                        image = request.make_array("main")
                        metadata = dict(request.get_metadata() or {})
                    finally:
                        request.release()
                else:
                    image = picam2.capture_array("main")
                    metadata = dict(picam2.capture_metadata() or {}) if hasattr(picam2, "capture_metadata") else {}
            except Exception as exc:
                raise CameraError(f"Failed to capture detection frame: {exc}") from exc

            width, height = _extract_image_size(
                image,
                self._config.low_res_width,
                self._config.low_res_height,
            )
            return CapturedFrame(
                image=image,
                timestamp_mono=capture_time_mono(metadata),
                width=width,
                height=height,
                stream_mode="lores_detection",
                metadata=metadata,
            )

    def capture_full_res_still(self) -> CapturedFrame:
        """Temporarily switch to still mode, capture 4056x3040 image, and restore stream."""
        with self._cam_lock:
            picam2 = self._require_open()
            try:
                if hasattr(picam2, "switch_mode_and_capture_request"):
                    request = picam2.switch_mode_and_capture_request(self._still_config)
                    try:
                        image = request.make_array("main")
                        metadata = dict(request.get_metadata() or {})
                    finally:
                        request.release()
                else:
                    image = picam2.switch_mode_and_capture_array(self._still_config, "main")
                    metadata = {}
                if self._config.manual_exposure:
                    self._apply_controls_safe(picam2, self._active_controls)
            except Exception as exc:
                raise CameraError(f"Failed to capture full-resolution still: {exc}") from exc

            width, height = _extract_image_size(
                image,
                self._config.still_width,
                self._config.still_height,
            )
            return CapturedFrame(
                image=image,
                timestamp_mono=capture_time_mono(metadata),
                width=width,
                height=height,
                stream_mode="full_still",
                metadata=metadata,
            )

    def start_stream(self) -> None:
        """Start non-blocking background thread pushing detection frames into a queue."""
        if self.is_streaming:
            LOGGER.debug("Camera background stream already running.")
            return
        self._require_open()
        self._clear_queue()
        self._stream_stop.clear()
        self._stream_thread = threading.Thread(
            target=self._stream_loop,
            name="camera-capture",
            daemon=True,
        )
        self._stream_thread.start()
        LOGGER.info("Background camera capture thread started (queue_size=%d).", self._frame_queue.maxsize)

    def stop_stream(self, join_timeout_s: float = 2.0) -> None:
        """Stop background capture thread cleanly."""
        self._stream_stop.set()
        thread = self._stream_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=join_timeout_s)
        self._stream_thread = None

    def get_latest_frame(self, timeout_s: float = 0.2) -> CapturedFrame | None:
        """Pop the next frame from the background stream queue without blocking long."""
        try:
            return self._frame_queue.get(timeout=max(0.0, timeout_s))
        except queue.Empty:
            return None

    def _clear_queue(self) -> None:
        while True:
            try:
                self._frame_queue.get_nowait()
            except queue.Empty:
                break

    def _push_frame_drop_oldest(self, frame: CapturedFrame) -> None:
        while True:
            try:
                self._frame_queue.put_nowait(frame)
                return
            except queue.Full:
                try:
                    self._frame_queue.get_nowait()
                except queue.Empty:
                    pass

    def _stream_loop(self) -> None:
        while not self._stream_stop.is_set():
            try:
                frame = self.capture_detection_frame()
                self._push_frame_drop_oldest(frame)
            except Exception:
                LOGGER.exception("Error in background camera capture loop.")
                self._stream_stop.wait(0.1)


def save_frame(
    frame: CapturedFrame,
    output_path: str | Path,
    jpeg_quality: int = 95,
    writer: Callable[[str, Any, list[int]], bool] | None = None,
) -> Path:
    """Save a ``CapturedFrame`` to disk via OpenCV, creating parent directories."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    params: list[int] = []
    suffix = dest.suffix.lower()
    if writer is None:
        if cv2 is None:
            raise CameraError(
                "OpenCV (cv2) is not available. Install `python3-opencv` via apt inside a "
                "`--system-site-packages` venv."
            )
        if suffix in {".jpg", ".jpeg"}:
            params = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
        ok = bool(cv2.imwrite(str(dest), frame.image, params))
    else:
        if suffix in {".jpg", ".jpeg"}:
            params = [1, int(jpeg_quality)]
        ok = bool(writer(str(dest), frame.image, params))

    if not ok:
        raise CameraError(f"Failed to write image frame to {dest}")
    return dest
