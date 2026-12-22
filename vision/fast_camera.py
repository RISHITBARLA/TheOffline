"""High-FPS dual-stream Picamera2 capture with short-exposure vibration freeze & sharpness ring.

WP1 Architecture (Sony IMX477 on Raspberry Pi 4):
- Single Picamera2 instance serving preview, YOLO, and QR concurrently (never opened twice).
- Primary profile:
    main  = 2028x1520 YUV420 (or RGB888 if configured) — full-FOV 2x2 binned sensor readout
            (Y plane is native 2028x1520 grayscale for zero-conversion WP5 QR ROI crops)
    lores = 640x480 YUV420 — hardware-scaled by the Pi 4 ISP for YOLO & Web GCS preview
    raw   = 2028x1520 — forces the 40 FPS full-FOV binned IMX477 sensor mode
    buffer_count = 6
- Fixed short exposure (default 1500 us, AeEnable=False) to freeze quadcopter vibration blur,
  with gain-first adaptation (AnalogueGain clamped [1, 16]) and last-resort exposure ramp
  capped at 4000 us.
- 8-frame sharpness ring buffer scored by Laplacian variance on a 320x240 grayscale Y slice
  (zero color conversion, zero resize):
    * get_latest() / get_latest_frame() — newest frame for smooth live preview
    * get_sharpest(window_s=0.12)       — crispest recent frame for YOLO
    * get_recent_frames(window_s=0.15)  — recent frames for multi-frame QR voting
    * crop_main_y(frame, lores_bbox)    — high-res grayscale ROI crop from main Y plane
- Automatic ISP saturation fallback ladder (logged + reported in get_status() / /api/status):
    0: main 2028x1520 @ 40 FPS (raw 2028x1520)
    1: main 1332x990  @ 40 FPS (raw 2028x1520)
    2: main 2028x1520 @ 30 FPS (raw 2028x1520)
    3: main 1332x990  @ 30 FPS (auto raw)
"""

from __future__ import annotations

from collections import deque
from vision.qr_geometry import stream_pair
from dataclasses import dataclass
import logging
import threading
import time
from typing import Any, Callable

try:
    import cv2
except ImportError:  # pragma: no cover - installed on Raspberry Pi via apt python3-opencv
    cv2 = None

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

try:
    from picamera2 import MappedArray, Picamera2
except ImportError:  # pragma: no cover - installed on Raspberry Pi via apt python3-picamera2
    MappedArray = None
    Picamera2 = None

from core.config_loader import CameraConfig
from vision.camera import (
    CameraError,
    CapturedFrame,
    _build_transform,
    capture_time_mono,
    _default_picamera2_factory,
)

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class FastCameraProfile:
    """Single video profile in the ISP fallback ladder."""

    level: int
    label: str
    main_size: tuple[int, int]
    lores_size: tuple[int, int]
    raw_size: tuple[int, int] | None
    fps: int
    main_format: str


def build_fallback_profiles(config: CameraConfig) -> tuple[FastCameraProfile, ...]:
    """Build ordered primary + ISP saturation fallback profiles from ``CameraConfig``."""
    main_w, main_h = int(config.fast_main_width), int(config.fast_main_height)
    lores = (int(config.low_res_width), int(config.low_res_height))
    target_fps = int(config.fast_fps)
    reduced_fps = min(30, target_fps)
    fmt = str(config.fast_main_format).upper()
    raw_binned = (2028, 1520)

    profiles = [
        FastCameraProfile(
            level=0,
            label=f"primary_{main_w}x{main_h}_{fmt}_{target_fps}fps",
            main_size=(main_w, main_h),
            lores_size=lores,
            raw_size=raw_binned,
            fps=target_fps,
            main_format=fmt,
        ),
        FastCameraProfile(
            level=1,
            label=f"fallback_1332x990_{fmt}_{target_fps}fps",
            main_size=(1332, 990),
            lores_size=lores,
            raw_size=raw_binned,
            fps=target_fps,
            main_format=fmt,
        ),
        FastCameraProfile(
            level=2,
            label=f"fallback_{main_w}x{main_h}_{fmt}_{reduced_fps}fps",
            main_size=(main_w, main_h),
            lores_size=lores,
            raw_size=raw_binned,
            fps=reduced_fps,
            main_format=fmt,
        ),
        FastCameraProfile(
            level=3,
            label=f"fallback_1332x990_{fmt}_{reduced_fps}fps",
            main_size=(1332, 990),
            lores_size=lores,
            raw_size=None,
            fps=reduced_fps,
            main_format=fmt,
        ),
    ]
    return tuple(profiles)


def compute_sharpness_laplacian(
    gray_or_bgr: Any,
    cv2_mod: Any = None,
    np_mod: Any = None,
) -> float:
    """Compute Laplacian variance sharpness score on a ~320x240 grayscale slice.

    Accepts a 2D grayscale/Y-plane array (fastest path: 2x strided slice if >= 640px wide,
    zero allocation/resize) or a 3-channel BGR array.
    """
    c_mod = cv2 if cv2_mod is None else cv2_mod
    n_mod = np if np_mod is None else np_mod
    if c_mod is None or n_mod is None:
        return 0.0
    shape = getattr(gray_or_bgr, "shape", None)
    if shape is None or len(shape) < 2:
        return 0.0

    if len(shape) == 3:
        h, w = int(shape[0]), int(shape[1])
        sub = gray_or_bgr[::2, ::2] if (w >= 560 and h >= 400) else gray_or_bgr
        gray = c_mod.cvtColor(sub, c_mod.COLOR_BGR2GRAY)
    else:
        h, w = int(shape[0]), int(shape[1])
        gray = gray_or_bgr[::2, ::2] if (w >= 560 and h >= 400) else gray_or_bgr

    gh, gw = int(gray.shape[0]), int(gray.shape[1])
    if gw > 360 or gh > 270:
        gray = c_mod.resize(gray, (320, 240), interpolation=c_mod.INTER_AREA)

    lap = c_mod.Laplacian(gray, c_mod.CV_32F)
    return float(n_mod.var(lap))


def yuv420_to_bgr_and_y(
    yuv_buf: Any,
    width: int,
    height: int,
    cv2_mod: Any = None,
    np_mod: Any = None,
) -> tuple[Any, Any]:
    """Convert a Picamera2 YUV420 (I420) buffer of nominal ``(width, height)`` to ``(bgr, y_plane)``.

    Handles Pi 4 64-byte row stride padding cleanly when ``yuv_buf.shape[1] > width``.
    """
    c_mod = cv2 if cv2_mod is None else cv2_mod
    n_mod = np if np_mod is None else np_mod
    if yuv_buf is None:
        raise CameraError("Empty YUV420 buffer.")

    shape = getattr(yuv_buf, "shape", None)
    if shape is None or len(shape) < 2:
        raise CameraError(f"Unexpected YUV420 array shape: {shape!r}")

    # Defensive pass-through if a mock/test passed an already-BGR HxWx3 image
    if len(shape) == 3 and int(shape[2]) >= 3:
        bgr = yuv_buf[:, :, :3]
        gray = c_mod.cvtColor(bgr, c_mod.COLOR_BGR2GRAY) if c_mod is not None else bgr[:, :, 0]
        return bgr, gray

    if c_mod is None or n_mod is None:
        raise CameraError("OpenCV (cv2) and NumPy are required to decode YUV420 frames.")

    buf_h, stride = int(shape[0]), int(shape[1])
    expected_h = (height * 3) // 2
    if buf_h < expected_h or stride < width:
        raise CameraError(
            f"YUV420 buffer shape {shape} too small for nominal {width}x{height} (need >= {expected_h}x{width})."
        )

    y_plane = n_mod.ascontiguousarray(yuv_buf[:height, :width])
    if stride == width and buf_h == expected_h:
        bgr = c_mod.cvtColor(yuv_buf, c_mod.COLOR_YUV2BGR_I420)
        return bgr, y_plane

    # Repack padded I420 planes (Y: Hxstride, U: (H/2)x(stride/2), V: (H/2)x(stride/2))
    half_h = height // 2
    half_w = width // 2
    u_rows = half_h // 2
    # Picamera2 lays out YUV420 as H rows of stride (Y), then H/4 rows of stride (each holds 2 U rows of stride/2),
    # then H/4 rows of stride (V). Flattening by stride bytes recovers exact U/V row strides cleanly.
    y_bytes = height * stride
    uv_stride = stride // 2
    uv_plane_bytes = half_h * uv_stride
    flat = n_mod.asarray(yuv_buf).reshape(-1)
    u_raw = flat[y_bytes : y_bytes + uv_plane_bytes].reshape(half_h, uv_stride)[:, :half_w]
    v_raw = flat[y_bytes + uv_plane_bytes : y_bytes + 2 * uv_plane_bytes].reshape(half_h, uv_stride)[:, :half_w]
    packed = n_mod.empty((expected_h, width), dtype=n_mod.uint8)
    packed[:height, :] = y_plane
    packed[height : height + u_rows, :] = n_mod.ascontiguousarray(u_raw).reshape(u_rows, width)
    packed[height + u_rows : expected_h, :] = n_mod.ascontiguousarray(v_raw).reshape(u_rows, width)
    bgr = c_mod.cvtColor(packed, c_mod.COLOR_YUV2BGR_I420)
    return bgr, y_plane


def extract_main_y_plane(
    main_buf: Any,
    width: int,
    height: int,
    main_format: str = "YUV420",
    cv2_mod: Any = None,
    np_mod: Any = None,
) -> Any:
    """Extract a contiguous ``(height, width)`` uint8 grayscale view/copy from the main stream."""
    c_mod = cv2 if cv2_mod is None else cv2_mod
    n_mod = np if np_mod is None else np_mod
    shape = getattr(main_buf, "shape", None)
    if shape is None or len(shape) < 2:
        return None
    if len(shape) == 3 and int(shape[2]) >= 3:
        if c_mod is not None:
            return c_mod.cvtColor(main_buf[:height, :width, :3], c_mod.COLOR_BGR2GRAY)
        return main_buf[:height, :width, 0].copy()
    if n_mod is not None:
        return n_mod.array(main_buf[:height, :width], dtype=n_mod.uint8, copy=True)
    return main_buf[:height, :width]


def crop_main_y(
    frame: CapturedFrame,
    lores_bbox: tuple[int, int, int, int],
    pad_ratio: float = 0.25,
    source_crop: tuple | None = None,
) -> tuple[Any | None, tuple[int, int, int, int] | None]:
    """Map a lores ``(x, y, w, h)`` bbox onto ``frame.main_y`` with padding and return ``(crop, main_xywh)``."""
    if frame.main_y is None or frame.main_size is None:
        return (None, None)
    main_w, main_h = int(frame.main_size[0]), int(frame.main_size[1])
    if main_w <= 0 or main_h <= 0 or frame.width <= 0 or frame.height <= 0:
        return (None, None)

    # The retained main plane can belong to an older request than the lores frame.
    metadata = frame.main_metadata if frame.main_metadata is not None else frame.metadata
    source, target = stream_pair((frame.width, frame.height), (main_w, main_h),
                                 source_crop if source_crop is not None else frame.metadata.get("ScalerCrop"),
                                 metadata.get("ScalerCrop"))
    if min(lores_bbox[2:]) <= 0:
        return None, None
    bounds = source.map_box(target, lores_bbox, max(0, pad_ratio))
    if bounds is None:
        return None, None
    x, y, w, h = bounds
    return frame.main_y[y:y+h, x:x+w], bounds


class GainFirstExposureController:
    """Short-exposure vibration-freeze controller with gain-first adaptation.

    Policy:
    - Always keeps ``AeEnable=False``.
    - Prefers keeping ``ExposureTime`` pinned at ``nominal_exposure_us`` (default 1500 us).
    - If too dark: raises ``AnalogueGain`` first up to ``max_gain`` (16.0); only as a last
      resort increases ``ExposureTime`` up to ``max_exposure_us`` (4000 us).
    - If too bright: lowers ``ExposureTime`` back toward ``nominal_exposure_us`` first, then
      lowers ``AnalogueGain`` to ``min_gain`` (1.0), and in bright sun allows ``ExposureTime``
      down to ``min_exposure_us`` (200 us) for even sharper motion freeze.
    """

    def __init__(
        self,
        nominal_exposure_us: int = 1500,
        min_exposure_us: int = 200,
        max_exposure_us: int = 4000,
        min_gain: float = 1.0,
        max_gain: float = 16.0,
        target_luma: float = 115.0,
        deadband_luma: float = 18.0,
        initial_gain: float = 2.0,
        update_interval_s: float = 0.2,
    ) -> None:
        self._nominal_exp = int(nominal_exposure_us)
        self._min_exp = int(min_exposure_us)
        self._max_exp = int(max_exposure_us)
        self._min_gain = float(min_gain)
        self._max_gain = float(max_gain)
        self._target_luma = float(target_luma)
        self._deadband = float(deadband_luma)
        self._update_interval_s = max(0.05, float(update_interval_s))

        self.exposure_us: int = int(nominal_exposure_us)
        self.gain: float = max(self._min_gain, min(self._max_gain, float(initial_gain)))
        self.last_mean_luma: float | None = None
        self._last_update_mono: float = 0.0

    def initial_controls(self, fps: int) -> dict[str, Any]:
        """Build initial Picamera2 controls dict enforcing fixed short exposure and target FPS."""
        frame_dur_us = max(1000, int(round(1_000_000.0 / max(1, int(fps)))))
        return {
            "AeEnable": False,
            "ExposureTime": int(self.exposure_us),
            "AnalogueGain": round(float(self.gain), 2),
            "FrameDurationLimits": (frame_dur_us, frame_dur_us),
        }

    def update(self, mean_luma: float, now_mono: float | None = None) -> dict[str, Any] | None:
        """Compute updated ``ExposureTime``/``AnalogueGain`` controls if luma is outside deadband."""
        now = time.monotonic() if now_mono is None else float(now_mono)
        self.last_mean_luma = float(mean_luma)
        if self._last_update_mono > 0.0 and (now - self._last_update_mono) < self._update_interval_s:
            return None
        self._last_update_mono = now

        err = self._target_luma - float(mean_luma)
        if abs(err) <= self._deadband:
            return None

        # Smooth proportional ratio damped to avoid oscillation on the 2-frame ISP pipeline delay
        safe_luma = max(4.0, float(mean_luma))
        ratio = max(0.55, min(1.85, (self._target_luma / safe_luma) ** 0.5))

        old_exp = self.exposure_us
        old_gain = self.gain
        new_exp = old_exp
        new_gain = old_gain

        if ratio > 1.0:
            # Too dark: (1) raise exposure back to nominal if previously pushed below it in bright sun
            if new_exp < self._nominal_exp:
                cand_exp = min(self._nominal_exp, int(round(new_exp * ratio)))
                rem_ratio = ratio / max(1e-6, cand_exp / float(new_exp))
                new_exp = cand_exp
            else:
                rem_ratio = ratio

            # (2) raise gain first up to max_gain
            if rem_ratio > 1.01 and new_gain < self._max_gain:
                cand_gain = min(self._max_gain, new_gain * rem_ratio)
                rem_ratio = rem_ratio / max(1e-6, cand_gain / new_gain)
                new_gain = cand_gain

            # (3) last resort: raise exposure above nominal, strictly capped at max_exposure_us (4000 us)
            if rem_ratio > 1.02 and new_gain >= (self._max_gain - 0.05) and new_exp < self._max_exp:
                new_exp = min(self._max_exp, int(round(new_exp * rem_ratio)))
        else:
            # Too bright: (1) pull exposure down to nominal first
            if new_exp > self._nominal_exp:
                cand_exp = max(self._nominal_exp, int(round(new_exp * ratio)))
                rem_ratio = ratio / max(1e-6, cand_exp / float(new_exp))
                new_exp = cand_exp
            else:
                rem_ratio = ratio

            # (2) lower gain toward min_gain
            if rem_ratio < 0.99 and new_gain > self._min_gain:
                cand_gain = max(self._min_gain, new_gain * rem_ratio)
                rem_ratio = rem_ratio / max(1e-6, cand_gain / new_gain)
                new_gain = cand_gain

            # (3) in bright sun at min_gain, shorten exposure even further (down to min_exposure_us)
            if rem_ratio < 0.98 and new_gain <= (self._min_gain + 0.05) and new_exp > self._min_exp:
                new_exp = max(self._min_exp, int(round(new_exp * rem_ratio)))

        new_exp = max(self._min_exp, min(self._max_exp, int(new_exp)))
        new_gain = round(max(self._min_gain, min(self._max_gain, float(new_gain))), 2)

        exp_changed = abs(new_exp - old_exp) >= 50
        gain_changed = abs(new_gain - old_gain) >= 0.15
        if not exp_changed and not gain_changed:
            return None

        self.exposure_us = new_exp
        self.gain = new_gain
        return {
            "AeEnable": False,
            "ExposureTime": self.exposure_us,
            "AnalogueGain": self.gain,
        }


class FastCamera:
    """High-FPS dual-stream IMX477 camera with sharpness ring buffer and ISP fallback.

    Preserves the public API of ``DownwardCamera`` (``open``, ``close``, ``start_stream``,
    ``stop_stream``, ``get_latest_frame``, ``capture_full_res_still``, ``is_open``,
    ``is_streaming``) while adding ``get_latest``, ``get_sharpest``, ``get_recent_frames``,
    ``measured_fps``, and ``get_status``.
    """

    def __init__(
        self,
        config: CameraConfig,
        picamera2_factory: Callable[[], Any] | None = None,
        cv2_mod: Any = None,
        np_mod: Any = None,
    ) -> None:
        self._config = config
        self._factory = picamera2_factory or _default_picamera2_factory
        self._cv2 = cv2 if cv2_mod is None else cv2_mod
        self._np = np if np_mod is None else np_mod
        self._profiles = build_fallback_profiles(config)

        self._cam_lock = threading.RLock()
        self._picam2: Any = None
        self._still_config: Any = None
        self._active_profile: FastCameraProfile = self._profiles[0]
        self._fallback_reason: str | None = None
        self._is_open = False

        self._exposure_ctrl = GainFirstExposureController(
            nominal_exposure_us=config.fast_exposure_us,
            min_exposure_us=config.fast_min_exposure_us,
            max_exposure_us=config.fast_max_exposure_us,
            min_gain=config.fast_min_gain,
            max_gain=config.fast_max_gain,
            target_luma=config.fast_target_luma,
        )

        self._stream_stop = threading.Event()
        self._stream_thread: threading.Thread | None = None

        self._ring_cond = threading.Condition()
        self._ring: deque[CapturedFrame] = deque(maxlen=max(2, int(config.fast_ring_size)))
        self._frame_seq: int = 0
        self._last_popped_seq: int = 0
        self._main_y_decimate: int = 4
        self._last_main_y: Any = None
        self._last_main_y_ts: float | None = None
        self._main_metadata = None
        self._measured_fps: float = 0.0
        self._fps_window_ts: deque[float] = deque(maxlen=45)
        self._profile_started_mono: float = 0.0
        self._low_fps_since_mono: float | None = None
        self._metering_lock = threading.Lock()
        self._metering_roi: tuple[int, int, int, int] | None = None
        self._highlight_clip_pct: float = 0.08
        self._last_roi_clip_frac: float | None = None

    def set_metering_roi(
        self,
        lores_bbox: tuple[int, int, int, int] | None,
        highlight_clip_pct: float = 0.08,
    ) -> None:
        """Set box-ROI (in lores pixel coords) for exposure metering to avoid sunlight white-label clipping."""
        with self._metering_lock:
            self._metering_roi = tuple(int(v) for v in lores_bbox) if lores_bbox is not None else None
            self._highlight_clip_pct = max(0.01, min(0.8, float(highlight_clip_pct)))
            if lores_bbox is None:
                self._last_roi_clip_frac = None

    def set_high_res_qr_mode(self, enabled: bool) -> None:
        """Capture 2028x1520 ``main_y`` on every frame while hovering for high-res QR bursts."""
        self._main_y_decimate = 1 if enabled else 4

    @property
    def is_open(self) -> bool:
        return self._is_open

    @property
    def is_streaming(self) -> bool:
        return (
            self._stream_thread is not None
            and self._stream_thread.is_alive()
            and not self._stream_stop.is_set()
        )

    @property
    def measured_fps(self) -> float:
        return round(self._measured_fps, 2)

    @property
    def active_profile(self) -> FastCameraProfile:
        return self._active_profile

    def __enter__(self) -> FastCamera:
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _build_video_config_dict(self, profile: FastCameraProfile) -> dict[str, Any]:
        controls = self._exposure_ctrl.initial_controls(profile.fps)
        transform = _build_transform(self._config.flip_horizontal, self._config.flip_vertical)
        kwargs: dict[str, Any] = {
            "main": {"size": profile.main_size, "format": profile.main_format},
            "lores": {"size": profile.lores_size, "format": "YUV420"},
            "buffer_count": int(self._config.fast_buffer_count),
            "controls": controls,
        }
        if profile.raw_size is not None:
            kwargs["raw"] = {"size": profile.raw_size}
        if transform is not None:
            kwargs["transform"] = transform
        return kwargs

    def _configure_and_start_profile(self, picam2: Any, profile: FastCameraProfile) -> None:
        vid_kwargs = self._build_video_config_dict(profile)
        video_cfg = picam2.create_video_configuration(**vid_kwargs)

        still_kwargs: dict[str, Any] = {
            "main": {
                "size": (self._config.still_width, self._config.still_height),
                "format": self._config.pixel_format,
            },
            "buffer_count": self._config.still_buffer_count,
            "controls": self._exposure_ctrl.initial_controls(15),
        }
        transform = _build_transform(self._config.flip_horizontal, self._config.flip_vertical)
        if transform is not None:
            still_kwargs["transform"] = transform
        still_cfg = picam2.create_still_configuration(**still_kwargs)

        picam2.configure(video_cfg)
        picam2.start()
        self._apply_controls_safe(picam2, self._exposure_ctrl.initial_controls(profile.fps))

        self._still_config = still_cfg
        self._active_profile = profile
        self._profile_started_mono = time.monotonic()
        self._low_fps_since_mono = None
        self._fps_window_ts.clear()

    def open(self) -> None:
        """Open Picamera2 with the primary 40 FPS profile, falling back automatically on ISP failure."""
        with self._cam_lock:
            if self._is_open:
                LOGGER.debug("FastCamera already open; skipping open().")
                return

            picam2 = self._factory()
            last_exc: Exception | None = None
            for idx, profile in enumerate(self._profiles):
                try:
                    self._configure_and_start_profile(picam2, profile)
                    self._picam2 = picam2
                    self._is_open = True
                    if idx > 0:
                        self._fallback_reason = f"Startup fallback to {profile.label} after: {last_exc}"
                        LOGGER.warning("FastCamera %s", self._fallback_reason)
                    else:
                        self._fallback_reason = None
                    LOGGER.info(
                        "FastCamera started [%s]: main=%s (%s), lores=%s (YUV420), raw=%s, target=%d fps, exp=%dus, gain=%.2f",
                        profile.label,
                        profile.main_size,
                        profile.main_format,
                        profile.lores_size,
                        profile.raw_size,
                        profile.fps,
                        self._exposure_ctrl.exposure_us,
                        self._exposure_ctrl.gain,
                    )
                    return
                except Exception as exc:
                    last_exc = exc
                    LOGGER.warning("FastCamera profile %s failed (%s); trying next fallback.", profile.label, exc)
                    try:
                        if hasattr(picam2, "stop"):
                            picam2.stop()
                    except Exception:
                        pass

            try:
                if hasattr(picam2, "close"):
                    picam2.close()
            except Exception:
                pass
            raise CameraError(f"FastCamera failed all ISP profiles (last error: {last_exc})") from last_exc

    def _apply_controls_safe(self, picam2: Any, controls: dict[str, Any]) -> None:
        if hasattr(picam2, "set_controls"):
            try:
                picam2.set_controls(controls)
            except Exception as exc:
                LOGGER.warning("FastCamera set_controls(%s) warning: %s", controls, exc)

    def _attempt_runtime_fallback(self, reason: str) -> bool:
        """Step down one profile in the ISP fallback ladder if measured FPS stays saturated."""
        next_level = self._active_profile.level + 1
        if next_level >= len(self._profiles):
            return False
        next_profile = self._profiles[next_level]
        with self._cam_lock:
            if not self._is_open or self._picam2 is None:
                return False
            LOGGER.warning(
                "FastCamera ISP saturation detected (%s); switching %s -> %s",
                reason,
                self._active_profile.label,
                next_profile.label,
            )
            try:
                if hasattr(self._picam2, "stop"):
                    self._picam2.stop()
                self._configure_and_start_profile(self._picam2, next_profile)
                self._fallback_reason = f"{reason} -> switched to {next_profile.label}"
                return True
            except Exception as exc:
                LOGGER.error("FastCamera runtime fallback to %s failed: %s", next_profile.label, exc)
                return False

    def close(self) -> None:
        """Stop capture thread and release Picamera2 cleanly."""
        self.stop_stream()
        with self._cam_lock:
            picam2 = self._picam2
            self._picam2 = None
            self._still_config = None
            self._is_open = False
            if picam2 is not None:
                for fn_name in ("stop", "close"):
                    fn = getattr(picam2, fn_name, None)
                    if callable(fn):
                        try:
                            fn()
                        except Exception as exc:  # pragma: no cover
                            LOGGER.warning("Error during FastCamera.%s(): %s", fn_name, exc)

    def start_stream(self) -> None:
        """Start the single high-FPS capture thread populating the sharpness ring buffer."""
        if self.is_streaming:
            return
        with self._cam_lock:
            if not self._is_open or self._picam2 is None:
                raise CameraError("FastCamera is not open. Call open() first.")
        self._stream_stop.clear()
        self._stream_thread = threading.Thread(
            target=self._capture_loop,
            name="fast-camera-capture",
            daemon=True,
        )
        self._stream_thread.start()

    def stop_stream(self, join_timeout_s: float = 2.0) -> None:
        """Stop background capture thread and wake any blocked consumers."""
        self._stream_stop.set()
        with self._ring_cond:
            self._ring_cond.notify_all()
        thread = self._stream_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=join_timeout_s)
        self._stream_thread = None

    def _capture_one_frame(self) -> CapturedFrame:
        with self._cam_lock:
            if not self._is_open or self._picam2 is None:
                raise CameraError("FastCamera is not open.")
            picam2 = self._picam2
            prof = self._active_profile
            lw, lh = prof.lores_size
            mw, mh = prof.main_size

            request = picam2.capture_request()
            try:
                metadata = dict(request.get_metadata() or {}) if hasattr(request, "get_metadata") else {}
                capture_mono = capture_time_mono(metadata)
                lores_buf = request.make_array("lores")
                # Copy 2028x1520 main_y at ~10 Hz (every 4th frame) to cut Pi RAM bandwidth by 4x at 40 FPS
                want_main_y = (self._frame_seq % self._main_y_decimate == 0) or (self._last_main_y is None)
                if want_main_y:
                    # Zero-copy mmap of main stream on real Picamera2 so only the Y plane is copied
                    if MappedArray is not None and not getattr(picam2, "_is_mock_picamera", False):
                        try:
                            with MappedArray(request, "main") as m:
                                main_y = extract_main_y_plane(
                                    m.array, mw, mh, prof.main_format, cv2_mod=self._cv2, np_mod=self._np
                                )
                        except Exception:
                            main_buf = request.make_array("main")
                            main_y = extract_main_y_plane(
                                main_buf, mw, mh, prof.main_format, cv2_mod=self._cv2, np_mod=self._np
                            )
                    else:
                        main_buf = request.make_array("main")
                        main_y = extract_main_y_plane(
                            main_buf, mw, mh, prof.main_format, cv2_mod=self._cv2, np_mod=self._np
                        )
                    self._last_main_y = main_y
                    self._last_main_y_ts = capture_mono
                    self._main_metadata = metadata
                else:
                    main_y = self._last_main_y
                main_y_ts = self._last_main_y_ts
            finally:
                if hasattr(request, "release"):
                    request.release()

        bgr, lores_y = yuv420_to_bgr_and_y(lores_buf, lw, lh, cv2_mod=self._cv2, np_mod=self._np)
        sharp = compute_sharpness_laplacian(lores_y, cv2_mod=self._cv2, np_mod=self._np)
        now_m = time.monotonic()

        # Gain-first exposure adaptation from box-ROI (preventing sunlit white-label clipping) or full lores Y plane
        if self._np is not None and lores_y is not None:
            with self._metering_lock:
                roi_box = self._metering_roi
                clip_thresh = self._highlight_clip_pct
            eff_luma: float | None = None
            clip_frac: float | None = None
            if roi_box is not None and len(getattr(lores_y, "shape", ())) >= 2:
                rh, rw = int(lores_y.shape[0]), int(lores_y.shape[1])
                rx, ry, rbw, rbh = roi_box
                x0 = max(0, min(rw - 1, rx))
                y0 = max(0, min(rh - 1, ry))
                x1 = max(x0 + 1, min(rw, rx + max(1, rbw)))
                y1 = max(y0 + 1, min(rh, ry + max(1, rbh)))
                roi_patch = lores_y[y0:y1, x0:x1]
                if getattr(roi_patch, "size", 0) > 0:
                    roi_mean = float(self._np.mean(roi_patch))
                    clip_frac = float(self._np.mean(roi_patch >= 245))
                    # Pull exposure/gain down aggressively whenever bright label pixels clip above threshold
                    if clip_frac > clip_thresh:
                        eff_luma = max(
                            roi_mean,
                            float(self._config.fast_target_luma) * (1.0 + 3.0 * (clip_frac - clip_thresh)),
                        )
                    else:
                        eff_luma = roi_mean
            self._last_roi_clip_frac = round(clip_frac, 4) if clip_frac is not None else None
            if eff_luma is None:
                eff_luma = float(self._np.mean(lores_y[::4, ::4]))
            ctrl_update = self._exposure_ctrl.update(eff_luma, now_mono=now_m)
            if ctrl_update is not None:
                with self._cam_lock:
                    if self._picam2 is not None and self._is_open:
                        self._apply_controls_safe(self._picam2, ctrl_update)

        return CapturedFrame(
            image=bgr,
            timestamp_mono=capture_mono,
            width=lw,
            height=lh,
            stream_mode=f"fast_{prof.label}",
            metadata=metadata,
            sharpness=sharp,
            main_y=main_y,
            main_y_timestamp_mono=main_y_ts,
            main_metadata=self._main_metadata,
            main_size=(mw, mh),
            lores_y=lores_y,
        )

    def _capture_loop(self) -> None:
        while not self._stream_stop.is_set():
            try:
                frame = self._capture_one_frame()
                now_m = frame.timestamp_mono

                self._fps_window_ts.append(now_m)
                if len(self._fps_window_ts) >= 5:
                    span = self._fps_window_ts[-1] - self._fps_window_ts[0]
                    if span > 0.01:
                        self._measured_fps = (len(self._fps_window_ts) - 1) / span

                with self._ring_cond:
                    self._ring.append(frame)
                    self._frame_seq += 1
                    self._ring_cond.notify_all()

                # Check for sustained ISP saturation after 3.0 s warmup on primary profile
                if (
                    self._active_profile.level == 0
                    and len(self._fps_window_ts) >= 20
                    and (now_m - self._profile_started_mono) >= 3.0
                ):
                    min_ok = min(float(self._config.fast_fallback_min_fps), float(self._active_profile.fps) * 0.8)
                    if self._measured_fps < min_ok:
                        if self._low_fps_since_mono is None:
                            self._low_fps_since_mono = now_m
                        elif (now_m - self._low_fps_since_mono) >= 2.0:
                            self._attempt_runtime_fallback(
                                f"measured {self._measured_fps:.1f} FPS < {min_ok:.1f} FPS"
                            )
                    else:
                        self._low_fps_since_mono = None
            except Exception:
                if not self._stream_stop.is_set():
                    LOGGER.exception("Error in FastCamera capture loop.")
                    self._stream_stop.wait(0.05)

    def get_latest(self, timeout_s: float = 0.1) -> CapturedFrame | None:
        """Return the newest captured frame (waits up to ``timeout_s`` if ring is empty)."""
        with self._ring_cond:
            if not self._ring and timeout_s > 0 and not self._stream_stop.is_set():
                self._ring_cond.wait(timeout=max(0.0, float(timeout_s)))
            return self._ring[-1] if self._ring else None

    def get_latest_frame(self, timeout_s: float = 0.2) -> CapturedFrame | None:
        """DownwardCamera-compatible consumer wait returning each new frame without blocking long."""
        with self._ring_cond:
            if self._frame_seq == self._last_popped_seq and not self._stream_stop.is_set():
                self._ring_cond.wait(timeout=max(0.0, float(timeout_s)))
            if not self._ring or self._frame_seq == self._last_popped_seq:
                return None
            self._last_popped_seq = self._frame_seq
            return self._ring[-1]

    def get_sharpest(self, window_s: float | None = None) -> CapturedFrame | None:
        """Return the sharpest frame (highest Laplacian variance) within the last ``window_s`` seconds."""
        win = float(self._config.fast_sharpest_window_s) if window_s is None else max(0.0, float(window_s))
        with self._ring_cond:
            if not self._ring:
                return None
            newest_ts = self._ring[-1].timestamp_mono
            cutoff = newest_ts - win
            candidates = [f for f in self._ring if f.timestamp_mono >= cutoff]
            if not candidates:
                return self._ring[-1]
            return max(candidates, key=lambda f: (f.sharpness if f.sharpness is not None else -1.0, f.timestamp_mono))

    def get_recent_frames(
        self,
        window_s: float = 0.15,
        min_sharpness: float = 0.0,
    ) -> list[CapturedFrame]:
        """Return frames from the ring within ``window_s`` sorted sharpest-first."""
        with self._ring_cond:
            if not self._ring:
                return []
            cutoff = self._ring[-1].timestamp_mono - max(0.0, float(window_s))
            cands = [
                f
                for f in self._ring
                if f.timestamp_mono >= cutoff and (f.sharpness is None or f.sharpness >= min_sharpness)
            ]
        cands.sort(key=lambda f: (f.sharpness if f.sharpness is not None else 0.0), reverse=True)
        return cands

    def capture_full_res_still(self) -> CapturedFrame:
        """Fallback 4056x3040 still capture (temporarily switches sensor mode, then restores fast video)."""
        with self._cam_lock:
            if not self._is_open or self._picam2 is None or self._still_config is None:
                raise CameraError("FastCamera is not open.")
            picam2 = self._picam2
            try:
                if hasattr(picam2, "switch_mode_and_capture_request"):
                    request = picam2.switch_mode_and_capture_request(self._still_config)
                    try:
                        image = request.make_array("main")
                        metadata = dict(request.get_metadata() or {}) if hasattr(request, "get_metadata") else {}
                    finally:
                        if hasattr(request, "release"):
                            request.release()
                else:
                    image = picam2.switch_mode_and_capture_array(self._still_config, "main")
                    metadata = {}
                self._apply_controls_safe(picam2, self._exposure_ctrl.initial_controls(self._active_profile.fps))
            except Exception as exc:
                raise CameraError(f"FastCamera fallback still capture failed: {exc}") from exc

            shape = getattr(image, "shape", None)
            w = int(shape[1]) if (shape is not None and len(shape) >= 2) else self._config.still_width
            h = int(shape[0]) if (shape is not None and len(shape) >= 2) else self._config.still_height
            return CapturedFrame(
                image=image,
                timestamp_mono=capture_time_mono(metadata),
                width=w,
                height=h,
                stream_mode="full_still",
                metadata=metadata,
            )

    def get_status(self) -> dict[str, Any]:
        """Return camera health & performance snapshot for ``/api/status`` and benchmarks."""
        with self._ring_cond:
            ring_len = len(self._ring)
            last_sharp = round(self._ring[-1].sharpness, 1) if (self._ring and self._ring[-1].sharpness is not None) else None
            total_frames = self._frame_seq
        prof = self._active_profile
        return {
            "backend": "fast",
            "profile": prof.label,
            "measured_fps": round(self._measured_fps, 2),
            "target_fps": prof.fps,
            "main_size": list(prof.main_size),
            "main_format": prof.main_format,
            "lores_size": list(prof.lores_size),
            "exposure_us": self._exposure_ctrl.exposure_us,
            "analogue_gain": round(self._exposure_ctrl.gain, 2),
            "mean_luma": round(self._exposure_ctrl.last_mean_luma, 1) if self._exposure_ctrl.last_mean_luma is not None else None,
            "sharpness_last": last_sharp,
            "ring_count": ring_len,
            "frames_captured": total_frames,
            "fallback_level": prof.level,
            "fallback_reason": self._fallback_reason,
            "metering_roi": list(self._metering_roi) if self._metering_roi is not None else None,
            "roi_clip_frac": self._last_roi_clip_frac,
        }


def create_camera(
    config: CameraConfig,
    picamera2_factory: Callable[[], Any] | None = None,
) -> Any:
    """Instantiate ``FastCamera`` or legacy ``DownwardCamera`` based on ``config.backend``."""
    backend = str(getattr(config, "backend", "legacy")).strip().lower()
    if backend == "fast":
        return FastCamera(config, picamera2_factory=picamera2_factory)
    from vision.camera import DownwardCamera

    return DownwardCamera(config, picamera2_factory=picamera2_factory)
