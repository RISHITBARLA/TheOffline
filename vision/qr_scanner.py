"""Offline QR code scanner with multi-variant preprocessing, burst voting, and PPM sizing.

Decoding pipeline per frame:
1. Generate grayscale image variants in fast-to-heavy order:
   ``gray`` -> ``clahe`` -> ``upscale`` -> ``otsu``
2. On each variant try ZXing, ZBar and OpenCV when available.
3. Stop early once a valid QR payload is decoded.
4. Aggregate detections across a burst of frames with majority/threshold voting.

References:
- OpenCV QRCodeDetector & CLAHE / Otsu thresholding:
  https://docs.opencv.org/4.x/de/dc3/classcv_1_1QRCodeDetector.html
- ZBar / pyzbar Python bindings:
  https://pypi.org/project/pyzbar/
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from collections import Counter, deque
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence, Iterator

try:
    import cv2
except ImportError:  # pragma: no cover - installed via apt python3-opencv on Pi
    cv2 = None

try:
    import numpy as np
except ImportError:  # pragma: no cover - installed in Pi venv
    np = None

try:
    import zxingcpp
except ImportError:  # pragma: no cover - installed on Pi via pip zxing-cpp
    zxingcpp = None

try:
    from pyzbar import pyzbar
    from pyzbar.pyzbar import ZBarSymbol
except (ImportError, OSError):  # optional native zbar library may be missing
    pyzbar = None
    ZBarSymbol = None

from core.config_loader import CameraConfig, VisionConfig

LOGGER = logging.getLogger(__name__)


@dataclass
class DecodeTrace:
    """Per-call budget shared by nested ROI fallbacks, isolated from preview threads."""

    deadline: float
    attempts: list[dict] = field(default_factory=list)
    conflict: bool = False
    expired: bool = False
    warped: Any = None
    quad: Any = None

    def stopped(self) -> bool:
        self.expired |= time.perf_counter() >= self.deadline
        return self.expired or self.conflict


_trace: ContextVar[DecodeTrace | None] = ContextVar("qr_trace", default=None)


@contextmanager
def trace_decode(budget_ms: float = 350):
    trace = DecodeTrace(time.perf_counter() + budget_ms / 1000)
    token = _trace.set(trace)
    try:
        yield trace
    finally:
        _trace.reset(token)


class QRScannerError(Exception):
    """Raised when QR scanning prerequisites or inputs are invalid."""


@dataclass(frozen=True)
class QRDecodeResult:
    """Single decoded QR code detection from one frame."""

    payload: str
    decoder: str
    variant: str
    bbox: tuple[int, int, int, int] | None
    polygon: list[tuple[int, int]] = field(default_factory=list)
    decode_time_ms: float = 0.0


@dataclass(frozen=True)
class QRBurstVoteResult:
    """Consensus outcome from voting across a burst of frames."""

    confirmed_payload: str | None
    votes: int
    total_frames: int
    decoded_frames: int
    vote_counts: dict[str, int]
    consensus_reached: bool
    winning_result: QRDecodeResult | None


@dataclass(frozen=True)
class QrResolutionEstimate:
    """Predicted ground footprint and pixels-per-module for a given altitude."""

    altitude_m: float
    qr_size_m: float
    qr_modules: int
    image_width_px: int
    image_height_px: int
    hfov_deg: float
    ground_width_m: float
    gsd_m_per_px: float
    qr_width_px: float
    pixels_per_module: float
    meets_min_ppm: bool


@dataclass(frozen=True)
class QrAttemptRecord:
    """Structured telemetry record for a single long-range or step-down QR decode attempt."""

    timestamp_mono: float
    altitude_m: float | None
    slant_range_m: float | None
    pixels_per_module: float | None
    blur_score: float
    decoder: str | None
    variant: str | None
    source_stream: str
    payload: str | None
    outcome: str  # "decoded" | "blurred" | "unreadable"
    decode_time_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "t_mono": round(self.timestamp_mono, 2),
            "altitude_m": None if self.altitude_m is None else round(self.altitude_m, 2),
            "slant_range_m": None if self.slant_range_m is None else round(self.slant_range_m, 2),
            "ppm": None if self.pixels_per_module is None else round(self.pixels_per_module, 2),
            "blur": round(self.blur_score, 1),
            "decoder": self.decoder,
            "variant": self.variant,
            "stream": self.source_stream,
            "payload": self.payload,
            "outcome": self.outcome,
            "ms": round(self.decode_time_ms, 1),
        }


def compute_blur_score(image: Any) -> float:
    """Return Laplacian variance sharpness score of an image/crop (0.0 if unavailable)."""
    if cv2 is None or np is None or not hasattr(image, "shape"):
        return 0.0
    shape = getattr(image, "shape", ())
    if len(shape) < 2 or int(shape[0]) < 8 or int(shape[1]) < 8:
        return 0.0
    gray = _to_grayscale(image)
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    return float(np.var(lap))


def estimate_slant_range_m(
    altitude_m: float | None,
    camera_pitch_deg: float = 45.0,
    horiz_offset_m: float | None = None,
) -> float | None:
    """Estimate slant range (m) from camera to box along the pitched sightline."""
    if altitude_m is None or altitude_m <= 0.0:
        return None
    if horiz_offset_m is not None and horiz_offset_m >= 0.0:
        return math.hypot(float(altitude_m), float(horiz_offset_m))
    cos_p = max(0.15, math.cos(math.radians(abs(float(camera_pitch_deg)))))
    return float(altitude_m) / cos_p


def compute_effective_ppm(
    slant_range_m: float | None,
    qr_size_m: float,
    qr_modules: int,
    image_width_px: int,
    hfov_deg: float = 55.0,
) -> float | None:
    """Estimate QR pixels-per-module at a given slant range ``slant_range_m``."""
    if slant_range_m is None or slant_range_m <= 0.0 or qr_size_m <= 0.0 or qr_modules <= 0 or image_width_px <= 0:
        return None
    ground_w = 2.0 * float(slant_range_m) * math.tan(math.radians(hfov_deg / 2.0))
    gsd = ground_w / float(image_width_px)
    return (float(qr_size_m) / max(1e-9, gsd)) / float(qr_modules)


def _order_quad_points(pts: Any) -> Any:
    """Order 4 corner points consistently as (top-left, top-right, bottom-right, bottom-left)."""
    # Sum/difference extrema can select the same vertex twice on a diamond.
    centered = pts - pts.mean(axis=0)
    ordered = pts[np.argsort(np.arctan2(centered[:, 1], centered[:, 0]))]
    return np.roll(ordered, -int(np.argmin(ordered.sum(axis=1))), axis=0).astype(np.float32)


def deskew_box_top_qr(image: Any, out_size: int = 360) -> Any | None:
    """Detect an oblique bright quad/label on the box top and perspective-warp it square."""
    if cv2 is None or np is None or not hasattr(image, "shape"):
        return None
    shape = getattr(image, "shape", ())
    if len(shape) < 2:
        return None
    h, w = int(shape[0]), int(shape[1])
    if h < 24 or w < 24:
        return None
    gray = _to_grayscale(image)
    crop_area = float(h * w)

    # Highlight bright white paper label / top face, then find dominant 4-corner contour
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_quad: Any = None
    best_area = 0.0
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < 0.08 * crop_area or area > 0.94 * crop_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            if area > best_area:
                best_area = area
                best_quad = approx.reshape(4, 2).astype(np.float32)
        elif area > best_area:
            rect = cv2.minAreaRect(cnt)
            box = cv2.boxPoints(rect).astype(np.float32)
            rw, rh = rect[1]
            if min(rw, rh) > 12.0 and (max(rw, rh) / max(1.0, min(rw, rh))) <= 2.4:
                best_area = area
                best_quad = box

    if best_quad is None:
        return None

    ordered = _order_quad_points(best_quad)
    pad = max(12, int(round(out_size * 0.06)))
    dst = np.array(
        [
            [pad, pad],
            [out_size - 1 - pad, pad],
            [out_size - 1 - pad, out_size - 1 - pad],
            [pad, out_size - 1 - pad],
        ],
        dtype=np.float32,
    )
    mat = cv2.getPerspectiveTransform(ordered, dst)
    warped = cv2.warpPerspective(
        gray,
        mat,
        (out_size, out_size),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )
    trace = _trace.get()
    if trace is not None:
        trace.warped, trace.quad = warped, ordered.tolist()
    return warped


def estimate_qr_pixels_per_module(
    altitude_m: float,
    qr_size_m: float,
    qr_modules: int,
    image_width_px: int,
    image_height_px: int,
    hfov_deg: float = 55.0,
    min_pixels_per_module: float = 3.0,
) -> QrResolutionEstimate:
    """Calculate expected QR pixels-per-module from altitude, lens HFOV, and QR size.

    Uses pinhole geometry: ``ground_width = 2 * altitude * tan(hfov / 2)``.
    """
    if altitude_m <= 0:
        raise ValueError("altitude_m must be > 0.")
    if qr_size_m <= 0:
        raise ValueError("qr_size_m must be > 0.")
    if qr_modules <= 0:
        raise ValueError("qr_modules must be > 0.")
    if image_width_px <= 0 or image_height_px <= 0:
        raise ValueError("image dimensions must be > 0.")
    if not (0.0 < hfov_deg < 180.0):
        raise ValueError("hfov_deg must be between 0 and 180 degrees.")

    half_fov_rad = math.radians(hfov_deg / 2.0)
    ground_width_m = 2.0 * altitude_m * math.tan(half_fov_rad)
    gsd_m_per_px = ground_width_m / float(image_width_px)
    qr_width_px = qr_size_m / gsd_m_per_px
    pixels_per_module = qr_width_px / float(qr_modules)

    return QrResolutionEstimate(
        altitude_m=altitude_m,
        qr_size_m=qr_size_m,
        qr_modules=qr_modules,
        image_width_px=image_width_px,
        image_height_px=image_height_px,
        hfov_deg=hfov_deg,
        ground_width_m=ground_width_m,
        gsd_m_per_px=gsd_m_per_px,
        qr_width_px=qr_width_px,
        pixels_per_module=pixels_per_module,
        meets_min_ppm=pixels_per_module >= min_pixels_per_module,
    )


def format_qr_resolution_report(
    altitude_m: float,
    camera_cfg: CameraConfig,
    vision_cfg: VisionConfig,
    qr_size_m: float | None = None,
    qr_modules: int | None = None,
) -> str:
    """Format a readable table comparing 640x480 stream vs 4056x3040 still at ``altitude_m``."""
    size_m = qr_size_m if qr_size_m is not None else vision_cfg.qr_size_m
    modules = qr_modules if qr_modules is not None else vision_cfg.qr_default_modules
    min_ppm = vision_cfg.qr_min_pixels_per_module

    lores = estimate_qr_pixels_per_module(
        altitude_m=altitude_m,
        qr_size_m=size_m,
        qr_modules=modules,
        image_width_px=camera_cfg.low_res_width,
        image_height_px=camera_cfg.low_res_height,
        hfov_deg=camera_cfg.hfov_deg,
        min_pixels_per_module=min_ppm,
    )
    still = estimate_qr_pixels_per_module(
        altitude_m=altitude_m,
        qr_size_m=size_m,
        qr_modules=modules,
        image_width_px=camera_cfg.still_width,
        image_height_px=camera_cfg.still_height,
        hfov_deg=camera_cfg.hfov_deg,
        min_pixels_per_module=min_ppm,
    )

    lines = [
        f"QR Resolution Estimate @ altitude={altitude_m:.2f}m, "
        f"QR={size_m * 100:.1f}cm ({modules}x{modules} modules), HFOV={camera_cfg.hfov_deg:.1f}deg:",
        f"  Ground width : {lores.ground_width_m:.2f} m",
    ]
    for label, est in (("Detection 640x480 ", lores), ("Full Still 4056x3040", still)):
        status = f"OK (>= {min_ppm:.1f} px/mod)" if est.meets_min_ppm else f"TOO SMALL (< {min_ppm:.1f} px/mod)"
        lines.append(
            f"  {label}: GSD={est.gsd_m_per_px * 1000:.2f} mm/px | "
            f"QR={est.qr_width_px:.1f} px | {est.pixels_per_module:.2f} px/module -> {status}"
        )
    return "\n".join(lines)


def _to_grayscale(image: Any) -> Any:
    if cv2 is None:
        raise QRScannerError(
            "OpenCV (cv2) is not available. Install python3-opencv via apt on the Pi."
        )
    shape = getattr(image, "shape", None)
    if shape is None or len(shape) < 2:
        raise QRScannerError("Input frame must be a 2D or 3D image array.")
    if len(shape) == 2:
        return image
    channels = int(shape[2])
    if channels == 1:
        return image[:, :, 0]
    if channels == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def build_image_variants(
    image: Any,
    config: VisionConfig,
) -> list[tuple[str, Any, float]]:
    """Build ordered ``(variant_name, gray_image, scale_factor)`` candidates for QR decoding."""
    return list(_iter_variants(image, config))


def _iter_variants(image: Any, config: VisionConfig) -> Iterator[tuple[str, Any, float]]:
    """Defer expensive preprocessing until the original grayscale actually fails."""
    gray = _to_grayscale(image)
    yield "gray", gray, 1.0

    clahe = cv2.createCLAHE(
        clipLimit=float(config.qr_clahe_clip_limit),
        tileGridSize=tuple(config.qr_clahe_tile_grid_size),
    )
    yield "clahe", clahe.apply(gray), 1.0

    h, w = int(gray.shape[0]), int(gray.shape[1])
    scale = float(config.qr_upscale_factor)
    if scale > 1.0 and max(h, w) <= int(config.qr_max_upscale_dim):
        upscaled = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        yield "upscale", upscaled, scale

    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    yield "otsu", otsu, 1.0


def _scale_bbox(
    bbox: tuple[int, int, int, int] | None,
    scale: float,
) -> tuple[int, int, int, int] | None:
    if bbox is None or scale == 1.0:
        return bbox
    x, y, w, h = bbox
    return (
        int(round(x / scale)),
        int(round(y / scale)),
        int(round(w / scale)),
        int(round(h / scale)),
    )


def _scale_polygon(polygon: list[tuple[int, int]], scale: float) -> list[tuple[int, int]]:
    if scale == 1.0:
        return polygon
    return [(int(round(px / scale)), int(round(py / scale))) for px, py in polygon]


def _polygon_to_bbox(points: list[tuple[int, int]]) -> tuple[int, int, int, int] | None:
    if not points:
        return None
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    return (min_x, min_y, max_x - min_x, max_y - min_y)


class QRScanner:
    """Multi-variant QR code decoder using zxing-cpp first, then pyzbar, then OpenCV fallback."""

    _logged_signatures: set[str] = set()

    def __init__(
        self,
        config: VisionConfig,
        variant_builder: Callable[[Any, VisionConfig], list[tuple[str, Any, float]]] | None = None,
        pyzbar_decoder: Callable[[Any], list[tuple[str, tuple[int, int, int, int] | None, list[tuple[int, int]]]]] | None = None,
        opencv_decoder: Callable[[Any], list[tuple[str, tuple[int, int, int, int] | None, list[tuple[int, int]]]]] | None = None,
        zxing_decoder: Callable[[Any], list[tuple[str, tuple[int, int, int, int] | None, list[tuple[int, int]]]]] | None = None,
    ) -> None:
        self._config = config
        self._variant_builder = variant_builder or _iter_variants
        self._has_custom_zxing = zxing_decoder is not None
        self._has_zbar = pyzbar is not None or pyzbar_decoder is not None
        self._zxing_decoder = zxing_decoder or self._default_zxing_decode
        self._pyzbar_decoder = pyzbar_decoder or self._default_pyzbar_decode
        self._opencv_decoder = opencv_decoder or self._default_opencv_decode
        self._cv_detector: Any = None
        self._wechat_detector: Any = None
        if cv2 is not None and hasattr(cv2, "wechat_qrcode_WeChatQRCode"):
            try:
                self._wechat_detector = cv2.wechat_qrcode_WeChatQRCode()
            except Exception as exc:
                LOGGER.debug("wechat_qrcode unavailable: %s", exc)
        self.runtime_info = self._collect_runtime_info()
        sig = json.dumps(self.runtime_info, sort_keys=True)
        if sig not in QRScanner._logged_signatures:
            QRScanner._logged_signatures.add(sig)
            LOGGER.info(
                "QRScanner initialized [status=%s]: decoders=%s qr_model_dir=%s files=%s input=%s conf=%s sha256=%s",
                self.runtime_info["qr_model_status"],
                self.runtime_info["active_decoders"],
                self.runtime_info["qr_model_dir"],
                self.runtime_info["qr_model_files"],
                self.runtime_info["qr_model_input_size"],
                self.runtime_info["qr_model_conf_threshold"],
                self.runtime_info["qr_model_sha256"],
            )

    def _collect_runtime_info(self) -> dict[str, Any]:
        decoders: list[str] = []
        if zxingcpp is not None or self._has_custom_zxing:
            decoders.append("zxingcpp")
        if self._wechat_detector is not None:
            decoders.append("wechat_qrcode")
        if self._has_zbar:
            decoders.append("pyzbar")
        if cv2 is not None or self._opencv_decoder is not self._default_opencv_decode:
            decoders.append("opencv")
        qr_dir = Path(__file__).resolve().parents[1] / "models" / "qr_detector"
        files: list[str] = []
        hashes: dict[str, str] = {}
        input_sz: int | None = None
        conf_th: float | None = None
        if qr_dir.is_dir():
            meta_p = qr_dir / "model_meta.json"
            if meta_p.is_file():
                try:
                    meta = json.loads(meta_p.read_text(encoding="utf-8"))
                    input_sz = int(meta.get("input_size", 320))
                    conf_th = float(meta.get("conf_threshold", 0.25))
                except Exception:
                    pass
            for fn in ("qr.param", "qr.bin", "qr.onnx"):
                fp = qr_dir / fn
                if fp.is_file():
                    files.append(fn)
                    hashes[fn] = hashlib.sha256(fp.read_bytes()).hexdigest()
        return {
            "active_decoders": decoders,
            "qr_model_dir": str(qr_dir.resolve()),
            "qr_model_files": files,
            "qr_model_sha256": hashes,
            "qr_model_input_size": [input_sz, input_sz] if input_sz else None,
            "qr_model_conf_threshold": conf_th,
            "qr_model_status": "READY" if (("qr.param" in files and "qr.bin" in files) or "qr.onnx" in files) else "FALLBACK_SCANNER_ONLY",
        }

    def _default_zxing_decode(
        self,
        img: Any,
    ) -> list[tuple[str, tuple[int, int, int, int] | None, list[tuple[int, int]]]]:
        if zxingcpp is None or not hasattr(img, "shape"):
            return []
        try:
            src = img
            if np is not None and isinstance(img, np.ndarray):
                if img.dtype != np.uint8:
                    src = img.astype(np.uint8)
                if not src.flags["C_CONTIGUOUS"]:
                    src = np.ascontiguousarray(src)
            qr_fmt = getattr(getattr(zxingcpp, "BarcodeFormat", None), "QRCode", None)
            if hasattr(zxingcpp, "read_barcodes"):
                if qr_fmt is not None:
                    try:
                        items = zxingcpp.read_barcodes(
                            src, formats=qr_fmt, try_rotate=True, try_downscale=True, try_invert=True
                        )
                    except TypeError:
                        try:
                            items = zxingcpp.read_barcodes(src, formats=qr_fmt, try_rotate=True, try_downscale=True)
                        except TypeError:
                            items = zxingcpp.read_barcodes(src, formats=qr_fmt)
                    # Fallback to GlobalHistogram binarizer (much cleaner on rectified oblique high-ISO QR crops)
                    if not items:
                        gh_bin = getattr(getattr(zxingcpp, "Binarizer", None), "GlobalHistogram", None)
                        if gh_bin is not None:
                            try:
                                items = zxingcpp.read_barcodes(
                                    src,
                                    formats=qr_fmt,
                                    binarizer=gh_bin,
                                    try_rotate=True,
                                    try_downscale=True,
                                    try_invert=True,
                                )
                            except TypeError:
                                try:
                                    items = zxingcpp.read_barcodes(
                                        src, formats=qr_fmt, binarizer=gh_bin, try_rotate=True, try_downscale=True
                                    )
                                except TypeError:
                                    items = zxingcpp.read_barcodes(src, formats=qr_fmt, binarizer=gh_bin)
                else:
                    items = zxingcpp.read_barcodes(src)
            elif hasattr(zxingcpp, "read_barcode"):
                one = zxingcpp.read_barcode(src, formats=qr_fmt) if qr_fmt is not None else zxingcpp.read_barcode(src)
                items = [one] if one is not None else []
            else:
                items = []
        except Exception as exc:
            LOGGER.warning("zxingcpp decode exception: %s: %s", type(exc).__name__, exc)
            return []

        results: list[tuple[str, tuple[int, int, int, int] | None, list[tuple[int, int]]]] = []
        for item in items:
            text = str(getattr(item, "text", "") or "")
            if not text:
                continue
            pos = getattr(item, "position", None)
            poly: list[tuple[int, int]] = []
            if pos is not None:
                for attr in ("top_left", "top_right", "bottom_right", "bottom_left"):
                    pt = getattr(pos, attr, None)
                    if pt is not None:
                        poly.append((int(round(pt.x)), int(round(pt.y))))
            results.append((text, _polygon_to_bbox(poly), poly))
        return results

    def _default_wechat_decode(
        self,
        img: Any,
    ) -> list[tuple[str, tuple[int, int, int, int] | None, list[tuple[int, int]]]]:
        """Native OpenCV contrib WeChatQRCode decoder (no QUIRC required; fast on <=800 px crops)."""
        if self._wechat_detector is None or cv2 is None or not hasattr(img, "shape"):
            return []
        if max(int(img.shape[0]), int(img.shape[1])) > 800:
            return []
        try:
            src = img
            if np is not None and isinstance(img, np.ndarray):
                if img.dtype != np.uint8:
                    src = img.astype(np.uint8)
                if not src.flags["C_CONTIGUOUS"]:
                    src = np.ascontiguousarray(src)
            texts, points_list = self._wechat_detector.detectAndDecode(src)
        except Exception as exc:
            LOGGER.warning("wechat_qrcode decode exception: %s: %s", type(exc).__name__, exc)
            return []
        results: list[tuple[str, tuple[int, int, int, int] | None, list[tuple[int, int]]]] = []
        for idx, raw_text in enumerate(texts or ()):
            text = str(raw_text or "")
            if not text:
                continue
            poly: list[tuple[int, int]] = []
            if points_list is not None and idx < len(points_list):
                pts = points_list[idx]
                if hasattr(pts, "reshape"):
                    for pt in pts.reshape(-1, 2):
                        poly.append((int(round(float(pt[0]))), int(round(float(pt[1])))))
            results.append((text, _polygon_to_bbox(poly), poly))
        return results

    def _default_pyzbar_decode(
        self,
        img: Any,
    ) -> list[tuple[str, tuple[int, int, int, int] | None, list[tuple[int, int]]]]:
        if pyzbar is None:
            return []
        kwargs: dict[str, Any] = {}
        if ZBarSymbol is not None:
            kwargs["symbols"] = [ZBarSymbol.QRCODE]
        decoded_items = pyzbar.decode(img, **kwargs)
        results: list[tuple[str, tuple[int, int, int, int] | None, list[tuple[int, int]]]] = []
        for item in decoded_items:
            raw_bytes = getattr(item, "data", b"")
            text = raw_bytes.decode("utf-8", errors="replace") if isinstance(raw_bytes, bytes) else str(raw_bytes)
            if not text:
                continue
            rect = getattr(item, "rect", None)
            bbox = (int(rect.left), int(rect.top), int(rect.width), int(rect.height)) if rect is not None else None
            poly = [(int(pt.x), int(pt.y)) for pt in (getattr(item, "polygon", None) or [])]
            results.append((text, bbox, poly))
        return results

    def _get_cv_detector(self) -> Any:
        if self._cv_detector is None:
            if cv2 is None:
                return None
            self._cv_detector = cv2.QRCodeDetector()
        return self._cv_detector

    def _default_opencv_decode(
        self,
        img: Any,
    ) -> list[tuple[str, tuple[int, int, int, int] | None, list[tuple[int, int]]]]:
        detector = self._get_cv_detector()
        if detector is None:
            return []

        # OpenCV QRCodeDetector is very slow on full 12MP frames; downscale only for OpenCV fallback
        # when no ROI crop was applied, then map coordinates back to variant space.
        cv_img = img
        cv_scale = 1.0
        shape = getattr(img, "shape", None)
        max_dim = int(self._config.qr_opencv_max_dim)
        if shape is not None and len(shape) >= 2 and cv2 is not None:
            h, w = int(shape[0]), int(shape[1])
            largest = max(h, w)
            if largest > max_dim:
                cv_scale = float(max_dim) / float(largest)
                cv_img = cv2.resize(img, None, fx=cv_scale, fy=cv_scale, interpolation=cv2.INTER_AREA)

        text, pts, _ = detector.detectAndDecode(cv_img)
        cleaned = str(text) if text else ""
        poly: list[tuple[int, int]] = []
        if pts is not None and len(pts) > 0:
            pts_2d = pts[0] if getattr(pts, "ndim", 2) == 3 else pts
            poly = [
                (int(round(pt[0] / cv_scale)), int(round(pt[1] / cv_scale)))
                for pt in pts_2d
            ]
        if not cleaned:
            trace = _trace.get()
            if trace is not None and poly:
                trace.quad = poly
            return []
        return [(cleaned, _polygon_to_bbox(poly), poly)]

    def _recover_crop(self, crop: Any) -> QRDecodeResult | None:
        """Try a white quiet zone on small, tightly cut or unevenly lit labels."""
        gray = _to_grayscale(crop)
        h, w = gray.shape
        if min(h, w) < 16 or max(h, w) > 1200 or int(gray.max()) == int(gray.min()):
            return None
        # Roughly four modules even for a tightly cropped version 1 symbol.
        pad = max(8, math.ceil(max(w, h) * 4 / 21))
        normalized = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
        sigma = max(0.8, min(h, w) / 100)
        smooth = cv2.GaussianBlur(normalized, (0, 0), sigma)
        sharp = cv2.addWeighted(normalized, 1.8, smooth, -0.8, 0)
        block = min(81, max(9, int(min(h, w) / 5) | 1))
        local = cv2.adaptiveThreshold(normalized, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv2.THRESH_BINARY, block, 5)
        for label, candidate in (("quiet", sharp), ("adaptive", local)):
            padded = cv2.copyMakeBorder(candidate, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
            res = self.scan_frame(padded, fast_preview=True)
            if res is None:
                continue
            bbox = None
            if res.bbox:
                x, y, bw, bh = res.bbox
                bbox = (x - pad, y - pad, bw, bh)
            return QRDecodeResult(res.payload, res.decoder, label, bbox,
                                  [(x-pad, y-pad) for x, y in res.polygon], res.decode_time_ms)
        return None

    def scan_roi(
        self,
        image: Any,
        bbox: tuple[int, int, int, int],
        padding_px: int | None = None,
        *,
        fast_preview: bool = False,
        min_sharpness: float | None = None,
    ) -> QRDecodeResult | None:
        """Crop a region of interest ``(x, y, w, h)`` before decoding and map coordinates back."""
        shape = getattr(image, "shape", None)
        if shape is None or len(shape) < 2:
            raise QRScannerError("Input frame must be a 2D or 3D image array.")
        pad = int(self._config.qr_roi_padding_px) if padding_px is None else max(0, int(padding_px))
        img_h, img_w = int(shape[0]), int(shape[1])
        x, y, w, h = bbox
        x0 = max(0, int(x) - pad)
        y0 = max(0, int(y) - pad)
        x1 = min(img_w, int(x + w) + pad)
        y1 = min(img_h, int(y + h) + pad)
        if x1 <= x0 or y1 <= y0:
            return None

        crop = image[y0:y1, x0:x1]
        if min_sharpness is not None and min_sharpness > 0.0 and hasattr(crop, "dtype"):
            if compute_blur_score(crop) < float(min_sharpness):
                return None

        trace = _trace.get()
        res = self.scan_frame(crop, fast_preview=fast_preview)
        if trace and trace.stopped():
            return None
        if res is None and not fast_preview and cv2 is not None and hasattr(crop, "dtype"):
            res = self._recover_crop(crop)
        if res is None and not fast_preview and cv2 is not None and hasattr(crop, "dtype"):
            if trace and trace.stopped():
                return None
            warped = deskew_box_top_qr(crop)
            if warped is not None:
                w_res = self.scan_frame(warped)
                if w_res is not None:
                    res = QRDecodeResult(
                        payload=w_res.payload,
                        decoder=w_res.decoder,
                        variant=f"{w_res.variant}_deskew",
                        bbox=(0, 0, max(1, x1 - x0), max(1, y1 - y0)),
                        polygon=[],
                        decode_time_ms=w_res.decode_time_ms,
                    )
        if res is None and not fast_preview and cv2 is not None and hasattr(crop, "dtype"):
            # Oblique perspective views compress one axis; deskew vertically/horizontally cleanly
            crop_h, crop_w = int(crop.shape[0]), int(crop.shape[1])
            if 16 <= crop_h <= 1200 and 16 <= crop_w <= 1200:
                for fx, fy, tag in ((1.0, 2.0, "stretch_y"), (1.7, 1.0, "stretch_x")):
                    if trace and trace.stopped():
                        return None
                    stretched = cv2.resize(crop, None, fx=fx, fy=fy, interpolation=cv2.INTER_CUBIC)
                    s_res = self.scan_frame(stretched)
                    if s_res is not None:
                        s_bbox = (
                            (
                                int(round(s_res.bbox[0] / fx)),
                                int(round(s_res.bbox[1] / fy)),
                                max(1, int(round(s_res.bbox[2] / fx))),
                                max(1, int(round(s_res.bbox[3] / fy))),
                            )
                            if s_res.bbox is not None
                            else None
                        )
                        s_poly = [(int(round(px / fx)), int(round(py / fy))) for px, py in s_res.polygon]
                        res = QRDecodeResult(
                            payload=s_res.payload,
                            decoder=s_res.decoder,
                            variant=f"{s_res.variant}_{tag}",
                            bbox=s_bbox,
                            polygon=s_poly,
                            decode_time_ms=s_res.decode_time_ms,
                        )
                        break
        if res is None:
            return None

        shifted_bbox = (
            (res.bbox[0] + x0, res.bbox[1] + y0, res.bbox[2], res.bbox[3])
            if res.bbox is not None
            else None
        )
        shifted_poly = [(px + x0, py + y0) for px, py in res.polygon]
        return QRDecodeResult(
            payload=res.payload,
            decoder=res.decoder,
            variant=res.variant,
            bbox=shifted_bbox,
            polygon=shifted_poly,
            decode_time_ms=res.decode_time_ms,
        )

    def scan_frame(self, image: Any, *, fast_preview: bool = False, zxing_only: bool = False) -> QRDecodeResult | None:
        """Attempt QR decode across variants using zxing-cpp -> pyzbar -> OpenCV fallback.

        When ``fast_preview=True``, decodes raw grayscale only to keep Raspberry Pi CPU low (~10 ms).
        """
        started = time.monotonic()
        trace = _trace.get()
        if trace and trace.stopped():
            return None
        if image is None or not hasattr(image, "shape") or getattr(image, "size", 0) == 0:
            return None
        if min(int(image.shape[0]), int(image.shape[1])) < 1:
            return None
        if fast_preview:
            variants = [("gray", _to_grayscale(image), 1.0)]
            fast_list: list[tuple[str, Callable[[Any], list[tuple[str, tuple[int, int, int, int] | None, list[tuple[int, int]]]]]]] = []
            if zxingcpp is not None or self._has_custom_zxing:
                fast_list.append(("zxingcpp", self._zxing_decoder))
            if self._wechat_detector is not None:
                fast_list.append(("wechat_qrcode", self._default_wechat_decode))
            if self._has_zbar:
                fast_list.append(("pyzbar", self._pyzbar_decoder))
            # Never invoke OpenCV QUIRC when zxingcpp/wechat_qrcode/pyzbar is installed (prevents QUIRC stderr flood on Pi).
            if not fast_list:
                fast_list.append(("opencv", self._opencv_decoder))
            decoders = tuple(pair for pair in fast_list if not zxing_only or pair[0] == "zxingcpp")
        else:
            variants = self._variant_builder(image, self._config)
            dec_list: list[tuple[str, Callable[[Any], list[tuple[str, tuple[int, int, int, int] | None, list[tuple[int, int]]]]]]] = []
            if zxingcpp is not None or self._has_custom_zxing:
                dec_list.append(("zxingcpp", self._zxing_decoder))
            if self._wechat_detector is not None:
                dec_list.append(("wechat_qrcode", self._default_wechat_decode))
            if self._has_zbar:
                dec_list.append(("pyzbar", self._pyzbar_decoder))
            if not dec_list:
                dec_list.append(("opencv", self._opencv_decoder))
            decoders = tuple(dec_list)

        for variant_name, variant_img, scale in variants:
            for decoder_name, decoder_fn in decoders:
                if trace and trace.stopped():
                    return None
                if decoder_name == "pyzbar" and not self._has_zbar:
                    continue
                if decoder_name == "zxingcpp" and zxingcpp is None and not self._has_custom_zxing:
                    continue
                then = time.perf_counter()
                error = None
                try:
                    candidates = decoder_fn(variant_img)
                except Exception as exc:
                    LOGGER.debug("Decoder %s failed on variant %s: %s", decoder_name, variant_name, exc)
                    error, candidates = type(exc).__name__, []

                if trace is not None:
                    trace.attempts.append(dict(
                        decoder=decoder_name, variant=variant_name, error=error, size=list(variant_img.shape[1::-1]) if hasattr(variant_img, "shape") else None,
                        ms=round((time.perf_counter() - then) * 1000, 3),
                        texts=[item[0] for item in candidates],
                        corners=[_scale_polygon(item[2], scale) for item in candidates],
                    ))
                    trace.conflict |= len({item[0] for item in candidates}) > 1
                    if trace.stopped():
                        return None
                elif len({item[0] for item in candidates}) > 1:
                    return None

                if candidates:
                    payload, bbox, poly = candidates[0]
                    elapsed_ms = (time.monotonic() - started) * 1000.0
                    return QRDecodeResult(
                        payload=payload,
                        decoder=decoder_name,
                        variant=variant_name,
                        bbox=_scale_bbox(bbox, scale),
                        polygon=_scale_polygon(poly, scale),
                        decode_time_ms=elapsed_ms,
                    )

        return None


class QRBurstVoter:
    """Sliding-window majority voter across multiple QR frame decodes."""

    def __init__(self, window_size: int = 5, min_votes: int = 2) -> None:
        if window_size <= 0:
            raise ValueError("window_size must be > 0.")
        if min_votes <= 0:
            raise ValueError("min_votes must be > 0.")
        self._window_size = window_size
        self._min_votes = min_votes
        self._history: deque[str | None] = deque(maxlen=window_size)
        self._latest_results: dict[str, QRDecodeResult] = {}

    def reset(self) -> None:
        """Clear accumulated burst votes."""
        self._history.clear()
        self._latest_results.clear()

    def add(self, result: QRDecodeResult | None) -> QRBurstVoteResult:
        """Record one frame outcome and compute current vote consensus."""
        if result is not None:
            self._history.append(result.payload)
            self._latest_results[result.payload] = result
        else:
            self._history.append(None)

        counts: Counter[str] = Counter(p for p in self._history if p is not None)
        decoded_frames = sum(counts.values())
        total_frames = len(self._history)

        confirmed_payload: str | None = None
        top_votes = 0
        consensus = False

        if counts:
            ranked = counts.most_common(2)
            top_payload, top_votes = ranked[0]
            runner_up_votes = ranked[1][1] if len(ranked) > 1 else 0
            if top_votes >= self._min_votes and top_votes > runner_up_votes:
                confirmed_payload = top_payload
                consensus = True

        winning_res = self._latest_results.get(confirmed_payload) if confirmed_payload is not None else None
        return QRBurstVoteResult(
            confirmed_payload=confirmed_payload,
            votes=top_votes,
            total_frames=total_frames,
            decoded_frames=decoded_frames,
            vote_counts=dict(counts),
            consensus_reached=consensus,
            winning_result=winning_res,
        )


def decode_burst(
    frames: Sequence[Any],
    scanner: QRScanner,
    min_votes: int | None = None,
) -> QRBurstVoteResult:
    """Decode a sequence of frames and return consensus vote result."""
    if not frames:
        return QRBurstVoteResult(
            confirmed_payload=None,
            votes=0,
            total_frames=0,
            decoded_frames=0,
            vote_counts={},
            consensus_reached=False,
            winning_result=None,
        )

    needed_votes = min_votes if min_votes is not None else max(1, (len(frames) // 2) + 1)
    voter = QRBurstVoter(window_size=len(frames), min_votes=needed_votes)
    outcome: QRBurstVoteResult | None = None
    for frame in frames:
        res = scanner.scan_frame(frame)
        outcome = voter.add(res)
    assert outcome is not None
    return outcome
