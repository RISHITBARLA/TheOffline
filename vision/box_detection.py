"""Downward box detection, multi-frame confirmation, and ground offset estimation.

Implements Stage 5:
- Clean ``BoxDetector`` interface so a future offline YOLO/NCNN model can drop in
- ``ClassicalBoxDetector`` combining edge/colour box contours with the white A3
  paper sheet cue on top of the box
- ``BoxConfirmationTracker`` (e.g. 3 of last 5 spatially consistent frames)
- ``estimate_ground_offset_m`` converting pixel coordinates + altitude (+ optional
  attitude roll/pitch/yaw) into body-frame forward/right metres

References:
- OpenCV Contours & Morphological Operations:
  https://docs.opencv.org/4.x/d4/d73/tutorial_py_contours_begin.html
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import platform
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

try:
    import cv2
except ImportError:  # pragma: no cover - installed via apt python3-opencv on Pi
    cv2 = None

try:
    import numpy as np
except ImportError:  # pragma: no cover - installed in Pi venv
    np = None

from core.config_loader import CameraConfig, VisionConfig

LOGGER = logging.getLogger(__name__)


class BoxDetectionError(Exception):
    """Raised when box detection configuration or inputs are invalid."""


_SHA256_CACHE: dict[tuple[str, int, int], str] = {}


def _sha256_file(path: Path) -> str:
    st = path.stat()
    key = (str(path.resolve()), int(st.st_size), int(st.st_mtime_ns))
    cached = _SHA256_CACHE.get(key)
    if cached is not None:
        return cached
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    digest = h.hexdigest()
    _SHA256_CACHE[key] = digest
    return digest


@dataclass(frozen=True)
class BoxCandidate:
    """Single detected box (and optional A3 paper cue) in image pixel space."""

    bbox: tuple[int, int, int, int]  # (x, y, w, h)
    center_px: tuple[float, float]
    confidence: float
    source: str
    a3_sheet_bbox: tuple[int, int, int, int] | None = None
    area_px: float = 0.0
    aspect_ratio: float = 1.0

    @property
    def top_center_px(self) -> tuple[float, float]:
        """Prefer a measured sheet centre on this observation to the whole silhouette."""
        if self.a3_sheet_bbox:
            x, y, w, h = self.a3_sheet_bbox
            bx, by, bw, bh = self.bbox
            if min(w, h) > 0 and bx <= x+w/2 <= bx+bw and by <= y+h/2 <= by+bh:
                return x+w/2, y+h/2
        return self.center_px


@dataclass(frozen=True)
class ConfirmedBoxResult:
    """Temporal multi-frame confirmation state."""

    confirmed: bool
    hits: int
    window_size: int
    seen_in_current_frame: bool
    candidate: BoxCandidate | None


@dataclass(frozen=True)
class GroundOffsetEstimate:
    """Estimated horizontal offset from the drone to a detected pixel target."""

    forward_m: float
    right_m: float
    horizontal_distance_m: float
    altitude_m: float
    north_m: float | None = None
    east_m: float | None = None


@dataclass(frozen=True)
class CameraCalibration:
    """Camera intrinsics & distortion parameters loaded from config/camera_calib.json."""

    image_width: int
    image_height: int
    camera_matrix: tuple[tuple[float, float, float], ...]
    dist_coeffs: tuple[float, ...]
    rms_reprojection_error_px: float | None = None

    def scaled_intrinsics(self, width: int, height: int) -> tuple[float, float, float, float]:
        """Return ``(fx, fy, cx, cy)`` scaled to ``(width, height)``."""
        sx = float(width) / float(self.image_width)
        sy = float(height) / float(self.image_height)
        fx = float(self.camera_matrix[0][0]) * sx
        cx = float(self.camera_matrix[0][2]) * sx
        fy = float(self.camera_matrix[1][1]) * sy
        cy = float(self.camera_matrix[1][2]) * sy
        return (fx, fy, cx, cy)


def load_camera_calibration(calib_path: str | Path) -> CameraCalibration | None:
    """Load camera calibration JSON; return None if missing or still unpopulated TODO."""
    path = Path(calib_path)
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BoxDetectionError(f"Failed reading camera calibration file '{path}': {exc}") from exc

    k_raw = raw.get("camera_matrix")
    d_raw = raw.get("dist_coeffs")
    if k_raw is None or d_raw is None:
        return None

    if (
        not isinstance(k_raw, list)
        or len(k_raw) != 3
        or any(not isinstance(row, list) or len(row) != 3 for row in k_raw)
    ):
        raise BoxDetectionError(f"'{path}' camera_matrix must be a 3x3 array.")

    try:
        k_rows = tuple(tuple(float(v) for v in row) for row in k_raw)
        d_vals = tuple(float(v) for v in d_raw)
        w = int(raw.get("image_width", 0))
        h = int(raw.get("image_height", 0))
    except (TypeError, ValueError) as exc:
        raise BoxDetectionError(f"Invalid numeric values in camera calibration '{path}': {exc}") from exc

    if w <= 0 or h <= 0 or k_rows[0][0] <= 0.0 or k_rows[1][1] <= 0.0:
        raise BoxDetectionError(f"'{path}' contains invalid image dimensions or focal lengths.")
    if len(d_vals) < 4:
        raise BoxDetectionError(f"'{path}' dist_coeffs must contain at least 4 coefficients.")

    rms_raw = raw.get("rms_reprojection_error_px")
    rms_val = float(rms_raw) if rms_raw is not None else None
    return CameraCalibration(
        image_width=w,
        image_height=h,
        camera_matrix=k_rows,
        dist_coeffs=d_vals,
        rms_reprojection_error_px=rms_val,
    )


def _undistort_pixel_pure(
    px: float,
    py: float,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    dist: tuple[float, ...],
) -> tuple[float, float]:
    """Iterative Brown-Conrady pixel undistortion usable even without OpenCV installed."""
    k1 = dist[0] if len(dist) > 0 else 0.0
    k2 = dist[1] if len(dist) > 1 else 0.0
    p1 = dist[2] if len(dist) > 2 else 0.0
    p2 = dist[3] if len(dist) > 3 else 0.0
    k3 = dist[4] if len(dist) > 4 else 0.0

    xd = (px - cx) / fx
    yd = (py - cy) / fy
    x, y = xd, yd
    for _ in range(8):
        r2 = x * x + y * y
        r4 = r2 * r2
        r6 = r4 * r2
        radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
        dx_t = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        dy_t = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        x = (xd - dx_t) / max(1e-6, radial)
        y = (yd - dy_t) / max(1e-6, radial)
    return (x * fx + cx, y * fy + cy)


class BoxDetector(Protocol):
    """Pluggable interface shared by classical OpenCV and future YOLO/NCNN detectors."""

    @property
    def name(self) -> str:
        """Human-readable identifier of the detector backend."""

    def detect(self, image: Any) -> list[BoxCandidate]:
        """Return candidate box detections sorted by descending confidence."""


def extract_box_patch_features(
    bgr_patch: Any,
    cv2_mod: Any = None,
    np_mod: Any = None,
) -> Any:
    """Compute a fixed-length HOG + HSV color histogram descriptor for a 64x64 box patch."""
    c_mod = cv2 if cv2_mod is None else cv2_mod
    n_mod = np if np_mod is None else np_mod
    if c_mod is None or n_mod is None:
        raise BoxDetectionError("OpenCV (cv2) and NumPy are required to extract box features.")

    patch = c_mod.resize(bgr_patch, (64, 64), interpolation=c_mod.INTER_AREA)
    gray = c_mod.cvtColor(patch, c_mod.COLOR_BGR2GRAY)
    hog = c_mod.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)
    hog_vec = hog.compute(gray).reshape(-1).astype(n_mod.float32)

    hsv = c_mod.cvtColor(patch, c_mod.COLOR_BGR2HSV)
    hist_hs = c_mod.calcHist([hsv], [0, 1], None, [12, 6], [0, 180, 0, 256]).reshape(-1).astype(n_mod.float32)
    hist_sum = float(n_mod.sum(hist_hs))
    if hist_sum > 1e-6:
        hist_hs /= hist_sum
    return n_mod.concatenate([hog_vec, hist_hs]).astype(n_mod.float32)


def _iou_xywh(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix0 = max(ax, bx)
    iy0 = max(ay, by)
    ix1 = min(ax + aw, bx + bw)
    iy1 = min(ay + ah, by + bh)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = float((ix1 - ix0) * (iy1 - iy0))
    union = float(aw * ah + bw * bh) - inter
    return inter / max(1e-6, union)


def decode_yolo_detections(
    raw_output: Any,
    frame_w: int,
    frame_h: int,
    input_size: int = 640,
    scale_ratio: float = 1.0,
    pad_x: float = 0.0,
    pad_y: float = 0.0,
    conf_thresh: float = 0.35,
    iou_thresh: float = 0.45,
    box_class_ids: tuple[int, ...] = (0,),
    a3_class_ids: tuple[int, ...] = (1,),
    allow_standalone_a3: bool = True,
    source_name: str = "yolo_onnx",
) -> list[BoxCandidate]:
    """Decode Ultralytics YOLOv8/v11 ONNX/NCNN output tensor into sorted ``BoxCandidate`` items."""
    if np is None:
        raise BoxDetectionError("NumPy is required to decode YOLO outputs.")
    arr = np.asarray(raw_output, dtype=np.float32)
    if arr.ndim == 3:
        if arr.shape[0] == 1:
            arr = arr[0]
        elif arr.shape[1] == 1:
            arr = arr[:, 0, :]
        else:
            arr = arr[0]
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return []

    # Ultralytics YOLOv8/v11 ONNX defaults to (4 + C, N); transpose when channels are rows
    if (arr.shape[0] < arr.shape[1] and arr.shape[0] <= 64) or (arr.shape[1] < 5 <= arr.shape[0]):
        arr = arr.T
    if arr.shape[1] < 5:
        return []

    raw_boxes: list[tuple[int, int, int, int]] = []
    raw_scores: list[float] = []
    raw_classes: list[int] = []

    scores = arr[:, 4:]
    cls_ids = np.argmax(scores, axis=1)
    confs = scores[np.arange(scores.shape[0]), cls_ids]
    keep_mask = (confs >= conf_thresh) & (arr[:, 2] > 1.0) & (arr[:, 3] > 1.0)
    kept_rows = np.flatnonzero(keep_mask)

    for r_idx in kept_rows:
        row = arr[r_idx]
        cx, cy, w, h = float(row[0]), float(row[1]), float(row[2]), float(row[3])
        cls_id = int(cls_ids[r_idx])
        conf = float(confs[r_idx])
        # Handle normalized 0..1 coords if exported that way
        if max(abs(cx), abs(cy), w, h) <= 2.0:
            cx *= float(input_size)
            cy *= float(input_size)
            w *= float(input_size)
            h *= float(input_size)

        x0 = int(round((cx - 0.5 * w - pad_x) / max(1e-6, scale_ratio)))
        y0 = int(round((cy - 0.5 * h - pad_y) / max(1e-6, scale_ratio)))
        bw = int(round(w / max(1e-6, scale_ratio)))
        bh = int(round(h / max(1e-6, scale_ratio)))
        x0 = max(0, min(frame_w - 1, x0))
        y0 = max(0, min(frame_h - 1, y0))
        bw = max(1, min(frame_w - x0, bw))
        bh = max(1, min(frame_h - y0, bh))
        raw_boxes.append((x0, y0, bw, bh))
        raw_scores.append(conf)
        raw_classes.append(cls_id)

    if not raw_boxes:
        return []

    # Greedy NMS per class/overall
    order = sorted(range(len(raw_boxes)), key=lambda idx: raw_scores[idx], reverse=True)
    kept: list[int] = []
    for idx in order:
        if any(
            raw_classes[idx] == raw_classes[k] and _iou_xywh(raw_boxes[idx], raw_boxes[k]) > iou_thresh
            for k in kept
        ):
            continue
        kept.append(idx)

    box_items = [(raw_boxes[i], raw_scores[i]) for i in kept if raw_classes[i] in box_class_ids]
    a3_items = [(raw_boxes[i], raw_scores[i]) for i in kept if raw_classes[i] in a3_class_ids]
    if not box_items and not a3_items:
        # Fallback: treat all classes as box candidates if custom class IDs were used
        box_items = [(raw_boxes[i], raw_scores[i]) for i in kept]

    used_a3: set[int] = set()
    candidates: list[BoxCandidate] = []
    for b_bbox, b_conf in box_items:
        best_a3_idx: int | None = None
        best_a3_conf = -1.0
        for a_idx, (a_bbox, a_conf) in enumerate(a3_items):
            if _bbox_contains_or_overlaps(b_bbox, a_bbox) and a_conf > best_a3_conf:
                best_a3_conf = a_conf
                best_a3_idx = a_idx
        a3_bbox: tuple[int, int, int, int] | None = None
        center_px = _bbox_center(b_bbox)
        if best_a3_idx is not None:
            a3_bbox = a3_items[best_a3_idx][0]
            center_px = _bbox_center(a3_bbox)
            used_a3.add(best_a3_idx)
        candidates.append(
            BoxCandidate(
                bbox=b_bbox,
                center_px=center_px,
                confidence=min(0.99, b_conf),
                source=source_name,
                a3_sheet_bbox=a3_bbox,
                area_px=float(b_bbox[2] * b_bbox[3]),
                aspect_ratio=_rect_aspect_ratio(float(b_bbox[2]), float(b_bbox[3])),
            )
        )

    if allow_standalone_a3:
        for a_idx, (a_bbox, a_conf) in enumerate(a3_items):
            if a_idx in used_a3:
                continue
            candidates.append(
                BoxCandidate(
                    bbox=a_bbox,
                    center_px=_bbox_center(a_bbox),
                    confidence=min(0.95, a_conf),
                    source=f"{source_name}_a3",
                    a3_sheet_bbox=a3_bbox,
                    area_px=float(a_bbox[2] * a_bbox[3]),
                    aspect_ratio=_rect_aspect_ratio(float(a_bbox[2]), float(a_bbox[3])),
                )
            )

    candidates.sort(key=lambda c: (c.confidence, c.area_px), reverse=True)
    return candidates


def detect_ncnn_blob_names(param_path: Path, meta: dict[str, Any] | None = None) -> tuple[str, str]:
    """Resolve input and output blob names from ``model_meta.json`` or an NCNN ``.param`` file."""
    meta_dict = meta or {}
    in_override = meta_dict.get("input_blob")
    out_override = meta_dict.get("output_blob")
    if isinstance(in_override, str) and in_override.strip() and isinstance(out_override, str) and out_override.strip():
        return in_override.strip(), out_override.strip()

    in_blob: str | None = None
    last_top_blob: str | None = None
    if param_path.is_file():
        for raw_line in param_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = raw_line.strip().split()
            if len(parts) < 4:
                continue
            layer_type = parts[0]
            try:
                num_bottom = int(parts[2])
                num_top = int(parts[3])
            except ValueError:
                continue
            top_start = 4 + max(0, num_bottom)
            if len(parts) < top_start + max(1, num_top):
                continue
            layer_tops = parts[top_start : top_start + num_top]
            if layer_type == "Input" and in_blob is None and layer_tops:
                in_blob = layer_tops[0]
            if layer_tops:
                last_top_blob = layer_tops[0]

    resolved_in = str(in_override).strip() if isinstance(in_override, str) and in_override.strip() else (in_blob or "in0")
    resolved_out = str(out_override).strip() if isinstance(out_override, str) and out_override.strip() else (last_top_blob or "out0")
    return resolved_in, resolved_out


def altitude_box_pixel_bounds(
    altitude_m: float,
    frame_w: int = 640,
    frame_h: int = 480,
    hfov_deg: float = 55.0,
    vfov_deg: float = 45.0,
    min_box_side_m: float = 0.32,
    max_box_side_m: float = 1.35,
    tolerance: float = 0.35,
) -> tuple[int, int, int, int]:
    """Return expected ``(min_side_px, max_side_px, min_area_px, max_area_px)`` for altitude."""
    if altitude_m <= 0:
        raise ValueError("altitude_m must be > 0.")
    ground_w_m = 2.0 * altitude_m * math.tan(math.radians(hfov_deg / 2.0))
    ground_h_m = 2.0 * altitude_m * math.tan(math.radians(vfov_deg / 2.0))
    px_per_m = 0.5 * ((float(frame_w) / max(1e-6, ground_w_m)) + (float(frame_h) / max(1e-6, ground_h_m)))
    min_side = max(8, int(round(min_box_side_m * (1.0 - tolerance) * px_per_m)))
    max_side = min(max(frame_w, frame_h), max(min_side + 4, int(round(max_box_side_m * (1.0 + tolerance) * px_per_m))))
    min_area = max(64, int(round(0.65 * (min_side**2))))
    max_area = min(frame_w * frame_h, int(round(1.25 * (max_side**2))))
    return min_side, max_side, min_area, max_area


class YoloNcnnBoxDetector:
    """Offline NCNN-first (with OpenCV DNN ONNX fallback) YOLO detector loaded from ``models/box_detector/``."""

    def __init__(self, config: VisionConfig) -> None:
        self._config = config
        self._model_dir = Path(config.box_model_path)
        meta_path = self._model_dir / "model_meta.json"
        meta: dict[str, Any] = {}
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self._input_size = int(meta.get("input_size", 416))
        self._input_height = int(meta.get("input_height", self._input_size))
        self._input_width = int(meta.get("input_width", self._input_size))
        self._conf_thresh = float(meta.get("conf_threshold", 0.35))
        self._iou_thresh = float(meta.get("iou_threshold", 0.45))
        self._box_class_ids = tuple(int(x) for x in meta.get("box_class_ids", [0]))
        self._a3_class_ids = tuple(int(x) for x in meta.get("a3_class_ids", []))
        self._allow_standalone_a3 = bool(meta.get("allow_standalone_a3", False))
        self._ncnn_threads = max(1, min(4, int(meta.get("ncnn_threads", 3))))
        self._ncnn_fp16 = bool(meta.get("ncnn_fp16", False))
        self._min_box_side_px = int(meta["min_box_side_px"]) if meta.get("min_box_side_px") is not None else None
        self._max_box_side_px = int(meta["max_box_side_px"]) if meta.get("max_box_side_px") is not None else None
        self._ncnn_input_blob = "in0"
        self._ncnn_output_blob = "out0"

        param_files = sorted(self._model_dir.glob("*.param")) if self._model_dir.exists() else []
        bin_files = sorted(self._model_dir.glob("*.bin")) if self._model_dir.exists() else []
        onnx_files = sorted(self._model_dir.glob("*.onnx")) if self._model_dir.exists() else []

        self._backend_kind = ""
        self._net: Any = None
        loaded_files: list[Path] = []
        arch = platform.machine().lower()
        is_32bit_userland = sys.maxsize <= 2**32
        is_armv7 = arch in ("armv7l", "armv6l", "armhf") or (
            is_32bit_userland and (arch == "aarch64" or "arm" in arch)
        )
        if param_files and bin_files:
            try:
                import ncnn  # type: ignore

                net = ncnn.Net()
                net.opt.use_vulkan_compute = False
                net.opt.num_threads = self._ncnn_threads
                if is_armv7:
                    # 32-bit ARM userland (including armhf on aarch64 kernel) lacks native FP16 SIMD; keep FP32.
                    for attr in ("use_fp16_storage", "use_fp16_arithmetic", "use_fp16_packed"):
                        if hasattr(net.opt, attr):
                            setattr(net.opt, attr, False)
                elif self._ncnn_fp16 and hasattr(net.opt, "use_fp16_storage"):
                    net.opt.use_fp16_storage = True
                net.load_param(str(param_files[0]))
                net.load_model(str(bin_files[0]))
                self._ncnn_input_blob, self._ncnn_output_blob = detect_ncnn_blob_names(param_files[0], meta)
                self._net = net
                self._backend_kind = "yolo_ncnn"
                loaded_files = [param_files[0], bin_files[0]]
            except ImportError as exc:
                if not onnx_files:
                    raise NotImplementedError(
                        f"Found NCNN files in {self._model_dir}, but 'ncnn' is not installed and no .onnx fallback exists."
                    ) from exc
                LOGGER.warning(
                    "NCNN files found in %s but 'ncnn' Python package is unavailable; falling back to ONNX (%s).",
                    self._model_dir,
                    onnx_files[0].name,
                )

        if not self._backend_kind and onnx_files:
            if cv2 is None:
                raise BoxDetectionError("OpenCV (cv2) is required to run ONNX YOLO inference.")
            self._net = cv2.dnn.readNetFromONNX(str(onnx_files[0]))
            self._backend_kind = "yolo_onnx"
            loaded_files = [onnx_files[0]]

        if not self._backend_kind:
            raise NotImplementedError(
                f"No offline NCNN (.param + .bin) or ONNX (.onnx) model found in {self._model_dir}. "
                "Keep vision.box_detector_backend='classical' until a trained offline model is placed there."
            )

        abs_dir = str(self._model_dir.resolve())
        file_hashes = {f.name: _sha256_file(f) for f in loaded_files}
        self.model_info: dict[str, Any] = {
            "status": "READY",
            "backend": self._backend_kind,
            "model_dir": abs_dir,
            "filenames": [f.name for f in loaded_files],
            "sha256": file_hashes,
            "input_resolution": [self._input_width, self._input_height],
            "conf_threshold": self._conf_thresh,
            "iou_threshold": self._iou_thresh,
            "box_class_ids": list(self._box_class_ids),
            "ncnn_threads": self._ncnn_threads,
            "ncnn_fp16": self._ncnn_fp16 and not is_armv7,
            "arch": arch,
            "bits": 32 if is_32bit_userland else 64,
        }
        LOGGER.info(
            "Model initialized [status=READY]: backend=%s dir=%s files=%s sha256=%s input=%dx%d conf=%.2f iou=%.2f classes=%s threads=%d fp16=%s arch=%s",
            self._backend_kind,
            abs_dir,
            self.model_info["filenames"],
            file_hashes,
            self._input_width,
            self._input_height,
            self._conf_thresh,
            self._iou_thresh,
            list(self._box_class_ids),
            self._ncnn_threads,
            self.model_info["ncnn_fp16"],
            arch,
        )

    @property
    def name(self) -> str:
        return self._backend_kind or "yolo_ncnn"

    def _filter_box_size(self, candidates: list[BoxCandidate]) -> list[BoxCandidate]:
        if self._min_box_side_px is None and self._max_box_side_px is None:
            return candidates
        kept: list[BoxCandidate] = []
        for cand in candidates:
            _, _, bw, bh = cand.bbox
            max_dim = max(bw, bh)
            min_dim = min(bw, bh)
            if self._min_box_side_px is not None and max_dim < self._min_box_side_px:
                continue
            if self._max_box_side_px is not None and min_dim > self._max_box_side_px:
                continue
            kept.append(cand)
        return kept

    def detect(self, image: Any) -> list[BoxCandidate]:
        if cv2 is None or np is None:
            raise BoxDetectionError("OpenCV (cv2) and NumPy are required for YOLO detection.")
        shape = getattr(image, "shape", None)
        if shape is None or len(shape) != 3 or int(shape[2]) < 3:
            raise BoxDetectionError("YoloNcnnBoxDetector expects an HxWx3 BGR image.")
        frame_h, frame_w = int(shape[0]), int(shape[1])
        bgr = image[:, :, :3]
        in_h, in_w = self._input_height, self._input_width
        scale = min(float(in_w) / float(frame_w), float(in_h) / float(frame_h))
        nw, nh = max(1, int(round(frame_w * scale))), max(1, int(round(frame_h * scale)))
        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((in_h, in_w, 3), 114, dtype=np.uint8)
        pad_x = (in_w - nw) // 2
        pad_y = (in_h - nh) // 2
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized

        if self._backend_kind == "yolo_onnx":
            blob = cv2.dnn.blobFromImage(canvas, scalefactor=1.0 / 255.0, size=(in_w, in_h), swapRB=True, crop=False)
            self._net.setInput(blob)
            raw_out = self._net.forward()
            cands = decode_yolo_detections(
                raw_out,
                frame_w=frame_w,
                frame_h=frame_h,
                input_size=max(in_w, in_h),
                scale_ratio=scale,
                pad_x=float(pad_x),
                pad_y=float(pad_y),
                conf_thresh=self._conf_thresh,
                iou_thresh=self._iou_thresh,
                box_class_ids=self._box_class_ids,
                a3_class_ids=self._a3_class_ids,
                allow_standalone_a3=self._allow_standalone_a3,
                source_name="yolo_onnx",
            )
            return self._filter_box_size(cands)

        import ncnn  # type: ignore

        mat_in = ncnn.Mat.from_pixels(canvas, ncnn.Mat.PixelType.PIXEL_BGR2RGB, in_w, in_h)
        mat_in.substract_mean_normalize([0.0, 0.0, 0.0], [1.0 / 255.0, 1.0 / 255.0, 1.0 / 255.0])
        ex = self._net.create_extractor()
        ex.input(self._ncnn_input_blob, mat_in)
        _, mat_out = ex.extract(self._ncnn_output_blob)
        cands = decode_yolo_detections(
            np.array(mat_out),
            frame_w=frame_w,
            frame_h=frame_h,
            input_size=max(in_w, in_h),
            scale_ratio=scale,
            pad_x=float(pad_x),
            pad_y=float(pad_y),
            conf_thresh=self._conf_thresh,
            iou_thresh=self._iou_thresh,
            box_class_ids=self._box_class_ids,
            a3_class_ids=self._a3_class_ids,
            allow_standalone_a3=self._allow_standalone_a3,
            source_name="yolo_ncnn",
        )
        return self._filter_box_size(cands)


class HailoBoxDetector:
    """Drop-in ``BoxDetector`` stub for future Raspberry Pi 5 + Hailo-8L HEF acceleration.

    Implements the identical ``BoxDetector`` protocol so MissionManager never needs changes
    when migrating from Pi 4 NCNN to Pi 5 Hailo-8L.
    """

    def __init__(self, config: VisionConfig) -> None:
        self._config = config
        self._model_dir = Path(config.box_model_path)
        hef_files = sorted(self._model_dir.glob("*.hef")) if self._model_dir.exists() else []
        if not hef_files:
            raise NotImplementedError(
                f"HailoBoxDetector stub: no .hef model found in {self._model_dir}. "
                "Compile a YOLO11n HEF with Hailo Dataflow Compiler for Pi 5 + Hailo-8L."
            )
        try:
            import hailo_platform  # type: ignore  # noqa: F401
        except ImportError as exc:
            raise NotImplementedError(
                "HailoBoxDetector stub: 'hailo_platform' (HailoRT Python bindings) is not installed on this host."
            ) from exc
        raise NotImplementedError("HailoBoxDetector runtime execution will be enabled on Pi 5 + Hailo-8L hardware.")

    @property
    def name(self) -> str:
        return "hailo"

    def detect(self, image: Any) -> list[BoxCandidate]:
        raise NotImplementedError("HailoBoxDetector requires Pi 5 + Hailo-8L hardware.")


def _bbox_center(bbox: tuple[int, int, int, int]) -> tuple[float, float]:
    x, y, w, h = bbox
    return (x + 0.5 * w, y + 0.5 * h)


def _rect_aspect_ratio(rect_w: float, rect_h: float) -> float:
    short_side = max(1e-6, min(rect_w, rect_h))
    long_side = max(rect_w, rect_h)
    return long_side / short_side


def _bbox_contains_or_overlaps(outer: tuple[int, int, int, int], inner: tuple[int, int, int, int]) -> bool:
    """Return True if ``inner`` center lies inside ``outer`` or boxes overlap meaningfully."""
    ox, oy, ow, oh = outer
    ix, iy, iw, ih = inner
    icx, icy = ix + 0.5 * iw, iy + 0.5 * ih
    if ox <= icx <= (ox + ow) and oy <= icy <= (oy + oh):
        return True

    inter_x0 = max(ox, ix)
    inter_y0 = max(oy, iy)
    inter_x1 = min(ox + ow, ix + iw)
    inter_y1 = min(oy + oh, iy + ih)
    if inter_x1 <= inter_x0 or inter_y1 <= inter_y0:
        return False
    inter_area = float((inter_x1 - inter_x0) * (inter_y1 - inter_y0))
    inner_area = max(1.0, float(iw * ih))
    return (inter_area / inner_area) >= 0.4


def _score_a3_cue(
    contour_area: float,
    rot_area: float,
    aspect: float,
    inner_std: float,
    min_inner_std: float,
) -> float:
    rectangularity = min(1.0, contour_area / max(1.0, rot_area))
    # Ideal A3 paper aspect ratio is sqrt(2) ~= 1.414
    aspect_err = min(1.0, abs(aspect - 1.414) / 1.0)
    contrast_bonus = 0.2 if inner_std >= min_inner_std else 0.05
    score = 0.45 * rectangularity + 0.35 * (1.0 - aspect_err) + contrast_bonus
    return max(0.05, min(0.95, score))


class ClassicalBoxDetector:
    """OpenCV box detector combining contour/HSV geometry, textured A3 QR cues, and optional trained SVM."""

    def __init__(
        self,
        config: VisionConfig,
        calibration: CameraCalibration | None = None,
    ) -> None:
        self._config = config
        self._calibration = calibration
        self._undistort_maps: dict[tuple[int, int], tuple[Any, Any]] = {}
        self._profile_hsv_lower: tuple[int, int, int] | None = config.box_hsv_lower
        self._profile_hsv_upper: tuple[int, int, int] | None = config.box_hsv_upper
        self._svm: Any = None
        self._load_optional_trained_profile()

    def _load_optional_trained_profile(self) -> None:
        model_dir = Path(self._config.box_model_path)
        if not model_dir.is_dir():
            return
        prof_path = model_dir / "box_profile.json"
        if prof_path.is_file() and (self._profile_hsv_lower is None or self._profile_hsv_upper is None):
            try:
                prof = json.loads(prof_path.read_text(encoding="utf-8"))
                low = prof.get("box_hsv_lower")
                high = prof.get("box_hsv_upper")
                if isinstance(low, list) and len(low) == 3 and isinstance(high, list) and len(high) == 3:
                    self._profile_hsv_lower = (int(low[0]), int(low[1]), int(low[2]))
                    self._profile_hsv_upper = (int(high[0]), int(high[1]), int(high[2]))
            except (OSError, json.JSONDecodeError, ValueError):
                LOGGER.warning("Ignoring unreadable box_profile.json at %s", prof_path)

        svm_path = model_dir / "box_svm.xml"
        if svm_path.is_file() and cv2 is not None and hasattr(cv2, "ml"):
            try:
                self._svm = cv2.ml.SVM_load(str(svm_path))
                LOGGER.info("Loaded offline trained box SVM classifier from %s.", svm_path)
            except Exception as exc:
                LOGGER.warning("Could not load box_svm.xml (%s): %s", svm_path, exc)

    @property
    def name(self) -> str:
        return "classical_opencv_svm" if self._svm is not None else "classical_opencv"

    @property
    def is_calibrated(self) -> bool:
        """Return True if camera undistortion calibration is active."""
        return self._calibration is not None

    def _maybe_undistort(self, bgr: Any, width: int, height: int) -> Any:
        if self._calibration is None or cv2 is None or np is None:
            return bgr
        maps = self._undistort_maps.get((width, height))
        if maps is None:
            fx, fy, cx, cy = self._calibration.scaled_intrinsics(width, height)
            k_mat = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
            d_vec = np.array(self._calibration.dist_coeffs, dtype=np.float64)
            map1, map2 = cv2.initUndistortRectifyMap(k_mat, d_vec, None, k_mat, (width, height), cv2.CV_16SC2)
            maps = (map1, map2)
            self._undistort_maps[(width, height)] = maps
        return cv2.remap(bgr, maps[0], maps[1], cv2.INTER_LINEAR)

    def detect(self, image: Any) -> list[BoxCandidate]:
        """Detect candidate boxes in a BGR image sorted by descending confidence."""
        if cv2 is None or np is None:
            raise BoxDetectionError(
                "OpenCV (cv2) and NumPy are required for ClassicalBoxDetector."
            )
        shape = getattr(image, "shape", None)
        if shape is None or len(shape) != 3 or int(shape[2]) < 3:
            raise BoxDetectionError("ClassicalBoxDetector expects a HxWx3 BGR image.")

        img_h, img_w = int(shape[0]), int(shape[1])
        frame_area = float(img_h * img_w)
        bgr = self._maybe_undistort(image[:, :, :3], img_w, img_h)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        a3_cues = self._detect_white_a3_cues(hsv, gray, frame_area)
        box_rects = self._detect_box_contours(bgr, hsv, gray, frame_area)
        cands = self._fuse_detections(box_rects, a3_cues, frame_area=frame_area)
        if self._svm is not None and cands:
            cands = self._filter_with_svm(bgr, cands)
        return cands

    def _filter_with_svm(self, bgr: Any, cands: list[BoxCandidate]) -> list[BoxCandidate]:
        filtered: list[BoxCandidate] = []
        img_h, img_w = int(bgr.shape[0]), int(bgr.shape[1])
        for cand in cands:
            x, y, w, h = cand.bbox
            x0, y0 = max(0, x), max(0, y)
            x1, y1 = min(img_w, x + w), min(img_h, y + h)
            if x1 - x0 < 8 or y1 - y0 < 8:
                continue
            feat = extract_box_patch_features(bgr[y0:y1, x0:x1], cv2_mod=cv2, np_mod=np).reshape(1, -1)
            _, res = self._svm.predict(feat)
            pred_label = int(round(float(res[0, 0])))
            if pred_label == 1:
                filtered.append(
                    BoxCandidate(
                        bbox=cand.bbox,
                        center_px=cand.center_px,
                        confidence=min(0.99, max(cand.confidence, 0.75)),
                        source="classical_svm",
                        a3_sheet_bbox=cand.a3_sheet_bbox,
                        area_px=cand.area_px,
                        aspect_ratio=cand.aspect_ratio,
                    )
                )
            elif cand.source == "classical_a3_box" and cand.confidence >= 0.78:
                filtered.append(
                    BoxCandidate(
                        bbox=cand.bbox,
                        center_px=cand.center_px,
                        confidence=max(0.45, cand.confidence * 0.75),
                        source=cand.source,
                        a3_sheet_bbox=cand.a3_sheet_bbox,
                        area_px=cand.area_px,
                        aspect_ratio=cand.aspect_ratio,
                    )
                )
        filtered.sort(key=lambda c: (c.confidence, c.area_px), reverse=True)
        return filtered

    def _detect_white_a3_cues(
        self,
        hsv: Any,
        gray: Any,
        frame_area: float,
    ) -> list[tuple[tuple[int, int, int, int], float, float, float, float, float]]:
        """Find rectangular white A3 sheet regions that contain dark QR/print contrast inside."""
        lower_white = np.array([0, 0, self._config.box_white_min_v], dtype=np.uint8)
        upper_white = np.array([180, self._config.box_white_max_s, 255], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower_white, upper_white)

        k = max(3, int(self._config.box_morph_kernel_px) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        max_area = self._config.box_max_area_ratio * frame_area
        dark_thresh = max(70, int(self._config.box_white_min_v) - 60)
        cues: list[tuple[tuple[int, int, int, int], float, float, float, float, float]] = []

        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < self._config.box_min_a3_area_px or area > max_area:
                continue

            (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
            rot_area = float(rw * rh)
            if rot_area <= 1.0:
                continue

            rectangularity = area / rot_area
            if rectangularity < self._config.box_min_rectangularity:
                continue

            aspect = _rect_aspect_ratio(float(rw), float(rh))
            if not (self._config.box_a3_min_aspect <= aspect <= self._config.box_a3_max_aspect):
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            roi_gray = gray[y : y + h, x : x + w]
            if roi_gray.size == 0:
                continue
            inner_std = float(np.std(roi_gray))
            if inner_std < float(self._config.box_min_inner_std):
                continue
            dark_ratio = float(np.mean(roi_gray < dark_thresh))
            if dark_ratio < 0.02:
                continue
            score = _score_a3_cue(area, rot_area, aspect, inner_std, self._config.box_min_inner_std)
            cues.append(((int(x), int(y), int(w), int(h)), score, area, aspect, inner_std, dark_ratio))

        return cues

    def _detect_box_contours(
        self,
        bgr: Any,
        hsv: Any,
        gray: Any,
        frame_area: float,
    ) -> list[tuple[tuple[int, int, int, int], float, float, float]]:
        """Find label-agnostic 3D cuboid / box silhouettes of varying sizes while rejecting floor tiles."""
        img_h, img_w = int(gray.shape[0]), int(gray.shape[1])
        # Process contour proposals at half-resolution (e.g. 320x240) for ~4x speed & natural grout smoothing
        scale = 0.5 if min(img_w, img_h) >= 400 else 1.0
        sw = max(32, int(round(img_w * scale)))
        sh = max(32, int(round(img_h * scale)))
        s_bgr = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr
        s_gray = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else gray
        s_hsv = cv2.resize(hsv, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else hsv

        blurred = cv2.GaussianBlur(s_gray, (5, 5), 0)
        s_edges = cv2.Canny(blurred, self._config.box_canny_low, self._config.box_canny_high)

        binary_masks: list[Any] = []
        if self._profile_hsv_lower is not None and self._profile_hsv_upper is not None:
            k_hsv = max(3, int(round(self._config.box_morph_kernel_px * scale)) | 1)
            kernel_hsv = cv2.getStructuringElement(cv2.MORPH_RECT, (k_hsv, k_hsv))
            lower = np.array(self._profile_hsv_lower, dtype=np.uint8)
            upper = np.array(self._profile_hsv_upper, dtype=np.uint8)
            hsv_mask = cv2.inRange(s_hsv, lower, upper)
            hsv_mask = cv2.morphologyEx(hsv_mask, cv2.MORPH_CLOSE, kernel_hsv)
            binary_masks.append(hsv_mask)

        # Label-agnostic foreground-vs-ground proposal map (isolates solid boxes cleanly from thin tile grout)
        border_w = max(4, sw // 10)
        border_h = max(4, sh // 10)
        border_samples = np.concatenate(
            [
                s_bgr[:border_h, :, :].reshape(-1, 3),
                s_bgr[sh - border_h :, :, :].reshape(-1, 3),
                s_bgr[:, :border_w, :].reshape(-1, 3),
                s_bgr[:, sw - border_w :, :].reshape(-1, 3),
            ],
            axis=0,
        )
        bg_bgr = np.median(border_samples, axis=0).astype(np.int16)
        diff_map = np.max(np.abs(s_bgr.astype(np.int16) - bg_bgr), axis=2).astype(np.uint8)
        fg_mask = (diff_map >= 28).astype(np.uint8) * 255
        k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, k_open)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, k_close, iterations=2)
        binary_masks.append(fg_mask)

        # Gentle single-pass Canny close (avoids bridging grid tiles while closing box boundaries)
        edges_dilated = cv2.dilate(s_edges, k_open)
        edge_closed = cv2.morphologyEx(s_edges, cv2.MORPH_CLOSE, k_open, iterations=1)
        binary_masks.append(edge_closed)

        min_area = float(self._config.box_min_box_area_px)
        max_area = float(self._config.box_max_area_ratio) * frame_area
        inv_scale = 1.0 / scale
        area_scale = inv_scale * inv_scale

        raw_candidates: list[tuple[tuple[int, int, int, int], float, float, float]] = []
        for mask in binary_masks:
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                area = float(cv2.contourArea(cnt)) * area_scale
                if area < min_area or area > max_area:
                    continue

                hull = cv2.convexHull(cnt)
                hull_area = float(cv2.contourArea(hull)) * area_scale
                if hull_area <= 1.0:
                    continue
                solidity = area / hull_area
                if solidity < 0.78:
                    continue

                peri = float(cv2.arcLength(hull, True))
                approx = cv2.approxPolyDP(hull, 0.03 * peri, True)
                if not (4 <= len(approx) <= 8):
                    continue

                (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
                rot_area = float(rw * rh) * area_scale
                if rot_area <= 1.0:
                    continue
                rectangularity = area / rot_area
                if rectangularity < self._config.box_min_rectangularity:
                    continue
                aspect = _rect_aspect_ratio(float(rw), float(rh))
                if aspect > 2.8:
                    continue

                sx, sy, sw_b, sh_b = cv2.boundingRect(cnt)
                x = max(0, int(round(sx * inv_scale)))
                y = max(0, int(round(sy * inv_scale)))
                w = max(1, min(img_w - x, int(round(sw_b * inv_scale))))
                h = max(1, min(img_h - y, int(round(sh_b * inv_scale))))

                passed, geom_score = self._verify_box_foreground_and_geometry(
                    bgr=bgr,
                    gray=gray,
                    s_edges=s_edges,
                    edges_dilated=edges_dilated,
                    cnt=cnt,
                    bbox=(x, y, w, h),
                    scale=scale,
                    rectangularity=rectangularity,
                    solidity=solidity,
                )
                if not passed:
                    continue
                raw_candidates.append(((x, y, w, h), geom_score, area, aspect))

        # Deduplicate overlapping proposals from multiple contour streams by IoU
        raw_candidates.sort(key=lambda item: (item[1], item[2]), reverse=True)
        boxes: list[tuple[tuple[int, int, int, int], float, float, float]] = []
        for cand in raw_candidates:
            if any(_iou_xywh(cand[0], kept[0]) >= 0.55 for kept in boxes):
                continue
            boxes.append(cand)
        return boxes

    def _verify_box_foreground_and_geometry(
        self,
        bgr: Any,
        gray: Any,
        s_edges: Any,
        edges_dilated: Any,
        cnt: Any,
        bbox: tuple[int, int, int, int],
        scale: float,
        rectangularity: float,
        solidity: float,
    ) -> tuple[bool, float]:
        """Reject flat floor tiles, smooth shadow gradients, and empty digital squares."""
        x, y, w, h = bbox
        img_h, img_w = int(gray.shape[0]), int(gray.shape[1])

        cy0 = y + int(round(0.18 * h))
        cy1 = min(y + h, max(cy0 + 1, y + int(round(0.82 * h))))
        cx0 = x + int(round(0.18 * w))
        cx1 = min(x + w, max(cx0 + 1, x + int(round(0.82 * w))))
        core_gray = gray[cy0:cy1, cx0:cx1]
        core_bgr = bgr[cy0:cy1, cx0:cx1]
        if core_gray.size == 0 or core_bgr.size == 0:
            return (False, 0.0)

        core_std = float(np.std(core_gray))
        if core_std < 3.0:
            return (False, 0.0)

        pad = max(8, min(w, h) // 5)
        ring_parts: list[Any] = []
        if y >= 4:
            ring_parts.append(bgr[max(0, y - pad) : y, x : x + w].reshape(-1, 3))
        if (img_h - (y + h)) >= 4:
            ring_parts.append(bgr[y + h : min(img_h, y + h + pad), x : x + w].reshape(-1, 3))
        if x >= 4:
            ring_parts.append(bgr[y : y + h, max(0, x - pad) : x].reshape(-1, 3))
        if (img_w - (x + w)) >= 4:
            ring_parts.append(bgr[y : y + h, x + w : min(img_w, x + w + pad)].reshape(-1, 3))

        if not ring_parts:
            return (False, 0.0)
        ring_pixels = np.concatenate(ring_parts, axis=0)
        core_med = np.median(core_bgr.reshape(-1, 3), axis=0).astype(np.float32)
        ring_med = np.median(ring_pixels, axis=0).astype(np.float32)
        fg_bg_diff = float(np.linalg.norm(core_med - ring_med))
        if fg_bg_diff < 18.0 or (fg_bg_diff < 35.0 and core_std < 6.0):
            return (False, 0.0)

        # Contour perimeter edge support & anti-grid check (kills soft floor shadow gradients & tile seams)
        sh, sw = int(s_edges.shape[0]), int(s_edges.shape[1])
        sx0 = max(0, min(sw - 1, int(round(x * scale))))
        sy0 = max(0, min(sh - 1, int(round(y * scale))))
        sx1 = max(sx0 + 1, min(sw, int(round((x + w) * scale))))
        sy1 = max(sy0 + 1, min(sh, int(round((y + h) * scale))))
        perim_mask = np.zeros((sy1 - sy0, sx1 - sx0), dtype=np.uint8)
        cv2.drawContours(perim_mask, [cnt], -1, 255, thickness=2, offset=(-sx0, -sy0))
        perim_hits = edges_dilated[sy0:sy1, sx0:sx1][perim_mask > 0] > 0
        edge_support = float(np.mean(perim_hits)) if perim_hits.size > 0 else 0.0
        if edge_support < 0.30:
            return (False, 0.0)

        ext = max(8, min(sx1 - sx0, sy1 - sy0) // 4)
        grid_hits = 0
        for ey in (sy0, sy1 - 1):
            y_band0, y_band1 = max(0, ey - 2), min(sh, ey + 3)
            if sx0 >= ext and float(np.mean(s_edges[y_band0:y_band1, sx0 - ext : sx0] > 0)) > 0.25:
                grid_hits += 1
            if (sw - sx1) >= ext and float(np.mean(s_edges[y_band0:y_band1, sx1 : min(sw, sx1 + ext)] > 0)) > 0.25:
                grid_hits += 1
        for ex in (sx0, sx1 - 1):
            x_band0, x_band1 = max(0, ex - 2), min(sw, ex + 3)
            if sy0 >= ext and float(np.mean(s_edges[sy0 - ext : sy0, x_band0:x_band1] > 0)) > 0.25:
                grid_hits += 1
            if (sh - sy1) >= ext and float(np.mean(s_edges[sy1 : min(sh, sy1 + ext), x_band0:x_band1] > 0)) > 0.25:
                grid_hits += 1
        if grid_hits >= 3 and fg_bg_diff < 38.0:
            return (False, 0.0)

        fg_bonus = min(0.25, fg_bg_diff / 200.0)
        tex_bonus = min(0.15, core_std / 120.0)
        score = min(0.74, 0.30 * rectangularity + 0.25 * solidity + fg_bonus + tex_bonus)
        return (True, score)

    def _fuse_detections(
        self,
        box_rects: list[tuple[tuple[int, int, int, int], float, float, float]],
        a3_cues: list[tuple[tuple[int, int, int, int], float, float, float, float, float]],
        frame_area: float = 307200.0,
    ) -> list[BoxCandidate]:
        """Combine box body contours with white A3 sheet cues into ranked BoxCandidates."""
        candidates: list[BoxCandidate] = []
        matched_a3: set[int] = set()
        matched_box: set[int] = set()

        for b_idx, (b_bbox, b_score, b_area, b_aspect) in enumerate(box_rects):
            best_a3_idx: int | None = None
            best_a3_score = -1.0
            for a_idx, (a_bbox, a_score, _, _, _, _) in enumerate(a3_cues):
                if _bbox_contains_or_overlaps(b_bbox, a_bbox) and a_score > best_a3_score:
                    best_a3_score = a_score
                    best_a3_idx = a_idx

            if best_a3_idx is not None:
                a_bbox, a_score, _, _, _, _ = a3_cues[best_a3_idx]
                matched_a3.add(best_a3_idx)
                matched_box.add(b_idx)
                fused_conf = min(0.99, 0.55 * a_score + 0.45 * b_score + 0.15)
                candidates.append(
                    BoxCandidate(
                        bbox=b_bbox,
                        center_px=_bbox_center(a_bbox),
                        confidence=fused_conf,
                        source="classical_a3_box",
                        a3_sheet_bbox=a_bbox,
                        area_px=b_area,
                        aspect_ratio=b_aspect,
                    )
                )

        min_standalone_std = max(22.0, float(self._config.box_min_inner_std) * 1.4)
        min_standalone_area = max(1600.0, 0.01 * max(1.0, float(frame_area)))
        for a_idx, (a_bbox, a_score, a_area, a_aspect, inner_std, dark_ratio) in enumerate(a3_cues):
            if a_idx in matched_a3:
                continue
            # Reject small distant white shipping stickers/labels unless enclosed in a detected box body
            if a_area < min_standalone_area:
                continue
            if inner_std < min_standalone_std or dark_ratio < 0.04 or a_score < 0.58:
                continue
            candidates.append(
                BoxCandidate(
                    bbox=a_bbox,
                    center_px=_bbox_center(a_bbox),
                    confidence=min(0.85, a_score),
                    source="classical_a3",
                    a3_sheet_bbox=a_bbox,
                    area_px=a_area,
                    aspect_ratio=a_aspect,
                )
            )

        if not self._config.box_require_a3_cue:
            for b_idx, (b_bbox, b_score, b_area, b_aspect) in enumerate(box_rects):
                if b_idx in matched_box:
                    continue
                size_boost = min(0.08, (b_area / max(1.0, float(frame_area))) * 0.25)
                candidates.append(
                    BoxCandidate(
                        bbox=b_bbox,
                        center_px=_bbox_center(b_bbox),
                        confidence=min(0.82, b_score + size_boost),
                        source="classical_box_geom",
                        a3_sheet_bbox=None,
                        area_px=b_area,
                        aspect_ratio=b_aspect,
                    )
                )

        candidates.sort(key=lambda c: (c.confidence, c.area_px), reverse=True)
        return candidates


class HybridBoxDetector:
    """Fuses YOLO (primary) with classical geometry (agreement check) to suppress false positives."""

    def __init__(
        self,
        config: VisionConfig,
        calibration: CameraCalibration | None = None,
        yolo_detector: BoxDetector | None = None,
        classical_detector: BoxDetector | None = None,
        min_agreement_iou: float = 0.25,
    ) -> None:
        self._yolo = yolo_detector if yolo_detector is not None else YoloNcnnBoxDetector(config)
        self._classical = (
            classical_detector
            if classical_detector is not None
            else ClassicalBoxDetector(config, calibration=calibration)
        )
        self._min_iou = float(min_agreement_iou)

    @property
    def name(self) -> str:
        return "hybrid"

    def detect(self, image: Any) -> list[BoxCandidate]:
        yolo_cands = self._yolo.detect(image)
        if not yolo_cands:
            return []

        classical_cands = self._classical.detect(image)
        if not classical_cands:
            LOGGER.debug(
                "HybridBoxDetector skipped %d YOLO candidate(s): classical detector found no geometry match.",
                len(yolo_cands),
            )
            return []

        agreed: list[BoxCandidate] = []
        for y in yolo_cands:
            best_c: BoxCandidate | None = None
            best_iou = 0.0
            for c in classical_cands:
                iou = _iou_xywh(y.bbox, c.bbox)
                if iou >= self._min_iou and iou > best_iou:
                    best_iou = iou
                    best_c = c

            if best_c is None:
                LOGGER.debug(
                    "HybridBoxDetector skipped YOLO candidate bbox=%s conf=%.2f (disagreed with %d classical boxes).",
                    y.bbox,
                    y.confidence,
                    len(classical_cands),
                )
                continue

            boosted_conf = min(0.99, max(y.confidence, 0.55 * y.confidence + 0.45 * best_c.confidence + 0.10))
            agreed.append(
                BoxCandidate(
                    bbox=y.bbox,
                    center_px=y.center_px,
                    confidence=boosted_conf,
                    source="hybrid_yolo_classical",
                    a3_sheet_bbox=y.a3_sheet_bbox or best_c.a3_sheet_bbox,
                    area_px=y.area_px,
                    aspect_ratio=y.aspect_ratio,
                )
            )

        agreed.sort(key=lambda c: (c.confidence, c.area_px), reverse=True)
        return agreed


def create_box_detector(
    config: VisionConfig,
    calibration: CameraCalibration | None = None,
    calib_path: str | Path | None = None,
) -> BoxDetector:
    """Instantiate the configured box detector backend without network calls."""
    calib = calibration if calibration is not None else (
        load_camera_calibration(calib_path) if calib_path is not None else None
    )
    backend = config.box_detector_backend.strip().lower()
    if backend == "classical":
        return ClassicalBoxDetector(config, calibration=calib)
    if backend == "yolo_ncnn":
        if getattr(config, "detector_multiprocess", False):
            from vision.detector_process import DetectorProcess

            return DetectorProcess(config)
        return YoloNcnnBoxDetector(config)
    if backend == "hybrid":
        return HybridBoxDetector(config, calibration=calib)
    if backend == "hailo":
        return HailoBoxDetector(config)
    raise BoxDetectionError(f"Unsupported vision.box_detector_backend: {config.box_detector_backend!r}")


class BoxConfirmationTracker:
    """Requires M spatially consistent hits within the last N frames (e.g. 3 of 5)."""

    def __init__(
        self,
        required_hits: int = 3,
        window_size: int = 5,
        max_center_jump_px: float = 90.0,
    ) -> None:
        if required_hits <= 0 or window_size <= 0 or required_hits > window_size:
            raise ValueError("Require 0 < required_hits <= window_size.")
        if max_center_jump_px <= 0:
            raise ValueError("max_center_jump_px must be > 0.")

        self._required_hits = required_hits
        self._window_size = window_size
        self._max_jump_px = float(max_center_jump_px)
        self._history: deque[BoxCandidate | None] = deque(maxlen=window_size)

    def reset(self) -> None:
        """Clear accumulated frame history."""
        self._history.clear()

    def update(self, candidates: Sequence[BoxCandidate]) -> ConfirmedBoxResult:
        """Record current frame candidates and return multi-frame confirmation status."""
        best = self._pick_consistent_candidate(candidates)
        self._history.append(best)

        recent_hits = [item for item in self._history if item is not None]
        if not recent_hits:
            return ConfirmedBoxResult(
                confirmed=False,
                hits=0,
                window_size=len(self._history),
                seen_in_current_frame=False,
                candidate=None,
            )

        anchor = recent_hits[-1]
        cluster = [
            item
            for item in recent_hits
            if math.hypot(item.center_px[0] - anchor.center_px[0], item.center_px[1] - anchor.center_px[1])
            <= self._max_jump_px
        ]
        hits = len(cluster)
        confirmed = hits >= self._required_hits
        return ConfirmedBoxResult(
            confirmed=confirmed,
            hits=hits,
            window_size=len(self._history),
            seen_in_current_frame=best is not None,
            candidate=cluster[-1] if cluster else anchor,
        )

    def _pick_consistent_candidate(self, candidates: Sequence[BoxCandidate]) -> BoxCandidate | None:
        if not candidates:
            return None
        recent_hits = [item for item in self._history if item is not None]
        if not recent_hits:
            return max(candidates, key=lambda c: (c.confidence, c.area_px))

        prev = recent_hits[-1]
        nearby = [
            c
            for c in candidates
            if math.hypot(c.center_px[0] - prev.center_px[0], c.center_px[1] - prev.center_px[1])
            <= self._max_jump_px
        ]
        pool = nearby if nearby else candidates
        return max(pool, key=lambda c: (c.confidence, c.area_px))


def estimate_ground_offset_m(
    pixel_x: float,
    pixel_y: float,
    altitude_m: float,
    camera_cfg: CameraConfig,
    image_width_px: int | None = None,
    image_height_px: int | None = None,
    roll_rad: float = 0.0,
    pitch_rad: float = 0.0,
    yaw_rad: float | None = None,
    camera_yaw_offset_deg: float = 0.0,
    camera_pitch_deg: float = 0.0,
    calibration: CameraCalibration | None = None,
    pixel_already_undistorted: bool = False,
) -> GroundOffsetEstimate:
    """Estimate horizontal offset (forward/right metres) from pixel coordinates and altitude.

    Image convention (camera_yaw_offset_deg=0):
      - Top of image (-y) corresponds to drone forward (+forward_m)
      - Right of image (+x) corresponds to drone right (+right_m)
      - camera_pitch_deg=0.0 is straight-down (nadir); camera_pitch_deg=45.0 is
        tilted 45 degrees forward from straight-down (looking forward and down).
    """
    if altitude_m <= 0:
        raise ValueError("altitude_m must be > 0 to project pixel offset onto the ground.")

    width = image_width_px if image_width_px is not None else camera_cfg.low_res_width
    height = image_height_px if image_height_px is not None else camera_cfg.low_res_height
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be > 0.")

    if calibration is not None:
        fx, fy, cx, cy = calibration.scaled_intrinsics(width, height)
        px, py = float(pixel_x), float(pixel_y)
        if not pixel_already_undistorted and any(abs(v) > 1e-12 for v in calibration.dist_coeffs):
            if cv2 is not None and np is not None:
                k_mat = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
                d_vec = np.array(calibration.dist_coeffs, dtype=np.float64)
                pts = np.array([[[px, py]]], dtype=np.float64)
                undist = cv2.undistortPoints(pts, k_mat, d_vec, P=k_mat)
                px = float(undist[0, 0, 0])
                py = float(undist[0, 0, 1])
            else:
                px, py = _undistort_pixel_pure(px, py, fx, fy, cx, cy, calibration.dist_coeffs)
        dx_px = px - cx
        dy_px = py - cy
    else:
        fx = float(width) / (2.0 * math.tan(math.radians(camera_cfg.hfov_deg / 2.0)))
        fy = float(height) / (2.0 * math.tan(math.radians(camera_cfg.vfov_deg / 2.0)))
        dx_px = pixel_x - (0.5 * width)
        dy_px = pixel_y - (0.5 * height)

    # Camera-frame forward/right normalized slopes before mount pitch/yaw & attitude tilt
    cam_fwd = -dy_px / fy
    cam_right = dx_px / fx
    cam_down = 1.0

    # Rotate camera ray by fixed forward mount pitch (0 deg = nadir, +45 deg = tilted forward)
    if camera_pitch_deg != 0.0:
        mp = math.radians(camera_pitch_deg)
        cmp, smp = math.cos(mp), math.sin(mp)
        pitched_x = cmp * cam_fwd + smp * cam_down
        pitched_y = cam_right
        pitched_z = -smp * cam_fwd + cmp * cam_down
    else:
        pitched_x, pitched_y, pitched_z = cam_fwd, cam_right, cam_down

    if camera_yaw_offset_deg != 0.0:
        theta = math.radians(camera_yaw_offset_deg)
        c_t, s_t = math.cos(theta), math.sin(theta)
        body_x = pitched_x * c_t - pitched_y * s_t
        body_y = pitched_x * s_t + pitched_y * c_t
    else:
        body_x, body_y = pitched_x, pitched_y

    # Rotate ray from body FRD frame into level horizon frame using roll & pitch
    body_z = pitched_z
    if roll_rad != 0.0 or pitch_rad != 0.0:
        cr, sr = math.cos(roll_rad), math.sin(roll_rad)
        cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
        # Apply roll around X, then pitch around Y
        y1 = cr * body_y - sr * body_z
        z1 = sr * body_y + cr * body_z
        x2 = cp * body_x + sp * z1
        z2 = -sp * body_x + cp * z1
        if z2 <= 0.05:
            raise BoxDetectionError("Camera ray points above horizon due to mount pitch or aircraft tilt.")
        forward_m = altitude_m * (x2 / z2)
        right_m = altitude_m * (y1 / z2)
    else:
        if body_z <= 0.05:
            raise BoxDetectionError("Camera ray points above horizon due to mount pitch.")
        forward_m = altitude_m * (body_x / body_z)
        right_m = altitude_m * (body_y / body_z)

    horiz_dist = math.hypot(forward_m, right_m)
    north_m: float | None = None
    east_m: float | None = None
    if yaw_rad is not None:
        cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
        north_m = forward_m * cy - right_m * sy
        east_m = forward_m * sy + right_m * cy

    return GroundOffsetEstimate(
        forward_m=forward_m,
        right_m=right_m,
        horizontal_distance_m=horiz_dist,
        altitude_m=altitude_m,
        north_m=north_m,
        east_m=east_m,
    )
