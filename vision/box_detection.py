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

import logging
import math
from collections import deque
from dataclasses import dataclass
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


class BoxDetector(Protocol):
    """Pluggable interface shared by classical OpenCV and future YOLO/NCNN detectors."""

    @property
    def name(self) -> str:
        """Human-readable identifier of the detector backend."""

    def detect(self, image: Any) -> list[BoxCandidate]:
        """Return candidate box detections sorted by descending confidence."""


class YoloNcnnBoxDetector:
    """Placeholder interface for a future offline NCNN/YOLO box detector in models/box_detector/."""

    def __init__(self, config: VisionConfig) -> None:
        self._model_dir = config.box_model_path
        param_files = list(self._model_dir.glob("*.param")) if self._model_dir.exists() else []
        bin_files = list(self._model_dir.glob("*.bin")) if self._model_dir.exists() else []
        if not param_files or not bin_files:
            raise NotImplementedError(
                f"No offline NCNN model (.param + .bin) found in {self._model_dir}. "
                "Keep vision.box_detector_backend='classical' until a trained offline model is placed there."
            )
        raise NotImplementedError("NCNN inference wrapper will be wired once trained model schema is added.")

    @property
    def name(self) -> str:
        return "yolo_ncnn"

    def detect(self, image: Any) -> list[BoxCandidate]:
        raise NotImplementedError("YoloNcnnBoxDetector is not loaded.")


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
    """OpenCV classical box detector using contour geometry and white A3 sheet cues."""

    def __init__(self, config: VisionConfig) -> None:
        self._config = config

    @property
    def name(self) -> str:
        return "classical_opencv"

    def detect(self, image: Any) -> list[BoxCandidate]:
        """Detect candidate boxes in a BGR image sorted by descending confidence."""
        if cv2 is None or np is None:
            raise BoxDetectionError(
                "OpenCV (cv2) and NumPy are required for ClassicalBoxDetector."
            )
        shape = getattr(image, "shape", None)
        if shape is None or len(shape) != 3 or int(shape[2]) < 3:
            raise BoxDetectionError("ClassicalBoxDetector expects a HxWx3 BGR image.")

        frame_area = float(int(shape[0]) * int(shape[1]))
        bgr = image[:, :, :3]
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        a3_cues = self._detect_white_a3_cues(hsv, gray, frame_area)
        box_rects = self._detect_box_contours(hsv, gray, frame_area)
        return self._fuse_detections(box_rects, a3_cues)

    def _detect_white_a3_cues(
        self,
        hsv: Any,
        gray: Any,
        frame_area: float,
    ) -> list[tuple[tuple[int, int, int, int], float, float, float]]:
        """Find rectangular white A3 sheet regions (merging inner dark QR modules)."""
        lower_white = np.array([0, 0, self._config.box_white_min_v], dtype=np.uint8)
        upper_white = np.array([180, self._config.box_white_max_s, 255], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower_white, upper_white)

        k = max(3, int(self._config.box_morph_kernel_px) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        max_area = self._config.box_max_area_ratio * frame_area
        cues: list[tuple[tuple[int, int, int, int], float, float, float]] = []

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
            inner_std = float(np.std(roi_gray)) if roi_gray.size > 0 else 0.0
            score = _score_a3_cue(area, rot_area, aspect, inner_std, self._config.box_min_inner_std)
            cues.append(((int(x), int(y), int(w), int(h)), score, area, aspect))

        return cues

    def _detect_box_contours(
        self,
        hsv: Any,
        gray: Any,
        frame_area: float,
    ) -> list[tuple[tuple[int, int, int, int], float, float, float]]:
        """Find candidate rectangular box body contours via HSV color mask or Canny edges."""
        k = max(3, int(self._config.box_morph_kernel_px) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))

        if self._config.box_hsv_lower is not None and self._config.box_hsv_upper is not None:
            lower = np.array(self._config.box_hsv_lower, dtype=np.uint8)
            upper = np.array(self._config.box_hsv_upper, dtype=np.uint8)
            binary = cv2.inRange(hsv, lower, upper)
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        else:
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            edges = cv2.Canny(blurred, self._config.box_canny_low, self._config.box_canny_high)
            binary = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        max_area = self._config.box_max_area_ratio * frame_area
        boxes: list[tuple[tuple[int, int, int, int], float, float, float]] = []

        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < self._config.box_min_box_area_px or area > max_area:
                continue
            (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
            rot_area = float(rw * rh)
            if rot_area <= 1.0:
                continue
            rectangularity = area / rot_area
            if rectangularity < self._config.box_min_rectangularity:
                continue
            aspect = _rect_aspect_ratio(float(rw), float(rh))
            if aspect > 3.5:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            boxes.append(((int(x), int(y), int(w), int(h)), min(0.75, rectangularity), area, aspect))

        return boxes

    def _fuse_detections(
        self,
        box_rects: list[tuple[tuple[int, int, int, int], float, float, float]],
        a3_cues: list[tuple[tuple[int, int, int, int], float, float, float]],
    ) -> list[BoxCandidate]:
        """Combine box body contours with white A3 sheet cues into ranked BoxCandidates."""
        candidates: list[BoxCandidate] = []
        matched_a3: set[int] = set()
        matched_box: set[int] = set()

        for b_idx, (b_bbox, b_score, b_area, b_aspect) in enumerate(box_rects):
            best_a3_idx: int | None = None
            best_a3_score = -1.0
            for a_idx, (a_bbox, a_score, _, _) in enumerate(a3_cues):
                if _bbox_contains_or_overlaps(b_bbox, a_bbox) and a_score > best_a3_score:
                    best_a3_score = a_score
                    best_a3_idx = a_idx

            if best_a3_idx is not None:
                a_bbox, a_score, _, _ = a3_cues[best_a3_idx]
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

        for a_idx, (a_bbox, a_score, a_area, a_aspect) in enumerate(a3_cues):
            if a_idx in matched_a3:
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
                candidates.append(
                    BoxCandidate(
                        bbox=b_bbox,
                        center_px=_bbox_center(b_bbox),
                        confidence=min(0.55, b_score),
                        source="classical_box",
                        a3_sheet_bbox=None,
                        area_px=b_area,
                        aspect_ratio=b_aspect,
                    )
                )

        candidates.sort(key=lambda c: (c.confidence, c.area_px), reverse=True)
        return candidates


def create_box_detector(config: VisionConfig) -> BoxDetector:
    """Instantiate the configured box detector backend without network calls."""
    backend = config.box_detector_backend.strip().lower()
    if backend == "classical":
        return ClassicalBoxDetector(config)
    if backend == "yolo_ncnn":
        return YoloNcnnBoxDetector(config)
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
) -> GroundOffsetEstimate:
    """Estimate horizontal offset (forward/right metres) from pixel coordinates and altitude.

    Image convention for downward mount (camera_yaw_offset_deg=0):
      - Top of image (-y) corresponds to drone forward (+forward_m)
      - Right of image (+x) corresponds to drone right (+right_m)
    """
    if altitude_m <= 0:
        raise ValueError("altitude_m must be > 0 to project pixel offset onto the ground.")

    width = image_width_px if image_width_px is not None else camera_cfg.low_res_width
    height = image_height_px if image_height_px is not None else camera_cfg.low_res_height
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be > 0.")

    fx = float(width) / (2.0 * math.tan(math.radians(camera_cfg.hfov_deg / 2.0)))
    fy = float(height) / (2.0 * math.tan(math.radians(camera_cfg.vfov_deg / 2.0)))

    dx_px = pixel_x - (0.5 * width)
    dy_px = pixel_y - (0.5 * height)

    # Camera-frame forward/right normalized slopes before mounting yaw & attitude tilt
    cam_fwd = -dy_px / fy
    cam_right = dx_px / fx

    if camera_yaw_offset_deg != 0.0:
        theta = math.radians(camera_yaw_offset_deg)
        c_t, s_t = math.cos(theta), math.sin(theta)
        body_x = cam_fwd * c_t - cam_right * s_t
        body_y = cam_fwd * s_t + cam_right * c_t
    else:
        body_x, body_y = cam_fwd, cam_right

    # Rotate ray from body FRD frame into level horizon frame using roll & pitch
    body_z = 1.0
    if roll_rad != 0.0 or pitch_rad != 0.0:
        cr, sr = math.cos(roll_rad), math.sin(roll_rad)
        cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
        # Apply roll around X, then pitch around Y
        y1 = cr * body_y - sr * body_z
        z1 = sr * body_y + cr * body_z
        x2 = cp * body_x + sp * z1
        z2 = -sp * body_x + cp * z1
        if z2 <= 0.1:
            raise BoxDetectionError("Camera ray points above horizon due to extreme aircraft tilt.")
        forward_m = altitude_m * (x2 / z2)
        right_m = altitude_m * (y1 / z2)
    else:
        forward_m = altitude_m * body_x
        right_m = altitude_m * body_y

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
