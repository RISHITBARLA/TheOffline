"""Map image edges through sensor coordinates and intersect a calibrated ray with the box top."""
from __future__ import annotations

import math
from dataclasses import dataclass

from vision.box_detection import CameraCalibration, estimate_ground_offset_m


@dataclass(frozen=True)
class Stream:
    size: tuple[int, int]  # active pixels, excluding any row stride
    crop: tuple[float, float, float, float]  # x,y,w,h in common sensor coordinates
    content: tuple[float, float, float, float] | None = None  # exclude letterbox
    stride: int | None = None

    def __post_init__(self):
        w, h = self.size
        x, y, cw, ch = self.active
        if (not all(map(math.isfinite, (*self.size, *self.crop, *self.active)))
                or min(w, h, cw, ch, *self.crop[2:]) <= 0 or min(*self.crop[:2], x, y) < 0
                or x + cw > w or y + ch > h or (self.stride is not None and self.stride < w)):
            raise ValueError("Invalid stream geometry")

    @property
    def active(self):
        return self.content or (0, 0, *self.size)

    def map_point(self, target, px, py):
        def axis(i, p):
            sensor = self.crop[i] + (p - self.active[i]) * self.crop[i+2] / self.active[i+2]
            return target.active[i] + (sensor - target.crop[i]) * target.active[i+2] / target.crop[i+2]
        return axis(0, px), axis(1, py)

    def map_box(self, target, box, pad=0.0):
        x, y, w, h = box
        if w <= 0 or h <= 0 or pad < 0:
            raise ValueError("Invalid ROI")
        a, b = self.map_point(target, x - pad*w, y - pad*h)
        c, d = self.map_point(target, x + (1+pad)*w, y + (1+pad)*h)
        left, top, width, height = target.active
        x0, y0 = max(left, round(a)), max(top, round(b))
        x1, y1 = min(left+width, round(c)), min(top+height, round(d))
        if x1 <= x0 or y1 <= y0:
            return None
        return int(x0), int(y0), int(x1-x0), int(y1-y0)


def top_projection(point, stream: Stream, calibration: CameraCalibration, calibrated_stream: Stream,
                   camera, *, height_agl, box_height, tilt_deg, yaw_offset_deg, attitude,
                   offset_frd, capture_s, pose_s, max_skew_s=0.1):
    """Use only a matching mode/crop. Return level offsets from the vehicle reference in metres."""
    roll, pitch, yaw = attitude
    x, y, z = offset_frd
    if (stream != calibrated_stream or calibration is None or stream.content
            or (calibration.image_width, calibration.image_height) != tuple(stream.size)
            or not all(map(math.isfinite, (*point, *attitude, *offset_frd, height_agl, box_height,
                                           tilt_deg, yaw_offset_deg, capture_s, pose_s, max_skew_s)))
            or abs(capture_s - pose_s) > max_skew_s or box_height < 0
            or not all(0 <= p < limit for p, limit in zip(point, stream.size))):
        raise ValueError("Calibration, pose or point does not match capture")
    # Body forward/right/down lever arm rotated into level, heading-aligned axes.
    right = math.cos(roll)*y - math.sin(roll)*z
    down = math.sin(roll)*y + math.cos(roll)*z
    forward = math.cos(pitch)*x + math.sin(pitch)*down
    h = height_agl - box_height - (math.cos(pitch)*down - math.sin(pitch)*x)
    ray = estimate_ground_offset_m(*point, h, camera, *stream.size, roll, pitch, yaw,
                                   yaw_offset_deg, tilt_deg, calibration)
    f, r = forward + ray.forward_m, right + ray.right_m
    if not all(map(math.isfinite, (f, r))):
        raise ValueError("Invalid ray")
    return dict(north_m=f*math.cos(yaw)-r*math.sin(yaw), east_m=f*math.sin(yaw)+r*math.cos(yaw),
                height_above_top_m=h, slant_m=math.hypot(h, ray.horizontal_distance_m))


def short_edge(corners):
    if len(corners) != 4:
        return None
    return min(math.dist(corners[i-1], corners[i]) for i in range(4))
