"""Map image edges through sensor coordinates and intersect a calibrated ray with the box top."""
from __future__ import annotations

import math
from dataclasses import dataclass

from core.camera_geometry import body_to_camera, body_to_world, camera_to_body, world_to_body
from vision.box_detection import CameraCalibration, cv2, np


@dataclass(frozen=True)
class Stream:
    size: tuple[int, int]  # active pixels, excluding any row stride
    crop: tuple[float, float, float, float]  # x,y,w,h in common sensor coordinates
    content: tuple[float, float, float, float] | None = None  # exclude letterbox
    stride: int | None = None

    def __post_init__(self):
        if len(self.crop) != 4 or len(self.size) != 2 or len(self.active) != 4:
            raise ValueError("Invalid stream dimensions")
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


def stream_pair(low_size, size, low_crop=None, sensor_crop=None):
    """Use both ScalerCrop rectangles or explicitly fall back to shared field of view."""
    if low_crop is None or sensor_crop is None:
        low_crop = sensor_crop = (0, 0, 1, 1)
    return Stream(low_size, tuple(low_crop)), Stream(size, tuple(sensor_crop))


@dataclass(frozen=True)
class Pose:
    """Vehicle reference above a common ground datum, in capture clock seconds."""
    time_s: float
    north: float
    east: float
    height_agl: float
    attitude: tuple[float, float, float]  # roll, pitch, yaw radians

    def __post_init__(self):
        if len(self.attitude) != 3 or not all(map(math.isfinite, (
                self.time_s, self.north, self.east, self.height_agl, *self.attitude))):
            raise ValueError("Non-finite pose")


def synchronized_pose(samples, capture_s, max_skew_s=.1):
    """Interpolate bracketing samples on one clock. No extrapolation through dropouts."""
    if not math.isfinite(capture_s) or not 0 <= max_skew_s <= .5:
        raise ValueError("Invalid time or synchronization tolerance")
    samples = tuple(samples)
    before = max((p for p in samples if p.time_s <= capture_s), key=lambda p: p.time_s, default=None)
    after = min((p for p in samples if p.time_s >= capture_s), key=lambda p: p.time_s, default=None)
    if not before or not after or max(capture_s-before.time_s, after.time_s-capture_s) > max_skew_s:
        raise ValueError("No synchronized pose")
    if before.time_s == after.time_s:
        return before
    t = (capture_s-before.time_s) / (after.time_s-before.time_s)
    angles = tuple(a + t*math.remainder(b-a, math.tau) for a, b in zip(before.attitude, after.attitude))
    return Pose(capture_s, before.north+t*(after.north-before.north),
                before.east+t*(after.east-before.east),
                before.height_agl+t*(after.height_agl-before.height_agl), angles)


@dataclass(frozen=True)
class Lens:
    """Explicit mode, calibrated sensor area, and camera mounting transform."""
    calibration: CameraCalibration
    calibrated_stream: Stream
    stream: Stream
    tilt_deg: float
    yaw_deg: float = 0.
    roll_deg: float = 0.
    offset_frd: tuple[float, float, float] = (0., 0., 0.)

    def __post_init__(self):
        k, base, active = self.calibration, self.calibrated_stream, self.stream
        if k is None or base.size != (k.image_width, k.image_height):
            raise ValueError("Missing or mismatched calibration")
        fx, fy, cx, cy = k.scaled_intrinsics(*base.size)
        if (not all(map(math.isfinite, (fx, fy, cx, cy, *k.dist_coeffs, self.yaw_deg,
                                       self.roll_deg, *self.offset_frd)))
                or min(fx, fy) <= 0 or len(k.dist_coeffs) not in (4, 5, 8, 12, 14)
                or not -90 < self.tilt_deg < 90 or len(self.offset_frd) != 3
                or not 0 <= cx < base.size[0] or not 0 <= cy < base.size[1]
                or any(active.crop[i] < base.crop[i] or
                       active.crop[i]+active.crop[i+2] > base.crop[i]+base.crop[i+2] for i in (0, 1))):
            raise ValueError("Invalid intrinsics, mount or uncalibrated sensor area")

    def _matrix(self):
        return np.asarray(self.calibration.camera_matrix, float), np.asarray(self.calibration.dist_coeffs, float)

    def contains(self, point, usable=1.):
        x, y, w, h = self.stream.active
        return (abs((point[0]-x)/w-.5) <= usable/2 and abs((point[1]-y)/h-.5) <= usable/2
                and point[0] < x+w and point[1] < y+h)

    def _origin(self, pose, box_height):
        n, e, d = body_to_world(self.offset_frd, pose.attitude)
        h = pose.height_agl-box_height-d
        if not 0 <= box_height < pose.height_agl or h <= 0:
            raise ValueError("Camera must be above the target plane")
        return pose.north+n, pose.east+e, h

    def _pixel(self, camera_vector):
        if camera_vector[2] <= 0:
            raise ValueError("Behind camera")
        k, d = self._matrix()
        zero = np.zeros(3)
        uv = cv2.projectPoints(np.asarray([camera_vector], float), zero, zero, k, d)[0].reshape(2)
        if not np.isfinite(uv).all():
            raise ValueError("Invalid distorted pixel")
        return self.calibrated_stream.map_point(self.stream, *map(float, uv))

    def pixel(self, target_ne, pose, box_height):
        """Project a world point on the box top, retaining off-frame coordinates."""
        n, e, h = self._origin(pose, box_height)
        body = world_to_body((target_ne[0]-n, target_ne[1]-e, h), pose.attitude)
        return self._pixel(body_to_camera(body, self.tilt_deg, self.yaw_deg, self.roll_deg))

    def intersect(self, point, pose, box_height, capture_s, max_skew_s=.1):
        if (not self.contains(point) or not 0 <= max_skew_s <= .5
                or not abs(capture_s-pose.time_s) <= max_skew_s):
            raise ValueError("Invalid pixel or unsynchronized pose")
        n, e, h = self._origin(pose, box_height)
        uv = self.stream.map_point(self.calibrated_stream, *point)
        k, d = self._matrix()
        x, y = cv2.undistortPoints(np.array([[uv]], float), k, d).reshape(2)
        vector = (float(x), float(y), 1.)
        if math.dist(self._pixel(vector), point) > .5:
            raise ValueError("Undistortion failed round trip")
        ray = camera_to_body(vector, self.tilt_deg, self.yaw_deg, self.roll_deg)
        dn, de, down = body_to_world(ray, pose.attitude)
        if not down > .05 * math.hypot(*ray):
            raise ValueError("Near or above horizon")
        scale = h / down
        return dict(north_m=n+scale*dn, east_m=e+scale*de,
                    height_above_top_m=h, slant_m=scale*math.hypot(*ray))


def top_projection(point, stream: Stream, calibration: CameraCalibration, calibrated_stream: Stream,
                   camera, *, height_agl, box_height, tilt_deg, yaw_offset_deg, attitude,
                   offset_frd, capture_s, pose_s, max_skew_s=0.1):
    """Compatibility wrapper for callers that require an exact mode match."""
    if stream != calibrated_stream or stream.content:
        raise ValueError("Calibration does not match capture")
    lens = Lens(calibration, calibrated_stream, stream, tilt_deg, yaw_offset_deg, offset_frd=offset_frd)
    return lens.intersect(point, Pose(pose_s, 0, 0, height_agl, attitude), box_height, capture_s, max_skew_s)


def short_edge(corners):
    if len(corners) != 4:
        return None
    return min(math.dist(corners[i-1], corners[i]) for i in range(4))
