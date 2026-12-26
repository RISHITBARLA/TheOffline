"""Local NE inspection geometry. No state transitions or flight commands."""
from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import median

from navigation.asgs_grid import project_ground_point_to_camera
from navigation.boundary_manager import point_to_segment_distance_m
from navigation.geo import LocalPointNE, distance_ne_m
from vision.qr_geometry import Stream


def bearing(a, b):
    return math.atan2(b.east_m - a.east_m, b.north_m - a.north_m)


def circle(center, radius, angle):
    return LocalPointNE(center.north_m + radius * math.cos(angle),
                        center.east_m + radius * math.sin(angle))


def safe_leg(fence, a, b, center, clearance):
    return (point_to_segment_distance_m(center.north_m, center.east_m, a.north_m, a.east_m,
                                        b.north_m, b.east_m) >= clearance
            and fence.is_segment_safe(a, b))


class InspectionGeometryError(ValueError):
    """Raised when an inspection orbit cannot fit inside the confirmed inner geofence."""

    def __init__(self, inner_clearance_m: float, required_clearance_m: float, message: str | None = None) -> None:
        self.inner_clearance_m = float(inner_clearance_m)
        self.required_clearance_m = float(required_clearance_m)
        super().__init__(
            message
            or f"Inspection circle does not fit inside geofence (inner={self.inner_clearance_m:.2f}m < required={self.required_clearance_m:.2f}m)"
        )


def approach(settings, fence, here, center):
    cfg = settings.inspection
    # Signed distance to the closest inset edge bounds the entire disk,
    # including between sampled waypoints on concave boundaries.
    required_clearance_m = cfg.orbit_radius_m + cfg.orbit_deviation_m
    inner_clearance_m = fence.signed_margin_distance_m(center.north_m, center.east_m)
    if inner_clearance_m < required_clearance_m:
        raise InspectionGeometryError(inner_clearance_m, required_clearance_m)
    # A level, fixed mount must see the box top below the horizon at
    # orbit entry. Widen the first standoff to the nearest usable ray.
    bottom = lower_ray(settings)
    height = cfg.orbit_altitude_m - settings.vision.box_height_m
    if bottom <= 0 or math.atan2(height, cfg.orbit_radius_m) > bottom:
        raise ValueError("Orbit below camera field of view")
    near = height / math.tan(bottom)
    goal = circle(center, max(cfg.standoff_m, near), bearing(center, here))
    if not safe_leg(fence, here, goal, center, cfg.clearance(settings.vision)):
        raise ValueError("Unsafe target approach")
    return goal


@dataclass
class Orbit:
    center: LocalPointNE
    previous: LocalPointNE
    sample_time: float
    started: float
    radians: float = 0.0

    def update(self, here, timestamp, settings):
        cfg = settings.inspection
        if abs(distance_ne_m(here, self.center) - cfg.orbit_radius_m) > cfg.orbit_deviation_m:
            raise ValueError("Orbit radial deviation")
        if timestamp == self.sample_time:
            return
        dt = timestamp - self.sample_time
        delta = math.remainder(bearing(self.center, here) - bearing(self.center, self.previous), math.tau)
        if (dt <= 0 or dt > settings.safety.telemetry_stale_timeout_s or abs(delta) >= math.pi / 2
                or distance_ne_m(here, self.previous) > settings.safety.max_horizontal_speed_mps * dt
                + cfg.position_allowance_m):
            raise ValueError("Discontinuous orbit position")
        # Signed, never absolute or clipped. Backtracking must be repaid.
        self.radians += delta
        self.previous, self.sample_time = here, timestamp

    def complete(self, lap, cfg):
        return self.radians >= lap * math.tau - math.radians(cfg.orbit_tolerance_deg)

    def velocity(self, here, cfg, kp):
        # Tangent of the parametric circle plus proportional cross-track feedback.
        phi = bearing(self.center, here)
        reference = circle(self.center, cfg.orbit_radius_m, phi)
        remaining = max(0, cfg.orbit_count * math.tau - self.radians) * cfg.orbit_radius_m
        speed = min(cfg.orbit_speed_mps, kp * remaining)
        vn = -speed * math.sin(phi) + kp * (reference.north_m - here.north_m)
        ve = speed * math.cos(phi) + kp * (reference.east_m - here.east_m)
        scale = max(1., math.hypot(vn, ve) / cfg.orbit_speed_mps)
        return vn / scale, ve / scale, speed / cfg.orbit_radius_m


def refine(lock, samples, cfg):
    """Median gate then mean and RMS spatial scatter, in metres."""
    valid = [p for p in samples if distance_ne_m(lock, p) <= cfg.position_allowance_m]
    if not valid:
        raise ValueError("No associated center observations")
    mid = LocalPointNE(median(p.north_m for p in valid), median(p.east_m for p in valid))
    inliers = [p for p in valid if distance_ne_m(mid, p) <= 2 * cfg.max_center_scatter_m]
    n = len(inliers)
    if n < 3:
        raise ValueError("Insufficient center observations")
    mean = LocalPointNE(sum(p.north_m for p in inliers)/n, sum(p.east_m for p in inliers)/n)
    scatter = math.sqrt(sum(distance_ne_m(p, mean)**2 for p in inliers)/n)
    if scatter > cfg.max_center_scatter_m:
        raise ValueError("Uncertain box center")
    return mean, scatter, n


@dataclass(frozen=True)
class View:
    position: LocalPointNE
    altitude: float
    yaw: float
    depression_deg: float
    incidence_deg: float
    slant_m: float
    pixels: float
    roi: tuple[int, int, int, int]
    edge: float


def project(settings, box, here, altitude, attitude=None, calibration=None):
    """Project the physical QR square. Plan at level hover and recheck with measured attitude."""
    cam, v, cfg = settings.camera, settings.vision, settings.inspection
    face = math.radians(cfg.face_bearing_deg)
    top = cfg.qr_surface == "top"
    q = box if top else circle(box, v.box_length_m / 2, face)
    dh = distance_ne_m(here, q)
    dz = altitude - (v.box_height_m if top else v.box_height_m / 2)
    if not dh > 0 or not dz > 0:
        return None
    theta = math.atan2(dz, dh)
    incidence = (math.pi / 2 - theta if top else
                 math.acos(math.cos(theta) * math.cos(bearing(q, here) - face)))
    if math.degrees(incidence) > cfg.max_incidence_deg:
        return None
    yaw = bearing(here, q) - math.radians(v.camera_yaw_offset_deg)
    w, h = cam.fast_main_width, cam.fast_main_height
    fx, fy, cx, cy = (calibration.scaled_intrinsics(w, h) if calibration else
                      (w / (2 * math.tan(math.radians(cam.hfov_deg / 2))),
                       h / (2 * math.tan(math.radians(cam.vfov_deg / 2))), w/2, h/2))
    half = v.qr_size_m / 2
    corners = []
    for i, j in ((-1,-1), (1,-1), (1,1), (-1,1)):
        # One axis spans the face, the other runs along the top or vertically.
        p = circle(q, half * i, face + math.pi / 2)
        if top:
            p = circle(p, half * j, face)
        hit = project_ground_point_to_camera(
            p.north_m - here.north_m, p.east_m - here.east_m, dz if top else dz - half*j,
            roll_rad=attitude.roll_rad if attitude else 0., pitch_rad=attitude.pitch_rad if attitude else 0.,
            yaw_rad=attitude.yaw_rad if attitude else yaw, camera_pitch_deg=v.camera_pitch_deg,
            camera_yaw_offset_deg=v.camera_yaw_offset_deg, fx=fx, fy=fy, cx=cx, cy=cy)
        if not hit or not all(map(math.isfinite, hit)):
            return None
        corners.append(hit[:2])
    xs, ys = zip(*corners)
    edge = min(min(xs)/w, 1-max(xs)/w, min(ys)/h, 1-max(ys)/h)
    # Minimum perpendicular width, even if the square is rotated in its plane.
    widths = []
    for k, (x, y) in enumerate(corners):
        dx, dy = corners[k-1][0]-x, corners[k-1][1]-y
        widths.append(min(abs(dx*(b-y) - dy*(a-x)) for a,b in
                          (corners[(k+1)%4], corners[(k+2)%4])) / max(1e-9, math.hypot(dx,dy)))
    pixels = min(widths)
    if edge < cfg.edge_margin_ratio or pixels < cfg.min_projected_px:
        return None
    stream = Stream((w,h), (0,0,1,1))
    low = Stream((cam.low_res_width,cam.low_res_height), stream.crop)
    roi = stream.map_box(low, (min(xs), min(ys), max(xs)-min(xs), max(ys)-min(ys)), pad=.5)
    if not roi:
        return None
    return View(here, altitude, yaw, math.degrees(theta), math.degrees(incidence),
                math.hypot(dh,dz), pixels, roi, edge)


def lower_ray(settings):
    cam, v, cfg = settings.camera, settings.vision, settings.inspection
    half = math.atan((1 - 2*cfg.edge_margin_ratio) * math.tan(math.radians(cam.vfov_deg / 2)))
    return min(math.pi/2, math.radians(90 - v.camera_pitch_deg) + half)


def viewpoints(settings, fence, box, here, calibration=None):
    """Bounded candidate lattice around the optical axis or nearest visible ground ray."""
    cfg, v = settings.inspection, settings.vision
    floor = max(settings.safety.min_altitude_m, settings.mission.qr_scan_altitude_m or 0) + cfg.arrival_m
    ceiling = min(settings.safety.max_altitude_m - cfg.arrival_m, max(cfg.orbit_altitude_m, floor) + cfg.qr_altitude_step_m)
    top = cfg.qr_surface == "top"
    ref = bearing(box, here) if top else math.radians(cfg.face_bearing_deg)
    bottom = lower_ray(settings)
    if bottom <= 0:
        return []
    views = []
    clearance = cfg.clearance(v)
    for i in range(12):
        alt = floor + i * cfg.qr_altitude_step_m
        if alt > ceiling:
            break
        height = alt - (v.box_height_m if top else (v.box_height_m - v.qr_size_m)/2)
        offset = v.qr_size_m / math.sqrt(2) if top else v.box_length_m/2
        near = max(clearance + cfg.arrival_m, height / math.tan(bottom) + offset)
        for j in range(8):
            radius = near + j * cfg.qr_range_step_m
            for k in (0, 1, -1, 2, -2):
                goal = circle(box, radius, ref + k * math.radians(cfg.qr_azimuth_step_deg))
                view = project(settings, box, goal, alt, calibration=calibration)
                if view and safe_leg(fence, here, goal, box, clearance):
                    views.append(view)
    # Trade a few pixels for tolerance to pitch jitter near the image edge.
    return sorted(views, key=lambda p: p.pixels * min(1., p.edge / (2*cfg.edge_margin_ratio))
                  / (1 + distance_ne_m(here, p.position) / cfg.orbit_radius_m), reverse=True)
