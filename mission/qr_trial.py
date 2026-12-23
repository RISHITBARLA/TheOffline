"""Opt-in QR trial profile and deterministic guidance for a stationary box."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from core.config_loader import AppSettings, ConfigError


HANDOFF_M = 7.0
TRIAL_YAW_LIMIT_DEG_S = 8.0
SCAN_LEVELS_M = (7.0, 5.0, 4.0, 3.5, 3.0)
MAX_IMAGE_AGE_S = 0.50
MAX_POSE_AGE_S = 0.50
MAX_LOCK_SHIFT_M = 1.0
HEADING_TOLERANCE_RAD = math.radians(4.0)
SETTLE_S = 0.4


def scan_floor(settings: AppSettings) -> float:
    return max(settings.safety.min_altitude_m or 0,
               settings.mission.qr_scan_altitude_m or SCAN_LEVELS_M[-1])


def grid_scan_levels(
    settings: AppSettings, height_m: float, *, box_range_m: float | None = None,
) -> list[float]:
    """Choose the first useful viewing height, keeping the configured scan floor."""
    floor = scan_floor(settings)
    top = min(height_m, settings.navigation.search_altitude_m or height_m,
              settings.safety.max_altitude_m or height_m, HANDOFF_M)
    if top < floor or settings.vision.box_height_m >= floor:
        return []
    levels = sorted(set((*SCAN_LEVELS_M, 2.5, *settings.vision.qr_step_down_altitudes_m)), reverse=True)
    steps = [top] + [h for h in levels if floor + 0.10 < h < top - 0.10] + ([floor] if top > floor + 0.10 else [])
    if box_range_m is None or not 0 < settings.vision.camera_pitch_deg < 90:
        return steps

    # A square on t   he horizontal box top is foreshortened along the camera's
    # vertical axis. At image centre its scale is fy*cos(pitch)^2 / height
    # in that direction and fx*cos(pitch) / height across the image.
    cam, vision = settings.camera, settings.vision
    width, height = ((cam.fast_main_width, cam.fast_main_height) if cam.backend == "fast"
                     else (cam.still_width, cam.still_height))
    fx = width / (2 * math.tan(math.radians(cam.hfov_deg / 2)))
    fy = height / (2 * math.tan(math.radians(cam.vfov_deg / 2)))
    pitch = math.radians(vision.camera_pitch_deg)
    cos_p = math.cos(pitch)
    resolution_height = (min(fx * cos_p, fy * cos_p**2) * vision.qr_size_m
                         / (vision.qr_default_modules * vision.qr_min_pixels_per_module))
    # If already near the optical axis, select a closer viewing point rather
    # than spending a burst at the detection pose. Never reverse to reach it.
    travel = min(0.25, settings.mission.align_tolerance_m)
    range_height = max(0.0, box_range_m - travel) / math.tan(pitch)
    first = vision.box_height_m + min(resolution_height, range_height)
    return [h for h in steps if h <= first] or [steps[-1]]


def trial_settings(settings: AppSettings) -> AppSettings:
    """Build a process-local profile without reducing any configured minimum."""
    mission, vision, safety = settings.mission, settings.vision, settings.safety
    floor = max(SCAN_LEVELS_M[-1], scan_floor(settings))
    if not 0 < vision.camera_pitch_deg < 90 - settings.camera.vfov_deg / 2 or vision.camera_yaw_offset_deg != 0:
        raise ConfigError("The QR trial assumes a forward, body-aligned camera.")
    if floor >= HANDOFF_M or vision.box_height_m >= floor:
        raise ConfigError("Check the QR trial height limits and box height.")
    if vision.qr_burst_frames < max(2, vision.qr_burst_min_votes):
        raise ConfigError("QR trial needs enough separate frames for consensus.")
    levels = tuple(h for h in SCAN_LEVELS_M if h > floor) + (floor,)
    return replace(
        settings, inspection=None,
        safety=replace(safety, min_altitude_m=floor) if safety.min_altitude_m is not None else safety,
        control=replace(settings.control, max_yaw_rate_deg_s=min(
            TRIAL_YAW_LIMIT_DEG_S, settings.control.max_yaw_rate_deg_s)),
        navigation=replace(settings.navigation, search_altitude_m=HANDOFF_M),
        vision=replace(vision, qr_step_down_altitudes_m=levels,
                       qr_burst_min_votes=max(2, vision.qr_burst_min_votes)),
        mission=replace(mission, qr_trial=True, qr_scan_altitude_m=floor),
    )


@dataclass(frozen=True)
class Guidance:
    phase: str
    forward_mps: float = 0.0
    down_mps: float = 0.0
    yaw_rate_rad_s: float = 0.0


def guide(
    settings: AppSettings, height_m: float, scan_height_m: float,
    range_m: float, bearing_error_rad: float, aligned_s: float,
) -> Guidance:
    """Body velocities, positive down. The caller checks pose, visibility and fence."""
    mission, vision, control = settings.mission, settings.vision, settings.control
    floor = scan_floor(settings)
    if (not all(map(math.isfinite, (
            height_m, scan_height_m, range_m, bearing_error_rad, aligned_s)))
            or height_m < floor or not floor <= scan_height_m <= HANDOFF_M or range_m <= 0):
        return Guidance("stop")
    yaw_limit = math.radians(min(control.max_yaw_rate_deg_s, TRIAL_YAW_LIMIT_DEG_S))
    yaw = max(-yaw_limit, min(yaw_limit, control.yaw_kp * bearing_error_rad))
    if abs(bearing_error_rad) > HEADING_TOLERANCE_RAD or aligned_s < SETTLE_S:
        return Guidance("turn", yaw_rate_rad_s=yaw)

    # For the level camera, distance to the optical axis on the box top is
    # (height - box height) * tan(mount). Stay near that axis during descent.
    slope = math.tan(math.radians(vision.camera_pitch_deg))
    range_error = range_m - (height_m - vision.box_height_m) * slope
    height_error = height_m - scan_height_m
    tolerance = min(0.25, mission.align_tolerance_m)
    if range_error > tolerance:
        speed = min(mission.align_max_speed_mps, mission.align_kp * range_error)
        return Guidance("close", speed, 0.0, yaw)
    if height_error <= 0.10:
        return Guidance("scan")
    # For a near box, spread the remaining travel over the descent. A large
    # negative centre error used to cancel forward motion until almost level.
    down = min(0.35, control.alt_kp * height_error, mission.align_max_speed_mps / slope)
    travel = max(0.0, range_m - (scan_height_m - vision.box_height_m) * slope)
    if range_error < 0:
        forward = down * travel / height_error
    else:
        forward = down * slope + mission.align_kp * range_error
    forward = min(mission.align_max_speed_mps, forward)
    return Guidance("descend", forward, down, yaw)
