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


def trial_settings(settings: AppSettings) -> AppSettings:
    """Build a process-local profile without reducing any configured minimum."""
    mission, vision, safety = settings.mission, settings.vision, settings.safety
    floor = max(SCAN_LEVELS_M[-1], safety.min_altitude_m or 0, mission.qr_scan_altitude_m or 0)
    if not 0 < vision.camera_pitch_deg < 90 - settings.camera.vfov_deg / 2 or vision.camera_yaw_offset_deg != 0:
        raise ConfigError("The QR trial assumes a forward, body-aligned camera.")
    if floor >= HANDOFF_M or vision.box_height_m >= floor:
        raise ConfigError("Check the QR trial height limits and box height.")
    if vision.qr_burst_frames < max(2, vision.qr_burst_min_votes):
        raise ConfigError("QR trial needs enough separate frames for consensus.")
    levels = tuple(h for h in SCAN_LEVELS_M if h > floor) + (floor,)
    return replace(
        settings,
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
    floor = mission.qr_scan_altitude_m
    if (floor is None or not all(map(math.isfinite, (
            height_m, scan_height_m, range_m, bearing_error_rad, aligned_s)))
            or height_m < floor or not floor <= scan_height_m <= HANDOFF_M or range_m <= 0):
        return Guidance("stop")
    yaw_limit = math.radians(control.max_yaw_rate_deg_s)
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
    # A box already nearer than the optical axis needs less forward travel.
    # Never reverse toward an unseen area or drive past the box.
    down = min(0.35, control.alt_kp * height_error, mission.align_max_speed_mps / slope)
    forward = min(mission.align_max_speed_mps, max(0.0, down * slope + mission.align_kp * range_error))
    return Guidance("descend", forward, down, yaw)
