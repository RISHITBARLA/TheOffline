"""Compare search visibility offline. No vehicle, camera, network or configuration writes."""

from __future__ import annotations

import argparse
import math
from collections import deque
from dataclasses import dataclass, replace

from core.config_loader import AppSettings, load_settings
from mission.qr_trial import HANDOFF_M, trial_settings
from navigation.boundary_manager import BoundaryDefinition, BoundaryManager
from navigation.coverage_map import CameraFootprint
from navigation.geo import GeoOrigin, LocalPointNE
from navigation.search_planner import SearchPlanner


@dataclass(frozen=True)
class SearchResult:
    method: str
    cells: int
    visible: int
    half_time: float | None
    ninety_time: float | None
    elapsed: float


def simulate(settings: AppSettings, radius: float, method: str, fps: float = 4.0) -> SearchResult:
    """Count cells visible in the required number of images in a sliding window."""
    if method not in ("fixed", "route", "sweep+route"):
        raise ValueError("Unknown search method.")
    nav, vis, control = settings.navigation, settings.vision, settings.control
    if not math.isfinite(radius) or not 0 < fps <= 60 or nav.boundary_margin_m is None:
        raise ValueError("Invalid trial inputs.")
    # Local synthetic circle. No field coordinates are required or saved.
    boundary = BoundaryManager(BoundaryDefinition(shape="circle", circle_center_gps=(0, 0),
                                                 circle_radius_m=radius), nav.boundary_margin_m, GeoOrigin(0, 0))
    planner = SearchPlanner(boundary, settings.camera, nav, settings.safety)
    points = planner.coverage_map.unvisited_centers()
    total = len(points)
    height = HANDOFF_M - vis.box_height_m
    footprint = CameraFootprint.project(settings.camera, height, nav.footprint_usable_ratio, vis.camera_pitch_deg)
    cam = settings.camera
    fx = cam.low_res_width / (2.0 * math.tan(math.radians(cam.hfov_deg / 2)))
    fy = cam.low_res_height / (2.0 * math.tan(math.radians(cam.vfov_deg / 2)))
    cp = math.cos(math.radians(vis.camera_pitch_deg))
    sp = math.sin(math.radians(vis.camera_pitch_deg))
    window = deque(maxlen=vis.confirmation_window)
    found: set[int] = set()
    half = ninety = None
    pos = LocalPointNE(0, 0)
    yaw = elapsed = 0.0
    dt = 1.0 / fps
    cap = math.radians(control.max_yaw_rate_deg_s)
    sweep = 2 * math.pi if method == "sweep+route" else 0.0
    while elapsed + 1e-8 < settings.mission.max_uav_phase_time_s:
        planner.update_position(pos, height, yaw, elapsed, camera_pitch_deg=vis.camera_pitch_deg)
        cy, sy = math.cos(yaw), math.sin(yaw)
        visible = {}
        for i, point in enumerate(points):
            if i in found:
                continue
            dn, de = point.north_m - pos.north_m, point.east_m - pos.east_m
            forward, right = dn * cy + de * sy, -dn * sy + de * cy
            if footprint.contains(forward, right):
                z = height * cp + forward * sp
                visible[i] = (fx * right / z, fy * (height * sp - forward * cp) / z)
        window.append(visible)
        # Match BoxConfirmationTracker against the latest pixel, including
        # all earlier frames in the window, not just consecutive pairs.
        for i, pixel in visible.items():
            hits = sum(i in frame and math.dist(pixel, frame[i]) <= vis.box_track_max_jump_px for frame in window)
            if hits >= vis.confirmation_frames:
                found.add(i)
        if half is None and len(found) >= .50 * total:
            half = elapsed
        if ninety is None and len(found) >= .90 * total:
            ninety = elapsed
        wp = planner.evaluate_status(pos, elapsed).next_waypoint
        if wp is None or len(found) == total:
            break
        if sweep > 1e-6:
            turn = min(sweep, cap * dt)
            yaw += turn
            sweep -= turn
        else:
            dn, de = wp.north_m - pos.north_m, wp.east_m - pos.east_m
            distance = math.hypot(dn, de)
            speed = min(nav.search_speed_mps, control.pos_kp * distance)
            fraction = min(1.0, speed * dt / max(1e-6, distance))
            pos = LocalPointNE(pos.north_m + fraction * dn, pos.east_m + fraction * de)
            if method != "fixed":
                error = math.remainder(math.atan2(de, dn) - yaw, 2 * math.pi)
                yaw += dt * max(-cap, min(cap, control.yaw_kp * error))
        elapsed += dt
    return SearchResult(method, total, len(found), half, ninety, min(elapsed, settings.mission.max_uav_phase_time_s))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--radius", type=float, nargs="+", default=[20.0, 30.0], help="Synthetic circle radii in metres")
    parser.add_argument("--fps", type=float, default=4.0, help="Assumed processed detections per second")
    parser.add_argument("--yaw-limit-deg-s", type=float, help="Override the yaw limit in this simulation only")
    args = parser.parse_args()
    settings = trial_settings(load_settings("config/settings.json"))
    if args.yaw_limit_deg_s is not None:
        if not 0 < args.yaw_limit_deg_s <= 90:
            parser.error("Yaw limit must be in (0, 90].")
        settings = replace(settings, control=replace(settings.control, max_yaw_rate_deg_s=args.yaw_limit_deg_s))
    print("Ideal flat field, level 7 m, center start facing north. Visibility only. No detector or flight dynamics.")
    print(f"Assuming {args.fps:g} processed images/s and {settings.control.max_yaw_rate_deg_s:g} deg/s maximum yaw.")
    print("radius_m,method,visible_cells,total_cells,visible_pct,t50_s,t90_s,end_s")
    for radius in args.radius:
        for method in ("fixed", "route", "sweep+route"):
            r = simulate(settings, radius, method, args.fps)
            print(f"{radius:g},{method},{r.visible},{r.cells},{100*r.visible/r.cells:.1f},"
                  f"{round(r.half_time, 2) if r.half_time is not None else '-'},"
                  f"{round(r.ninety_time, 2) if r.ninety_time is not None else '-'},{r.elapsed:.2f}")


if __name__ == "__main__":
    main()
