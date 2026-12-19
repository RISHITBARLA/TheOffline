"""Adaptive Stabilized Grid Search (ASGS) planner and quality-aware view controller.

Implements Sections 4, 9, 13, 16, and 18 of ASGS:
- Sparse shared-corridor spine generation: evaluates Front + Left + Right neighbouring
  virtual grids from a shared corridor instead of physically flying every lane.
- Decoupled travel velocity vs camera viewing heading (supported natively by
  ``MovementController.fly_toward_ne(..., target_yaw_rad=...)``).
- Quality-aware stabilized sector scanning:
    * Smooth yaw transitions capped to ``asgs_max_yaw_rate_deg_s``
    * Brief stabilized capture windows (``asgs_stabilize_dwell_s``) so motion blur and
      rolling-shutter skew remain low while visible grids accumulate valid observations
    * Skips left/right yaw rotations whenever those neighbouring grids are already GREEN
    * Automatically prunes upcoming corridor segments whose target grids are already GREEN
- Shared multi-grid gap viewpoint planner for remaining GREY / YELLOW cells (including
  concave L/U pockets and cells near the inward safety margin), routing strictly via
  ``BoundaryManager.safe_route``.
- Mission time & safe-return reserve tracking (target ~180 s competition budget) without
  ever increasing configured flight speed or bypassing obstacle/geofence protections.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

from core.config_loader import CameraConfig, NavigationConfig, SafetyConfig, VisionConfig
from navigation.asgs_grid import (
    ASGSGridConfig,
    ASGSGridManager,
    ExclusionZone,
    GridCellStatus,
    effective_detection_footprint_m,
    project_ground_point_to_camera,
)
from navigation.boundary_manager import BoundaryManager
from navigation.geo import LocalPointNE, distance_ne_m
from vision.box_detection import CameraCalibration
from vision.frame_quality import FrameQualityReport


@dataclass(frozen=True)
class ASGSGuidanceCommand:
    """Per-tick decoupled travel target, viewing heading, and speed moderation for ASGS."""

    target_north_m: float
    target_east_m: float
    target_alt_m: float
    cruise_speed_mps: float
    target_yaw_rad: float
    active_sector: str  # "front" | "left" | "right" | "viewpoint"
    stabilizing: bool
    note: str


@dataclass(frozen=True)
class ASGSTimeEstimate:
    """Mission time-budget evaluation (target ~180 s with safe return reserve)."""

    elapsed_s: float
    budget_s: float
    estimated_remaining_search_s: float
    return_reserve_s: float
    qr_verify_reserve_s: float
    estimated_total_s: float
    can_complete_within_budget: bool
    must_return_now: bool


def _wrap_pi(angle_rad: float) -> float:
    return math.remainder(angle_rad, math.tau)


class ASGSPlanner:
    """Adaptive Stabilized Grid Search engine backed by ``ASGSGridManager``."""

    def __init__(
        self,
        boundary: BoundaryManager,
        camera_cfg: CameraConfig,
        vision_cfg: VisionConfig,
        nav_cfg: NavigationConfig,
        safety_cfg: SafetyConfig,
        *,
        calibration: CameraCalibration | None = None,
        start_pos: LocalPointNE | None = None,
        exclusion_zones: Sequence[ExclusionZone] = (),
        obstacles: Sequence[tuple[float, float, float]] = (),
    ) -> None:
        self._boundary = boundary
        self._camera_cfg = camera_cfg
        self._vision_cfg = vision_cfg
        self._nav_cfg = nav_cfg
        self._safety_cfg = safety_cfg
        self._calib = calibration
        self._exclusions = tuple(exclusion_zones)
        self._obstacles = tuple(obstacles)

        self._altitude_m = float(nav_cfg.search_altitude_m or 5.5)
        self._cruise_speed_mps = float(nav_cfg.search_speed_mps or 2.0)
        self._side_look_rad = math.radians(min(34.0, max(20.0, 0.58 * camera_cfg.hfov_deg)))
        self._stabilize_dwell_s = float(getattr(nav_cfg, "asgs_stabilize_dwell_s", 0.35))
        self._max_scan_yaw_rate_rad_s = math.radians(
            float(getattr(nav_cfg, "asgs_max_yaw_rate_deg_s", 18.0))
        )
        self._camera_yaw_offset_rad = math.radians(vision_cfg.camera_yaw_offset_deg) + (
            math.pi if vision_cfg.camera_pitch_deg < 0 else 0.0
        )

        self.grid = ASGSGridManager(
            boundary,
            camera_cfg,
            vision_cfg,
            nav_cfg,
            calibration=calibration,
            launch_position_ne=start_pos,
            exclusion_zones=self._exclusions,
            obstacles=self._obstacles,
        )

        near_m, far_m, near_w_m, _ = effective_detection_footprint_m(
            camera_cfg,
            vision_cfg,
            nav_cfg,
            self._altitude_m,
            min_box_pixels=self.grid.config.min_box_pixels,
            frame_width=camera_cfg.low_res_width,
            frame_height=camera_cfg.low_res_height,
        )
        self._near_m = near_m
        self._far_m = far_m
        self._focus_m = 0.5 * (near_m + far_m)
        # Multi-grid corridor reach: front swath + left/right stabilized side-look lateral reach
        side_reach_m = self._focus_m * math.sin(self._side_look_rad) + 0.45 * near_w_m
        self._corridor_reach_m = max(near_w_m * 0.75, side_reach_m)
        # Sparse corridor spacing (~1.85-2.1x wider than single-lane lawnmower while retaining overlap)
        raw_corridor_spacing = 2.0 * self._corridor_reach_m * (1.0 - 0.5 * nav_cfg.strip_overlap_ratio)
        self._corridor_spacing_m = max(near_w_m, min(raw_corridor_spacing, 2.35 * near_w_m))

        self._spine_points: list[LocalPointNE] = []
        self._spine_is_connector: list[bool] = []
        self._wp_idx: int = 0
        self._revisit_passes_done: int = 0
        self._max_revisit_viewpoints: int = max(4, nav_cfg.max_revisit_passes * 10)
        self._active_viewpoint: tuple[LocalPointNE, float, str] | None = None  # (pose, target_yaw, cell_id)
        self._viewpoint_route: list[LocalPointNE] = []
        self._viewpoint_arrived_mono: float | None = None

        # Sector stabilization state along spine corridors
        self._active_sector: str = "front"
        self._sector_aligned_since: float | None = None
        self._last_sector_switch_mono: float = -math.inf
        self._last_side_visited: str = "right"
        self._last_quality: FrameQualityReport | None = None

        self._build_sparse_corridors(start_pos)

    @property
    def corridor_spacing_m(self) -> float:
        return self._corridor_spacing_m

    @property
    def corridor_reach_m(self) -> float:
        return self._corridor_reach_m

    @property
    def spine_waypoints(self) -> list[tuple[LocalPointNE, bool]]:
        return list(zip(self._spine_points, self._spine_is_connector))

    @property
    def current_index(self) -> int:
        return self._wp_idx

    @property
    def revisit_passes_done(self) -> int:
        return self._revisit_passes_done

    def _is_point_obstacle_free(self, n: float, e: float, clearance_m: float = 0.75) -> bool:
        if any(z.contains(n, e, clearance_m=clearance_m) for z in self._exclusions):
            return False
        if any(math.hypot(n - on, e - oe) <= (orad + clearance_m) for on, oe, orad in self._obstacles):
            return False
        return True

    def _is_pose_safe(self, n: float, e: float) -> bool:
        return self._boundary.is_inside_safe(n, e) and self._is_point_obstacle_free(n, e)

    def _build_sparse_corridors(self, start_pos: LocalPointNE | None) -> None:
        """Generate sparse shared-observation spine corridors across the safe geofence."""
        from navigation.search_planner import generate_lawnmower_waypoints

        angle_rad = (
            math.radians(self._nav_cfg.strip_angle_deg)
            if self._nav_cfg.strip_angle_deg is not None
            else self.grid.analysis.orientation_rad
        )
        wps = generate_lawnmower_waypoints(
            boundary=self._boundary,
            altitude_m=self._altitude_m,
            strip_spacing_m=self._corridor_spacing_m,
            angle_rad=angle_rad,
            start_pos=start_pos,
        )
        if not wps:
            anchor = self._boundary.safe_anchor
            self._spine_points = [anchor]
            self._spine_is_connector = [False]
            return

        pts: list[LocalPointNE] = []
        conns: list[bool] = []
        for wp in wps:
            target = wp.as_point()
            if not self._is_point_obstacle_free(target.north_m, target.east_m):
                continue
            if not pts or distance_ne_m(pts[-1], target) > 0.05:
                pts.append(target)
                conns.append(wp.connector)

        self._spine_points = pts if pts else [self._boundary.safe_anchor]
        self._spine_is_connector = conns if pts else [False]
        self._wp_idx = 0

    def rebuild_from_entry(self, start_pos: LocalPointNE) -> None:
        """Re-anchor sparse ASGS corridors from the drone's actual handoff position."""
        if self._wp_idx == 0 and self._revisit_passes_done == 0:
            self._build_sparse_corridors(start_pos)

    def record_observation(
        self,
        *,
        drone_north_m: float,
        drone_east_m: float,
        altitude_m: float,
        roll_rad: float,
        pitch_rad: float,
        yaw_rad: float,
        timestamp_mono: float,
        quality: FrameQualityReport,
        frame_width: int = 640,
        frame_height: int = 480,
        current_pos: LocalPointNE | None = None,
    ) -> None:
        """Feed one quality-assessed frame into ``ASGSGridManager`` for simultaneous multi-grid update."""
        self._last_quality = quality
        travel_yaw = self._current_course_rad(
            current_pos or LocalPointNE(drone_north_m, drone_east_m), yaw_rad
        )
        self.grid.observe_frame(
            drone_north_m=drone_north_m,
            drone_east_m=drone_east_m,
            altitude_m=altitude_m,
            roll_rad=roll_rad,
            pitch_rad=pitch_rad,
            yaw_rad=yaw_rad,
            timestamp_mono=timestamp_mono,
            quality=quality,
            frame_width=frame_width,
            frame_height=frame_height,
            travel_heading_rad=travel_yaw,
        )

    def _current_course_rad(self, current_pos: LocalPointNE, fallback_yaw_rad: float) -> float:
        if self._wp_idx < len(self._spine_points):
            tgt = self._spine_points[self._wp_idx]
            dn = tgt.north_m - current_pos.north_m
            de = tgt.east_m - current_pos.east_m
            if math.hypot(dn, de) > 0.35:
                return math.atan2(de, dn)
            if self._wp_idx + 1 < len(self._spine_points):
                nxt = self._spine_points[self._wp_idx + 1]
                dn2 = nxt.north_m - current_pos.north_m
                de2 = nxt.east_m - current_pos.east_m
                if math.hypot(dn2, de2) > 0.35:
                    return math.atan2(de2, dn2)
        return fallback_yaw_rad

    def _segment_has_pending_work(self, p_from: LocalPointNE, p_to: LocalPointNE) -> bool:
        """Return False if every virtual cell within multi-grid viewing reach of p_from->p_to is already GREEN."""
        pending = self.grid.pending_cells(include_yellow=True)
        if not pending:
            return False
        reach = self._far_m + self.grid.cell_size_m
        dn = p_to.north_m - p_from.north_m
        de = p_to.east_m - p_from.east_m
        len_sq = dn * dn + de * de
        for cell in pending:
            if len_sq <= 1e-6:
                d = distance_ne_m(p_from, cell.center_ne)
            else:
                t = max(0.0, min(1.0, ((cell.center_ne.north_m - p_from.north_m) * dn + (cell.center_ne.east_m - p_from.east_m) * de) / len_sq))
                proj = LocalPointNE(p_from.north_m + t * dn, p_from.east_m + t * de)
                d = distance_ne_m(proj, cell.center_ne)
            if d <= reach:
                return True
        return False

    def _advance_waypoints(self, current_pos: LocalPointNE) -> None:
        accept_r = self._nav_cfg.waypoint_acceptance_radius_m
        while self._wp_idx < len(self._spine_points):
            tgt = self._spine_points[self._wp_idx]
            is_conn = self._spine_is_connector[self._wp_idx]
            tol = min(accept_r, 0.5) if is_conn else accept_r
            if distance_ne_m(current_pos, tgt) <= tol:
                self._wp_idx += 1
                continue
            # Prune non-connector spine checkpoint if all cells in its multi-grid reach are already GREEN!
            if not is_conn and self._wp_idx > 0 and not self._segment_has_pending_work(current_pos, tgt):
                if self._wp_idx + 1 >= len(self._spine_points) or self._boundary.is_segment_safe(
                    current_pos, self._spine_points[self._wp_idx + 1]
                ):
                    self._wp_idx += 1
                    continue
            break

    def _choose_stabilized_sector(
        self,
        current_pos: LocalPointNE,
        course_rad: float,
        current_yaw_rad: float,
        now_mono: float,
    ) -> tuple[str, float, bool]:
        """Quality-aware front/left/right sector scheduler avoiding unnecessary yaw oscillation."""
        max_r = self._far_m + 1.25 * self.grid.cell_size_m
        counts = self.grid.sector_needs_observation(current_pos, course_rad, max_range_m=max_r)

        needed: list[str] = []
        if counts["front"] > 0:
            needed.append("front")
        if counts["left"] > 0:
            needed.append("left")
        if counts["right"] > 0:
            needed.append("right")

        # If all neighbouring grids within range are already GREEN, hold steady Front with zero rotation!
        if not needed or needed == ["front"]:
            self._active_sector = "front"
            target_yaw = _wrap_pi(course_rad - self._camera_yaw_offset_rad)
            aligned = abs(_wrap_pi(target_yaw - current_yaw_rad)) <= math.radians(7.0)
            return ("front", target_yaw, not aligned)

        # Extend dwell slightly when recent frame had motion blur / rolling shutter
        dwell_req = self._stabilize_dwell_s
        if self._last_quality is not None and self._last_quality.needs_reobservation:
            dwell_req += 0.18

        sector_yaw_map = {
            "front": _wrap_pi(course_rad - self._camera_yaw_offset_rad),
            "left": _wrap_pi(course_rad - self._camera_yaw_offset_rad - self._side_look_rad),
            "right": _wrap_pi(course_rad - self._camera_yaw_offset_rad + self._side_look_rad),
        }

        if self._active_sector not in needed:
            # Pick next needed sector minimizing redundant turn reversals
            if "front" in needed and self._active_sector in {"left", "right"}:
                self._active_sector = "front"
            elif "left" in needed and "right" in needed:
                self._active_sector = "left" if self._last_side_visited == "right" else "right"
            else:
                self._active_sector = needed[0]
            self._sector_aligned_since = None
            self._last_sector_switch_mono = now_mono

        target_yaw = sector_yaw_map[self._active_sector]
        yaw_err = abs(_wrap_pi(target_yaw - current_yaw_rad))
        if yaw_err <= math.radians(7.0):
            if self._sector_aligned_since is None:
                self._sector_aligned_since = now_mono
            held_s = now_mono - self._sector_aligned_since
            if held_s >= dwell_req and len(needed) > 1:
                if self._active_sector in {"left", "right"}:
                    self._last_side_visited = self._active_sector
                # Advance cleanly to next needed sector
                idx_next = (needed.index(self._active_sector) + 1) % len(needed)
                self._active_sector = needed[idx_next]
                self._sector_aligned_since = None
                self._last_sector_switch_mono = now_mono
                target_yaw = sector_yaw_map[self._active_sector]
                return (self._active_sector, target_yaw, True)
            return (self._active_sector, target_yaw, False)

        self._sector_aligned_since = None
        return (self._active_sector, target_yaw, True)

    def _count_cells_visible_from_pose(
        self,
        pose: LocalPointNE,
        view_yaw_rad: float,
        pending: Sequence[ Any ],
    ) -> int:
        h_plane = max(0.5, self._altitude_m - self._vision_cfg.box_height_m)
        w, h = self._camera_cfg.low_res_width, self._camera_cfg.low_res_height
        fx, fy, cx, cy = self.grid._intrinsics(w, h)
        f_avg = 0.5 * (fx + fy)
        min_box_m = min(self._vision_cfg.box_length_m, self._vision_cfg.box_width_m)
        inset_x = 0.16 * w
        inset_y = 0.16 * h
        hits = 0
        for cell in pending:
            proj = project_ground_point_to_camera(
                cell.center_ne.north_m - pose.north_m,
                cell.center_ne.east_m - pose.east_m,
                h_plane,
                roll_rad=0.0,
                pitch_rad=0.0,
                yaw_rad=view_yaw_rad,
                camera_pitch_deg=self._vision_cfg.camera_pitch_deg,
                camera_yaw_offset_deg=self._vision_cfg.camera_yaw_offset_deg,
                fx=fx,
                fy=fy,
                cx=cx,
                cy=cy,
            )
            if proj is None:
                continue
            px, py, slant_m, _, _ = proj
            if not (inset_x <= px <= w - inset_x and inset_y <= py <= h - inset_y):
                continue
            if (min_box_m * f_avg) / max(0.2, slant_m) >= self.grid.config.min_box_pixels:
                hits += 1
        return hits

    def _select_shared_gap_viewpoint(
        self,
        current_pos: LocalPointNE,
    ) -> tuple[LocalPointNE, float, str] | None:
        """Select a safe pose observing the maximum cluster of remaining GREY/YELLOW cells."""
        pending = self.grid.pending_cells(include_yellow=True)
        if not pending or self._revisit_passes_done >= self._max_revisit_viewpoints:
            return None

        # Sort candidate anchor cells by proximity to current drone position
        pending_sorted = sorted(pending, key=lambda c: distance_ne_m(current_pos, c.center_ne))
        standoff_candidates = (
            self._focus_m,
            max(0.5, 0.72 * self._focus_m),
            min(self._far_m - 0.5, 1.22 * self._focus_m),
            max(0.0, self._near_m + 0.55),
        )

        best_choice: tuple[LocalPointNE, float, str] | None = None
        best_score = -1e9

        for target_cell in pending_sorted[:6]:
            cn, ce = target_cell.center_ne.north_m, target_cell.center_ne.east_m
            direct_ang = math.atan2(ce - current_pos.east_m, cn - current_pos.north_m)
            bearings = [direct_ang] + [math.tau * k / 12.0 for k in range(12)]
            found_for_cell = False
            for brg in bearings:
                for dist_d in standoff_candidates:
                    pn = cn - dist_d * math.cos(brg)
                    pe = ce - dist_d * math.sin(brg)
                    if not self._is_pose_safe(pn, pe):
                        continue
                    pose = LocalPointNE(pn, pe)
                    route = self._boundary.safe_route(current_pos, pose)
                    if not route:
                        continue
                    view_yaw = _wrap_pi(brg - self._camera_yaw_offset_rad)
                    multi_hits = self._count_cells_visible_from_pose(pose, view_yaw, pending_sorted[:24])
                    if multi_hits <= 0:
                        continue
                    found_for_cell = True
                    travel_m = distance_ne_m(current_pos, route[0]) + sum(
                        distance_ne_m(a, b) for a, b in zip(route, route[1:])
                    )
                    # Reward covering multiple GREY/YELLOW neighbours from a single pose while minimizing travel
                    score = 6.0 * multi_hits - 0.45 * travel_m
                    if score > best_score:
                        best_score = score
                        best_choice = (pose, view_yaw, target_cell.cell_id)
            if not found_for_cell and target_cell == pending_sorted[0]:
                # Truly unobservable geometry corner given safety inset & camera standoff
                self.grid.mark_unobservable(target_cell.cell_id)

        if best_choice is not None:
            self._revisit_passes_done += 1
        return best_choice

    def compute_guidance(
        self,
        current_pos: LocalPointNE,
        current_yaw_rad: float,
        now_mono: float,
    ) -> ASGSGuidanceCommand | None:
        """Compute next decoupled travel target, stabilized camera heading, and moderated speed."""
        self._advance_waypoints(current_pos)

        # Phase 1: Sparse shared multi-grid spine corridors
        if self._wp_idx < len(self._spine_points):
            wp_pt = self._spine_points[self._wp_idx]
            is_conn = self._spine_is_connector[self._wp_idx]
            route = self._boundary.safe_route(current_pos, wp_pt)
            if not route:
                self._wp_idx += 1
                return self.compute_guidance(current_pos, current_yaw_rad, now_mono)
            leg_pt = route[0]
            course = math.atan2(leg_pt.east_m - current_pos.east_m, leg_pt.north_m - current_pos.north_m)
            if distance_ne_m(current_pos, leg_pt) <= 0.25:
                course = current_yaw_rad

            if is_conn or len(route) > 1:
                tgt_yaw = _wrap_pi(course - self._camera_yaw_offset_rad)
                return ASGSGuidanceCommand(
                    target_north_m=leg_pt.north_m,
                    target_east_m=leg_pt.east_m,
                    target_alt_m=self._altitude_m,
                    cruise_speed_mps=self._cruise_speed_mps,
                    target_yaw_rad=tgt_yaw,
                    active_sector="front",
                    stabilizing=False,
                    note="ASGS safe detour",
                )

            sector, raw_target_yaw, transitioning = self._choose_stabilized_sector(
                current_pos, course, current_yaw_rad, now_mono
            )
            # Smooth yaw transition step so requested yaw error never demands excessive angular blur
            yaw_err = _wrap_pi(raw_target_yaw - current_yaw_rad)
            max_step_rad = 0.65  # smooth proportional lead (~37 deg)
            smooth_yaw = _wrap_pi(current_yaw_rad + max(-max_step_rad, min(max_step_rad, yaw_err)))

            speed = self._cruise_speed_mps
            if transitioning and abs(yaw_err) > math.radians(12.0):
                speed *= 0.65
            elif self._last_quality is not None and self._last_quality.needs_reobservation:
                speed *= 0.60

            return ASGSGuidanceCommand(
                target_north_m=leg_pt.north_m,
                target_east_m=leg_pt.east_m,
                target_alt_m=self._altitude_m,
                cruise_speed_mps=max(0.45, speed),
                target_yaw_rad=smooth_yaw,
                active_sector=sector,
                stabilizing=not transitioning,
                note=f"ASGS {sector} scan ({'stabilized' if not transitioning else 'slewing'})",
            )

        # Phase 2: Adaptive shared-viewpoint re-observation of remaining GREY / YELLOW grids
        if self._active_viewpoint is not None:
            vp_pose, vp_yaw, vp_cid = self._active_viewpoint
            cell_obj = self.grid.get_cell(vp_cid)
            already_done = (
                cell_obj is None
                or cell_obj.status
                in {
                    GridCellStatus.SCANNED_CLEAR,
                    GridCellStatus.CONFIRMED_BOX,
                    GridCellStatus.QR_VERIFIED,
                }
                or cell_obj.unobservable_from_safe
            )
            if already_done:
                self._active_viewpoint = None
                self._viewpoint_arrived_mono = None
            elif distance_ne_m(current_pos, vp_pose) <= min(0.55, self._nav_cfg.waypoint_acceptance_radius_m):
                yaw_err = abs(_wrap_pi(vp_yaw - current_yaw_rad))
                if yaw_err <= math.radians(6.0):
                    if self._viewpoint_arrived_mono is None:
                        self._viewpoint_arrived_mono = now_mono
                    elif (now_mono - self._viewpoint_arrived_mono) >= max(0.75, 2.2 * self._stabilize_dwell_s):
                        # Dwell completed; if still not resolved from here, release and re-evaluate
                        if cell_obj is not None and cell_obj.status in {
                            GridCellStatus.UNSCANNED,
                            GridCellStatus.NEEDS_REOBSERVATION,
                            GridCellStatus.SCANNING,
                        }:
                            self.grid.mark_unobservable(vp_cid)
                        self._active_viewpoint = None
                        self._viewpoint_arrived_mono = None
                if self._active_viewpoint is not None:
                    return ASGSGuidanceCommand(
                        target_north_m=vp_pose.north_m,
                        target_east_m=vp_pose.east_m,
                        target_alt_m=self._altitude_m,
                        cruise_speed_mps=0.4,
                        target_yaw_rad=vp_yaw,
                        active_sector="viewpoint",
                        stabilizing=True,
                        note=f"ASGS stabilized gap view ({vp_cid})",
                    )

        if self._active_viewpoint is None:
            self._active_viewpoint = self._select_shared_gap_viewpoint(current_pos)
            self._viewpoint_arrived_mono = None

        if self._active_viewpoint is not None:
            vp_pose, vp_yaw, vp_cid = self._active_viewpoint
            route = self._boundary.safe_route(current_pos, vp_pose)
            if not route:
                self.grid.mark_unobservable(vp_cid)
                self._active_viewpoint = None
                return None
            leg_pt = route[0]
            use_yaw = vp_yaw if len(route) == 1 and distance_ne_m(current_pos, vp_pose) < 3.0 else _wrap_pi(
                math.atan2(leg_pt.east_m - current_pos.east_m, leg_pt.north_m - current_pos.north_m)
                - self._camera_yaw_offset_rad
            )
            return ASGSGuidanceCommand(
                target_north_m=leg_pt.north_m,
                target_east_m=leg_pt.east_m,
                target_alt_m=self._altitude_m,
                cruise_speed_mps=self._cruise_speed_mps,
                target_yaw_rad=use_yaw,
                active_sector="viewpoint",
                stabilizing=False,
                note=f"ASGS gap transit ({vp_cid})",
            )

        return None

    def estimate_remaining_distance_m(self, current_pos: LocalPointNE) -> float:
        dist = 0.0
        if self._wp_idx < len(self._spine_points):
            dist += distance_ne_m(current_pos, self._spine_points[self._wp_idx])
            for i in range(self._wp_idx, len(self._spine_points) - 1):
                dist += distance_ne_m(self._spine_points[i], self._spine_points[i + 1])
        pending_n = len(self.grid.pending_cells(include_yellow=True))
        if self._wp_idx >= len(self._spine_points) and pending_n > 0:
            dist += min(25.0, pending_n * 0.6 * self.grid.cell_size_m)
        return dist

    def evaluate_time_budget(
        self,
        current_pos: LocalPointNE,
        home_pos: LocalPointNE | None,
        elapsed_s: float,
        target_mission_s: float = 180.0,
    ) -> ASGSTimeEstimate:
        """Evaluate 180 s mission feasibility and safe-return time reserve (Section 16)."""
        cfg_limit = self._nav_cfg.max_search_time_s
        budget_s = float(cfg_limit) if cfg_limit is not None else float(target_mission_s)
        spd = max(0.5, self._cruise_speed_mps)

        if home_pos is not None:
            route = self._boundary.safe_route(current_pos, home_pos)
            if route:
                ret_dist = distance_ne_m(current_pos, route[0]) + sum(
                    distance_ne_m(a, b) for a, b in zip(route, route[1:])
                )
            else:
                ret_dist = distance_ne_m(current_pos, home_pos)
            return_reserve_s = (ret_dist / spd) + 10.0  # travel + braking/landing margin
        else:
            return_reserve_s = 0.0

        qr_verify_reserve_s = 16.0
        rem_dist = self.estimate_remaining_distance_m(current_pos)
        rem_search_s = rem_dist / max(0.4, 0.82 * spd)
        est_total_s = elapsed_s + rem_search_s + return_reserve_s
        can_fit = (est_total_s + qr_verify_reserve_s) <= max(target_mission_s, budget_s)
        must_return = (elapsed_s + return_reserve_s) >= budget_s
        return ASGSTimeEstimate(
            elapsed_s=round(elapsed_s, 2),
            budget_s=round(budget_s, 2),
            estimated_remaining_search_s=round(rem_search_s, 2),
            return_reserve_s=round(return_reserve_s, 2),
            qr_verify_reserve_s=qr_verify_reserve_s,
            estimated_total_s=round(est_total_s, 2),
            can_complete_within_budget=can_fit,
            must_return_now=must_return,
        )
