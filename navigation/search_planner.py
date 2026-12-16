"""Onboard lawn-mower search planner with revisit logic and battery/time budgets.

Generates boustrophedon (back-and-forth) search strips strictly inside the
safe boundary (polygon or circle minus inward margin), tracks progress via
``CoverageMap``, inserts revisit passes for any unvisited pockets, and checks
battery/time completion criteria without sending preloaded Pixhawk waypoints.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Sequence

from core.config_loader import CameraConfig, ConfigError, NavigationConfig, SafetyConfig
from navigation.boundary_manager import BoundaryManager
from navigation.coverage_map import CoverageMap
from navigation.geo import LocalPointNE, distance_ne_m


class SearchOutcome(str, Enum):
    """Decision state returned by the search planner."""

    CONTINUE = "CONTINUE"
    TARGET_FOUND = "TARGET_FOUND"
    COMPLETE_COVERAGE_REACHED = "COMPLETE_COVERAGE_REACHED"
    BUDGET_TIME_EXHAUSTED = "BUDGET_TIME_EXHAUSTED"
    BUDGET_BATTERY_LOW = "BUDGET_BATTERY_LOW"


@dataclass(frozen=True)
class SearchWaypoint:
    """Target point generated onboard for velocity-guided tracking (not uploaded to Pixhawk)."""

    north_m: float
    east_m: float
    altitude_m: float
    strip_index: int
    is_revisit: bool = False

    def as_point(self) -> LocalPointNE:
        """Return the 2D local NE coordinates of this waypoint."""
        return LocalPointNE(self.north_m, self.east_m)


@dataclass(frozen=True)
class SearchPlanStatus:
    """Current search planner evaluation combining waypoint target, coverage, and budget."""

    outcome: SearchOutcome
    next_waypoint: SearchWaypoint | None
    coverage_ratio: float
    waypoints_completed: int
    total_waypoints: int
    revisit_passes_done: int
    reason: str


def validate_navigation_ready(nav_cfg: NavigationConfig, safety_cfg: SafetyConfig) -> tuple[float, float, float]:
    """Validate that required TODO limits are configured; never guess missing flight limits."""
    missing: list[str] = []
    if nav_cfg.boundary_margin_m is None or nav_cfg.boundary_margin_m < 0:
        missing.append("navigation.boundary_margin_m (>= 0)")
    if nav_cfg.search_altitude_m is None or nav_cfg.search_altitude_m <= 0:
        missing.append("navigation.search_altitude_m (> 0)")
    if nav_cfg.search_speed_mps is None or nav_cfg.search_speed_mps <= 0:
        missing.append("navigation.search_speed_mps (> 0)")
    if missing:
        raise ConfigError(
            "Cannot generate autonomous search plan while TODO parameters are unset: "
            + ", ".join(missing)
        )

    assert nav_cfg.boundary_margin_m is not None
    assert nav_cfg.search_altitude_m is not None
    assert nav_cfg.search_speed_mps is not None

    alt = float(nav_cfg.search_altitude_m)
    speed = float(nav_cfg.search_speed_mps)
    margin = float(nav_cfg.boundary_margin_m)

    if safety_cfg.min_altitude_m is not None and alt < safety_cfg.min_altitude_m:
        raise ConfigError(f"search_altitude_m ({alt}m) < safety.min_altitude_m ({safety_cfg.min_altitude_m}m).")
    if safety_cfg.max_altitude_m is not None and alt > safety_cfg.max_altitude_m:
        raise ConfigError(f"search_altitude_m ({alt}m) > safety.max_altitude_m ({safety_cfg.max_altitude_m}m).")
    if safety_cfg.max_horizontal_speed_mps is not None and speed > safety_cfg.max_horizontal_speed_mps:
        raise ConfigError(
            f"search_speed_mps ({speed} m/s) > safety.max_horizontal_speed_mps ({safety_cfg.max_horizontal_speed_mps} m/s)."
        )
    return margin, alt, speed


def compute_strip_spacing_m(
    altitude_m: float,
    camera_cfg: CameraConfig,
    nav_cfg: NavigationConfig,
) -> float:
    """Calculate cross-track strip spacing from altitude, camera FOV, and overlap."""
    w_foot = 2.0 * altitude_m * math.tan(math.radians(camera_cfg.hfov_deg / 2.0)) * nav_cfg.footprint_usable_ratio
    h_foot = 2.0 * altitude_m * math.tan(math.radians(camera_cfg.vfov_deg / 2.0)) * nav_cfg.footprint_usable_ratio
    effective_width = w_foot if nav_cfg.yaw_aligned_strips else min(w_foot, h_foot)
    spacing = effective_width * (1.0 - nav_cfg.strip_overlap_ratio)
    if spacing <= 0.1:
        raise ConfigError(f"Computed strip spacing ({spacing:.2f}m) is too small; check altitude/overlap.")
    return spacing


def _rotate_ne_to_uv(north_m: float, east_m: float, angle_rad: float) -> tuple[float, float]:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    # u is along sweep direction; v is perpendicular cross-track axis
    u = north_m * c + east_m * s
    v = -north_m * s + east_m * c
    return u, v


def _rotate_uv_to_ne(u: float, v: float, angle_rad: float) -> LocalPointNE:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    north_m = u * c - v * s
    east_m = u * s + v * c
    return LocalPointNE(north_m=north_m, east_m=east_m)


def choose_optimal_strip_angle_rad(boundary: BoundaryManager, nav_cfg: NavigationConfig) -> float:
    """Pick strip sweep angle minimizing turns across polygon width (or configured angle)."""
    if nav_cfg.strip_angle_deg is not None:
        return math.radians(nav_cfg.strip_angle_deg)
    if boundary.shape == "circle":
        return 0.0

    verts = boundary.local_vertices
    best_angle_deg = 0.0
    best_span = float("inf")
    for deg in range(0, 180, 5):
        rad = math.radians(deg)
        vs = [_rotate_ne_to_uv(pt.north_m, pt.east_m, rad)[1] for pt in verts]
        span = max(vs) - min(vs)
        if span < best_span:
            best_span = span
            best_angle_deg = float(deg)
    return math.radians(best_angle_deg)


def _scanline_polygon_intervals_u(
    v_line: float,
    uv_vertices: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Intersect horizontal line ``v = v_line`` with polygon edges -> sorted ``[u_start, u_end]`` pairs."""
    intersections: list[float] = []
    n = len(uv_vertices)
    for i in range(n):
        u1, v1 = uv_vertices[i]
        u2, v2 = uv_vertices[(i + 1) % n]
        if (v1 <= v_line < v2) or (v2 <= v_line < v1):
            t = (v_line - v1) / (v2 - v1)
            intersections.append(u1 + t * (u2 - u1))
    intersections.sort()
    intervals: list[tuple[float, float]] = []
    for i in range(0, len(intersections) - 1, 2):
        intervals.append((intersections[i], intersections[i + 1]))
    return intervals


def _trim_segment_to_safe(
    p_start: LocalPointNE,
    p_end: LocalPointNE,
    boundary: BoundaryManager,
    step_m: float = 0.25,
) -> list[tuple[LocalPointNE, LocalPointNE]]:
    """Split and trim a segment so every sub-segment strictly remains inside the safe boundary."""
    dist = distance_ne_m(p_start, p_end)
    if dist <= 1e-6:
        return [(p_start, p_start)] if boundary.is_inside_safe(p_start.north_m, p_start.east_m) else []

    steps = max(2, int(math.ceil(dist / max(0.05, step_m))))
    safe_runs: list[tuple[LocalPointNE, LocalPointNE]] = []
    run_start: LocalPointNE | None = None
    last_safe: LocalPointNE | None = None

    for idx in range(steps + 1):
        t = idx / float(steps)
        pt = LocalPointNE(
            north_m=p_start.north_m + t * (p_end.north_m - p_start.north_m),
            east_m=p_start.east_m + t * (p_end.east_m - p_start.east_m),
        )
        if boundary.is_inside_safe(pt.north_m, pt.east_m):
            if run_start is None:
                run_start = pt
            last_safe = pt
        else:
            if run_start is not None and last_safe is not None:
                safe_runs.append((run_start, last_safe))
            run_start = None
            last_safe = None

    if run_start is not None and last_safe is not None:
        safe_runs.append((run_start, last_safe))
    return safe_runs


def generate_lawnmower_waypoints(
    boundary: BoundaryManager,
    altitude_m: float,
    strip_spacing_m: float,
    angle_rad: float,
    start_pos: LocalPointNE | None = None,
) -> list[SearchWaypoint]:
    """Generate ordered boustrophedon (lawn-mower) waypoints inside the safe boundary."""
    if boundary.shape == "circle":
        center = boundary.local_center
        cu, cv = _rotate_ne_to_uv(center.north_m, center.east_m, angle_rad)
        r_safe = boundary.safe_radius_m
        min_v, max_v = cv - r_safe, cv + r_safe
    else:
        uv_verts = [_rotate_ne_to_uv(pt.north_m, pt.east_m, angle_rad) for pt in boundary.local_vertices]
        vs = [pt[1] for pt in uv_verts]
        min_v, max_v = min(vs), max(vs)

    if max_v - min_v <= 0.0:
        return []

    v_positions: list[float] = []
    v_curr = min_v + min(0.5 * strip_spacing_m, 0.5 * (max_v - min_v))
    while v_curr < max_v:
        v_positions.append(v_curr)
        v_curr += strip_spacing_m

    # Ensure last edge band isn't skipped when field width is not an exact multiple of spacing
    if not v_positions or (max_v - v_positions[-1]) > 0.6 * strip_spacing_m:
        edge_v = max_v - min(0.5 * strip_spacing_m, 0.25 * (max_v - min_v))
        if not v_positions or edge_v > v_positions[-1] + 0.25:
            v_positions.append(edge_v)

    strip_segments: list[list[tuple[LocalPointNE, LocalPointNE]]] = []
    for v_line in v_positions:
        raw_intervals: list[tuple[float, float]] = []
        if boundary.shape == "circle":
            center = boundary.local_center
            cu, cv = _rotate_ne_to_uv(center.north_m, center.east_m, angle_rad)
            dv = v_line - cv
            r_sq = boundary.safe_radius_m ** 2 - dv * dv
            if r_sq > 0.0:
                du = math.sqrt(r_sq)
                raw_intervals.append((cu - du, cu + du))
        else:
            raw_intervals = _scanline_polygon_intervals_u(v_line, uv_verts)

        row_safe_segs: list[tuple[LocalPointNE, LocalPointNE]] = []
        for u_a, u_b in raw_intervals:
            p_a = _rotate_uv_to_ne(u_a, v_line, angle_rad)
            p_b = _rotate_uv_to_ne(u_b, v_line, angle_rad)
            row_safe_segs.extend(_trim_segment_to_safe(p_a, p_b, boundary))
        if row_safe_segs:
            strip_segments.append(row_safe_segs)

    if not strip_segments:
        return []

    # Optionally flip strip order so search begins nearest to drone's start position
    if start_pos is not None and len(strip_segments) > 1:
        first_pt = strip_segments[0][0][0]
        last_pt = strip_segments[-1][-1][1]
        if distance_ne_m(start_pos, last_pt) < distance_ne_m(start_pos, first_pt):
            strip_segments.reverse()

    waypoints: list[SearchWaypoint] = []
    reverse_dir = False
    if start_pos is not None:
        seg0 = strip_segments[0][0]
        if distance_ne_m(start_pos, seg0[1]) < distance_ne_m(start_pos, seg0[0]):
            reverse_dir = True

    for strip_idx, row_segs in enumerate(strip_segments):
        ordered_segs = list(reversed(row_segs)) if reverse_dir else list(row_segs)
        for seg_a, seg_b in ordered_segs:
            p_enter, p_exit = (seg_b, seg_a) if reverse_dir else (seg_a, seg_b)
            if waypoints:
                prev_pt = waypoints[-1].as_point()
                if not boundary.is_segment_safe(prev_pt, p_enter):
                    anchor = boundary.safe_anchor
                    if boundary.is_segment_safe(prev_pt, anchor) and boundary.is_segment_safe(anchor, p_enter):
                        waypoints.append(
                            SearchWaypoint(anchor.north_m, anchor.east_m, altitude_m, strip_idx)
                        )
            waypoints.append(SearchWaypoint(p_enter.north_m, p_enter.east_m, altitude_m, strip_idx))
            if distance_ne_m(p_enter, p_exit) > 0.25:
                waypoints.append(SearchWaypoint(p_exit.north_m, p_exit.east_m, altitude_m, strip_idx))
        reverse_dir = not reverse_dir

    return waypoints


def generate_revisit_waypoints(
    unvisited_cells: Sequence[LocalPointNE],
    current_pos: LocalPointNE,
    altitude_m: float,
    cluster_radius_m: float,
    strip_index_offset: int,
) -> list[SearchWaypoint]:
    """Select compact nearest-neighbor revisit targets covering unvisited coverage pockets."""
    remaining = list(unvisited_cells)
    if not remaining:
        return []

    selected: list[SearchWaypoint] = []
    cursor = current_pos
    idx = 0
    while remaining:
        nearest_i = min(range(len(remaining)), key=lambda i: distance_ne_m(cursor, remaining[i]))
        chosen = remaining.pop(nearest_i)
        selected.append(
            SearchWaypoint(
                north_m=chosen.north_m,
                east_m=chosen.east_m,
                altitude_m=altitude_m,
                strip_index=strip_index_offset + idx,
                is_revisit=True,
            )
        )
        idx += 1
        cursor = chosen
        # Drop neighboring cells already covered within cluster_radius_m of this revisit point
        remaining = [pt for pt in remaining if distance_ne_m(chosen, pt) > cluster_radius_m]
    return selected


class SearchPlanner:
    """Stateful onboard search mission planner managing strips, revisits, and budgets."""

    def __init__(
        self,
        boundary: BoundaryManager,
        camera_cfg: CameraConfig,
        nav_cfg: NavigationConfig,
        safety_cfg: SafetyConfig,
        start_pos: LocalPointNE | None = None,
    ) -> None:
        margin_m, alt_m, speed_mps = validate_navigation_ready(nav_cfg, safety_cfg)
        if abs(boundary.margin_m - margin_m) > 1e-6:
            raise ConfigError(
                f"BoundaryManager margin ({boundary.margin_m}m) does not match settings ({margin_m}m)."
            )

        self._boundary = boundary
        self._camera_cfg = camera_cfg
        self._nav_cfg = nav_cfg
        self._safety_cfg = safety_cfg
        self._altitude_m = alt_m
        self._cruise_speed_mps = speed_mps
        self._strip_spacing_m = compute_strip_spacing_m(alt_m, camera_cfg, nav_cfg)
        self._angle_rad = choose_optimal_strip_angle_rad(boundary, nav_cfg)
        self._coverage = CoverageMap(boundary, camera_cfg, nav_cfg)

        self._waypoints: list[SearchWaypoint] = generate_lawnmower_waypoints(
            boundary=boundary,
            altitude_m=alt_m,
            strip_spacing_m=self._strip_spacing_m,
            angle_rad=self._angle_rad,
            start_pos=start_pos,
        )
        if not self._waypoints:
            raise ConfigError("Generated search plan has 0 waypoints; boundary safe area is too small.")

        self._wp_idx = 0
        self._revisit_passes_done = 0

    @property
    def strip_spacing_m(self) -> float:
        """Cross-track spacing between adjacent search strips in metres."""
        return self._strip_spacing_m

    @property
    def strip_angle_deg(self) -> float:
        """Chosen strip sweep orientation in degrees from North."""
        return math.degrees(self._angle_rad)

    @property
    def waypoints(self) -> tuple[SearchWaypoint, ...]:
        """Return immutable tuple of currently planned waypoints."""
        return tuple(self._waypoints)

    @property
    def coverage_map(self) -> CoverageMap:
        """Expose underlying CoverageMap for progress reporting."""
        return self._coverage

    @property
    def boundary(self) -> BoundaryManager:
        """Expose the active BoundaryManager backing this plan."""
        return self._boundary

    @property
    def current_waypoint_index(self) -> int:
        """Index of the next unreached waypoint in ``waypoints``."""
        return self._wp_idx

    @property
    def revisit_passes_done(self) -> int:
        """Count of revisit passes scheduled after initial coverage."""
        return self._revisit_passes_done

    def update_position(
        self,
        current_pos: LocalPointNE,
        altitude_m: float,
        yaw_rad: float = 0.0,
        timestamp_mono: float | None = None,
        camera_pitch_deg: float = 0.0,
    ) -> None:
        """Record current drone observation in the coverage map and advance reached waypoints."""
        if altitude_m > 0:
            self._coverage.mark_observed(
                current_pos.north_m,
                current_pos.east_m,
                altitude_m=altitude_m,
                yaw_rad=yaw_rad,
                timestamp_mono=timestamp_mono,
                camera_pitch_deg=camera_pitch_deg,
            )

        accept_r = self._nav_cfg.waypoint_acceptance_radius_m
        while self._wp_idx < len(self._waypoints):
            target = self._waypoints[self._wp_idx].as_point()
            if distance_ne_m(current_pos, target) <= accept_r:
                self._wp_idx += 1
            else:
                break

        # If current pass finished, check whether revisit waypoints are needed
        if self._wp_idx >= len(self._waypoints):
            self._maybe_schedule_revisit(current_pos)

    def _maybe_schedule_revisit(self, current_pos: LocalPointNE) -> None:
        stats = self._coverage.get_stats()
        if stats.coverage_ratio >= self._nav_cfg.completion_coverage_ratio:
            return
        if self._revisit_passes_done >= self._nav_cfg.max_revisit_passes:
            return
        unvisited = self._coverage.unvisited_centers()
        if len(unvisited) < self._nav_cfg.revisit_min_unvisited_cells:
            return

        revisit_wps = generate_revisit_waypoints(
            unvisited_cells=unvisited,
            current_pos=current_pos,
            altitude_m=self._altitude_m,
            cluster_radius_m=0.75 * self._strip_spacing_m,
            strip_index_offset=len(self._waypoints),
        )
        if revisit_wps:
            self._waypoints.extend(revisit_wps)
            self._revisit_passes_done += 1

    def estimate_remaining_path_m(self, current_pos: LocalPointNE) -> float:
        """Estimate remaining horizontal distance across unvisited waypoints in metres."""
        if self._wp_idx >= len(self._waypoints):
            return 0.0
        total = distance_ne_m(current_pos, self._waypoints[self._wp_idx].as_point())
        for idx in range(self._wp_idx, len(self._waypoints) - 1):
            total += distance_ne_m(
                self._waypoints[idx].as_point(),
                self._waypoints[idx + 1].as_point(),
            )
        return total

    def evaluate_status(
        self,
        current_pos: LocalPointNE,
        elapsed_search_s: float,
        battery_voltage_v: float | None = None,
        battery_remaining_pct: int | None = None,
        target_found: bool = False,
        home_pos: LocalPointNE | None = None,
    ) -> SearchPlanStatus:
        """Evaluate completion, battery/time budget, and next target waypoint."""
        stats = self._coverage.get_stats()
        next_wp = self._waypoints[self._wp_idx] if self._wp_idx < len(self._waypoints) else None

        if target_found:
            return SearchPlanStatus(
                outcome=SearchOutcome.TARGET_FOUND,
                next_waypoint=None,
                coverage_ratio=stats.coverage_ratio,
                waypoints_completed=self._wp_idx,
                total_waypoints=len(self._waypoints),
                revisit_passes_done=self._revisit_passes_done,
                reason="Target detected and validated; stopping search.",
            )

        if (
            self._safety_cfg.min_battery_voltage_v is not None
            and battery_voltage_v is not None
            and battery_voltage_v > 0.0
            and battery_voltage_v <= self._safety_cfg.min_battery_voltage_v
        ):
            return SearchPlanStatus(
                outcome=SearchOutcome.BUDGET_BATTERY_LOW,
                next_waypoint=None,
                coverage_ratio=stats.coverage_ratio,
                waypoints_completed=self._wp_idx,
                total_waypoints=len(self._waypoints),
                revisit_passes_done=self._revisit_passes_done,
                reason=f"Battery voltage {battery_voltage_v:.2f}V <= reserve {self._safety_cfg.min_battery_voltage_v:.2f}V.",
            )

        if (
            self._safety_cfg.min_battery_remaining_pct is not None
            and battery_remaining_pct is not None
            and battery_remaining_pct <= self._safety_cfg.min_battery_remaining_pct
        ):
            return SearchPlanStatus(
                outcome=SearchOutcome.BUDGET_BATTERY_LOW,
                next_waypoint=None,
                coverage_ratio=stats.coverage_ratio,
                waypoints_completed=self._wp_idx,
                total_waypoints=len(self._waypoints),
                revisit_passes_done=self._revisit_passes_done,
                reason=(
                    f"Battery remaining {battery_remaining_pct}% <= reserve "
                    f"{self._safety_cfg.min_battery_remaining_pct}%."
                ),
            )

        if self._nav_cfg.max_search_time_s is not None:
            rtl_dist_m = distance_ne_m(current_pos, home_pos) if home_pos is not None else 0.0
            rtl_reserve_s = rtl_dist_m / max(0.5, self._cruise_speed_mps)
            if (elapsed_search_s + rtl_reserve_s) >= self._nav_cfg.max_search_time_s:
                return SearchPlanStatus(
                    outcome=SearchOutcome.BUDGET_TIME_EXHAUSTED,
                    next_waypoint=None,
                    coverage_ratio=stats.coverage_ratio,
                    waypoints_completed=self._wp_idx,
                    total_waypoints=len(self._waypoints),
                    revisit_passes_done=self._revisit_passes_done,
                    reason=(
                        f"Search time ({elapsed_search_s:.1f}s + {rtl_reserve_s:.1f}s RTL reserve) "
                        f"reached budget {self._nav_cfg.max_search_time_s:.1f}s."
                    ),
                )

        if stats.coverage_ratio >= self._nav_cfg.completion_coverage_ratio or next_wp is None:
            return SearchPlanStatus(
                outcome=SearchOutcome.COMPLETE_COVERAGE_REACHED,
                next_waypoint=None,
                coverage_ratio=stats.coverage_ratio,
                waypoints_completed=self._wp_idx,
                total_waypoints=len(self._waypoints),
                revisit_passes_done=self._revisit_passes_done,
                reason=(
                    f"Search coverage reached {stats.coverage_ratio * 100:.1f}% "
                    f"(completed {self._wp_idx}/{len(self._waypoints)} waypoints)."
                ),
            )

        return SearchPlanStatus(
            outcome=SearchOutcome.CONTINUE,
            next_waypoint=next_wp,
            coverage_ratio=stats.coverage_ratio,
            waypoints_completed=self._wp_idx,
            total_waypoints=len(self._waypoints),
            revisit_passes_done=self._revisit_passes_done,
            reason=f"Flying toward waypoint {self._wp_idx + 1}/{len(self._waypoints)}.",
        )
