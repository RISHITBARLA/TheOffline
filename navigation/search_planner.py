"""Camera-directed rings, parallel strips, gap revisits and mission budgets."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Sequence

from core.config_loader import CameraConfig, ConfigError, NavigationConfig, SafetyConfig, VisionConfig
from navigation.asgs_planner import ASGSGuidanceCommand, ASGSPlanner
from navigation.boundary_manager import BoundaryManager
from navigation.coverage_map import CameraFootprint, CoverageMap
from navigation.geo import LocalPointNE, distance_ne_m
from vision.box_detection import CameraCalibration


class SearchOutcome(str, Enum):
    """Decision state returned by the search planner."""

    CONTINUE = "CONTINUE"
    TARGET_FOUND = "TARGET_FOUND"
    COMPLETE_COVERAGE_REACHED = "COMPLETE_COVERAGE_REACHED"
    INCOMPLETE_COVERAGE = "INCOMPLETE_COVERAGE"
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
    view_yaw_rad: float | None = None
    look_at: LocalPointNE | None = None
    connector: bool = False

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
    # The minimum-width enclosing strip is parallel to an edge of the
    # convex hull. Include hull edges spanning indentations too.
    pts = sorted({(p.north_m, p.east_m) for p in verts})
    def half(points):
        hull = []
        for x, y in points:
            while len(hull) >= 2:
                (a, b), (c, d) = hull[-2:]
                if (c-a)*(y-b) > (d-b)*(x-a):
                    break
                hull.pop()
            hull.append((x, y))
        return hull[:-1]
    hull = half(pts) + half(reversed(pts))
    def width(angle):
        vs = [_rotate_ne_to_uv(n, e, angle)[1] for n, e in hull]
        return max(vs) - min(vs)
    angles = [math.atan2(e-hull[i-1][1], n-hull[i-1][0]) % math.pi for i, (n, e) in enumerate(hull)]
    return min(angles, key=width)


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

    if boundary.definition.grid_meta:
        # Distribute the lanes across the flight inset. A half-swath from
        # the outer edge can be outside the inset and lose an entire row.
        inset = max(boundary.margin_m + 0.25, strip_spacing_m / 2)
        span = max_v - min_v - 2 * inset
        if span <= 0:
            v_positions = [(min_v + max_v) / 2]
        else:
            intervals = math.ceil(span / strip_spacing_m)
            v_positions = [min_v + inset + span * i / intervals for i in range(intervals + 1)]
    else:
        v_positions = []
        v_curr = min_v + min(0.5 * strip_spacing_m, 0.5 * (max_v - min_v))
        while v_curr < max_v:
            v_positions.append(v_curr)
            v_curr += strip_spacing_m

        # Ensure the last edge band isn't skipped for a non-integral number of strips.
        if not v_positions or (max_v - v_positions[-1]) > 0.6 * strip_spacing_m:
            edge_v = max_v - min(0.5 * strip_spacing_m, 0.25 * (max_v - min_v))
            if not v_positions or edge_v > v_positions[-1] + 0.25:
                v_positions.append(edge_v)

    strip_segments: list[list[tuple[LocalPointNE, LocalPointNE]]] = []
    # A legal narrow corridor can fit between two nominal sweep lines.
    anchor = boundary.safe_anchor
    fallback_v = _rotate_ne_to_uv(anchor.north_m, anchor.east_m, angle_rad)[1]
    for idx, v_line in enumerate([*v_positions, fallback_v]):
        if idx == len(v_positions) and strip_segments:
            break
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
            for target in (p_enter, p_exit):
                if waypoints and distance_ne_m(waypoints[-1].as_point(), target) < 1e-5:
                    continue
                prev = waypoints[-1].as_point() if waypoints else start_pos
                leg = boundary.safe_route(prev, target) if prev is not None else [target]
                if leg is None:
                    # Leave disconnected ground for observation from a reachable pose.
                    continue
                for p in leg:
                    waypoints.append(SearchWaypoint(p.north_m, p.east_m, altitude_m, strip_idx,
                                                    connector=p != target))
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


def _rings(boundary: BoundaryManager, alt: float, spacing: float, footprint: CameraFootprint,
           yaw_offset: float) -> list[SearchWaypoint]:
    """Look inward over the centre, then outwards over overlapping annuli."""
    center, limit = boundary.local_center, boundary.safe_radius_m
    focus = max(0.0, (footprint.near_m + footprint.far_m) / 2)
    radii = []
    if footprint.near_m > 0:
        radii.append((min(focus, limit), math.pi))
    # Place the rim in the outer half of the swath, retaining a quarter
    # swath for tracking error. This avoids flying a redundant last orbit.
    rim_range = focus + 0.25 * (footprint.far_m - footprint.near_m)
    last = max(0.0, min(limit, boundary.outer_radius_m - rim_range))
    steps = max(1, math.ceil(last / spacing))
    radii.extend((last * i / steps, 0.0) for i in range(steps + 1) if last or not i)
    waypoints = []
    for k, (radius, look) in enumerate(radii):
        count = max(12, math.ceil(math.tau * radius / 5.5))
        # At the centre the tilted camera scans by yawing in place.
        if not radius and footprint.near_m <= 0:
            count = 1
        for i in range(count):
            a = math.tau*i/count
            waypoints.append(SearchWaypoint(center.north_m + radius*math.cos(a),
                                            center.east_m + radius*math.sin(a), alt, k,
                                            view_yaw_rad=a + look - yaw_offset))
    return waypoints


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
        self._start_pos = start_pos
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

        self.strategy = "Parallel strips"
        self._vision: VisionConfig | None = None
        self._asgs: ASGSPlanner | None = None
        self._calibration: CameraCalibration | None = None
        self._pending_cells: set[LocalPointNE] = set()
        self._looking_for_pose = False
        self._grid_legs: dict[SearchWaypoint, SearchWaypoint] = {}
        self._wp_idx = 0
        self._revisit_passes_done = 0

    @property
    def search_algorithm(self) -> str:
        """Selected search algorithm: 'lawnmower' | 'zigzag' | 'asgs'."""
        return str(getattr(self._nav_cfg, "search_algorithm", "zigzag")).strip().lower()

    @property
    def asgs_planner(self) -> ASGSPlanner | None:
        """Active ``ASGSPlanner`` instance when ``search_algorithm == 'asgs'``."""
        return self._asgs

    def configure_camera(
        self,
        vision: VisionConfig,
        *,
        parallel_only: bool = False,
        calibration: CameraCalibration | None = None,
    ) -> None:
        """Bind the installed camera before launch. Keep explicit strip overrides."""
        if self._vision == vision and self._calibration == calibration and (
            self.search_algorithm != "asgs" or self._asgs is not None
        ):
            return
        self._vision = vision
        self._calibration = calibration
        self._grid_legs.clear()
        self._asgs = None
        nav, boundary = self._nav_cfg, self._boundary
        height = self._altitude_m - vision.box_height_m
        if height <= 0:
            raise ConfigError("Search altitude must exceed the box height.")
        try:
            self._view = CameraFootprint.project(self._camera_cfg, height, nav.footprint_usable_ratio,
                                                 abs(vision.camera_pitch_deg))
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc
        self._yaw_offset = math.radians(vision.camera_yaw_offset_deg) + (math.pi if vision.camera_pitch_deg < 0 else 0)
        self._coverage = CoverageMap(boundary, self._camera_cfg, nav, whole_field=True,
                                     required_views=vision.confirmation_frames)

        algo = "zigzag" if parallel_only else self.search_algorithm
        if algo == "asgs":
            self._asgs = ASGSPlanner(
                boundary=boundary,
                camera_cfg=self._camera_cfg,
                vision_cfg=vision,
                nav_cfg=nav,
                safety_cfg=self._safety_cfg,
                calibration=calibration,
                start_pos=self._start_pos,
            )
            self.strategy = "ASGS (Multi-Grid)"
            self._strip_spacing_m = self._asgs.corridor_spacing_m
            self._waypoints = [
                SearchWaypoint(pt.north_m, pt.east_m, self._altitude_m, idx, connector=is_conn)
                for idx, (pt, is_conn) in enumerate(self._asgs.spine_waypoints)
            ]
        elif algo == "lawnmower":
            self.strategy = "Lawn Mower Grid Search"
            width = (
                2 * (self._view.width_intercept + self._view.near_m * self._view.width_slope)
                if self._view.near_m > 0
                else compute_strip_spacing_m(self._altitude_m, self._camera_cfg, nav) / max(0.05, 1.0 - nav.strip_overlap_ratio)
            )
            spacing = max(0.5, width * (1.0 - nav.strip_overlap_ratio))
            lanes = generate_lawnmower_waypoints(
                boundary, self._altitude_m, spacing, self._angle_rad, self._start_pos
            )
            if lanes:
                self._strip_spacing_m, self._waypoints = spacing, lanes
        elif not parallel_only and nav.strip_angle_deg is None and boundary.shape == "circle":
            self.strategy = "Concentric rings"
            depth = self._view.far_m - self._view.near_m
            self._strip_spacing_m = max(0.5, (depth - nav.coverage_cell_size_m * math.sqrt(2))
                                        * (1 - nav.strip_overlap_ratio))
            self._waypoints = _rings(boundary, self._altitude_m, self._strip_spacing_m, self._view, self._yaw_offset)
        elif boundary.shape != "circle":
            self.strategy = "Grid strips" if boundary.definition.grid_meta else "Polygon strips"
            if boundary.definition.grid_meta and not parallel_only and self._view.near_m > 0:
                # Narrowest cross-track swath of the tilted camera on the box-top plane.
                width = 2 * (self._view.width_intercept + self._view.near_m * self._view.width_slope)
                spacing = width * (1 - nav.strip_overlap_ratio)
                if vision.camera_pitch_deg + self._camera_cfg.vfov_deg / 2 >= 90:
                    # Do not widen zigzag lanes because a horizon-facing camera
                    # sees distant terrain with poor spatial resolution.
                    spacing = min(spacing, self._strip_spacing_m)
                if spacing > 0.1:
                    lanes = generate_lawnmower_waypoints(
                        boundary, self._altitude_m, spacing, self._angle_rad, self._start_pos,
                    )
                    if lanes:
                        self._strip_spacing_m, self._waypoints = spacing, lanes
        self._wp_idx = self._revisit_passes_done = 0
        self._pending_cells.clear()

    def select_grid_entry(self, start: LocalPointNE) -> None:
        """Order the remaining passes from the nearest reachable end of each lane."""
        if self._asgs is not None:
            self._asgs.rebuild_from_entry(start)
            self._waypoints = [
                SearchWaypoint(pt.north_m, pt.east_m, self._altitude_m, idx, connector=is_conn)
                for idx, (pt, is_conn) in enumerate(self._asgs.spine_waypoints)
            ]
            return
        if not self._boundary.definition.grid_meta or self._wp_idx or self._revisit_passes_done:
            return

        # A concave grid can have several separate passes on one scan line.
        # Rebuild detours between passes, never reverse a connector in isolation.
        ends = [wp for wp in self._waypoints if not wp.connector]
        pairs = list(zip(ends[::2], ends[1::2]))
        if len(ends) % 2 or any(a.strip_index != b.strip_index or
                               not self._boundary.is_segment_safe(a.as_point(), b.as_point())
                               for a, b in pairs):
            return
        ordered = []
        legs = {}
        here = start
        while pairs:
            choices = [(a, b) for pair in pairs for a, b in (pair, pair[::-1])]
            choices.sort(key=lambda ab: distance_ne_m(here, ab[0].as_point()))
            # Prefer the nearest directly reachable neighbouring pass before
            # routing around a notch to the other side.
            a, b = next(((a, b) for a, b in choices if self._boundary.is_segment_safe(here, a.as_point())),
                        choices[0])
            route = self._boundary.safe_route(here, a.as_point())
            if not route:
                return
            for p in route[:-1]:
                ordered.append(SearchWaypoint(p.north_m, p.east_m, self._altitude_m, a.strip_index, connector=True))
            ordered.extend((a, b))
            legs[b] = a
            pairs.remove((a, b) if (a, b) in pairs else (b, a))
            here = b.as_point()
        self._waypoints = ordered
        if self._vision and self._view.near_m > 0 and self._vision.camera_pitch_deg > 0:
            self._grid_legs = legs

    def grid_scan_yaw(self, current: LocalPointNE, wp: SearchWaypoint) -> float | None:
        """Sweep the fixed oblique camera left and right as the aircraft advances."""
        start = self._grid_legs.get(wp)
        if start is None:
            return wp.view_yaw_rad
        course = math.atan2(wp.east_m - start.east_m, wp.north_m - start.north_m)
        if self.search_algorithm == "lawnmower":
            return course - self._yaw_offset
        along = ((current.north_m - start.north_m) * math.cos(course)
                 + (current.east_m - start.east_m) * math.sin(course))
        # Tie the zigzag yaw sweep to distance so the 45-deg camera inspects
        # left and right neighbouring clusters as the aircraft advances.
        period = max(1.8 * self._strip_spacing_m, 3.0 * self._cruise_speed_mps)
        amplitude = math.radians(min(25.0, self._camera_cfg.hfov_deg * 0.45))
        return course - self._yaw_offset + amplitude * math.sin(math.tau * along / period)

    def compute_asgs_guidance(
        self,
        current_pos: LocalPointNE,
        current_yaw_rad: float,
        now_mono: float,
    ) -> ASGSGuidanceCommand | None:
        """Delegate per-tick stabilized multi-grid guidance when ``search_algorithm == 'asgs'``."""
        if self._asgs is None:
            return None
        cmd = self._asgs.compute_guidance(current_pos, current_yaw_rad, now_mono)
        self._wp_idx = self._asgs.current_index
        self._revisit_passes_done = self._asgs.revisit_passes_done
        return cmd

    def _grid_pass_seen(self, current: LocalPointNE, end: SearchWaypoint) -> bool:
        """Turn early when the entire remaining band has real image coverage."""
        start = self._grid_legs[end]
        course = math.atan2(end.east_m - start.east_m, end.north_m - start.north_m)
        c, s = math.cos(course), math.sin(course)
        remaining = (end.north_m - current.north_m) * c + (end.east_m - current.east_m) * s
        edge = self._boundary.margin_m + self._coverage.cell_size_m
        half_band = max(edge, self._strip_spacing_m / 2)
        for cell in self._coverage.unvisited_centers():
            dn, de = cell.north_m - end.north_m, cell.east_m - end.east_m
            if abs(de * c - dn * s) <= half_band and -remaining <= dn * c + de * s <= edge:
                return False
        return True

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
        camera_pitch_deg: float | None = None,
        footprint_ne: tuple[tuple[float, float], ...] | None = None,
    ) -> None:
        """Record current drone observation in the coverage map and advance reached waypoints."""
        if footprint_ne is not None:
            if timestamp_mono is not None:
                self._coverage.mark_frame(footprint_ne, timestamp_mono)
        elif altitude_m > 0:
            self._coverage.mark_observed(
                current_pos.north_m,
                current_pos.east_m,
                altitude_m=altitude_m,
                yaw_rad=yaw_rad + (math.radians(self._vision.camera_yaw_offset_deg) if self._vision else 0),
                timestamp_mono=timestamp_mono,
                camera_pitch_deg=(camera_pitch_deg if camera_pitch_deg is not None
                                  else self._vision.camera_pitch_deg if self._vision else 0.0),
            )

        accept_r = self._nav_cfg.waypoint_acceptance_radius_m
        while self._wp_idx < len(self._waypoints):
            wp = self._waypoints[self._wp_idx]
            if (wp in self._grid_legs and altitude_m > 0
                    and self._grid_pass_seen(current_pos, wp)):
                self._wp_idx += 1
                continue
            if wp.look_at is not None and self._coverage.observed(wp.look_at):
                self._wp_idx += 1
                continue
            distance = distance_ne_m(current_pos, wp.as_point())
            if distance > (min(accept_r, 0.3) if wp.connector or wp.is_revisit else accept_r):
                break
            if wp.view_yaw_rad is not None:
                if altitude_m <= 0 or abs(math.remainder(yaw_rad - wp.view_yaw_rad, math.tau)) > math.radians(10):
                    break
                if wp.look_at is not None:
                    # Give the verifier a full window of fresh frames at the pose.
                    self._settling_frames += 1
                    precise = distance <= 0.06 and abs(math.remainder(yaw_rad - wp.view_yaw_rad, math.tau)) <= math.radians(2)
                    if not precise and self._settling_frames < 3 * self._vision.confirmation_window:
                        break
                    self._dwell_frames += 1
                    if self._dwell_frames < self._vision.confirmation_window:
                        break
            self._wp_idx += 1

        # If current pass finished, check whether revisit waypoints are needed
        if self._wp_idx >= len(self._waypoints):
            self._maybe_schedule_revisit(current_pos)

    def _viewpoint(self, current: LocalPointNE, cell: LocalPointNE) -> SearchWaypoint | None:
        """Find a safe pose looking at a gap, including ground outside the flight inset."""
        view = self._view
        clearance = self._coverage.cell_size_m / math.sqrt(2)
        # Keep room for the position acceptance radius and residual yaw error.
        clearance += min(0.6, max(0.0, (view.far_m - view.near_m - 2*clearance) / 4))
        low = max(0.0, view.near_m + clearance)
        high = view.far_m - clearance
        if high < low:
            return None
        dn, de = cell.north_m - current.north_m, cell.east_m - current.east_m
        angle = math.atan2(de, dn)
        focus = (high + low) / 2 if low > 0 else 0.0
        distances = (max(low, min(high, math.hypot(dn, de))), focus, low, high)
        candidates = []
        tight = []
        # Include the exact strip axes and diagonals even when the bearing
        # to the nearest cell falls halfway between them.
        bearings = [angle] + [self._angle_rad + math.tau*i/16 for i in range(16)]
        for i, yaw in enumerate(bearings):
            # In narrow fields retry the same rays with less extra clearance.
            # The aircraft inset and actual whole-cell test stay unchanged.
            half_cell = self._coverage.cell_size_m * (abs(math.cos(yaw)) + abs(math.sin(yaw))) / 2
            near_limit = max(0.0, view.near_m + half_cell + 0.08)
            for d in (*distances, near_limit):
                n, e = cell.north_m - d*math.cos(yaw), cell.east_m - d*math.sin(yaw)
                if self._boundary.is_inside_safe(n, e):
                    wp = SearchWaypoint(n, e, self._altitude_m, len(self._waypoints), True,
                                        yaw - self._yaw_offset, cell)
                    (tight if d < low else candidates).append(wp)
                    if not i and d == distances[0] and self._boundary.is_segment_safe(current, wp.as_point()):
                        return wp
        for group in (candidates, tight):
            for wp in sorted(group, key=lambda w: distance_ne_m(current, w.as_point())):
                if self._boundary.is_segment_safe(current, wp.as_point()):
                    return wp
        candidates.extend(tight)
        if candidates and self._boundary.safe_route(current, candidates[0].as_point()):
            return candidates[0]
        return None

    def _next_gap(self, current: LocalPointNE) -> None:
        self._looking_for_pose = False
        unseen = set(self._coverage.unvisited_centers())
        if not unseen:
            return
        # Bound the number of unreachable cells examined on one control tick.
        for _ in range(2):
            self._pending_cells.intersection_update(unseen)
            if not self._pending_cells:
                if self._revisit_passes_done >= self._nav_cfg.max_revisit_passes:
                    return
                self._pending_cells = unseen.copy()
                self._revisit_passes_done += 1
            cell = min(self._pending_cells, key=lambda p: distance_ne_m(current, p))
            self._pending_cells.remove(cell)
            wp = self._viewpoint(current, cell)
            if wp:
                self._waypoints.append(wp)
                self._dwell_frames = self._settling_frames = 0
                return
        self._looking_for_pose = True

    def _maybe_schedule_revisit(self, current_pos: LocalPointNE) -> None:
        if self._vision is not None:
            self._next_gap(current_pos)
            return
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
                        f"reached budget {self._nav_cfg.max_search_time_s:.1f}s. "
                        f"{stats.unvisited_cells} cells unobserved."
                    ),
                )

        if self._asgs is not None:
            asgs_cov = self._asgs.grid.reliable_coverage_ratio()
            pending_cells = self._asgs.grid.pending_cells(include_yellow=True)
            time_est = self._asgs.evaluate_time_budget(current_pos, home_pos, elapsed_search_s)
            if time_est.must_return_now:
                return SearchPlanStatus(
                    outcome=SearchOutcome.BUDGET_TIME_EXHAUSTED,
                    next_waypoint=None,
                    coverage_ratio=asgs_cov,
                    waypoints_completed=self._asgs.current_index,
                    total_waypoints=len(self._waypoints),
                    revisit_passes_done=self._asgs.revisit_passes_done,
                    reason=(
                        f"ASGS time reserve reached ({elapsed_search_s:.1f}s + "
                        f"{time_est.return_reserve_s:.1f}s return >= {time_est.budget_s:.1f}s). "
                        f"{len(pending_cells)} virtual grids pending."
                    ),
                )
            if not pending_cells or asgs_cov >= self._nav_cfg.completion_coverage_ratio:
                return SearchPlanStatus(
                    outcome=SearchOutcome.COMPLETE_COVERAGE_REACHED,
                    next_waypoint=None,
                    coverage_ratio=asgs_cov,
                    waypoints_completed=len(self._waypoints),
                    total_waypoints=len(self._waypoints),
                    revisit_passes_done=self._asgs.revisit_passes_done,
                    reason=f"ASGS multi-grid reliable coverage reached {asgs_cov * 100:.1f}%.",
                )
            if self._asgs.current_index < len(self._waypoints):
                next_asgs_wp = self._waypoints[self._asgs.current_index]
            elif self._asgs._active_viewpoint is not None:
                vp_pt = self._asgs._active_viewpoint[0]
                next_asgs_wp = SearchWaypoint(
                    vp_pt.north_m, vp_pt.east_m, self._altitude_m, len(self._waypoints), is_revisit=True
                )
            else:
                # Probe if any safe shared viewpoint remains
                probe = self._asgs.compute_guidance(current_pos, 0.0, elapsed_search_s)
                if probe is not None:
                    next_asgs_wp = SearchWaypoint(
                        probe.target_north_m,
                        probe.target_east_m,
                        probe.target_alt_m,
                        len(self._waypoints),
                        is_revisit=True,
                    )
                else:
                    return SearchPlanStatus(
                        outcome=SearchOutcome.INCOMPLETE_COVERAGE,
                        next_waypoint=None,
                        coverage_ratio=asgs_cov,
                        waypoints_completed=len(self._waypoints),
                        total_waypoints=len(self._waypoints),
                        revisit_passes_done=self._asgs.revisit_passes_done,
                        reason=f"ASGS completed reachable views ({asgs_cov * 100:.1f}% reliable coverage).",
                    )
            return SearchPlanStatus(
                outcome=SearchOutcome.CONTINUE,
                next_waypoint=next_asgs_wp,
                coverage_ratio=asgs_cov,
                waypoints_completed=self._asgs.current_index,
                total_waypoints=len(self._waypoints),
                revisit_passes_done=self._asgs.revisit_passes_done,
                reason=f"ASGS scanning ({asgs_cov * 100:.1f}% reliable coverage).",
            )

        threshold = 1.0 if self._vision is not None else self._nav_cfg.completion_coverage_ratio
        if next_wp is None and self._looking_for_pose and stats.unvisited_cells:
            return SearchPlanStatus(
                SearchOutcome.CONTINUE, None, stats.coverage_ratio, self._wp_idx,
                len(self._waypoints), self._revisit_passes_done, "Finding a safe view of remaining cells.",
            )
        if next_wp is None and stats.coverage_ratio < threshold:
            return SearchPlanStatus(
                SearchOutcome.INCOMPLETE_COVERAGE, None, stats.coverage_ratio, self._wp_idx,
                len(self._waypoints), self._revisit_passes_done,
                f"Search incomplete. {stats.unvisited_cells}/{stats.total_safe_cells} cells still unobserved.",
            )
        if stats.coverage_ratio >= threshold:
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

        # The actual aircraft may turn early or start on the far side of a notch.
        if self._vision is not None:
            route = self._boundary.safe_route(current_pos, next_wp.as_point())
            if not route:
                return SearchPlanStatus(
                    SearchOutcome.INCOMPLETE_COVERAGE, None, stats.coverage_ratio, self._wp_idx,
                    len(self._waypoints), self._revisit_passes_done,
                    f"No safe route. {stats.unvisited_cells} cells still unobserved.",
                )
            if len(route) > 1:
                p = route[0]
                next_wp = SearchWaypoint(p.north_m, p.east_m, self._altitude_m, next_wp.strip_index, connector=True)

        return SearchPlanStatus(
            outcome=SearchOutcome.CONTINUE,
            next_waypoint=next_wp,
            coverage_ratio=stats.coverage_ratio,
            waypoints_completed=self._wp_idx,
            total_waypoints=len(self._waypoints),
            revisit_passes_done=self._revisit_passes_done,
            reason=f"Flying toward waypoint {self._wp_idx + 1}/{len(self._waypoints)}.",
        )
