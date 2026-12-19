"""Virtual grid coverage, dynamic geofence analysis, and multi-grid projection for ASGS.

Implements Sections 5, 6, 7, 8, 11, 12, and 13 of Adaptive Stabilized Grid Search:
- Dynamic geofence geometry analysis (orientation, width/length, area, launch pose,
  exclusion zones, obstacles, safety margins).
- Configurable virtual ground-coverage grid (distinct from navigation waypoints).
- Exact 3D camera-frustum back-projection with attitude/altitude/terrain uncertainty
  shrinkage so a single frame simultaneously updates front, left, right, and diagonal
  neighbouring grids within reliable box-detection slant range.
- Strict negative-observation discipline: a cell NEVER turns GREEN merely because the
  drone flew over it, appeared at excessive slant range, or was captured in a blurry /
  low-quality / single unconfirmed frame.
- 7 real-time visual states:
    * grey   : Unscanned
    * blue   : Currently being scanned
    * green  : Reliably scanned negative observation
    * yellow : Needs additional observation (insufficient coverage%, quality, or range)
    * orange : Possible box detected (tentative, unverified)
    * red    : Confirmed box candidate
    * purple : QR code decoded and verified
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
import threading
from typing import Any, Sequence

from core.config_loader import CameraConfig, NavigationConfig, VisionConfig
from navigation.boundary_manager import (
    BoundaryManager,
    point_in_polygon,
    polygon_area_m2,
)
from navigation.geo import LocalPointNE, distance_ne_m, local_ne_to_gps
from vision.box_detection import CameraCalibration
from vision.frame_quality import FrameQualityReport


class GridCellStatus(str, Enum):
    """Exact 7 visual states for real-time ASGS geofence grid colouring."""

    UNSCANNED = "grey"
    SCANNING = "blue"
    SCANNED_CLEAR = "green"
    NEEDS_REOBSERVATION = "yellow"
    POSSIBLE_BOX = "orange"
    CONFIRMED_BOX = "red"
    QR_VERIFIED = "purple"


@dataclass(frozen=True)
class ExclusionZone:
    """Circular or polygonal no-fly / obstacle exclusion region in local NE metres."""

    zone_id: str
    center_ne: LocalPointNE | None = None
    radius_m: float = 0.0
    polygon_ne: tuple[LocalPointNE, ...] = ()

    def contains(self, north_m: float, east_m: float, clearance_m: float = 0.0) -> bool:
        if self.center_ne is not None and self.radius_m > 0.0:
            d = math.hypot(north_m - self.center_ne.north_m, east_m - self.center_ne.east_m)
            return d <= (self.radius_m + max(0.0, clearance_m))
        if len(self.polygon_ne) >= 3:
            return point_in_polygon(north_m, east_m, self.polygon_ne)
        return False


@dataclass(frozen=True)
class GeofenceAnalysis:
    """Dynamic geometric & operational summary of an arbitrary geofence."""

    shape: str
    orientation_rad: float
    orientation_deg: float
    length_m: float
    width_m: float
    total_area_m2: float
    approved_safe_area_m2: float
    safety_margin_m: float
    is_convex: bool
    launch_position_ne: LocalPointNE | None
    safe_anchor_ne: LocalPointNE
    bounding_box_ne: tuple[float, float, float, float]
    exclusion_count: int = 0
    obstacle_count: int = 0


def _convex_hull_ne(points: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    pts = sorted(set(points))
    if len(pts) <= 1:
        return list(pts)

    def _half(seq: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
        hull: list[tuple[float, float]] = []
        for x, y in seq:
            while len(hull) >= 2:
                (ax, ay), (bx, by) = hull[-2], hull[-1]
                if (bx - ax) * (y - ay) - (by - ay) * (x - ax) > 0:
                    break
                hull.pop()
            hull.append((x, y))
        return hull[:-1]

    return _half(pts) + _half(list(reversed(pts)))


def _is_polygon_convex(verts: Sequence[LocalPointNE]) -> bool:
    n = len(verts)
    if n < 3:
        return False
    sign = 0
    for i in range(n):
        a = verts[i]
        b = verts[(i + 1) % n]
        c = verts[(i + 2) % n]
        cross = (b.north_m - a.north_m) * (c.east_m - b.east_m) - (b.east_m - a.east_m) * (c.north_m - b.north_m)
        if abs(cross) > 1e-6:
            cur = 1 if cross > 0 else -1
            if sign == 0:
                sign = cur
            elif sign != cur:
                return False
    return True


def analyze_geofence(
    boundary: BoundaryManager,
    launch_position_ne: LocalPointNE | None = None,
    exclusion_zones: Sequence[ExclusionZone] = (),
    obstacles: Sequence[tuple[float, float, float]] = (),
) -> GeofenceAnalysis:
    """Analyse geofence geometry, orientation, dimensions, area, margins, and exclusions."""
    bbox = boundary.outer_bounding_box_ne()
    if boundary.shape == "circle":
        r_out = boundary.outer_radius_m
        r_safe = boundary.safe_radius_m
        return GeofenceAnalysis(
            shape="circle",
            orientation_rad=0.0,
            orientation_deg=0.0,
            length_m=2.0 * r_out,
            width_m=2.0 * r_out,
            total_area_m2=math.pi * r_out * r_out,
            approved_safe_area_m2=math.pi * max(0.0, r_safe) ** 2,
            safety_margin_m=boundary.margin_m,
            is_convex=True,
            launch_position_ne=launch_position_ne,
            safe_anchor_ne=boundary.safe_anchor,
            bounding_box_ne=bbox,
            exclusion_count=len(exclusion_zones),
            obstacle_count=len(obstacles),
        )

    verts = boundary.local_vertices
    total_area = polygon_area_m2(verts)
    hull = _convex_hull_ne([(v.north_m, v.east_m) for v in verts])
    best_angle = 0.0
    best_width = float("inf")
    best_length = 0.0
    if len(hull) >= 2:
        for i in range(len(hull)):
            p0 = hull[i - 1]
            p1 = hull[i]
            ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0]) % math.pi
            ca, sa = math.cos(ang), math.sin(ang)
            us = [n * ca + e * sa for n, e in hull]
            vs = [-n * sa + e * ca for n, e in hull]
            w_span = max(vs) - min(vs)
            l_span = max(us) - min(us)
            if w_span < best_width:
                best_width = w_span
                best_length = l_span
                best_angle = ang
    else:
        best_width = bbox[3] - bbox[1]
        best_length = bbox[2] - bbox[0]

    # Estimate approved safe flight area via fine grid sampling
    min_n, min_e, max_n, max_e = bbox
    sample_step = max(0.5, min(best_width, best_length) / 30.0) if best_width > 0 else 1.0
    safe_hits = 0
    n_cur = min_n + 0.5 * sample_step
    while n_cur <= max_n:
        e_cur = min_e + 0.5 * sample_step
        while e_cur <= max_e:
            if boundary.is_inside_safe(n_cur, e_cur):
                if not any(z.contains(n_cur, e_cur) for z in exclusion_zones):
                    if not any(math.hypot(n_cur - on, e_cur - oe) <= orad for on, oe, orad in obstacles):
                        safe_hits += 1
            e_cur += sample_step
        n_cur += sample_step
    safe_area = min(total_area, safe_hits * (sample_step ** 2))

    return GeofenceAnalysis(
        shape="polygon",
        orientation_rad=best_angle,
        orientation_deg=round(math.degrees(best_angle), 2),
        length_m=round(best_length, 3),
        width_m=round(best_width, 3),
        total_area_m2=round(total_area, 2),
        approved_safe_area_m2=round(safe_area, 2),
        safety_margin_m=boundary.margin_m,
        is_convex=_is_polygon_convex(verts),
        launch_position_ne=launch_position_ne,
        safe_anchor_ne=boundary.safe_anchor,
        bounding_box_ne=bbox,
        exclusion_count=len(exclusion_zones),
        obstacle_count=len(obstacles),
    )


@dataclass
class VirtualGridCell:
    """Rich ground-coverage cell state for ASGS (distinct from flight waypoints)."""

    cell_id: str
    row: int
    col: int
    center_ne: LocalPointNE
    center_gps: tuple[float, float]
    bounds_ne: tuple[float, float, float, float]  # (min_n, min_e, max_n, max_e)
    corners_gps: tuple[tuple[float, float], ...]
    flyable_center: bool
    coverage_pct: float = 0.0
    status: GridCellStatus = GridCellStatus.UNSCANNED
    valid_observations: int = 0
    total_observations: int = 0
    last_observation_mono: float | None = None
    image_quality_score: float = 0.0
    box_confidence: float = 0.0
    qr_verification_status: str = "unverified"
    qr_payload: str | None = None
    best_slant_range_m: float | None = None
    best_box_pixels: float = 0.0
    last_sector: str | None = None
    unobservable_from_safe: bool = False
    _subcell_valid_mask: int = field(default=0, repr=False)
    _subcell_seen_mask: int = field(default=0, repr=False)


@dataclass(frozen=True)
class ASGSGridConfig:
    """Configurable thresholds governing virtual grid resolution and negative confirmation."""

    cell_size_m: float = 2.5
    min_valid_views: int = 2
    min_view_interval_s: float = 0.18
    min_coverage_pct_for_clear: float = 77.0  # >= 7 of 9 (77.8%) 3x3 sub-points reliably covered
    min_quality_score: float = 0.55
    min_box_pixels: float = 14.0
    altitude_uncertainty_m: float = 0.25
    attitude_uncertainty_deg: float = 2.0
    active_scan_ttl_s: float = 0.45


@dataclass(frozen=True)
class FrameMultiGridUpdate:
    """Per-frame summary of simultaneous multi-grid observation across sectors."""

    visible_cell_ids: tuple[str, ...]
    front_cell_ids: tuple[str, ...]
    left_cell_ids: tuple[str, ...]
    right_cell_ids: tuple[str, ...]
    newly_cleared_count: int
    downgraded_yellow_count: int


def effective_detection_footprint_m(
    camera_cfg: CameraConfig,
    vision_cfg: VisionConfig,
    nav_cfg: NavigationConfig,
    altitude_m: float,
    min_box_pixels: float = 14.0,
    frame_width: int = 640,
    frame_height: int = 480,
) -> tuple[float, float, float, float]:
    """Return ``(near_m, reliable_far_m, near_width_m, max_reliable_slant_m)`` at ``altitude_m``.

    Caps the far ground distance by the slant range where ``min(box_length_m, box_width_m)``
    projects to at least ``min_box_pixels`` on the detector stream.
    """
    h_eff = max(0.5, altitude_m - vision_cfg.box_height_m)
    pitch = math.radians(abs(vision_cfg.camera_pitch_deg))
    usable = nav_cfg.footprint_usable_ratio
    half_v = math.atan(usable * math.tan(math.radians(camera_cfg.vfov_deg / 2.0)))
    half_h = usable * math.tan(math.radians(camera_cfg.hfov_deg / 2.0))

    near_m = max(0.0, h_eff * math.tan(max(0.0, pitch - half_v)))
    geom_far_m = (
        h_eff * math.tan(min(math.radians(82.0), pitch + half_v))
        if (pitch + half_v) < math.radians(82.0)
        else h_eff * 6.5
    )

    fx = float(frame_width) / (2.0 * math.tan(math.radians(camera_cfg.hfov_deg / 2.0)))
    fy = float(frame_height) / (2.0 * math.tan(math.radians(camera_cfg.vfov_deg / 2.0)))
    f_avg = 0.5 * (fx + fy)
    min_box_m = min(vision_cfg.box_length_m, vision_cfg.box_width_m)
    max_slant_m = (min_box_m * f_avg) / max(4.0, float(min_box_pixels))
    max_horiz_by_px = math.sqrt(max(0.25, max_slant_m * max_slant_m - h_eff * h_eff)) if max_slant_m > h_eff else near_m
    reliable_far_m = max(near_m + 0.4, min(geom_far_m, max_horiz_by_px))

    near_slant = math.hypot(h_eff, near_m)
    near_width_m = 2.0 * half_h * near_slant
    return (near_m, reliable_far_m, near_width_m, max_slant_m)


def project_ground_point_to_camera(
    dn_m: float,
    de_m: float,
    height_above_plane_m: float,
    *,
    roll_rad: float,
    pitch_rad: float,
    yaw_rad: float,
    camera_pitch_deg: float,
    camera_yaw_offset_deg: float,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> tuple[float, float, float, float, float] | None:
    """Exact inverse of ``estimate_ground_offset_m``: project NED offset onto camera image.

    Returns ``(px, py, slant_range_m, body_fwd_m, body_right_m)`` or ``None`` if behind camera.
    """
    if height_above_plane_m <= 0.05:
        return None
    cy_w, sy_w = math.cos(yaw_rad), math.sin(yaw_rad)
    # Level horizon frame (forward, right, down)
    x2 = dn_m * cy_w + de_m * sy_w
    y1 = -dn_m * sy_w + de_m * cy_w
    z2 = height_above_plane_m

    # Undo aircraft pitch & roll
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    cr, sr = math.cos(roll_rad), math.sin(roll_rad)
    body_x = cp * x2 - sp * z2
    z1 = sp * x2 + cp * z2
    body_y = cr * y1 + sr * z1
    body_z = -sr * y1 + cr * z1

    # Undo camera mount yaw offset
    if camera_yaw_offset_deg != 0.0:
        th = math.radians(camera_yaw_offset_deg)
        ct, st = math.cos(th), math.sin(th)
        pitched_x = body_x * ct + body_y * st
        pitched_y = -body_x * st + body_y * ct
    else:
        pitched_x, pitched_y = body_x, body_y
    pitched_z = body_z

    # Undo camera mount pitch (0 = nadir, +45 = tilted forward from nadir)
    if camera_pitch_deg != 0.0:
        mp = math.radians(camera_pitch_deg)
        cmp, smp = math.cos(mp), math.sin(mp)
        cam_fwd = cmp * pitched_x - smp * pitched_z
        cam_down = smp * pitched_x + cmp * pitched_z
    else:
        cam_fwd = pitched_x
        cam_down = pitched_z
    cam_right = pitched_y

    if cam_down <= 0.08:
        return None

    px = cx + (cam_right / cam_down) * fx
    py = cy - (cam_fwd / cam_down) * fy
    slant_m = math.sqrt(dn_m * dn_m + de_m * de_m + height_above_plane_m * height_above_plane_m)
    return (px, py, slant_m, x2, y1)


# 3x3 sub-cell quadrature offsets in [-0.35, 0.0, +0.35] * cell_size_m
_SUBCELL_OFFSETS: tuple[tuple[float, float], ...] = tuple(
    (rn, ce) for rn in (-0.34, 0.0, 0.34) for ce in (-0.34, 0.0, 0.34)
)


class ASGSGridManager:
    """Manages virtual search cells, simultaneous multi-grid scanning, and 7-state colouring."""

    def __init__(
        self,
        boundary: BoundaryManager,
        camera_cfg: CameraConfig,
        vision_cfg: VisionConfig,
        nav_cfg: NavigationConfig,
        *,
        calibration: CameraCalibration | None = None,
        grid_cfg: ASGSGridConfig | None = None,
        launch_position_ne: LocalPointNE | None = None,
        exclusion_zones: Sequence[ExclusionZone] = (),
        obstacles: Sequence[tuple[float, float, float]] = (),
    ) -> None:
        self._boundary = boundary
        self._camera_cfg = camera_cfg
        self._vision_cfg = vision_cfg
        self._nav_cfg = nav_cfg
        self._calib = calibration
        self._exclusions = tuple(exclusion_zones)
        self._obstacles = tuple(obstacles)
        self._lock = threading.Lock()

        nom_alt = float(nav_cfg.search_altitude_m or 5.5)
        cfg_in = grid_cfg or ASGSGridConfig(
            cell_size_m=float(getattr(nav_cfg, "asgs_grid_size_m", 2.5)),
            min_valid_views=int(getattr(nav_cfg, "asgs_min_valid_views", 2)),
            min_quality_score=float(getattr(nav_cfg, "asgs_min_quality_score", 0.55)),
            min_box_pixels=float(getattr(nav_cfg, "asgs_min_box_pixels", 14.0)),
        )
        near_m, far_m, near_w_m, max_slant_m = effective_detection_footprint_m(
            camera_cfg,
            vision_cfg,
            nav_cfg,
            nom_alt,
            min_box_pixels=cfg_in.min_box_pixels,
            frame_width=camera_cfg.low_res_width,
            frame_height=camera_cfg.low_res_height,
        )
        # Clamp virtual cell size to experimentally viable single-frame detection footprint
        max_viable_cell = max(1.0, min(near_w_m * 0.85, (far_m - near_m) * 0.85, 5.0))
        eff_cell_size = max(1.0, min(float(cfg_in.cell_size_m), max_viable_cell))
        self._cfg = ASGSGridConfig(
            cell_size_m=round(eff_cell_size, 3),
            min_valid_views=max(1, cfg_in.min_valid_views),
            min_view_interval_s=cfg_in.min_view_interval_s,
            min_coverage_pct_for_clear=cfg_in.min_coverage_pct_for_clear,
            min_quality_score=cfg_in.min_quality_score,
            min_box_pixels=cfg_in.min_box_pixels,
            altitude_uncertainty_m=cfg_in.altitude_uncertainty_m,
            attitude_uncertainty_deg=cfg_in.attitude_uncertainty_deg,
            active_scan_ttl_s=cfg_in.active_scan_ttl_s,
        )
        self._footprint_bounds = (near_m, far_m, near_w_m, max_slant_m)
        self._analysis = analyze_geofence(
            boundary,
            launch_position_ne=launch_position_ne,
            exclusion_zones=self._exclusions,
            obstacles=self._obstacles,
        )

        min_n, min_e, max_n, max_e = boundary.outer_bounding_box_ne()
        self._min_n = min_n
        self._min_e = min_e
        s = self._cfg.cell_size_m
        self._rows = max(1, math.ceil((max_n - min_n) / s - 1e-8))
        self._cols = max(1, math.ceil((max_e - min_e) / s - 1e-8))

        self._cells: dict[tuple[int, int], VirtualGridCell] = {}
        self._id_to_key: dict[str, tuple[int, int]] = {}
        self._active_scanning_keys: set[tuple[int, int]] = set()
        self._last_scan_mono: float = -math.inf
        self._valid_frame_count: int = 0
        self._rejected_frame_count: int = 0

        for r in range(self._rows):
            c_min_n = min_n + r * s
            c_max_n = c_min_n + s
            cn = 0.5 * (c_min_n + c_max_n)
            for c in range(self._cols):
                c_min_e = min_e + c * s
                c_max_e = c_min_e + s
                ce = 0.5 * (c_min_e + c_max_e)
                # Cell belongs to virtual search grid if its center lies inside outer geofence
                # and is not inside an exclusion/obstacle zone.
                if not boundary.is_inside_outer(cn, ce):
                    continue
                if any(z.contains(cn, ce) for z in self._exclusions):
                    continue
                if any(math.hypot(cn - on, ce - oe) <= orad for on, oe, orad in self._obstacles):
                    continue
                cid = f"G_r{r:03d}_c{c:03d}"
                cgps = local_ne_to_gps(cn, ce, boundary.origin)
                corners_gps = (
                    local_ne_to_gps(c_min_n, c_min_e, boundary.origin),
                    local_ne_to_gps(c_min_n, c_max_e, boundary.origin),
                    local_ne_to_gps(c_max_n, c_max_e, boundary.origin),
                    local_ne_to_gps(c_max_n, c_min_e, boundary.origin),
                )
                flyable = boundary.is_inside_safe(cn, ce)
                cell = VirtualGridCell(
                    cell_id=cid,
                    row=r,
                    col=c,
                    center_ne=LocalPointNE(cn, ce),
                    center_gps=cgps,
                    bounds_ne=(round(c_min_n, 3), round(c_min_e, 3), round(c_max_n, 3), round(c_max_e, 3)),
                    corners_gps=corners_gps,
                    flyable_center=flyable,
                )
                self._cells[(r, c)] = cell
                self._id_to_key[cid] = (r, c)

    @property
    def analysis(self) -> GeofenceAnalysis:
        return self._analysis

    @property
    def config(self) -> ASGSGridConfig:
        return self._cfg

    @property
    def cell_size_m(self) -> float:
        return self._cfg.cell_size_m

    @property
    def total_cells(self) -> int:
        return len(self._cells)

    @property
    def footprint_bounds_m(self) -> tuple[float, float, float, float]:
        """Return ``(near_m, reliable_far_m, near_width_m, max_reliable_slant_m)``."""
        return self._footprint_bounds

    def cell_key_at(self, north_m: float, east_m: float) -> tuple[int, int] | None:
        r = int(math.floor((north_m - self._min_n) / self._cfg.cell_size_m))
        c = int(math.floor((east_m - self._min_e) / self._cfg.cell_size_m))
        return (r, c) if (r, c) in self._cells else None

    def get_cell(self, cell_id: str) -> VirtualGridCell | None:
        with self._lock:
            key = self._id_to_key.get(cell_id)
            return None if key is None else self._cells.get(key)

    def _intrinsics(self, width: int, height: int) -> tuple[float, float, float, float]:
        if self._calib is not None:
            return self._calib.scaled_intrinsics(width, height)
        fx = float(width) / (2.0 * math.tan(math.radians(self._camera_cfg.hfov_deg / 2.0)))
        fy = float(height) / (2.0 * math.tan(math.radians(self._camera_cfg.vfov_deg / 2.0)))
        return (fx, fy, 0.5 * width, 0.5 * height)

    def observe_frame(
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
        travel_heading_rad: float | None = None,
    ) -> FrameMultiGridUpdate:
        """Simultaneously evaluate all ground virtual grids visible in one camera frame.

        - Classifies visible grids into Front, Left-neighbour, and Right-neighbour sectors
          relative to ``travel_heading_rad`` (or ``yaw_rad`` if stationary).
        - Applies pose/altitude uncertainty shrinkage to the usable image margin.
        - Rejects distant views where expected box pixels < ``min_box_pixels`` from turning
          GREEN (marks them YELLOW so the planner knows closer observation is required).
        - Downgrades blurry / overexposed / high-yaw-rate frames to YELLOW instead of GREEN.
        """
        h_plane = altitude_m - self._vision_cfg.box_height_m
        if h_plane <= 0.25 or not self._cells or frame_width <= 0 or frame_height <= 0:
            return FrameMultiGridUpdate((), (), (), (), 0, 0)

        fx, fy, cx, cy = self._intrinsics(frame_width, frame_height)
        f_avg = 0.5 * (fx + fy)
        min_box_m = min(self._vision_cfg.box_length_m, self._vision_cfg.box_width_m)

        # Uncertainty margin in pixels: accounts for attitude + altitude/terrain uncertainty
        att_unc_px = math.radians(self._cfg.attitude_uncertainty_deg) * f_avg
        alt_unc_ratio = min(0.10, self._cfg.altitude_uncertainty_m / max(1.0, h_plane))
        base_inset_x = 0.5 * (1.0 - self._nav_cfg.footprint_usable_ratio) * frame_width
        base_inset_y = 0.5 * (1.0 - self._nav_cfg.footprint_usable_ratio) * frame_height
        inset_x = min(0.35 * frame_width, base_inset_x + 0.5 * att_unc_px + alt_unc_ratio * frame_width * 0.25)
        inset_y = min(0.35 * frame_height, base_inset_y + 0.5 * att_unc_px + alt_unc_ratio * frame_height * 0.25)
        min_px_x, max_px_x = inset_x, frame_width - inset_x
        min_px_y, max_px_y = inset_y, frame_height - inset_y

        # Search bounding box around drone out to generous geometric horizon
        max_search_r = max(12.0, h_plane * 5.0)
        s = self._cfg.cell_size_m
        r0 = max(0, int(math.floor((drone_north_m - max_search_r - self._min_n) / s)))
        r1 = min(self._rows - 1, int(math.ceil((drone_north_m + max_search_r - self._min_n) / s)))
        c0 = max(0, int(math.floor((drone_east_m - max_search_r - self._min_e) / s)))
        c1 = min(self._cols - 1, int(math.ceil((drone_east_m + max_search_r - self._min_e) / s)))

        ref_heading = yaw_rad if travel_heading_rad is None else travel_heading_rad
        ch_ref, sh_ref = math.cos(ref_heading), math.sin(ref_heading)

        visible_ids: list[str] = []
        front_ids: list[str] = []
        left_ids: list[str] = []
        right_ids: list[str] = []
        newly_cleared = 0
        downgraded_yellow = 0
        new_scanning_keys: set[tuple[int, int]] = set()

        with self._lock:
            if quality.usable_for_negative_coverage:
                self._valid_frame_count += 1
            else:
                self._rejected_frame_count += 1

            # Clear previous transient BLUE scanning highlights back to GREY/YELLOW if not finalized
            for old_key in list(self._active_scanning_keys):
                old_cell = self._cells.get(old_key)
                if old_cell is not None and old_cell.status == GridCellStatus.SCANNING:
                    old_cell.status = (
                        GridCellStatus.NEEDS_REOBSERVATION
                        if old_cell._subcell_seen_mask != 0
                        else GridCellStatus.UNSCANNED
                    )
            self._active_scanning_keys.clear()
            self._last_scan_mono = timestamp_mono

            for r in range(r0, r1 + 1):
                for c in range(c0, c1 + 1):
                    key = (r, c)
                    cell = self._cells.get(key)
                    if cell is None:
                        continue

                    # Evaluate 3x3 sub-cell points for accurate partial/full coverage
                    center_proj = project_ground_point_to_camera(
                        cell.center_ne.north_m - drone_north_m,
                        cell.center_ne.east_m - drone_east_m,
                        h_plane,
                        roll_rad=roll_rad,
                        pitch_rad=pitch_rad,
                        yaw_rad=yaw_rad,
                        camera_pitch_deg=self._vision_cfg.camera_pitch_deg,
                        camera_yaw_offset_deg=self._vision_cfg.camera_yaw_offset_deg,
                        fx=fx,
                        fy=fy,
                        cx=cx,
                        cy=cy,
                    )
                    if center_proj is None:
                        continue
                    _, _, center_slant_m, _, _ = center_proj

                    vis_mask = 0
                    for bit_idx, (off_n, off_e) in enumerate(_SUBCELL_OFFSETS):
                        pn = cell.center_ne.north_m + off_n * s
                        pe = cell.center_ne.east_m + off_e * s
                        proj = project_ground_point_to_camera(
                            pn - drone_north_m,
                            pe - drone_east_m,
                            h_plane,
                            roll_rad=roll_rad,
                            pitch_rad=pitch_rad,
                            yaw_rad=yaw_rad,
                            camera_pitch_deg=self._vision_cfg.camera_pitch_deg,
                            camera_yaw_offset_deg=self._vision_cfg.camera_yaw_offset_deg,
                            fx=fx,
                            fy=fy,
                            cx=cx,
                            cy=cy,
                        )
                        if proj is None:
                            continue
                        px, py, _, _, _ = proj
                        if min_px_x <= px <= max_px_x and min_px_y <= py <= max_px_y:
                            vis_mask |= 1 << bit_idx

                    if vis_mask == 0:
                        continue

                    visible_ids.append(cell.cell_id)
                    cell.total_observations += 1

                    # Sector classification relative to travel direction (front / left / right neighbour)
                    dn_t = cell.center_ne.north_m - drone_north_m
                    de_t = cell.center_ne.east_m - drone_east_m
                    along_t = dn_t * ch_ref + de_t * sh_ref
                    right_t = -dn_t * sh_ref + de_t * ch_ref
                    bearing_rel = math.atan2(right_t, max(0.05, along_t))
                    if abs(bearing_rel) <= math.radians(20.0):
                        sector = "front"
                        front_ids.append(cell.cell_id)
                    elif bearing_rel < 0.0:
                        sector = "left"
                        left_ids.append(cell.cell_id)
                    else:
                        sector = "right"
                        right_ids.append(cell.cell_id)
                    cell.last_sector = sector

                    # Effective target pixel resolution check at this cell's exact 3D slant range
                    box_px = (min_box_m * f_avg) / max(0.2, center_slant_m)
                    cell.best_slant_range_m = (
                        center_slant_m
                        if cell.best_slant_range_m is None
                        else min(cell.best_slant_range_m, center_slant_m)
                    )
                    cell.best_box_pixels = max(cell.best_box_pixels, round(box_px, 2))
                    cell._subcell_seen_mask |= vis_mask

                    in_reliable_range = box_px >= self._cfg.min_box_pixels
                    frame_sub_pct = (100.0 * bin(vis_mask).count("1")) / 9.0
                    distinct_interval = (
                        cell.last_observation_mono is None
                        or (timestamp_mono - cell.last_observation_mono) >= self._cfg.min_view_interval_s
                    )

                    # High-priority positive states (ORANGE/RED/PURPLE) are never overwritten by negative scans
                    high_priority_positive = cell.status in {
                        GridCellStatus.POSSIBLE_BOX,
                        GridCellStatus.CONFIRMED_BOX,
                        GridCellStatus.QR_VERIFIED,
                    }

                    if quality.usable_for_negative_coverage and in_reliable_range and frame_sub_pct >= 33.0:
                        cell._subcell_valid_mask |= vis_mask
                        cell.coverage_pct = round((100.0 * bin(cell._subcell_valid_mask).count("1")) / 9.0, 1)
                        cell.image_quality_score = round(
                            max(cell.image_quality_score, quality.quality_score), 3
                        )
                        if distinct_interval:
                            cell.valid_observations += 1
                            cell.last_observation_mono = timestamp_mono

                        was_clear = cell.status == GridCellStatus.SCANNED_CLEAR
                        if not high_priority_positive:
                            if (
                                cell.valid_observations >= self._cfg.min_valid_views
                                and cell.coverage_pct >= self._cfg.min_coverage_pct_for_clear
                                and cell.image_quality_score >= self._cfg.min_quality_score
                            ):
                                cell.status = GridCellStatus.SCANNED_CLEAR
                                if not was_clear:
                                    newly_cleared += 1
                            else:
                                # Currently under active valid observation -> BLUE until finalized
                                cell.status = GridCellStatus.SCANNING
                                new_scanning_keys.add(key)
                    else:
                        # Visible, but either too distant (box_px < min), blurry/poor quality, or tiny sliver:
                        # NEVER turn GREEN — mark YELLOW (or transient BLUE if clean & in range)
                        if cell.status not in {GridCellStatus.SCANNED_CLEAR} and not high_priority_positive:
                            cell.coverage_pct = max(
                                cell.coverage_pct,
                                round(0.5 * (100.0 * bin(cell._subcell_seen_mask).count("1")) / 9.0, 1),
                            )
                            cell.image_quality_score = round(
                                max(cell.image_quality_score, 0.5 * quality.quality_score), 3
                            )
                            cell.status = GridCellStatus.NEEDS_REOBSERVATION
                            downgraded_yellow += 1

            self._active_scanning_keys = new_scanning_keys

        return FrameMultiGridUpdate(
            visible_cell_ids=tuple(visible_ids),
            front_cell_ids=tuple(front_ids),
            left_cell_ids=tuple(left_ids),
            right_cell_ids=tuple(right_ids),
            newly_cleared_count=newly_cleared,
            downgraded_yellow_count=downgraded_yellow,
        )

    def mark_box_candidate(
        self,
        north_m: float,
        east_m: float,
        *,
        confidence: float,
        confirmed: bool,
        timestamp_mono: float,
    ) -> str | None:
        """Mark the grid cell containing ``(north_m, east_m)`` as ORANGE (tentative) or RED (confirmed)."""
        key = self.cell_key_at(north_m, east_m)
        if key is None:
            # Snap to nearest virtual cell if box lies slightly on boundary edge
            with self._lock:
                if not self._cells:
                    return None
                key = min(
                    self._cells.keys(),
                    key=lambda k: distance_ne_m(self._cells[k].center_ne, LocalPointNE(north_m, east_m)),
                )
                if distance_ne_m(self._cells[key].center_ne, LocalPointNE(north_m, east_m)) > 2.0 * self._cfg.cell_size_m:
                    return None
        with self._lock:
            cell = self._cells[key]
            cell.box_confidence = round(max(cell.box_confidence, float(confidence)), 3)
            cell.last_observation_mono = timestamp_mono
            if cell.status != GridCellStatus.QR_VERIFIED:
                if confirmed:
                    cell.status = GridCellStatus.CONFIRMED_BOX
                elif cell.status != GridCellStatus.CONFIRMED_BOX:
                    cell.status = GridCellStatus.POSSIBLE_BOX
            return cell.cell_id

    def clear_false_or_decoy_box(self, north_m: float, east_m: float, *, invalid_qr: bool = False) -> None:
        """Downgrade a decoy/rejected box cell so search can continue cleanly."""
        key = self.cell_key_at(north_m, east_m)
        if key is None:
            return
        with self._lock:
            cell = self._cells.get(key)
            if cell is None:
                return
            if invalid_qr:
                cell.qr_verification_status = "invalid_payload"
                # Decoy box is a confirmed negative for the target QR -> mark SCANNED_CLEAR
                cell.status = GridCellStatus.SCANNED_CLEAR
            elif cell.status in {GridCellStatus.POSSIBLE_BOX, GridCellStatus.CONFIRMED_BOX}:
                cell.status = GridCellStatus.NEEDS_REOBSERVATION

    def mark_qr_status(
        self,
        north_m: float,
        east_m: float,
        *,
        verified: bool,
        payload: str | None = None,
        unreadable: bool = False,
    ) -> str | None:
        """Update QR verification state; sets PURPLE only when decoded & verified against mission rule."""
        key = self.cell_key_at(north_m, east_m)
        with self._lock:
            if key is None and self._cells:
                key = min(
                    self._cells.keys(),
                    key=lambda k: distance_ne_m(self._cells[k].center_ne, LocalPointNE(north_m, east_m)),
                )
            if key is None:
                return None
            cell = self._cells[key]
            if verified:
                cell.qr_verification_status = "verified"
                cell.qr_payload = payload
                cell.status = GridCellStatus.QR_VERIFIED
            elif unreadable:
                # Section 12: An unreadable QR MUST remain an unverified observation (never purple/green)
                if cell.qr_verification_status != "verified":
                    cell.qr_verification_status = "unreadable"
                    if cell.status not in {GridCellStatus.CONFIRMED_BOX, GridCellStatus.POSSIBLE_BOX}:
                        cell.status = GridCellStatus.NEEDS_REOBSERVATION
            return cell.cell_id

    def mark_unobservable(self, cell_id: str) -> None:
        """Flag a cell that cannot be observed reliably from any safe pose inside the geofence."""
        with self._lock:
            key = self._id_to_key.get(cell_id)
            if key is not None and key in self._cells:
                self._cells[key].unobservable_from_safe = True

    def pending_cells(self, include_yellow: bool = True) -> list[VirtualGridCell]:
        """Return cells still needing reliable observation (GREY, BLUE, and optionally YELLOW)."""
        target_states = {GridCellStatus.UNSCANNED, GridCellStatus.SCANNING}
        if include_yellow:
            target_states.add(GridCellStatus.NEEDS_REOBSERVATION)
        with self._lock:
            return [
                cell
                for cell in self._cells.values()
                if cell.status in target_states and not cell.unobservable_from_safe
            ]

    def sector_needs_observation(
        self,
        drone_pos: LocalPointNE,
        travel_heading_rad: float,
        *,
        max_range_m: float,
    ) -> dict[str, int]:
        """Count unscanned/uncertain cells in Front, Left, and Right neighbouring sectors.

        Enables ASGS to skip unnecessary yaw rotations when left/right neighbours are already GREEN.
        """
        counts = {"front": 0, "left": 0, "right": 0}
        ch, sh = math.cos(travel_heading_rad), math.sin(travel_heading_rad)
        need_states = {
            GridCellStatus.UNSCANNED,
            GridCellStatus.SCANNING,
            GridCellStatus.NEEDS_REOBSERVATION,
            GridCellStatus.POSSIBLE_BOX,
        }
        with self._lock:
            for cell in self._cells.values():
                if cell.status not in need_states or cell.unobservable_from_safe:
                    continue
                dn = cell.center_ne.north_m - drone_pos.north_m
                de = cell.center_ne.east_m - drone_pos.east_m
                dist = math.hypot(dn, de)
                if dist > max_range_m or dist < 0.4:
                    continue
                along = dn * ch + de * sh
                if along < -0.5 * self._cfg.cell_size_m:
                    continue
                right = -dn * sh + de * ch
                ang = math.atan2(right, max(0.1, along))
                if abs(ang) <= math.radians(20.0):
                    counts["front"] += 1
                elif abs(ang) <= math.radians(68.0):
                    if ang < 0.0:
                        counts["left"] += 1
                    else:
                        counts["right"] += 1
        return counts

    def reliable_coverage_ratio(self) -> float:
        """Fraction of total virtual cells reliably resolved (GREEN, RED, or PURPLE)."""
        with self._lock:
            total = len(self._cells)
            if total == 0:
                return 0.0
            resolved = sum(
                1
                for c in self._cells.values()
                if c.status
                in {
                    GridCellStatus.SCANNED_CLEAR,
                    GridCellStatus.CONFIRMED_BOX,
                    GridCellStatus.QR_VERIFIED,
                }
            )
            return float(resolved) / float(total)

    def get_metrics(self) -> dict[str, Any]:
        """Return measurable ASGS coverage, quality, and repeat-observation statistics."""
        with self._lock:
            total = len(self._cells)
            by_color = {st.value: 0 for st in GridCellStatus}
            repeated_obs = 0
            unobs = 0
            for c in self._cells.values():
                by_color[c.status.value] += 1
                if c.total_observations > self._cfg.min_valid_views:
                    repeated_obs += c.total_observations - self._cfg.min_valid_views
                if c.unobservable_from_safe:
                    unobs += 1
            total_frames = self._valid_frame_count + self._rejected_frame_count
            valid_img_pct = (100.0 * self._valid_frame_count / total_frames) if total_frames > 0 else 100.0
            reliable_resolved = (
                by_color[GridCellStatus.SCANNED_CLEAR.value]
                + by_color[GridCellStatus.CONFIRMED_BOX.value]
                + by_color[GridCellStatus.QR_VERIFIED.value]
            )
            cov_pct = (100.0 * reliable_resolved / total) if total > 0 else 0.0
        return {
            "total_cells": total,
            "cell_size_m": self._cfg.cell_size_m,
            "reliable_coverage_pct": round(cov_pct, 1),
            "status_counts": by_color,
            "unobservable_cells": unobs,
            "repeated_observations": repeated_obs,
            "valid_frames": self._valid_frame_count,
            "rejected_frames": self._rejected_frame_count,
            "valid_image_pct": round(valid_img_pct, 1),
        }

    def serialize_for_gcs(self) -> list[list[Any]]:
        """Compact per-cell array for Web GCS real-time 7-colour rendering.

        Format per entry: ``[north_m, east_m, color_status, coverage_pct, quality_score, cell_id]``.
        """
        with self._lock:
            return [
                [
                    round(c.center_ne.north_m, 2),
                    round(c.center_ne.east_m, 2),
                    c.status.value,
                    round(c.coverage_pct, 0),
                    round(c.image_quality_score, 2),
                    c.cell_id,
                ]
                for _, c in sorted(self._cells.items())
            ]
