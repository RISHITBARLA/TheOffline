"""Track camera observations in local metres, independently of aircraft clearance."""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass

from core.config_loader import CameraConfig, NavigationConfig
from navigation.boundary_manager import BoundaryManager
from navigation.geo import LocalPointNE


@dataclass(frozen=True)
class CoverageStats:
    """Summary of search progress over the safe boundary grid."""

    total_safe_cells: int
    visited_cells: int
    unvisited_cells: int
    coverage_ratio: float


@dataclass(frozen=True)
class CoverageGridSnapshot:
    """Compact immutable snapshot of safe grid cells for HUD overlays."""

    rows: int
    cols: int
    cells: tuple[tuple[int, int, bool], ...]  # (row, col, visited)
    drone_cell: tuple[int, int] | None
    coverage_ratio: float
    min_n_m: float = 0.0
    min_e_m: float = 0.0
    cell_size_m: float = 1.0


@dataclass(frozen=True)
class CameraFootprint:
    """Usable field of view on a flat plane for a level aircraft."""

    near_m: float
    far_m: float
    width_intercept: float
    width_slope: float

    @classmethod
    def project(cls, camera: CameraConfig, height_m: float, usable: float, pitch_deg: float) -> "CameraFootprint":
        pitch = math.radians(pitch_deg)
        half_angle = math.atan(usable * math.tan(math.radians(camera.vfov_deg / 2)))
        # For a forward camera only use the lower half of the below-horizon
        # image band. The upper corners have no finite ground intersection.
        far_angle = pitch + half_angle
        if far_angle >= math.pi / 2:
            far_angle = (pitch - half_angle + math.pi / 2) / 2
        if pitch - half_angle <= -math.pi / 2 or far_angle >= math.pi / 2:
            raise ValueError("Camera footprint misses the ground.")
        half_width = usable * math.tan(math.radians(camera.hfov_deg / 2))
        return cls(height_m * math.tan(pitch - half_angle), height_m * math.tan(far_angle),
                   half_width * height_m * math.cos(pitch), half_width * math.sin(pitch))

    def contains(self, forward: float, right: float) -> bool:
        return (self.near_m <= forward <= self.far_m
                and abs(right) <= self.width_intercept + forward * self.width_slope)

    @property
    def radius_m(self) -> float:
        return max(math.hypot(x, self.width_intercept + x * self.width_slope) for x in (self.near_m, self.far_m))


class CoverageMap:
    """Tracks which safe cells inside the boundary have been observed by the camera."""

    def __init__(
        self,
        boundary: BoundaryManager,
        camera_cfg: CameraConfig,
        nav_cfg: NavigationConfig,
        *,
        whole_field: bool = False,
        required_views: int = 1,
    ) -> None:
        self._whole_field = whole_field
        self._required_views = required_views
        self._last_frame = -math.inf
        self._boundary = boundary
        self._camera_cfg = camera_cfg
        self._cell_size_m = float(nav_cfg.coverage_cell_size_m)
        self._usable_ratio = float(nav_cfg.footprint_usable_ratio)

        min_n, min_e, max_n, max_e = boundary.outer_bounding_box_ne()
        self._min_n = min_n
        self._min_e = min_e
        self._rows = max(1, math.ceil((max_n - min_n) / self._cell_size_m - 1e-8))
        self._cols = max(1, math.ceil((max_e - min_e) / self._cell_size_m - 1e-8))

        self._safe_cells: dict[tuple[int, int], LocalPointNE] = {}
        self._visit_counts: dict[tuple[int, int], int] = {}
        self._last_visit_mono: dict[tuple[int, int], float] = {}
        self._lock = threading.Lock()

        for r in range(self._rows):
            cn = self._min_n + (r + 0.5) * self._cell_size_m
            for c in range(self._cols):
                ce = self._min_e + (c + 0.5) * self._cell_size_m
                # Include even a sliver of the outer fence. Half a diagonal is
                # a conservative bound for any cell intersecting the field.
                inset = boundary.signed_margin_distance_m(cn, ce)
                limit = -(boundary.margin_m + self._cell_size_m / math.sqrt(2)) if whole_field else 0.0
                if inset >= limit - 1e-6:
                    key = (r, c)
                    self._safe_cells[key] = LocalPointNE(cn, ce)
                    self._visit_counts[key] = 0

    @property
    def cell_size_m(self) -> float:
        """Grid cell side length in metres."""
        return self._cell_size_m

    @property
    def total_safe_cells(self) -> int:
        """Total number of safe cells requiring search coverage."""
        return len(self._safe_cells)

    def footprint_dimensions_m(self, altitude_m: float) -> tuple[float, float]:
        """Return usable camera ground footprint ``(forward_len_m, right_width_m)``."""
        if altitude_m <= 0:
            raise ValueError("altitude_m must be > 0.")
        w_right = 2.0 * altitude_m * math.tan(math.radians(self._camera_cfg.hfov_deg / 2.0)) * self._usable_ratio
        h_fwd = 2.0 * altitude_m * math.tan(math.radians(self._camera_cfg.vfov_deg / 2.0)) * self._usable_ratio
        return (h_fwd, w_right)

    def mark_observed(
        self,
        north_m: float,
        east_m: float,
        altitude_m: float,
        yaw_rad: float = 0.0,
        timestamp_mono: float | None = None,
        camera_pitch_deg: float = 0.0,
    ) -> int:
        """Mark all safe cells inside the camera's ground footprint as visited.

        Returns the number of newly visited cells on this update.
        """
        if altitude_m <= 0 or not self._safe_cells:
            return 0

        footprint = CameraFootprint.project(self._camera_cfg, altitude_m, self._usable_ratio, camera_pitch_deg)
        if self._whole_field:
            c, s = math.cos(yaw_rad), math.sin(yaw_rad)
            corners = []
            for f, sign in ((footprint.near_m, -1), (footprint.far_m, -1),
                            (footprint.far_m, 1), (footprint.near_m, 1)):
                r = sign * (footprint.width_intercept + f * footprint.width_slope)
                corners.append((north_m + f*c - r*s, east_m + f*s + r*c))
            return self.mark_frame(tuple(corners), time.monotonic() if timestamp_mono is None else timestamp_mono)
        radius = footprint.radius_m

        r_min = max(0, int(math.floor((north_m - radius - self._min_n) / self._cell_size_m)))
        r_max = min(self._rows - 1, int(math.floor((north_m + radius - self._min_n) / self._cell_size_m)))
        c_min = max(0, int(math.floor((east_m - radius - self._min_e) / self._cell_size_m)))
        c_max = min(self._cols - 1, int(math.floor((east_m + radius - self._min_e) / self._cell_size_m)))

        cos_y = math.cos(yaw_rad)
        sin_y = math.sin(yaw_rad)
        now_mono = time.monotonic() if timestamp_mono is None else timestamp_mono
        newly_visited = 0

        with self._lock:
            for r in range(r_min, r_max + 1):
                for c in range(c_min, c_max + 1):
                    key = (r, c)
                    center = self._safe_cells.get(key)
                    if center is None:
                        continue
                    dn = center.north_m - north_m
                    de = center.east_m - east_m
                    # Project NE offset into body Forward/Right frame
                    body_fwd = dn * cos_y + de * sin_y
                    body_right = -dn * sin_y + de * cos_y
                    if footprint.contains(body_fwd, body_right):
                        if self._visit_counts[key] == 0:
                            newly_visited += 1
                        self._visit_counts[key] += 1
                        self._last_visit_mono[key] = now_mono

        return newly_visited

    def mark_frame(self, corners: tuple[tuple[float, float], ...], stamp: float) -> int:
        """Credit a whole square only when all four corners fit in the projected image."""
        if len(corners) != 4 or not math.isfinite(stamp) or not all(math.isfinite(v) for p in corners for v in p):
            return 0
        ns, es = zip(*corners)
        side = self._cell_size_m
        rows = range(max(0, math.floor((min(ns) - self._min_n) / side)),
                     min(self._rows, math.ceil((max(ns) - self._min_n) / side)))
        cols = range(max(0, math.floor((min(es) - self._min_e) / side)),
                     min(self._cols, math.ceil((max(es) - self._min_e) / side)))
        # Inset each half-plane by the support of a half-cell along its normal.
        planes = []
        for i, (n, e) in enumerate(corners):
            a, b = es[i-1] - e, n - ns[i-1]
            if a * (sum(ns)/4 - n) + b * (sum(es)/4 - e) < 0:
                a, b = -a, -b
            if math.hypot(a, b) < 1e-6 or any(a*(x-n) + b*(y-e) < -1e-6 for x, y in corners):
                return 0
            planes.append((a, b, a*n + b*e + (abs(a)+abs(b)) * side/2))
        added = 0
        with self._lock:
            if stamp <= self._last_frame:
                return 0
            self._last_frame = stamp
            for r in rows:
                for col in cols:
                    key = r, col
                    p = self._safe_cells.get(key)
                    if p is None or self._visit_counts[key] >= self._required_views:
                        continue
                    if all(a*p.north_m + b*p.east_m >= d - 1e-7 for a, b, d in planes):
                        self._visit_counts[key] += 1
                        added += self._visit_counts[key] == self._required_views
                        self._last_visit_mono[key] = stamp
        return added

    def observed(self, center: LocalPointNE) -> bool:
        key = (math.floor((center.north_m - self._min_n) / self._cell_size_m),
               math.floor((center.east_m - self._min_e) / self._cell_size_m))
        with self._lock:
            return self._visit_counts.get(key, 0) >= self._required_views

    def get_stats(self) -> CoverageStats:
        """Return current visited/unvisited counts and coverage ratio [0.0, 1.0]."""
        total = len(self._safe_cells)
        if total == 0:
            return CoverageStats(total_safe_cells=0, visited_cells=0, unvisited_cells=0, coverage_ratio=0.0)
        with self._lock:
            visited = sum(1 for count in self._visit_counts.values() if count >= self._required_views)
        unvisited = total - visited
        return CoverageStats(
            total_safe_cells=total,
            visited_cells=visited,
            unvisited_cells=unvisited,
            coverage_ratio=float(visited) / float(total),
        )

    def unvisited_centers(self) -> list[LocalPointNE]:
        """Return local NE center coordinates of all unvisited safe cells."""
        with self._lock:
            return [
                self._safe_cells[key]
                for key, count in self._visit_counts.items()
                if count < self._required_views
            ]

    def is_complete(self, min_coverage_ratio: float) -> bool:
        """Return True if observed coverage meets or exceeds ``min_coverage_ratio``."""
        return self.get_stats().coverage_ratio >= min_coverage_ratio

    def grid_snapshot(self, current_pos: LocalPointNE | None = None) -> CoverageGridSnapshot:
        """Return a thread-friendly copy of all safe cells and current drone cell."""
        with self._lock:
            cells = tuple(
                (r, c, self._visit_counts.get((r, c), 0) >= self._required_views)
                for (r, c) in sorted(self._safe_cells.keys())
            )
            total = len(self._safe_cells)
            visited = sum(1 for count in self._visit_counts.values() if count >= self._required_views)
            ratio = 0.0 if total == 0 else float(visited) / float(total)
        drone_cell: tuple[int, int] | None = None
        if current_pos is not None:
            r = int(math.floor((current_pos.north_m - self._min_n) / self._cell_size_m))
            c = int(math.floor((current_pos.east_m - self._min_e) / self._cell_size_m))
            if 0 <= r < self._rows and 0 <= c < self._cols:
                drone_cell = (r, c)
        return CoverageGridSnapshot(
            rows=self._rows,
            cols=self._cols,
            cells=cells,
            drone_cell=drone_cell,
            coverage_ratio=ratio,
            min_n_m=self._min_n,
            min_e_m=self._min_e,
            cell_size_m=self._cell_size_m,
        )
