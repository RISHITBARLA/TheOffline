"""Search boundary loader, inward safety margin, and inside/outside checks.

Supports both:
- GPS ``polygon`` (any simple polygon, convex or concave, minimum 3 vertices)
- GPS ``circle`` (center lat/lon + radius_m)

Converted to local North/East metres via ``navigation.geo``. For arbitrary
polygons, the inward safety margin is evaluated exactly using point-in-polygon
plus minimum distance to every boundary edge, avoiding vertex-inset inversion
artifacts on sharp or concave corners.
"""

from __future__ import annotations

import heapq
import math
from functools import cached_property
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from core.config_loader import ConfigError, load_json_file
from navigation.geo import GeoOrigin, LocalPointNE, gps_to_local_ne, validate_lat_lon


class BoundaryError(Exception):
    """Raised when boundary geometry or safety margin checks fail."""


@dataclass(frozen=True)
class BoundaryDefinition:
    """Validated GPS boundary specification from ``config/boundary.json``."""

    shape: str  # "polygon" or "circle"
    polygon_vertices_gps: tuple[tuple[float, float], ...] = ()
    circle_center_gps: tuple[float, float] | None = None
    circle_radius_m: float | None = None
    grid_meta: dict[str, Any] | None = field(default=None, compare=False)


def load_boundary_definition(path: str | Path = "config/boundary.json") -> BoundaryDefinition:
    """Load and validate ``config/boundary.json``, failing loudly if TODOs are unset."""
    raw = load_json_file(Path(path))
    shape = raw.get("shape")
    if shape is None:
        raise ConfigError(
            f"Search boundary is not configured yet ({path} -> 'shape' is null). "
            "Set 'shape' to 'polygon' or 'circle' and fill in competition GPS coordinates."
        )
    if not isinstance(shape, str) or shape.strip().lower() not in {"polygon", "circle"}:
        raise ConfigError(f"'{path}' -> 'shape' must be 'polygon' or 'circle', got {shape!r}.")

    shape_norm = shape.strip().lower()
    if shape_norm == "polygon":
        poly_obj = raw.get("polygon")
        if not isinstance(poly_obj, dict) or not isinstance(poly_obj.get("vertices"), list):
            raise ConfigError(f"'{path}' -> 'polygon.vertices' must be a list of [lat, lon] pairs.")
        verts: list[tuple[float, float]] = []
        for idx, pt in enumerate(poly_obj["vertices"]):
            if (
                not isinstance(pt, (list, tuple))
                or len(pt) != 2
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in pt)
            ):
                raise ConfigError(f"'{path}' -> polygon vertex {idx} must be [lat_deg, lon_deg].")
            lat, lon = float(pt[0]), float(pt[1])
            validate_lat_lon(lat, lon)
            verts.append((lat, lon))
        if len(verts) >= 2 and verts[0] == verts[-1]:
            verts.pop()
        if len(verts) < 3:
            raise ConfigError(f"'{path}' -> polygon requires at least 3 distinct vertices.")
        raw_grid = raw.get("grid_meta")
        grid_meta = raw_grid if isinstance(raw_grid, dict) else None
        return BoundaryDefinition(shape="polygon", polygon_vertices_gps=tuple(verts), grid_meta=grid_meta)

    circle_obj = raw.get("circle")
    if not isinstance(circle_obj, dict):
        raise ConfigError(f"'{path}' -> 'circle' must be an object.")
    clat = circle_obj.get("center_lat")
    clon = circle_obj.get("center_lon")
    radius = circle_obj.get("radius_m")
    if any(v is None or isinstance(v, bool) or not isinstance(v, (int, float)) for v in (clat, clon, radius)):
        raise ConfigError(f"'{path}' -> 'circle' requires numeric center_lat, center_lon, and radius_m.")
    clat_f, clon_f, radius_f = float(clat), float(clon), float(radius)
    validate_lat_lon(clat_f, clon_f)
    if radius_f <= 0:
        raise ConfigError(f"'{path}' -> 'circle.radius_m' must be > 0.")
    return BoundaryDefinition(
        shape="circle",
        circle_center_gps=(clat_f, clon_f),
        circle_radius_m=radius_f,
    )


def point_to_segment_distance_m(
    pn: float,
    pe: float,
    an: float,
    ae: float,
    bn: float,
    be: float,
) -> float:
    """Minimum Euclidean distance from point P to line segment AB in NE metres."""
    dn = bn - an
    de = be - ae
    len_sq = dn * dn + de * de
    if len_sq <= 1e-12:
        return math.hypot(pn - an, pe - ae)
    t = max(0.0, min(1.0, ((pn - an) * dn + (pe - ae) * de) / len_sq))
    proj_n = an + t * dn
    proj_e = ae + t * de
    return math.hypot(pn - proj_n, pe - proj_e)


def point_in_polygon(pn: float, pe: float, vertices: Sequence[LocalPointNE]) -> bool:
    """Ray-casting point-in-polygon test treating boundary edges as inside."""
    n_verts = len(vertices)
    if n_verts < 3:
        return False

    for i in range(n_verts):
        a = vertices[i]
        b = vertices[(i + 1) % n_verts]
        if point_to_segment_distance_m(pn, pe, a.north_m, a.east_m, b.north_m, b.east_m) <= 1e-9:
            return True

    inside = False
    j = n_verts - 1
    for i in range(n_verts):
        vi = vertices[i]
        vj = vertices[j]
        if ((vi.east_m > pe) != (vj.east_m > pe)) and (
            pn < (vj.north_m - vi.north_m) * (pe - vi.east_m) / (vj.east_m - vi.east_m) + vi.north_m
        ):
            inside = not inside
        j = i
    return inside


def polygon_area_m2(vertices: Sequence[LocalPointNE]) -> float:
    """Compute unsigned area of a simple polygon in square metres via Shoelace formula."""
    if len(vertices) < 3:
        return 0.0
    total = 0.0
    for i in range(len(vertices)):
        a = vertices[i]
        b = vertices[(i + 1) % len(vertices)]
        total += a.north_m * b.east_m - b.north_m * a.east_m
    return 0.5 * abs(total)


def distance_to_polygon_edges_m(pn: float, pe: float, vertices: Sequence[LocalPointNE]) -> float:
    """Minimum distance in metres from point ``(pn, pe)`` to all polygon boundary edges."""
    if not vertices:
        return 0.0
    best = float("inf")
    for i in range(len(vertices)):
        a = vertices[i]
        b = vertices[(i + 1) % len(vertices)]
        d = point_to_segment_distance_m(pn, pe, a.north_m, a.east_m, b.north_m, b.east_m)
        if d < best:
            best = d
    return best


class BoundaryManager:
    """Manages local-metre search boundary, inward safety margin, and path checks."""

    def __init__(
        self,
        definition: BoundaryDefinition,
        margin_m: float,
        origin: GeoOrigin | None = None,
    ) -> None:
        if margin_m < 0.0 or not math.isfinite(margin_m):
            raise BoundaryError(f"Inward safety margin_m must be >= 0, got {margin_m}.")

        self._def = definition
        self._margin_m = float(margin_m)
        self._shape = definition.shape

        if self._shape == "circle":
            assert definition.circle_center_gps is not None
            assert definition.circle_radius_m is not None
            clat, clon = definition.circle_center_gps
            self._origin = origin if origin is not None else GeoOrigin(clat, clon)
            self._circle_center_ne = gps_to_local_ne(clat, clon, self._origin)
            self._outer_radius_m = float(definition.circle_radius_m)
            self._safe_radius_m = self._outer_radius_m - self._margin_m
            if self._safe_radius_m <= 0.0:
                raise BoundaryError(
                    f"Inward margin ({self._margin_m:.1f}m) eliminates circle radius ({self._outer_radius_m:.1f}m)."
                )
            self._vertices_ne: tuple[LocalPointNE, ...] = ()
            self._safe_anchor = self._circle_center_ne
            self._safe_preview_step_m = 0.0
            self._safe_preview_points_ne: tuple[tuple[float, float], ...] = ()
        else:
            verts_gps = definition.polygon_vertices_gps
            if origin is None:
                mean_lat = sum(v[0] for v in verts_gps) / len(verts_gps)
                mean_lon = sum(v[1] for v in verts_gps) / len(verts_gps)
                self._origin = GeoOrigin(mean_lat, mean_lon)
            else:
                self._origin = origin
            self._vertices_ne = tuple(gps_to_local_ne(lat, lon, self._origin) for lat, lon in verts_gps)
            area = polygon_area_m2(self._vertices_ne)
            if area <= 1.0:
                raise BoundaryError("Polygon boundary area is too small or vertices are collinear.")
            self._circle_center_ne = LocalPointNE(0.0, 0.0)
            self._outer_radius_m = 0.0
            self._safe_radius_m = 0.0
            self._safe_anchor = self._find_interior_safe_anchor()
            self._safe_preview_step_m, self._safe_preview_points_ne = self._compute_safe_preview_grid()

    @property
    def shape(self) -> str:
        """Return 'polygon' or 'circle'."""
        return self._shape

    @property
    def definition(self) -> BoundaryDefinition:
        """Return underlying GPS ``BoundaryDefinition``."""
        return self._def

    @property
    def outer_radius_m(self) -> float:
        """Return raw circle radius in metres before inward safety margin (0 for polygon)."""
        return self._outer_radius_m

    @property
    def origin(self) -> GeoOrigin:
        """Return reference GPS origin used for local NE coordinates."""
        return self._origin

    @property
    def margin_m(self) -> float:
        """Return inward safety margin in metres."""
        return self._margin_m

    @property
    def local_vertices(self) -> tuple[LocalPointNE, ...]:
        """Return polygon vertices in local NE metres (empty for circle)."""
        return self._vertices_ne

    @property
    def local_center(self) -> LocalPointNE:
        """Return circle center in local NE metres."""
        return self._circle_center_ne

    @property
    def safe_radius_m(self) -> float:
        """Return circle radius minus inward safety margin (0 for polygon)."""
        return self._safe_radius_m

    @property
    def safe_anchor(self) -> LocalPointNE:
        """Return a deep-interior safe anchor point inside the boundary."""
        return self._safe_anchor

    def safe_preview_grid(self) -> tuple[float, tuple[tuple[float, float], ...]]:
        """Return ``(cell_step_m, interior_safe_centers_ne)`` for UI safe-margin rendering."""
        return (self._safe_preview_step_m, self._safe_preview_points_ne)

    def _compute_safe_preview_grid(self) -> tuple[float, tuple[tuple[float, float], ...]]:
        ns = [v.north_m for v in self._vertices_ne]
        es = [v.east_m for v in self._vertices_ne]
        min_n, max_n = min(ns), max(ns)
        min_e, max_e = min(es), max(es)
        span = max(max_n - min_n, max_e - min_e, 1.0)
        step = max(1.0, round(span / 24.0, 2))
        pts: list[tuple[float, float]] = []
        n = min_n + 0.5 * step
        while n <= max_n:
            e = min_e + 0.5 * step
            while e <= max_e:
                if point_in_polygon(n, e, self._vertices_ne):
                    d_edge = distance_to_polygon_edges_m(n, e, self._vertices_ne)
                    if d_edge >= self._margin_m - 1e-6:
                        pts.append((round(n, 2), round(e, 2)))
                e += step
            n += step
        return (step, tuple(pts))

    def _find_interior_safe_anchor(self) -> LocalPointNE:
        """Find a point guaranteed inside the safe polygon region or raise BoundaryError."""
        ns = [v.north_m for v in self._vertices_ne]
        es = [v.east_m for v in self._vertices_ne]
        min_n, max_n = min(ns), max(ns)
        min_e, max_e = min(es), max(es)

        # Probe centroid first, then a 21x21 grid to handle concave/L-shaped polygons
        candidates = [
            LocalPointNE(sum(ns) / len(ns), sum(es) / len(es)),
        ]
        steps = 20
        for i in range(1, steps):
            n = min_n + (max_n - min_n) * (i / steps)
            for j in range(1, steps):
                e = min_e + (max_e - min_e) * (j / steps)
                candidates.append(LocalPointNE(n, e))

        best_pt: LocalPointNE | None = None
        best_dist = -1.0
        for pt in candidates:
            if point_in_polygon(pt.north_m, pt.east_m, self._vertices_ne):
                d = distance_to_polygon_edges_m(pt.north_m, pt.east_m, self._vertices_ne)
                if d >= self._margin_m and d > best_dist:
                    best_dist = d
                    best_pt = pt

        if best_pt is None:
            raise BoundaryError(
                f"Inward safety margin ({self._margin_m:.1f}m) leaves no valid interior area in polygon."
            )
        return best_pt

    def outer_bounding_box_ne(self) -> tuple[float, float, float, float]:
        """Return ``(min_north_m, min_east_m, max_north_m, max_east_m)`` of the outer boundary."""
        if self._shape == "circle":
            cn, ce = self._circle_center_ne.north_m, self._circle_center_ne.east_m
            r = self._outer_radius_m
            return (cn - r, ce - r, cn + r, ce + r)
        ns = [v.north_m for v in self._vertices_ne]
        es = [v.east_m for v in self._vertices_ne]
        return (min(ns), min(es), max(ns), max(es))

    def is_inside_outer(self, north_m: float, east_m: float) -> bool:
        """Return True if point lies inside or on the outer competition boundary."""
        if self._shape == "circle":
            d = math.hypot(north_m - self._circle_center_ne.north_m, east_m - self._circle_center_ne.east_m)
            return d <= self._outer_radius_m + 1e-9
        return point_in_polygon(north_m, east_m, self._vertices_ne)

    def signed_margin_distance_m(self, north_m: float, east_m: float) -> float:
        """Signed distance into the safe area (>0 safe, 0 on safe edge, <0 outside safe area)."""
        if self._shape == "circle":
            d = math.hypot(north_m - self._circle_center_ne.north_m, east_m - self._circle_center_ne.east_m)
            return self._safe_radius_m - d

        edge_dist = distance_to_polygon_edges_m(north_m, east_m, self._vertices_ne)
        if point_in_polygon(north_m, east_m, self._vertices_ne):
            return edge_dist - self._margin_m
        return -(edge_dist + self._margin_m)

    def is_inside_safe(self, north_m: float, east_m: float) -> bool:
        """Return True if point is inside the boundary by at least ``margin_m``."""
        return self.signed_margin_distance_m(north_m, east_m) >= -1e-6

    def is_segment_safe(
        self,
        p1: LocalPointNE,
        p2: LocalPointNE,
        sample_step_m: float = 0.5,
    ) -> bool:
        """Check the continuous leg, including notches narrower than a sampling step."""
        if not all(self.is_inside_safe(p.north_m, p.east_m) for p in (p1, p2)):
            return False
        if self._shape == "circle":
            return True
        n, e = p1.north_m, p1.east_m
        dn, de = p2.north_m - n, p2.east_m - e
        cuts = [0.0, 1.0]
        for i, a in enumerate(self._vertices_ne):
            b = self._vertices_ne[i - 1]
            # For disjoint segments the closest pair includes an endpoint.
            # p1 and p2 were already checked against every edge above.
            if point_to_segment_distance_m(a.north_m, a.east_m, n, e, p2.north_m, p2.east_m) < self._margin_m - 1e-6:
                return False
            x, y = b.north_m - a.north_m, b.east_m - a.east_m
            det = dn * y - de * x
            if abs(det) < 1e-12:
                continue
            u, v = a.north_m - n, a.east_m - e
            t, s = (u * y - v * x) / det, (u * de - v * dn) / det
            if 0 <= t <= 1 and 0 <= s <= 1:
                if self._margin_m > 0:
                    return False
                cuts.append(t)
        if not self._margin_m:
            cuts.sort()
            for lo, hi in zip(cuts, cuts[1:]):
                t = (lo + hi) / 2
                if not self.is_inside_outer(n + t * dn, e + t * de):
                    return False
        return True

    @cached_property
    def _turn_points(self) -> tuple[LocalPointNE, ...]:
        """Candidate detours around the inset arcs of concave corners."""
        vs = self._vertices_ne
        area = sum(vs[i-1].north_m * p.east_m - vs[i-1].east_m * p.north_m for i, p in enumerate(vs))
        points = [self.safe_anchor]
        radius = self.margin_m * 1.05 + 0.15
        for i, p in enumerate(vs):
            a, b = vs[i-1], vs[(i+1) % len(vs)]
            turn = ((p.north_m - a.north_m) * (b.east_m - p.east_m)
                    - (p.east_m - a.east_m) * (b.north_m - p.north_m))
            if turn * area >= 0:
                continue
            for j in range(16):
                angle = math.tau * j / 16
                n, e = p.north_m + radius * math.cos(angle), p.east_m + radius * math.sin(angle)
                if self.is_inside_safe(n, e):
                    points.append(LocalPointNE(n, e))
        return tuple(points)

    def safe_route(self, start: LocalPointNE, goal: LocalPointNE) -> list[LocalPointNE] | None:
        """Shortest visible detour through turn points, excluding start. Fail closed."""
        if self.is_segment_safe(start, goal):
            return [goal]
        if (self.shape == "circle" or not self.is_inside_safe(start.north_m, start.east_m)
                or not self.is_inside_safe(goal.north_m, goal.east_m)):
            return None
        nodes = (start, goal, *self._turn_points)
        costs = {0: 0.0}
        parent: dict[int, int] = {}
        queue = [(0.0, 0)]
        while queue:
            cost, i = heapq.heappop(queue)
            if i == 1:
                route = []
                while i:
                    route.append(nodes[i])
                    i = parent[i]
                return route[::-1]
            if cost > costs[i]:
                continue
            for j, p in enumerate(nodes):
                new = cost + math.hypot(nodes[i].north_m - p.north_m, nodes[i].east_m - p.east_m)
                if new < costs.get(j, math.inf) and self.is_segment_safe(nodes[i], p):
                    costs[j], parent[j] = new, i
                    heapq.heappush(queue, (new, j))
        return None

    def will_motion_stay_safe(
        self,
        north_m: float,
        east_m: float,
        vn_mps: float,
        ve_mps: float,
        lookahead_s: float = 1.0,
    ) -> bool:
        """Safety check for velocity commands: verifies current & predicted positions stay safe."""
        if not self.is_inside_safe(north_m, east_m):
            return False
        next_n = north_m + vn_mps * lookahead_s
        next_e = east_m + ve_mps * lookahead_s
        return self.is_segment_safe(LocalPointNE(north_m, east_m), LocalPointNE(next_n, next_e))

    def inward_unit_vector_ne(self, north_m: float, east_m: float) -> tuple[float, float]:
        """Return a unit vector ``(un, ue)`` pointing from ``(north_m, east_m)`` toward safe interior."""
        target = self._circle_center_ne if self._shape == "circle" else self._safe_anchor
        dn = target.north_m - north_m
        de = target.east_m - east_m
        norm = math.hypot(dn, de)
        if norm <= 1e-9:
            return (0.0, 0.0)
        return (dn / norm, de / norm)
