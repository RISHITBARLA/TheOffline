"""5m / 10m grid-cell geofence validation and exact outer-polygon conversion.

Operators tap or drag to select grid cells (each cell `(row, col)` covers
`N in [row * s, (row + 1) * s]`, `E in [col * s, (col + 1) * s]`).
Validations enforced before converting to a GPS ``BoundaryDefinition``:
1. Non-empty selection of valid finite `(row, col)` integer pairs.
2. Single 4-connected region (no disconnected islands).
3. No interior holes (unselected cells enclosed by selected cells).
4. No diagonal-only pinch corners (which would create self-touching vertices).
"""

from __future__ import annotations

from collections import deque
import math
from typing import Any, Mapping, Sequence

from navigation.boundary_manager import BoundaryDefinition
from navigation.geo import GeoOrigin, local_ne_to_gps


class GridGeofenceError(ValueError):
    """Raised when a grid-cell geofence selection violates topology or geometry rules."""


def validate_grid_cells(
    cells: Sequence[Any],
    cell_size_m: float,
) -> set[tuple[int, int]]:
    """Validate selected grid cells as one 4-connected hole-free simple region."""
    if isinstance(cell_size_m, bool) or not isinstance(cell_size_m, (int, float)) or not math.isfinite(float(cell_size_m)):
        raise GridGeofenceError("cell_size_m must be a positive number (5 or 10 m).")
    s_m = float(cell_size_m)
    if s_m <= 0.0:
        raise GridGeofenceError(f"cell_size_m must be > 0, got {cell_size_m}.")

    if not cells:
        raise GridGeofenceError("Grid selection is empty; tap or drag to select cells first.")

    cell_set: set[tuple[int, int]] = set()
    for idx, item in enumerate(cells):
        if (
            not isinstance(item, (list, tuple))
            or len(item) != 2
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in item)
        ):
            raise GridGeofenceError(f"Grid cell #{idx} must be [row, col].")
        r_f, c_f = float(item[0]), float(item[1])
        if not (r_f.is_integer() and c_f.is_integer()):
            raise GridGeofenceError(f"Grid cell #{idx} indices must be integers, got {item!r}.")
        cell_set.add((int(r_f), int(c_f)))

    if not cell_set:
        raise GridGeofenceError("Grid selection is empty; tap or drag to select cells first.")

    # 1. Check 4-connectivity (single connected region)
    start = min(cell_set)
    visited: set[tuple[int, int]] = {start}
    q: deque[tuple[int, int]] = deque([start])
    while q:
        r, c = q.popleft()
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            nb = (nr, nc)
            if nb in cell_set and nb not in visited:
                visited.add(nb)
                q.append(nb)

    if len(visited) != len(cell_set):
        # Count extra components for a helpful operator error message
        remaining = set(cell_set) - visited
        components = 1
        while remaining:
            components += 1
            seed = min(remaining)
            cq: deque[tuple[int, int]] = deque([seed])
            remaining.remove(seed)
            while cq:
                cr, cc = cq.popleft()
                for nr, nc in ((cr - 1, cc), (cr + 1, cc), (cr, cc - 1), (cr, cc + 1)):
                    nb = (nr, nc)
                    if nb in remaining:
                        remaining.remove(nb)
                        cq.append(nb)
        raise GridGeofenceError(
            f"Grid selection has {components} disconnected regions; select one single connected area."
        )

    # 2. Bounding box + interior-hole check via exterior BFS flood-fill
    rs = [p[0] for p in cell_set]
    cs = [p[1] for p in cell_set]
    min_r, max_r = min(rs) - 1, max(rs) + 1
    min_c, max_c = min(cs) - 1, max(cs) + 1

    exterior: set[tuple[int, int]] = {(min_r, min_c)}
    eq: deque[tuple[int, int]] = deque([(min_r, min_c)])
    while eq:
        r, c = eq.popleft()
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if not (min_r <= nr <= max_r and min_c <= nc <= max_c):
                continue
            nb = (nr, nc)
            if nb in cell_set or nb in exterior:
                continue
            exterior.add(nb)
            eq.append(nb)

    holes: list[tuple[int, int]] = []
    for r in range(min_r + 1, max_r):
        for c in range(min_c + 1, max_c):
            if (r, c) not in cell_set and (r, c) not in exterior:
                holes.append((r, c))
    if holes:
        raise GridGeofenceError(
            f"Grid selection contains an interior hole ({len(holes)} enclosed empty cell(s)); "
            "fill enclosed cells so the geofence has no holes."
        )

    # 3. Check for diagonal-only corner pinches (2x2 checkerboard at a shared vertex)
    for vr in range(min_r + 1, max_r + 1):
        for vc in range(min_c + 1, max_c + 1):
            bl = (vr - 1, vc - 1) in cell_set
            br = (vr - 1, vc) in cell_set
            tl = (vr, vc - 1) in cell_set
            tr = (vr, vc) in cell_set
            if (bl and tr and not br and not tl) or (br and tl and not bl and not tr):
                raise GridGeofenceError(
                    "Grid selection has a diagonal corner-only touch (pinch); "
                    "add an adjacent connecting cell so the boundary is a clean polygon."
                )

    return cell_set


def cells_to_outer_polygon_ne(
    cell_set: set[tuple[int, int]],
    cell_size_m: float,
) -> list[tuple[float, float]]:
    """Convert a validated simple connected grid cell set into simplified CCW polygon vertices ``(north_m, east_m)``."""
    s_m = float(cell_size_m)
    # Build CCW boundary edges in lattice coordinates (e_idx, n_idx)
    next_vertex: dict[tuple[int, int], tuple[int, int]] = {}
    for r, c in cell_set:
        if (r - 1, c) not in cell_set:
            _register_edge(next_vertex, (c, r), (c + 1, r))
        if (r, c + 1) not in cell_set:
            _register_edge(next_vertex, (c + 1, r), (c + 1, r + 1))
        if (r + 1, c) not in cell_set:
            _register_edge(next_vertex, (c + 1, r + 1), (c, r + 1))
        if (r, c - 1) not in cell_set:
            _register_edge(next_vertex, (c, r + 1), (c, r))

    if not next_vertex:
        raise GridGeofenceError("Could not extract boundary edges from grid selection.")

    start_v = min(next_vertex.keys())
    loop: list[tuple[int, int]] = []
    curr = start_v
    for _ in range(len(next_vertex) + 2):
        loop.append(curr)
        if curr not in next_vertex:
            raise GridGeofenceError("Grid boundary is disconnected at a vertex.")
        curr = next_vertex[curr]
        if curr == start_v:
            break
    if curr != start_v or len(loop) != len(next_vertex):
        raise GridGeofenceError("Grid boundary must form a single closed loop with no holes.")

    # Drop collinear intermediate vertices
    simplified: list[tuple[int, int]] = []
    n_pts = len(loop)
    for i in range(n_pts):
        prev_v = loop[(i - 1) % n_pts]
        cur_v = loop[i]
        nxt_v = loop[(i + 1) % n_pts]
        dx1 = cur_v[0] - prev_v[0]
        dy1 = cur_v[1] - prev_v[1]
        dx2 = nxt_v[0] - cur_v[0]
        dy2 = nxt_v[1] - cur_v[1]
        if dx1 * dy2 - dy1 * dx2 != 0:
            simplified.append(cur_v)

    if len(simplified) < 4:
        raise GridGeofenceError("Simplified grid polygon must have at least 4 corners.")

    # Return (north_m, east_m) pairs
    return [(round(n_idx * s_m, 4), round(e_idx * s_m, 4)) for (e_idx, n_idx) in simplified]


def _register_edge(
    next_vertex: dict[tuple[int, int], tuple[int, int]],
    src: tuple[int, int],
    dst: tuple[int, int],
) -> None:
    if src in next_vertex:
        raise GridGeofenceError("Grid selection has an invalid shared pinch vertex.")
    next_vertex[src] = dst


def grid_cells_to_boundary_definition(
    cells: Sequence[Any],
    cell_size_m: float,
    origin: GeoOrigin,
) -> BoundaryDefinition:
    """Validate grid cells, trace the outer polygon, and convert to GPS ``BoundaryDefinition``."""
    cell_set = validate_grid_cells(cells, cell_size_m)
    poly_ne = cells_to_outer_polygon_ne(cell_set, cell_size_m)
    gps_verts = tuple(local_ne_to_gps(pn, pe, origin) for pn, pe in poly_ne)
    grid_meta: dict[str, Any] = {
        "cell_size_m": float(cell_size_m),
        "cells": [[r, c] for r, c in sorted(cell_set)],
        "origin_gps": [round(origin.lat_deg, 7), round(origin.lon_deg, 7)],
    }
    return BoundaryDefinition(
        shape="polygon",
        polygon_vertices_gps=gps_verts,
        grid_meta=grid_meta,
    )
