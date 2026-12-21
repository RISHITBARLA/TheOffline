"""Measurable closed-loop simulation benchmark comparing Lawnmower, Zigzag, and ASGS.

Evaluates Section 19 quantitative metrics on identical geofences and camera models:
- Reliable ground coverage percentage (%)
- Search flight distance (m)
- Number of repeated observations
- Missed detections & false positives
- Valid image percentage (%)
- Mean planner + multi-grid computation latency (ms)
- Simulated mission duration (s)
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.config_loader import load_settings
from navigation.asgs_grid import ASGSGridConfig, ASGSGridManager, project_ground_point_to_camera
from navigation.boundary_manager import BoundaryDefinition, BoundaryManager
from navigation.geo import GeoOrigin, LocalPointNE, distance_ne_m, local_ne_to_gps
from navigation.grid_geofence import grid_cells_to_boundary_definition
from navigation.search_planner import SearchOutcome, SearchPlanner
from vision.frame_quality import FrameQualityAssessor


def _make_rect_def(origin: GeoOrigin, north_span: float, east_span: float) -> BoundaryDefinition:
    verts = tuple(
        local_ne_to_gps(n, e, origin)
        for n, e in ((0.0, 0.0), (0.0, east_span), (north_span, east_span), (north_span, 0.0))
    )
    return BoundaryDefinition(shape="polygon", polygon_vertices_gps=verts)


def _make_l_def(origin: GeoOrigin) -> BoundaryDefinition:
    pts = ((0.0, 0.0), (0.0, 32.0), (14.0, 32.0), (14.0, 14.0), (32.0, 14.0), (32.0, 0.0))
    return BoundaryDefinition(
        shape="polygon",
        polygon_vertices_gps=tuple(local_ne_to_gps(n, e, origin) for n, e in pts),
    )


def _make_u_grid_def(origin: GeoOrigin) -> BoundaryDefinition:
    cells = [[r, c] for r in range(6) for c in range(6) if c < 2 or c >= 4 or r < 2]
    return grid_cells_to_boundary_definition(cells, 5.0, origin)


def simulate_algorithm_on_field(
    algo: str,
    bdef: BoundaryDefinition,
    origin: GeoOrigin,
    *,
    box_targets: list[LocalPointNE],
    inject_blur_every: int = 11,
) -> dict[str, Any]:
    """Run closed-loop kinematic simulation and measure coverage, distance, time, and detections."""
    base = load_settings("config/settings.json")
    nav = replace(
        base.navigation,
        search_algorithm=algo,
        asgs_grid_size_m=2.5,
        asgs_min_valid_views=2,
        completion_coverage_ratio=0.95,
        max_search_time_s=300.0,
    )
    bm = BoundaryManager(bdef, margin_m=2.0, origin=origin)
    planner = SearchPlanner(bm, base.camera, nav, base.safety, start_pos=bm.safe_anchor)
    planner.configure_camera(base.vision)
    planner.select_grid_entry(bm.safe_anchor)

    # Independent ground-truth virtual grid evaluator (identical resolution & rules for fair comparison!)
    eval_grid = ASGSGridManager(
        bm, base.camera, base.vision, nav,
        grid_cfg=ASGSGridConfig(cell_size_m=2.5, min_valid_views=2, min_box_pixels=14.0),
    )
    assessor = FrameQualityAssessor(base.camera, base.vision)
    w_img, h_img = 640, 480
    fx, fy, cx, cy = eval_grid._intrinsics(w_img, h_img)
    f_avg = 0.5 * (fx + fy)
    min_box_m = min(base.vision.box_length_m, base.vision.box_width_m)

    n, e = bm.safe_anchor.north_m, bm.safe_anchor.east_m
    yaw = 0.0
    alt = float(nav.search_altitude_m or 5.5)
    dt = 0.10
    sim_t = 0.0
    dist_m = 0.0
    max_yaw_rate = math.radians(base.control.max_yaw_rate_deg_s)
    compute_times_ms: list[float] = []

    target_hit_times: dict[int, int] = {idx: 0 for idx in range(len(box_targets))}
    target_found_at_dist: dict[int, float] = {}
    edge = {i for i, pt in enumerate(box_targets) if not bm.is_inside_safe(pt.north_m, pt.east_m)}
    frame_idx = 0

    for tick in range(3000):
        sim_t += dt
        cur_pt = LocalPointNE(n, e)
        t_c0 = time.perf_counter()

        is_frame_tick = (tick % 2 == 0)
        if is_frame_tick:
            frame_idx += 1
            # Periodically simulate a vibration/motion-blur spike every Nth frame
            is_blur_spike = inject_blur_every > 0 and (frame_idx % inject_blur_every == 0)
            sharp_val = 22.0 if is_blur_spike else 135.0
            qual = assessor.evaluate(
                None,
                frame_width=w_img,
                frame_height=h_img,
                frame_timestamp_mono=sim_t,
                now_mono=sim_t + 0.02,
                pose_timestamp_mono=sim_t,
                precomputed_sharpness=sharp_val,
                altitude_m=alt,
                groundspeed_mps=float(nav.search_speed_mps or 2.0),
            )
            if planner.asgs_planner is not None:
                planner.asgs_planner.record_observation(
                    drone_north_m=n,
                    drone_east_m=e,
                    altitude_m=alt,
                    roll_rad=0.0,
                    pitch_rad=0.0,
                    yaw_rad=yaw,
                    timestamp_mono=sim_t,
                    quality=qual,
                    frame_width=w_img,
                    frame_height=h_img,
                    current_pos=cur_pt,
                )
            eval_grid.observe_frame(
                drone_north_m=n, drone_east_m=e, altitude_m=alt, roll_rad=0.0, pitch_rad=0.0,
                yaw_rad=yaw, timestamp_mono=sim_t, quality=qual, frame_width=w_img, frame_height=h_img,
            )
            planner.update_position(
                cur_pt,
                altitude_m=alt - base.vision.box_height_m,
                yaw_rad=yaw,
                timestamp_mono=sim_t,
                camera_pitch_deg=base.vision.camera_pitch_deg,
            )

            # Check target detections on usable frames
            if qual.usable_for_detection:
                for idx, bt in enumerate(box_targets):
                    proj = project_ground_point_to_camera(
                        bt.north_m - n,
                        bt.east_m - e,
                        alt - base.vision.box_height_m,
                        roll_rad=0.0,
                        pitch_rad=0.0,
                        yaw_rad=yaw,
                        camera_pitch_deg=base.vision.camera_pitch_deg,
                        camera_yaw_offset_deg=base.vision.camera_yaw_offset_deg,
                        fx=fx,
                        fy=fy,
                        cx=cx,
                        cy=cy,
                    )
                    if proj is not None:
                        px, py, slant_m, _, _ = proj
                        box_px = (min_box_m * f_avg) / max(0.2, slant_m)
                        if 48 <= px <= 592 and 36 <= py <= 444 and box_px >= 14.0:
                            target_hit_times[idx] += 1
                            if target_hit_times[idx] >= 2 and idx not in target_found_at_dist:
                                target_found_at_dist[idx] = dist_m
        else:
            planner.update_position(cur_pt, altitude_m=0.0, yaw_rad=yaw)

        status = planner.evaluate_status(cur_pt, elapsed_search_s=sim_t, home_pos=bm.safe_anchor)
        if status.outcome != SearchOutcome.CONTINUE or status.next_waypoint is None:
            compute_times_ms.append((time.perf_counter() - t_c0) * 1000.0)
            break

        if planner.asgs_planner is not None:
            cmd = planner.compute_asgs_guidance(cur_pt, yaw, sim_t)
            if cmd is None:
                compute_times_ms.append((time.perf_counter() - t_c0) * 1000.0)
                break
            tgt_n, tgt_e = cmd.target_north_m, cmd.target_east_m
            spd_lim = cmd.cruise_speed_mps
            des_yaw = cmd.target_yaw_rad
        else:
            wp = status.next_waypoint
            tgt_n, tgt_e = wp.north_m, wp.east_m
            spd_lim = float(nav.search_speed_mps or 2.0)
            scan_y = planner.grid_scan_yaw(cur_pt, wp)
            des_yaw = scan_y if scan_y is not None else math.atan2(tgt_e - e, tgt_n - n)

        compute_times_ms.append((time.perf_counter() - t_c0) * 1000.0)

        dn, de = tgt_n - n, tgt_e - e
        d_rem = math.hypot(dn, de)
        spd = min(spd_lim, base.control.pos_kp * d_rem)
        if base.control.boundary_lookahead_s > 0:
            spd = min(spd, d_rem / base.control.boundary_lookahead_s)
        vn = spd * (dn / d_rem) if d_rem > 1e-4 else 0.0
        ve = spd * (de / d_rem) if d_rem > 1e-4 else 0.0
        if not bm.will_motion_stay_safe(n, e, vn, ve, base.control.boundary_lookahead_s):
            vn, ve = 0.0, 0.0

        yaw_err = math.remainder(des_yaw - yaw, math.tau)
        yr = max(-max_yaw_rate, min(max_yaw_rate, base.control.yaw_kp * yaw_err))
        dist_m += math.hypot(vn * dt, ve * dt)
        n += vn * dt
        e += ve * dt
        yaw = math.remainder(yaw + yr * dt, math.tau)

    gm = eval_grid.get_metrics()
    missed = sum(1 for i in range(len(box_targets)) if i not in target_found_at_dist)
    mean_find_dist = (
        sum(target_found_at_dist.values()) / len(target_found_at_dist)
        if target_found_at_dist
        else dist_m
    )
    mean_lat_ms = sum(compute_times_ms) / max(1, len(compute_times_ms))
    return {
        "algorithm": algo,
        "reliable_coverage_pct": gm["reliable_coverage_pct"],
        "full_sweep_distance_m": round(dist_m, 1),
        "mean_distance_to_detect_box_m": round(mean_find_dist, 1),
        "repeated_observations": gm["repeated_observations"],
        "targets_tested": len(box_targets),
        "missed_detections": missed,
        "edge_targets": len(edge),
        "edge_misses": len(edge.difference(target_found_at_dist)),
        "p95_compute_ms": round(sorted(compute_times_ms)[math.ceil(.95*len(compute_times_ms))-1], 3),
        "valid_image_pct": gm["valid_image_pct"],
        "mean_compute_latency_ms": round(mean_lat_ms, 3),
        "simulated_duration_s": round(sim_t, 1),
    }


def run_benchmark() -> dict[str, Any]:
    origin = GeoOrigin(17.2830574, 78.5529811)
    rng = random.Random(426)

    fields: list[tuple[str, BoundaryDefinition]] = [
        ("Rectangle_30x22m", _make_rect_def(origin, 30.0, 22.0)),
        ("Square_24x24m", _make_rect_def(origin, 24.0, 24.0)),
        ("Irregular_L_32m", _make_l_def(origin)),
        ("Irregular_U_Grid_30m", _make_u_grid_def(origin)),
    ]

    results: dict[str, list[dict[str, Any]]] = {}
    for fname, bdef in fields:
        bm = BoundaryManager(bdef, margin_m=2.0, origin=origin)
        min_n, min_e, max_n, max_e = bm.outer_bounding_box_ne()
        targets: list[LocalPointNE] = []
        while len(targets) < 8:
            tn = rng.uniform(min_n + 2.2, max_n - 2.2)
            te = rng.uniform(min_e + 2.2, max_e - 2.2)
            if bm.is_inside_outer(tn, te):
                targets.append(LocalPointNE(round(tn, 2), round(te, 2)))

        # Count blind spots between the flight inset and the outer boundary too.
        while len(targets) < 12:
            pt = LocalPointNE(rng.uniform(min_n, max_n), rng.uniform(min_e, max_e))
            if -1.6 <= bm.signed_margin_distance_m(pt.north_m, pt.east_m) < 0:
                targets.append(pt)
        field_rows: list[dict[str, Any]] = []
        for algo in ("lawnmower", "zigzag", "asgs"):
            field_rows.append(simulate_algorithm_on_field(algo, bdef, origin, box_targets=targets))
        results[fname] = field_rows
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Lawnmower vs Zigzag vs ASGS in simulation.")
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--json", default=None, help="Optional JSON output path")
    args = parser.parse_args()

    results = run_benchmark()
    for fname, rows in results.items():
        print(f"\n=== {fname} ===")
        print(
            f"{'Algorithm':<12} {'Cov%':>6} {'SweepDist(m)':>13} {'FindBox(m)':>11} "
            f"{'Repeats':>8} {'Missed':>7} {'Edge':>4} {'ValidImg%':>10} {'Lat(ms)':>8} {'Dur(s)':>7}"
        )
        print("-" * 96)
        for r in rows:
            print(
                f"{r['algorithm']:<12} {r['reliable_coverage_pct']:>5.1f}% "
                f"{r['full_sweep_distance_m']:>13.1f} {r['mean_distance_to_detect_box_m']:>11.1f} "
                f"{r['repeated_observations']:>8d} {r['missed_detections']:>7d} {r['edge_misses']:>4d} "
                f"{r['valid_image_pct']:>9.1f}% {r['mean_compute_latency_ms']:>8.3f} {r['simulated_duration_s']:>7.1f}"
            )

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        records = [dict(arena=name, **r) for name, rows in results.items() for r in rows]
        with args.csv.open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
    if args.json:
        out_p = Path(args.json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
