"""Unit tests for Stage 6 navigation: geo, boundary_manager, coverage_map, and search_planner."""

from __future__ import annotations

import dataclasses
import json
import math
import tempfile
import unittest
from pathlib import Path

from core.config_loader import ConfigError, load_settings
from navigation.boundary_manager import (
    BoundaryDefinition,
    BoundaryError,
    BoundaryManager,
    load_boundary_definition,
)
from navigation.coverage_map import CoverageMap
from navigation.geo import (
    GeoOrigin,
    LocalPointNE,
    bearing_rad,
    distance_ne_m,
    estimate_ekf_origin,
    gps_to_local_ne,
    haversine_distance_m,
    local_ne_to_gps,
)
from navigation.search_planner import SearchOutcome, SearchPlanner


def _make_rectangle_polygon_gps(origin: GeoOrigin, width_m: float, height_m: float) -> BoundaryDefinition:
    corners_ne = [
        (0.0, 0.0),
        (height_m, 0.0),
        (height_m, width_m),
        (0.0, width_m),
    ]
    verts_gps = tuple(local_ne_to_gps(n, e, origin) for n, e in corners_ne)
    return BoundaryDefinition(shape="polygon", polygon_vertices_gps=verts_gps)


def _make_l_shape_polygon_gps(origin: GeoOrigin) -> BoundaryDefinition:
    corners_ne = [
        (0.0, 0.0),
        (40.0, 0.0),
        (40.0, 20.0),
        (20.0, 20.0),
        (20.0, 40.0),
        (0.0, 40.0),
    ]
    verts_gps = tuple(local_ne_to_gps(n, e, origin) for n, e in corners_ne)
    return BoundaryDefinition(shape="polygon", polygon_vertices_gps=verts_gps)


class GeoTest(unittest.TestCase):
    """Verify WGS84 GPS <-> local NE conversions, bearings, and distances."""

    def test_gps_to_local_roundtrip_and_haversine_agreement(self) -> None:
        origin = GeoOrigin(12.9716, 77.5946)
        p0 = gps_to_local_ne(origin.lat_deg, origin.lon_deg, origin)
        self.assertAlmostEqual(p0.north_m, 0.0, places=9)
        self.assertAlmostEqual(p0.east_m, 0.0, places=9)

        target_n, target_e = 185.4, -142.7
        lat2, lon2 = local_ne_to_gps(target_n, target_e, origin)
        back = gps_to_local_ne(lat2, lon2, origin)
        self.assertAlmostEqual(back.north_m, target_n, places=4)
        self.assertAlmostEqual(back.east_m, target_e, places=4)

        hav = haversine_distance_m(origin.lat_deg, origin.lon_deg, lat2, lon2)
        eucl = math.hypot(target_n, target_e)
        self.assertAlmostEqual(hav, eucl, delta=1.0)  # sphere vs WGS84 ellipsoid < 0.5%

    def test_bearings_and_invalid_coords(self) -> None:
        p0 = LocalPointNE(0.0, 0.0)
        self.assertAlmostEqual(bearing_rad(p0, LocalPointNE(10.0, 0.0)), 0.0, places=6)
        self.assertAlmostEqual(bearing_rad(p0, LocalPointNE(0.0, 10.0)), math.pi / 2.0, places=6)
        self.assertAlmostEqual(bearing_rad(p0, LocalPointNE(-10.0, 0.0)), math.pi, places=6)
        self.assertAlmostEqual(bearing_rad(p0, LocalPointNE(0.0, -10.0)), 1.5 * math.pi, places=6)

        with self.assertRaises(ValueError):
            GeoOrigin(95.0, 0.0)
        with self.assertRaises(ValueError):
            gps_to_local_ne(0.0, 185.0, GeoOrigin(0.0, 0.0))

    def test_estimate_ekf_origin_aligns_nonzero_local_offset(self) -> None:
        true_ekf = GeoOrigin(12.9716, 77.5946)
        drone_lat, drone_lon = local_ne_to_gps(15.6, -10.5, true_ekf)
        recovered = estimate_ekf_origin(drone_lat, drone_lon, 15.6, -10.5)
        self.assertAlmostEqual(recovered.lat_deg, true_ekf.lat_deg, places=7)
        self.assertAlmostEqual(recovered.lon_deg, true_ekf.lon_deg, places=7)

        bdef = BoundaryDefinition(shape="circle", circle_center_gps=(drone_lat, drone_lon), circle_radius_m=20.0)
        bm = BoundaryManager(bdef, margin_m=5.0, origin=recovered)
        self.assertAlmostEqual(bm.local_center.north_m, 15.6, places=2)
        self.assertAlmostEqual(bm.local_center.east_m, -10.5, places=2)
        self.assertTrue(bm.is_inside_safe(15.6, -10.5))


class BoundaryManagerTest(unittest.TestCase):
    """Verify polygon/circle loading, inward safety margins, and motion checks."""

    def test_default_repo_boundary_raises_config_error(self) -> None:
        with self.assertRaises(ConfigError):
            load_boundary_definition("config/boundary.json")

    def test_circle_boundary_margin_and_motion_lookahead(self) -> None:
        origin = GeoOrigin(12.9716, 77.5946)
        bdef = BoundaryDefinition(shape="circle", circle_center_gps=(12.9716, 77.5946), circle_radius_m=30.0)
        bm = BoundaryManager(bdef, margin_m=5.0, origin=origin)

        self.assertTrue(bm.is_inside_safe(0.0, 0.0))
        self.assertTrue(bm.is_inside_safe(24.9, 0.0))
        self.assertFalse(bm.is_inside_safe(26.0, 0.0))  # inside 5m margin
        self.assertTrue(bm.is_inside_outer(26.0, 0.0))
        self.assertFalse(bm.is_inside_outer(31.0, 0.0))

        self.assertTrue(bm.will_motion_stay_safe(20.0, 0.0, vn_mps=2.0, ve_mps=0.0, lookahead_s=1.0))
        self.assertFalse(bm.will_motion_stay_safe(23.5, 0.0, vn_mps=3.0, ve_mps=0.0, lookahead_s=1.0))

        with self.assertRaises(BoundaryError):
            BoundaryManager(bdef, margin_m=30.0, origin=origin)

    def test_polygon_and_concave_l_shape_margin_checks(self) -> None:
        origin = GeoOrigin(12.9716, 77.5946)
        bdef = _make_l_shape_polygon_gps(origin)
        bm = BoundaryManager(bdef, margin_m=3.0, origin=origin)

        # Inside lower-left wing, >3m from edges
        self.assertTrue(bm.is_inside_safe(10.0, 10.0))
        # Inside outer polygon, but too close (1m) to south edge -> outside safe margin
        self.assertTrue(bm.is_inside_outer(1.0, 10.0))
        self.assertFalse(bm.is_inside_safe(1.0, 10.0))
        # Inside concave notch (30N, 30E) -> outside polygon completely
        self.assertFalse(bm.is_inside_outer(30.0, 30.0))
        self.assertFalse(bm.is_inside_safe(30.0, 30.0))

        # Segment crossing concave notch from (30, 10) to (10, 30) must be rejected
        self.assertFalse(bm.is_segment_safe(LocalPointNE(30.0, 10.0), LocalPointNE(10.0, 30.0)))

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "boundary.json"
            p.write_text(
                json.dumps(
                    {
                        "shape": "polygon",
                        "polygon": {"vertices": [list(v) for v in bdef.polygon_vertices_gps]},
                    }
                ),
                encoding="utf-8",
            )
            loaded = load_boundary_definition(p)
            self.assertEqual(loaded.shape, "polygon")
            self.assertEqual(len(loaded.polygon_vertices_gps), 6)


class CoverageAndSearchPlannerTest(unittest.TestCase):
    """Verify coverage tracking, lawn-mower strips, revisits, and budget/completion rules."""

    def setUp(self) -> None:
        self.settings = load_settings("config/settings.json")
        self.origin = GeoOrigin(12.9716, 77.5946)
        self.nav_ready = dataclasses.replace(
            self.settings.navigation,
            boundary_margin_m=2.0,
            search_altitude_m=6.0,
            search_speed_mps=2.5,
            strip_overlap_ratio=0.2,
            coverage_cell_size_m=1.0,
            waypoint_acceptance_radius_m=1.0,
            completion_coverage_ratio=0.95,
            max_revisit_passes=2,
            revisit_min_unvisited_cells=2,
            max_search_time_s=180.0,
        )
        self.safety_ready = dataclasses.replace(
            self.settings.safety,
            min_altitude_m=2.0,
            max_altitude_m=15.0,
            max_horizontal_speed_mps=4.0,
            min_battery_remaining_pct=20,
        )

    def test_unset_todo_limits_fail_loudly_without_guessing(self) -> None:
        bdef = _make_rectangle_polygon_gps(self.origin, 30.0, 20.0)
        bm = BoundaryManager(bdef, margin_m=2.0, origin=self.origin)
        unset_nav = dataclasses.replace(self.settings.navigation, search_altitude_m=None, search_speed_mps=None)
        with self.assertRaises(ConfigError):
            SearchPlanner(
                boundary=bm,
                camera_cfg=self.settings.camera,
                nav_cfg=unset_nav,
                safety_cfg=self.settings.safety,
            )

    def test_enforces_safety_speed_and_altitude_bounds(self) -> None:
        bdef = _make_rectangle_polygon_gps(self.origin, 30.0, 20.0)
        bm = BoundaryManager(bdef, margin_m=2.0, origin=self.origin)
        too_high = dataclasses.replace(self.nav_ready, search_altitude_m=25.0)
        with self.assertRaises(ConfigError):
            SearchPlanner(bm, self.settings.camera, too_high, self.safety_ready)

        too_fast = dataclasses.replace(self.nav_ready, search_speed_mps=6.0)
        with self.assertRaises(ConfigError):
            SearchPlanner(bm, self.settings.camera, too_fast, self.safety_ready)

    def _simulate_flight_along_plan(self, planner: SearchPlanner, boundary: BoundaryManager) -> SearchOutcome:
        wps = planner.waypoints
        self.assertGreater(len(wps), 0)
        for wp in wps:
            self.assertTrue(boundary.is_inside_safe(wp.north_m, wp.east_m))

        pos = wps[0].as_point()
        for step in range(500):
            status = planner.evaluate_status(
                current_pos=pos,
                elapsed_search_s=step * 0.5,
                battery_voltage_v=15.5,
                battery_remaining_pct=75,
                home_pos=LocalPointNE(0.0, 0.0),
            )
            if status.outcome != SearchOutcome.CONTINUE or status.next_waypoint is None:
                return status.outcome

            target = status.next_waypoint.as_point()
            d = distance_ne_m(pos, target)
            step_m = 1.0
            if d <= step_m:
                pos = target
            else:
                pos = LocalPointNE(
                    pos.north_m + step_m * (target.north_m - pos.north_m) / d,
                    pos.east_m + step_m * (target.east_m - pos.east_m) / d,
                )
            planner.update_position(pos, altitude_m=self.nav_ready.search_altitude_m or 6.0)
        self.fail("Simulated search did not finish within step limit.")

    def test_polygon_lawnmower_achieves_complete_coverage(self) -> None:
        bdef = _make_rectangle_polygon_gps(self.origin, width_m=28.0, height_m=18.0)
        bm = BoundaryManager(bdef, margin_m=2.0, origin=self.origin)
        planner = SearchPlanner(
            boundary=bm,
            camera_cfg=self.settings.camera,
            nav_cfg=self.nav_ready,
            safety_cfg=self.safety_ready,
            start_pos=LocalPointNE(3.0, 3.0),
        )
        outcome = self._simulate_flight_along_plan(planner, bm)
        self.assertEqual(outcome, SearchOutcome.COMPLETE_COVERAGE_REACHED)
        self.assertGreaterEqual(planner.coverage_map.get_stats().coverage_ratio, 0.95)

    def test_circle_lawnmower_stays_inside_safe_radius_and_covers_field(self) -> None:
        bdef = BoundaryDefinition(shape="circle", circle_center_gps=(12.9716, 77.5946), circle_radius_m=16.0)
        bm = BoundaryManager(bdef, margin_m=2.0, origin=self.origin)
        planner = SearchPlanner(
            boundary=bm,
            camera_cfg=self.settings.camera,
            nav_cfg=self.nav_ready,
            safety_cfg=self.safety_ready,
        )
        outcome = self._simulate_flight_along_plan(planner, bm)
        self.assertEqual(outcome, SearchOutcome.COMPLETE_COVERAGE_REACHED)
        self.assertGreaterEqual(planner.coverage_map.get_stats().coverage_ratio, 0.95)

    def test_concave_l_shape_lawnmower_waypoints_stay_inside_safe_region(self) -> None:
        bdef = _make_l_shape_polygon_gps(self.origin)
        bm = BoundaryManager(bdef, margin_m=2.0, origin=self.origin)
        planner = SearchPlanner(
            boundary=bm,
            camera_cfg=self.settings.camera,
            nav_cfg=self.nav_ready,
            safety_cfg=self.safety_ready,
        )
        wps = planner.waypoints
        self.assertGreater(len(wps), 0)
        for idx, wp in enumerate(wps):
            self.assertTrue(bm.is_inside_safe(wp.north_m, wp.east_m))
            if idx + 1 < len(wps):
                self.assertTrue(bm.is_segment_safe(wp.as_point(), wps[idx + 1].as_point()))

    def test_revisit_schedules_unvisited_pockets_and_budget_stops_cleanly(self) -> None:
        bdef = _make_rectangle_polygon_gps(self.origin, width_m=24.0, height_m=16.0)
        bm = BoundaryManager(bdef, margin_m=2.0, origin=self.origin)
        planner = SearchPlanner(bm, self.settings.camera, self.nav_ready, self.safety_ready)

        # Jump straight through waypoints without observing the field at altitude (altitude=0 skips coverage mark)
        for wp in list(planner.waypoints):
            planner.update_position(wp.as_point(), altitude_m=0.0)

        # Finishing primary pass with <95% coverage must trigger revisit pass
        self.assertTrue(any(wp.is_revisit for wp in planner.waypoints))

        cur = LocalPointNE(5.0, 5.0)
        found_status = planner.evaluate_status(cur, elapsed_search_s=10.0, target_found=True)
        self.assertEqual(found_status.outcome, SearchOutcome.TARGET_FOUND)

        assert self.safety_ready.min_battery_voltage_v is not None
        assert self.safety_ready.battery_full_voltage_v is not None
        low_v_status = planner.evaluate_status(
            cur,
            elapsed_search_s=10.0,
            battery_voltage_v=self.safety_ready.min_battery_voltage_v - 0.1,
        )
        self.assertEqual(low_v_status.outcome, SearchOutcome.BUDGET_BATTERY_LOW)

        low_pct_status = planner.evaluate_status(cur, elapsed_search_s=10.0, battery_remaining_pct=19)
        self.assertEqual(low_pct_status.outcome, SearchOutcome.BUDGET_BATTERY_LOW)

        timeout_status = planner.evaluate_status(
            cur,
            elapsed_search_s=179.0,
            battery_voltage_v=self.safety_ready.battery_full_voltage_v - 0.2,
            battery_remaining_pct=80,
            home_pos=LocalPointNE(0.0, 0.0),
        )
        self.assertEqual(timeout_status.outcome, SearchOutcome.BUDGET_TIME_EXHAUSTED)

    def test_coverage_map_rotated_footprint(self) -> None:
        bdef = _make_rectangle_polygon_gps(self.origin, width_m=20.0, height_m=20.0)
        bm = BoundaryManager(bdef, margin_m=2.0, origin=self.origin)
        cmap = CoverageMap(bm, self.settings.camera, self.nav_ready)
        newly = cmap.mark_observed(10.0, 10.0, altitude_m=6.0, yaw_rad=math.radians(45.0))
        self.assertGreater(newly, 0)
        self.assertGreater(cmap.get_stats().coverage_ratio, 0.0)


if __name__ == "__main__":
    unittest.main()
