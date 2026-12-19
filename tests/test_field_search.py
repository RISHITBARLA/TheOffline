"""Offline coverage checks using the recording transport and an ideal velocity response."""

import math
import tempfile
import unittest
from dataclasses import replace
from unittest.mock import patch

from core.config_loader import load_settings
from flight.movement_controller import MovementController
from mission.mission_states import MissionState, VisionDetectionEvent
from navigation.boundary_manager import BoundaryDefinition, BoundaryManager
from navigation.coverage_map import CoverageMap
from navigation.geo import GeoOrigin, LocalPointNE, local_ne_to_gps
from navigation.grid_geofence import grid_cells_to_boundary_definition
from navigation.search_planner import SearchOutcome, SearchPlanner
from tests import test_autonomous_flow_e2e as fixture
from tests.test_navigation import _make_l_shape_polygon_gps, _make_rectangle_polygon_gps
from vision.box_detection import ConfirmedBoxResult
from vision.camera import CapturedFrame


class FieldSearchTest(unittest.TestCase):
    def setUp(self):
        self.s = load_settings()
        self.o = GeoOrigin(17.2830574, 78.5529811)

    def polygon(self, points, margin=2):
        vertices = tuple(local_ne_to_gps(n, e, self.o) for n, e in points)
        return BoundaryManager(BoundaryDefinition(shape="polygon", polygon_vertices_gps=vertices), margin, self.o)

    def test_continuous_clearance_and_detour(self):
        # A 2 cm notch between samples must still prevent a straight flight.
        fence = self.polygon([(0, 0), (0, 10), (10, 10), (10, 5.22), (4, 5.22),
                              (4, 5.2), (10, 5.2), (10, 0)], margin=0)
        a, b = LocalPointNE(8, 1), LocalPointNE(8, 9)
        self.assertFalse(fence.is_segment_safe(a, b))
        fence = BoundaryManager(_make_l_shape_polygon_gps(self.o), 2, self.o)
        a, b = LocalPointNE(33, 11), LocalPointNE(12, 32)
        route = fence.safe_route(a, b)
        self.assertGreater(len(route), 1)
        self.assertEqual(route[-1], b)
        for p, q in zip([a] + route, route):
            self.assertTrue(fence.is_segment_safe(p, q))

    def test_disconnected_inset_has_no_route(self):
        fence = self.polygon([(0, 0), (0, 10), (4, 10), (4, 20), (0, 20), (0, 30),
                              (10, 30), (10, 20), (6, 20), (6, 10), (10, 10), (10, 0)])
        self.assertIsNone(fence.safe_route(LocalPointNE(5, 5), LocalPointNE(5, 25)))

    def test_coverage_requires_distinct_whole_cell_views_including_margin(self):
        fence = BoundaryManager(_make_rectangle_polygon_gps(self.o, 20, 10), 2, self.o)
        cov = CoverageMap(fence, self.s.camera, self.s.navigation, whole_field=True, required_views=3)
        self.assertEqual(cov.total_safe_cells, 200)
        edge = LocalPointNE(0.5, 0.5)
        self.assertFalse(fence.is_inside_safe(0.5, 0.5))
        full = ((-0.1, -0.1), (-0.1, 1.1), (1.1, 1.1), (1.1, -0.1))
        for ts in range(3):
            cov.mark_frame(((0, 0), (0, .8), (.8, .8), (.8, 0)), ts)
        for ts in (3, 3, 3, 2, 4):
            cov.mark_frame(full, ts)
        self.assertFalse(cov.observed(edge))
        self.assertEqual(cov.mark_frame(full, 5), 1)
        self.assertTrue(cov.observed(edge))

    def test_empty_pass_never_claims_complete(self):
        b = BoundaryManager(_make_rectangle_polygon_gps(self.o, 15, 12), 2, self.o)
        nav = replace(self.s.navigation, max_revisit_passes=0)
        p = SearchPlanner(b, self.s.camera, nav, self.s.safety)
        p.configure_camera(self.s.vision)
        for wp in p.waypoints:
            p.update_position(wp.as_point(), 0)
        status = p.evaluate_status(wp.as_point(), 30)
        self.assertEqual(status.outcome, SearchOutcome.INCOMPLETE_COVERAGE)
        self.assertEqual(status.coverage_ratio, 0)

    def _fly(self, definition, strategy, expected=SearchOutcome.COMPLETE_COVERAGE_REACHED):
        f = fixture.AutonomousFlowE2ETest()
        f.setUp()
        self.addCleanup(f.tearDown)
        s = f.settings = replace(f.settings, control=self.s.control, mission=self.s.mission)
        bm = f.boundary = BoundaryManager(definition, 2, f.origin)
        p = f.planner = SearchPlanner(bm, s.camera, s.navigation, s.safety)
        f.movement = MovementController(f.conn, f.store, s.safety, s.control, f.mav_cfg, bm)
        n, e = bm.safe_anchor.north_m, bm.safe_anchor.east_m
        yaw, h, now, dt = 0.0, 5.5, 1000.0, .101
        with tempfile.TemporaryDirectory() as tmp, patch("time.monotonic", side_effect=lambda: now):
            m, btn = f._make_mgr(tmp)
            m._box_detector.is_calibrated = False
            self.assertEqual(p.strategy, strategy)
            for _ in range(6):
                now += dt
                f._push_telem(mode="GUIDED", armed=True, alt_m=h, north_m=n, east_m=e)
                m.step()
            btn.trigger_simulated_hold()
            self.assertEqual(m.step(), MissionState.SEARCHING)
            for tick in range(3000):
                now += dt
                f._push_telem(mode="GUIDED", armed=True, alt_m=h, north_m=n, east_m=e)
                f.store._attitude = replace(f.store._attitude, yaw_rad=yaw)
                if tick % 2 == 0:
                    footprint = m._frame_footprint(CapturedFrame(None, now, 640, 480, "lores"), f.store.get_snapshot())
                    m._vision_queue.put(VisionDetectionEvent(
                        now, ConfirmedBoxResult(False, 0, 5, False, None), None, 640, 480,
                        footprint_ne=footprint,
                    ))
                if m.step() != MissionState.SEARCHING:
                    break
                vx, vy, vz, yr = f.master.velocity_targets[-1][2:]
                dn, de = vx * math.cos(yaw) - vy * math.sin(yaw), vx * math.sin(yaw) + vy * math.cos(yaw)
                self.assertTrue(bm.will_motion_stay_safe(n, e, dn, de, s.control.boundary_lookahead_s))
                n, e, h, yaw = n + dt*dn, e + dt*de, h - dt*vz, yaw + dt*yr
            self.assertEqual(m.state, MissionState.RETURN_OR_LAND)
            self.assertEqual(m._last_plan_status.outcome, expected, m.status_reason)
            report = m.get_gcs_snapshot()["map"]["planner"]
            if expected == SearchOutcome.COMPLETE_COVERAGE_REACHED:
                self.assertEqual(report["unobserved_cells"], 0)
                self.assertEqual(report["coverage_pct"], 100.0)
            else:
                self.assertGreater(report["unobserved_cells"], 0)
                self.assertLess(report["coverage_pct"], 100.0)

    def test_circle_30m(self):
        self._fly(BoundaryDefinition(shape="circle", circle_center_gps=(self.o.lat_deg, self.o.lon_deg),
                                     circle_radius_m=30), "Concentric rings")

    def test_rectangle_and_l_shape(self):
        self._fly(_make_rectangle_polygon_gps(self.o, 24, 18), "Polygon strips")
        self._fly(_make_l_shape_polygon_gps(self.o), "Polygon strips")

    def test_u_shaped_grid(self):
        cells = [[i, j] for i in range(6) for j in range(6) if j < 2 or j >= 4 or i < 2]
        self._fly(grid_cells_to_boundary_definition(cells, 5, self.o), "Grid strips")

    def test_grid_entry_uses_handoff_position_and_preserves_serpentine_legs(self):
        cells = [[i, j] for i in range(6) for j in range(4)]
        fence = BoundaryManager(grid_cells_to_boundary_definition(cells, 5, self.o), 2, self.o)
        plan = SearchPlanner(fence, self.s.camera, self.s.navigation, self.s.safety)
        plan.configure_camera(self.s.vision)
        original = plan.waypoints
        self.assertGreater(len(original), 4)
        plan.select_grid_entry(original[-1].as_point())
        self.assertEqual(plan.waypoints, original[::-1])
        ends = plan.waypoints[::2]
        self.assertLess(min(pt.east_m for pt in ends), 2.5)
        self.assertGreater(max(pt.east_m for pt in ends), 17.5)
        for a, b in zip(ends, ends[1:]):
            self.assertLessEqual(abs(a.east_m - b.east_m), plan.strip_spacing_m + 1e-6)
            self.assertLess((a.north_m - 15) * (b.north_m - 15), 0)
        for a, b in zip(plan.waypoints, plan.waypoints[1:]):
            self.assertTrue(fence.is_segment_safe(a.as_point(), b.as_point()))

    def test_grid_entry_starts_at_nearest_midfield_neighbor_cluster(self):
        cells = [[i, j] for i in range(6) for j in range(6)]
        fence = BoundaryManager(grid_cells_to_boundary_definition(cells, 5, self.o), 2, self.o)
        plan = SearchPlanner(fence, self.s.camera, self.s.navigation, self.s.safety)
        plan.configure_camera(self.s.vision)
        # Launch near the centre-south of the 30x30m grid (far from East=2.5 and East=27.5 corners)
        mid_start = LocalPointNE(3.0, 15.0)
        plan.select_grid_entry(mid_start)
        first_wp = plan.waypoints[0]
        self.assertLess(abs(first_wp.east_m - 15.0), plan.strip_spacing_m + 1.0)
        for a, b in zip(plan.waypoints, plan.waypoints[1:]):
            self.assertTrue(fence.is_segment_safe(a.as_point(), b.as_point()))

    def test_narrow_corridor_and_corner_views(self):
        self._fly(_make_rectangle_polygon_gps(self.o, 10, 6), "Polygon strips")
        self._fly(_make_rectangle_polygon_gps(self.o, 8, 8), "Polygon strips")

    def test_field_too_small_for_camera_standoff(self):
        self._fly(_make_rectangle_polygon_gps(self.o, 5, 5), "Polygon strips", SearchOutcome.INCOMPLETE_COVERAGE)
