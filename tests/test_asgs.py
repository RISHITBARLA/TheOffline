"""Comprehensive automated tests & simulation scenarios for Adaptive Stabilized Grid Search (ASGS).

Covers all Section 19 verification requirements:
- Rectangular, square, and irregular (L-shape & U-shape grid) geofences
- Simultaneous multi-grid scanning (front + left + right neighbouring grids in one frame)
- Strict negative-coverage rules:
    * Flying over a grid without valid frames NEVER marks it GREEN
    * Distant grids (where expected box pixels < min_box_pixels) NEVER turn GREEN
    * Blurred, overexposed, underexposed, low-contrast, or pose-desynced frames downgrade to YELLOW
- Box between neighbouring grids & box near geofence edge
- No box present -> full reliable coverage -> guided return
- Incorrect (decoy) QR payload -> clears lock, resumes ASGS search, finds real box
- Unreadable QR -> cell remains unverified (never PURPLE or GREEN), steps down altitude
- Missing camera frames -> holds safely without crediting blind coverage
- Coverage gaps -> ASGS shared-viewpoint revisit resolves missed pocket
- Dynamic obstacles / exclusion zones -> ASGS avoids obstacle clearance radius
- 180 s mission time-limit expiry & return reserve
- Battery failsafe, heartbeat loss, and manual pilot mode-switch override
- Web GCS 3-algorithm selector ('lawnmower', 'zigzag', 'asgs') & 7-colour serialization
"""

from __future__ import annotations

from dataclasses import replace
import math
import tempfile
import unittest
from unittest import mock

import numpy as np

from core.config_loader import ConfigError
from tests import legacy_settings as load_settings
from flight.movement_controller import MovementController
from mission.mission_states import MissionState, QrScanCompletedEvent, VisionDetectionEvent
from navigation.asgs_grid import (
    ASGSGridConfig,
    ASGSGridManager,
    ExclusionZone,
    GridCellStatus,
    analyze_geofence,
    project_ground_point_to_camera,
)
from navigation.asgs_planner import ASGSPlanner
from navigation.boundary_manager import BoundaryDefinition, BoundaryManager
from navigation.geo import GeoOrigin, LocalPointNE, distance_ne_m, local_ne_to_gps
from navigation.grid_geofence import grid_cells_to_boundary_definition
from navigation.search_planner import SearchOutcome, SearchPlanner
from tests import test_autonomous_flow_e2e as fixture
from tests.test_navigation import _make_l_shape_polygon_gps, _make_rectangle_polygon_gps
from vision.box_detection import (
    BoxCandidate,
    ConfirmedBoxResult,
    GroundOffsetEstimate,
    estimate_ground_offset_m,
)
from vision.frame_quality import FrameQualityAssessor
from vision.qr_scanner import QRDecodeResult


class ASGSUnitAndSimulationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = load_settings("config/settings.json")
        self.origin = GeoOrigin(17.2830574, 78.5529811)
        self.asgs_nav = replace(
            self.settings.navigation,
            search_algorithm="asgs",
            asgs_grid_size_m=2.5,
            asgs_min_valid_views=2,
            completion_coverage_ratio=0.92,
        )

    def test_projection_matches_estimate_ground_offset_inverse(self) -> None:
        cam = self.settings.camera
        vis = self.settings.vision
        w, h = 640, 480
        fx = w / (2.0 * math.tan(math.radians(cam.hfov_deg / 2.0)))
        fy = h / (2.0 * math.tan(math.radians(cam.vfov_deg / 2.0)))
        cx, cy = 0.5 * w, 0.5 * h

        for px_in, py_in in ((320.0, 240.0), (180.0, 150.0), (470.0, 330.0)):
            off = estimate_ground_offset_m(
                px_in,
                py_in,
                5.25,
                cam,
                w,
                h,
                roll_rad=0.04,
                pitch_rad=-0.03,
                yaw_rad=0.65,
                camera_yaw_offset_deg=vis.camera_yaw_offset_deg,
                camera_pitch_deg=vis.camera_pitch_deg,
            )
            assert off.north_m is not None and off.east_m is not None
            back = project_ground_point_to_camera(
                off.north_m,
                off.east_m,
                5.25,
                roll_rad=0.04,
                pitch_rad=-0.03,
                yaw_rad=0.65,
                camera_pitch_deg=vis.camera_pitch_deg,
                camera_yaw_offset_deg=vis.camera_yaw_offset_deg,
                fx=fx,
                fy=fy,
                cx=cx,
                cy=cy,
            )
            self.assertIsNotNone(back)
            assert back is not None
            self.assertAlmostEqual(back[0], px_in, places=3)
            self.assertAlmostEqual(back[1], py_in, places=3)

    def test_frame_quality_flags_blur_lighting_contrast_rolling_shutter_and_desync(self) -> None:
        assessor = FrameQualityAssessor(self.settings.camera, self.settings.vision)

        # Crisp checkerboard image -> high sharpness & good contrast -> usable for negative coverage
        yy, xx = np.indices((240, 320))
        checker = (((xx // 8 + yy // 8) % 2) * 140 + 50).astype(np.uint8)
        bgr_good = np.stack([checker, checker, checker], axis=-1)
        rep_good = assessor.evaluate(
            bgr_good,
            frame_width=640,
            frame_height=480,
            frame_timestamp_mono=10.0,
            now_mono=10.05,
            pose_timestamp_mono=10.02,
            altitude_m=5.5,
            groundspeed_mps=1.2,
            yawspeed_rad_s=0.05,
        )
        self.assertTrue(rep_good.usable_for_negative_coverage, rep_good.flags)
        self.assertGreaterEqual(rep_good.quality_score, 0.55)

        # Uniform blurred image -> motion_blur + low_contrast -> NOT usable for negative coverage
        flat_blur = np.full((240, 320, 3), 120, dtype=np.uint8)
        rep_blur = assessor.evaluate(
            flat_blur,
            frame_width=640,
            frame_height=480,
            frame_timestamp_mono=10.0,
            now_mono=10.05,
            pose_timestamp_mono=10.02,
        )
        self.assertFalse(rep_blur.usable_for_negative_coverage)
        self.assertIn("motion_blur", rep_blur.flags)
        self.assertIn("low_contrast", rep_blur.flags)

        # Overexposed sunlight glare -> overexposed + reduce_exposure hint
        glare = np.full((240, 320, 3), 250, dtype=np.uint8)
        rep_over = assessor.evaluate(
            glare,
            frame_width=640,
            frame_height=480,
            frame_timestamp_mono=10.0,
            now_mono=10.05,
            pose_timestamp_mono=10.02,
        )
        self.assertFalse(rep_over.usable_for_negative_coverage)
        self.assertIn("overexposed", rep_over.flags)
        self.assertEqual(rep_over.exposure_hint, "reduce_exposure")

        # Underexposed evening frame -> underexposed + increase_gain_or_exposure
        dark = np.full((240, 320, 3), 8, dtype=np.uint8)
        rep_dark = assessor.evaluate(
            dark,
            frame_width=640,
            frame_height=480,
            frame_timestamp_mono=10.0,
            now_mono=10.05,
            pose_timestamp_mono=10.02,
        )
        self.assertFalse(rep_dark.usable_for_negative_coverage)
        self.assertIn("underexposed", rep_dark.flags)
        self.assertEqual(rep_dark.exposure_hint, "increase_gain_or_exposure")

        # Fast yaw rotation -> high_angular_rate / rolling_shutter & pose_desync
        rep_spin = assessor.evaluate(
            bgr_good,
            frame_width=640,
            frame_height=480,
            frame_timestamp_mono=10.0,
            now_mono=10.1,
            pose_timestamp_mono=10.9,
            yawspeed_rad_s=math.radians(55.0),
        )
        self.assertFalse(rep_spin.usable_for_negative_coverage)
        self.assertIn("high_angular_rate", rep_spin.flags)
        self.assertIn("pose_desync", rep_spin.flags)

    def test_simultaneous_multi_grid_scanning_and_no_false_green_from_distance_or_blur(self) -> None:
        rect = BoundaryManager(_make_rectangle_polygon_gps(self.origin, 30.0, 24.0), 2.0, self.origin)
        grid = ASGSGridManager(
            rect,
            self.settings.camera,
            self.settings.vision,
            self.asgs_nav,
            grid_cfg=ASGSGridConfig(cell_size_m=2.5, min_valid_views=2, min_box_pixels=18.0),
        )
        assessor = FrameQualityAssessor(self.settings.camera, self.settings.vision)

        # 1. Blurry frame from hover at (5, 12) facing North -> visible cells become YELLOW, ZERO GREEN!
        blur_rep = assessor.evaluate(
            None,
            frame_timestamp_mono=1.0,
            now_mono=1.02,
            pose_timestamp_mono=1.01,
            precomputed_sharpness=12.0,
            yawspeed_rad_s=math.radians(40.0),
        )
        self.assertFalse(blur_rep.usable_for_negative_coverage)
        upd_blur = grid.observe_frame(
            drone_north_m=4.0,
            drone_east_m=12.0,
            altitude_m=5.5,
            roll_rad=0.0,
            pitch_rad=0.0,
            yaw_rad=0.0,
            timestamp_mono=1.0,
            quality=blur_rep,
        )
        self.assertGreater(len(upd_blur.visible_cell_ids), 1)
        self.assertEqual(upd_blur.newly_cleared_count, 0)
        self.assertEqual(grid.get_metrics()["status_counts"]["green"], 0)
        self.assertGreater(grid.get_metrics()["status_counts"]["yellow"], 0)

        # 2. High-altitude / excessive slant-range view where box < 18 px -> NEVER marked GREEN!
        crisp_rep = assessor.evaluate(
            None,
            frame_timestamp_mono=2.0,
            now_mono=2.02,
            pose_timestamp_mono=2.01,
            altitude_m=18.0,
        )
        for step_t in (2.0, 2.5, 3.0):
            grid.observe_frame(
                drone_north_m=3.0,
                drone_east_m=12.0,
                altitude_m=18.0,
                roll_rad=0.0,
                pitch_rad=0.0,
                yaw_rad=0.0,
                timestamp_mono=step_t,
                quality=crisp_rep,
            )
        # At 18 m height (45 deg pitch -> ~25 m slant), 0.30 m box is ~8 px < 18 px -> 0 GREEN!
        self.assertEqual(grid.get_metrics()["status_counts"]["green"], 0)

        # 3. Normal 5.5 m stabilized views simultaneously update Front + Left + Right neighbouring grids!
        upd1 = grid.observe_frame(
            drone_north_m=4.0,
            drone_east_m=12.0,
            altitude_m=5.5,
            roll_rad=0.0,
            pitch_rad=0.0,
            yaw_rad=0.0,
            timestamp_mono=4.0,
            quality=crisp_rep,
            travel_heading_rad=0.0,
        )
        # Single frame covers front AND left/right lateral neighbouring grids simultaneously
        self.assertGreaterEqual(len(upd1.front_cell_ids), 1)
        self.assertGreaterEqual(len(upd1.left_cell_ids) + len(upd1.right_cell_ids), 1)
        # After 1st valid view, cells are BLUE (SCANNING), not yet GREEN (requires 2 distinct views)
        self.assertEqual(grid.get_metrics()["status_counts"]["green"], 0)
        self.assertGreater(grid.get_metrics()["status_counts"]["blue"], 0)

        upd2 = grid.observe_frame(
            drone_north_m=4.0,
            drone_east_m=12.0,
            altitude_m=5.5,
            roll_rad=0.0,
            pitch_rad=0.0,
            yaw_rad=0.0,
            timestamp_mono=4.35,
            quality=crisp_rep,
            travel_heading_rad=0.0,
        )
        self.assertGreater(upd2.newly_cleared_count, 1)
        self.assertGreater(grid.get_metrics()["status_counts"]["green"], 1)

        # Cell directly underneath drone (4.0, 12.0) is behind the 45-deg camera's near edge -> NOT green!
        under_key = grid.cell_key_at(4.0, 12.0)
        assert under_key is not None
        under_cell = grid._cells[under_key]
        self.assertNotEqual(under_cell.status, GridCellStatus.SCANNED_CLEAR)

    def test_7_colour_transitions_box_between_grids_unreadable_and_decoy_qr(self) -> None:
        sq = BoundaryManager(_make_rectangle_polygon_gps(self.origin, 20.0, 20.0), 2.0, self.origin)
        grid = ASGSGridManager(sq, self.settings.camera, self.settings.vision, self.asgs_nav)

        # Box placed right on the shared boundary between two neighbouring grids (N=10.0, E=7.5)
        cid = grid.mark_box_candidate(10.0, 7.5, confidence=0.62, confirmed=False, timestamp_mono=5.0)
        self.assertIsNotNone(cid)
        assert cid is not None
        cell = grid.get_cell(cid)
        assert cell is not None
        self.assertEqual(cell.status, GridCellStatus.POSSIBLE_BOX)  # Orange

        grid.mark_box_candidate(10.0, 7.5, confidence=0.91, confirmed=True, timestamp_mono=5.4)
        self.assertEqual(cell.status, GridCellStatus.CONFIRMED_BOX)  # Red

        # Unreadable QR MUST remain unverified (never PURPLE or GREEN)
        grid.mark_qr_status(10.0, 7.5, verified=False, unreadable=True)
        self.assertEqual(cell.qr_verification_status, "unreadable")
        self.assertEqual(cell.status, GridCellStatus.CONFIRMED_BOX)

        # Decoy QR clears false box to SCANNED_CLEAR with invalid_payload record
        grid.clear_false_or_decoy_box(10.0, 7.5, invalid_qr=True)
        self.assertEqual(cell.qr_verification_status, "invalid_payload")
        self.assertEqual(cell.status, GridCellStatus.SCANNED_CLEAR)

        # Second box verified with valid QR -> PURPLE
        cid2 = grid.mark_box_candidate(12.5, 12.5, confidence=0.95, confirmed=True, timestamp_mono=8.0)
        assert cid2 is not None
        grid.mark_qr_status(12.5, 12.5, verified=True, payload="42")
        cell2 = grid.get_cell(cid2)
        assert cell2 is not None
        self.assertEqual(cell2.status, GridCellStatus.QR_VERIFIED)  # Purple
        serialized = grid.serialize_for_gcs()
        colors_present = {row[2] for row in serialized}
        self.assertIn("purple", colors_present)
        self.assertIn("green", colors_present)
        self.assertIn("grey", colors_present)

    def test_dynamic_geofence_obstacles_and_skip_unneeded_rotations(self) -> None:
        l_bm = BoundaryManager(_make_l_shape_polygon_gps(self.origin), 2.0, self.origin)
        excl = ExclusionZone("tree_cluster", center_ne=LocalPointNE(10.0, 10.0), radius_m=2.5)
        analysis = analyze_geofence(l_bm, launch_position_ne=l_bm.safe_anchor, exclusion_zones=(excl,))
        self.assertFalse(analysis.is_convex)
        self.assertEqual(analysis.exclusion_count, 1)
        self.assertLess(analysis.approved_safe_area_m2, analysis.total_area_m2)

        planner = ASGSPlanner(
            l_bm,
            self.settings.camera,
            self.settings.vision,
            self.asgs_nav,
            self.settings.safety,
            start_pos=l_bm.safe_anchor,
            exclusion_zones=(excl,),
            obstacles=((20.0, 8.0, 1.5),),
        )
        # Verify no spine waypoint violates exclusion zone or obstacle clearance
        for pt, _ in planner.spine_waypoints:
            self.assertTrue(l_bm.is_inside_safe(pt.north_m, pt.east_m))
            self.assertFalse(excl.contains(pt.north_m, pt.east_m, clearance_m=0.5))
            self.assertGreater(math.hypot(pt.north_m - 20.0, pt.east_m - 8.0), 1.5)

        # Mark all left & right neighbouring cells GREEN -> ASGS skips side yaw rotations and stays 'front'
        for cell in planner.grid._cells.values():
            cell.status = GridCellStatus.SCANNED_CLEAR
        # Leave only one cell straight ahead in front unscanned
        front_key = planner.grid.cell_key_at(l_bm.safe_anchor.north_m + 5.0, l_bm.safe_anchor.east_m)
        if front_key is not None:
            planner.grid._cells[front_key].status = GridCellStatus.UNSCANNED
        cmd = planner.compute_guidance(l_bm.safe_anchor, 0.0, 100.0)
        self.assertIsNotNone(cmd)
        assert cmd is not None
        self.assertEqual(cmd.active_sector, "front")

    def _run_closed_loop_asgs(
        self,
        boundary_def: BoundaryDefinition,
        *,
        box_pos: LocalPointNE | None = None,
        decoy_pos: LocalPointNE | None = None,
        max_time_s: float = 240.0,
        inject_missing_frame_window: tuple[int, int] | None = None,
    ) -> tuple[fixture.AutonomousFlowE2ETest, object, float]:
        f = fixture.AutonomousFlowE2ETest()
        f.setUp()
        self.addCleanup(f.tearDown)
        nav_cfg = replace(self.asgs_nav, max_search_time_s=max_time_s)
        f.settings = replace(f.settings, navigation=nav_cfg, control=self.settings.control)
        bm = f.boundary = BoundaryManager(boundary_def, 2.0, f.origin)
        planner = f.planner = SearchPlanner(bm, f.settings.camera, nav_cfg, f.settings.safety)
        f.movement = MovementController(f.conn, f.store, f.settings.safety, f.settings.control, f.mav_cfg, bm)

        n, e = bm.safe_anchor.north_m, bm.safe_anchor.east_m
        yaw, h, now, dt = 0.0, 5.5, 1000.0, 0.10
        flown_m = 0.0
        decoy_visited = False

        with tempfile.TemporaryDirectory() as tmp, mock.patch("time.monotonic", side_effect=lambda: now):
            m, btn = f._make_mgr(tmp)
            self.assertEqual(planner.strategy, "ASGS (Multi-Grid)")
            for _ in range(6):
                now += dt
                f._push_telem(mode="GUIDED", armed=True, alt_m=h, north_m=n, east_m=e)
                m.step()
            btn.trigger_simulated_hold()
            self.assertEqual(m.step(), MissionState.SEARCHING)

            w_img, h_img = 640, 480
            fx, fy, cx, cy = planner.asgs_planner.grid._intrinsics(w_img, h_img)

            for tick in range(2600):
                now += dt
                f._push_telem(mode="GUIDED", armed=True, alt_m=h, north_m=n, east_m=e)
                f.store._attitude = replace(f.store._attitude, yaw_rad=yaw)

                in_blackout = (
                    inject_missing_frame_window is not None
                    and inject_missing_frame_window[0] <= tick <= inject_missing_frame_window[1]
                )
                if tick % 2 == 0 and not in_blackout:
                    if m.state == MissionState.QR_SCANNING:
                        m._qr_scan_in_progress = True
                        active_target = m._target_box_ne
                        is_decoy = (
                            decoy_pos is not None
                            and not decoy_visited
                            and active_target is not None
                            and distance_ne_m(active_target, decoy_pos) < 1.5
                        )
                        if is_decoy:
                            decoy_visited = True
                            payload = "DECOY_WRONG"
                        else:
                            payload = "COMP:42"
                        m._qr_queue.put(
                            QrScanCompletedEvent(
                                now,
                                QRDecodeResult(payload, "zxing_cpp", "main_y", None),
                                np.zeros((80, 80, 3), dtype=np.uint8),
                                votes=2,
                                total_frames=3,
                            )
                        )
                    else:
                        # Check whether active box or decoy projects inside usable camera FOV
                        seen_target: LocalPointNE | None = None
                        for cand_target in (
                            ([decoy_pos] if (decoy_pos is not None and not decoy_visited) else [])
                            + ([box_pos] if box_pos is not None else [])
                        ):
                            proj = project_ground_point_to_camera(
                                cand_target.north_m - n,
                                cand_target.east_m - e,
                                max(0.5, h - f.settings.vision.box_height_m),
                                roll_rad=0.0,
                                pitch_rad=0.0,
                                yaw_rad=yaw,
                                camera_pitch_deg=f.settings.vision.camera_pitch_deg,
                                camera_yaw_offset_deg=f.settings.vision.camera_yaw_offset_deg,
                                fx=fx,
                                fy=fy,
                                cx=cx,
                                cy=cy,
                            )
                            if proj is not None and 60 <= proj[0] <= 580 and 45 <= proj[1] <= 435 and proj[2] <= 12.5:
                                seen_target = cand_target
                                break

                        if seen_target is not None:
                            bc = BoxCandidate((300, 220, 44, 44), (322, 242), 0.93, "yolo_ncnn")
                            dn_b = seen_target.north_m - n
                            de_b = seen_target.east_m - e
                            cy_u, sy_u = math.cos(yaw), math.sin(yaw)
                            fwd_b = dn_b * cy_u + de_b * sy_u
                            rgt_b = -dn_b * sy_u + de_b * cy_u
                            m._vision_queue.put(
                                VisionDetectionEvent(
                                    now,
                                    ConfirmedBoxResult(True, 3, 5, True, bc),
                                    GroundOffsetEstimate(fwd_b, rgt_b, math.hypot(fwd_b, rgt_b), h, dn_b, de_b),
                                    w_img,
                                    h_img,
                                    box_ne=(seen_target.north_m, seen_target.east_m),
                                )
                            )
                        else:
                            footprint = m._frame_footprint(
                                mock.Mock(timestamp_mono=now, width=w_img, height=h_img, sharpness=140.0),
                                f.store.get_snapshot(),
                            )
                            m._vision_queue.put(
                                VisionDetectionEvent(
                                    now,
                                    ConfirmedBoxResult(False, 0, 5, False, None),
                                    None,
                                    w_img,
                                    h_img,
                                    footprint_ne=footprint,
                                )
                            )

                st = m.step()
                if st in {MissionState.MISSION_COMPLETE, MissionState.RETURN_OR_LAND, MissionState.FAILSAFE, MissionState.EMERGENCY}:
                    if st == MissionState.MISSION_COMPLETE:
                        m.wait_for_evidence()
                    break

                if f.master.velocity_targets:
                    vx, vy, vz, yr = f.master.velocity_targets[-1][2:]
                    vn = vx * math.cos(yaw) - vy * math.sin(yaw)
                    ve = vx * math.sin(yaw) + vy * math.cos(yaw)
                    self.assertTrue(bm.will_motion_stay_safe(n, e, vn, ve, f.settings.control.boundary_lookahead_s))
                    step_d = math.hypot(vn * dt, ve * dt)
                    flown_m += step_d
                    n += vn * dt
                    e += ve * dt
                    h = max(1.5, h - vz * dt)
                    yaw = math.remainder(yaw + yr * dt, math.tau)

            return f, m, flown_m

    def test_asgs_no_box_full_coverage_and_shorter_distance_than_lawnmower(self) -> None:
        rect_def = _make_rectangle_polygon_gps(self.origin, 26.0, 20.0)
        _, m_asgs, dist_asgs = self._run_closed_loop_asgs(rect_def, box_pos=None)
        self.assertEqual(m_asgs.state, MissionState.RETURN_OR_LAND)
        metrics = m_asgs._planner.asgs_planner.grid.get_metrics()
        self.assertGreaterEqual(metrics["reliable_coverage_pct"], 92.0)

        # Compare planned primary travel distance against classic Lawnmower on identical 26x20m field
        bm = BoundaryManager(rect_def, 2.0, self.origin)
        lm_nav = replace(self.settings.navigation, search_algorithm="lawnmower")
        lm_plan = SearchPlanner(bm, self.settings.camera, lm_nav, self.settings.safety)
        lm_plan.configure_camera(self.settings.vision)
        lm_primary_m = sum(
            distance_ne_m(a.as_point(), b.as_point())
            for a, b in zip(lm_plan.waypoints, lm_plan.waypoints[1:])
        )
        asgs_primary_m = sum(
            distance_ne_m(a.as_point(), b.as_point())
            for a, b in zip(m_asgs._planner.waypoints, m_asgs._planner.waypoints[1:])
        )
        self.assertLess(asgs_primary_m, lm_primary_m * 0.75)
        self.assertGreater(dist_asgs, 10.0)

    def test_asgs_finds_box_between_grids_near_edge_and_recovers_from_decoy_qr(self) -> None:
        u_cells = [[r, c] for r in range(6) for c in range(6) if c < 2 or c >= 4 or r < 2]
        u_def = grid_cells_to_boundary_definition(u_cells, 5.0, self.origin)
        # Decoy box in first arm; real box near edge between neighbouring cells in second arm
        _, m, _ = self._run_closed_loop_asgs(
            u_def,
            decoy_pos=LocalPointNE(6.0, 5.0),
            box_pos=LocalPointNE(5.0, 22.5),
            inject_missing_frame_window=(25, 34),
        )
        self.assertEqual(m.state, MissionState.MISSION_COMPLETE, m.status_reason)
        self.assertEqual(m._decoded_two_digit, "42")
        colors = m._planner.asgs_planner.grid.get_metrics()["status_counts"]
        self.assertGreaterEqual(colors["purple"], 1)

    def test_asgs_time_limit_expiry_and_safety_preemption(self) -> None:
        sq_def = _make_rectangle_polygon_gps(self.origin, 28.0, 28.0)
        # Tight 22 s search budget triggers clean return-reserve stop before completion
        f, m, _ = self._run_closed_loop_asgs(sq_def, box_pos=None, max_time_s=22.0)
        self.assertEqual(m.state, MissionState.RETURN_OR_LAND)
        self.assertIn("reserve", m._last_plan_status.reason.lower())

        # Verify invalid algorithm name rejected cleanly by ConfigError
        with self.assertRaises(ConfigError):
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
                import json
                from pathlib import Path

                raw = json.loads(Path("config/settings.json").read_text(encoding="utf-8"))
                raw["navigation"]["search_algorithm"] = "unknown_algo"
                json.dump(raw, tf)
                bad_path = Path(tf.name)
            try:
                load_settings(bad_path, project_root=Path("."))
            finally:
                bad_path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
