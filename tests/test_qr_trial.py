"""Offline trial tests with a recording transport, fake clock and no camera hardware."""
from dataclasses import replace
import math
import tempfile
import threading
import unittest
from unittest import mock

import main
from core.config_loader import load_settings
from flight.movement_controller import MovementController
from flight.pixhawk_connection import MAV_CMD_NAV_LAND
from mission import qr_trial
from mission.mission_states import MissionState as State, QrScanCompletedEvent, VisionDetectionEvent
from navigation.boundary_manager import BoundaryDefinition, BoundaryManager
from navigation.coverage_map import CameraFootprint
from navigation.geo import local_ne_to_gps
from navigation.grid_geofence import grid_cells_to_boundary_definition
from navigation.search_planner import SearchPlanner
from tests import test_autonomous_flow_e2e as fixture
from vision.box_detection import BoxCandidate, CameraCalibration, ConfirmedBoxResult, GroundOffsetEstimate
from vision.camera import CapturedFrame
from vision.fast_camera import FastCamera
from vision.qr_scanner import QRDecodeResult


CALIB = CameraCalibration(640, 480, ((600, 0, 320), (0, 600, 240), (0, 0, 1)), (0, 0, 0, 0, 0))
DECODE = QRDecodeResult("COMP:42", "test", "gray", None)


def legacy_mount():
    """These recorded fixture distances and expected scan schedules assume 45 degrees."""
    settings = load_settings()
    return replace(settings, vision=replace(settings.vision, camera_pitch_deg=45.0))


class TrialTest(unittest.TestCase):
    def setUp(self):
        f = self.f = fixture.AutonomousFlowE2ETest()
        f.setUp()
        self.addCleanup(f.tearDown)
        self.tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.t = 1000.0
        self.enterContext(mock.patch("time.monotonic", side_effect=lambda: self.t))
        self.base = f.settings
        s = f.settings = qr_trial.trial_settings(f.settings)
        f.planner = SearchPlanner(f.boundary, s.camera, s.navigation, s.safety)
        f.movement = MovementController(f.conn, f.store, s.safety, s.control, s.mavlink, f.boundary)
        self.m, self.btn = f._make_mgr(self.tmp, camera_calibration=CALIB)

    def push(self, height=7.0, north=0.0, mode="GUIDED"):
        self.t += 0.21
        self.f._push_telem(mode=mode, armed=True, alt_m=height, north_m=north)
        self.m._last_processed_frame_mono = self.t

    def start(self):
        for _ in range(10):
            self.push()
            self.m.step()
        self.assertEqual(self.m.state, State.AWAIT_START)
        self.assertFalse(self.f.master.velocity_targets)
        self.btn.trigger_simulated_hold()
        self.assertEqual(self.m.step(), State.SEARCHING)

    def observe(self, x=10.0, y=0.0, height=7.0, north=0.0, age=0.0, visible=True):
        self.push(height, north)
        candidate = BoxCandidate((300, 220, 40, 40), (320, 240), .95, "mock")
        self.m._vision_queue.put(VisionDetectionEvent(
            self.t - age, ConfirmedBoxResult(True, 3, 5, visible, candidate),
            GroundOffsetEstimate(x - north, y, math.hypot(x - north, y), height), 640, 480,
            box_ne=(x, y),
        ))
        return self.m.step()

    def prepare_grid(self):
        f = self.f
        s = f.settings = self.base
        cells = [[r, c] for r in range(-2, 2) for c in range(-6, 6)]
        grid = grid_cells_to_boundary_definition(cells, 5.0, f.origin)
        f.boundary = BoundaryManager(grid, margin_m=2.0, origin=f.origin)
        f.planner = SearchPlanner(f.boundary, s.camera, s.navigation, s.safety)
        f.movement = MovementController(f.conn, f.store, s.safety, s.control, s.mavlink, f.boundary)
        self.m, self.btn = f._make_mgr(self.tmp, camera_calibration=CALIB)
        for _ in range(6):
            self.push()
            self.m.step()
        self.assertEqual(self.m.state, State.AWAIT_START)
        self.assertFalse(f.master.velocity_targets)

    def test_camera_diagnostics_and_unknowns(self):
        self.base = replace(self.base, vision=load_settings().vision)
        self.prepare_grid()
        status = self.m.get_gcs_snapshot()
        camera = status["vision"]
        self.assertEqual(camera["depression_deg"], 28)
        self.assertEqual(camera["tilt_from_nadir_deg"], 62)
        self.assertAlmostEqual(camera["effective_depression_deg"], 28)
        self.assertIsNotNone(camera["calibration_id"])
        self.assertIsNone(camera["distance_uncertainty_m"])
        self.assertIsNone(status["qr"]["candidate_confidence"])
        self.assertEqual(status["qr"]["remaining_here"], 0)

    def test_web_start_rechecked_and_no_delayed_start(self):
        self.prepare_grid()
        self.assertTrue(self.m.enqueue_remote_command("start_mission")[0])
        self.assertTrue(self.m.get_gcs_snapshot()["start_pending"])
        self.assertFalse(self.m.enqueue_remote_command("start_mission")[0])
        self.push(mode="LOITER")
        self.assertEqual(self.m.step(), State.AWAIT_START)
        self.assertIn("GUIDED", self.m.get_gcs_snapshot()["start_result"])
        self.assertFalse(self.m.enqueue_remote_command("start_mission")[0])
        self.push()
        self.assertEqual(self.m.step(), State.AWAIT_START)
        self.assertFalse(self.f.master.velocity_targets)
        self.assertTrue(self.m.enqueue_remote_command("start_mission")[0])
        self.t += 3
        self.push()
        self.assertEqual(self.m.step(), State.AWAIT_START)
        self.assertIn("expired", self.m.get_gcs_snapshot()["start_result"])
        self.assertIsNone(self.m._search_start_mono)

    def test_inset_blocks_start_and_rtl_keeps_reason(self):
        self.prepare_grid()
        self.push(height=5.79, north=8.2)
        self.assertEqual(self.m.step(), State.AWAIT_START)
        self.assertIn("0.20 m", self.m.get_gcs_snapshot()["start_blocker"])
        self.assertTrue(self.m.enqueue_remote_command("rtl")[0])
        self.assertEqual(self.m.step(), State.EMERGENCY)
        status = self.m.get_gcs_snapshot()
        self.assertIn("0.20 m", status["last_start_blocker"])
        self.assertFalse(status["allowed_commands"]["rtl"])
        self.assertFalse(self.m.enqueue_remote_command("rtl")[0])
        self.assertFalse(self.f.master.velocity_targets)

    def test_grid_rtl_overrides_pending_start(self):
        self.prepare_grid()
        self.assertTrue(self.m.enqueue_remote_command("start_mission")[0])
        self.assertTrue(self.m.enqueue_remote_command("rtl")[0])
        self.assertEqual(self.m.step(), State.EMERGENCY)
        self.assertFalse(self.m.get_gcs_snapshot()["start_pending"])
        self.assertFalse(self.f.master.velocity_targets)
        self.assertIsNone(self.m._search_start_mono)

    def test_grid_voltage_dip_recovers_but_sustained_low_wins_over_box(self):
        self.prepare_grid()
        self.btn.trigger_simulated_hold()
        self.assertEqual(self.m.step(), State.SEARCHING)

        def sample(volts, dt):
            self.t += dt
            self.f._push_telem(mode="GUIDED", armed=True, alt_m=5.5, batt_v=volts)
            self.m._vision_queue.put(VisionDetectionEvent(
                self.t, ConfirmedBoxResult(False, 0, 5, False, None), None, 640, 480))
            return self.m.step()

        grace = self.f.safety_cfg.battery_low_grace_s
        self.assertEqual(sample(10.4, .2), State.SEARCHING)
        self.assertEqual(sample(12.4, grace / 2), State.SEARCHING)
        self.assertEqual(self.observe(x=5.25, height=5.5), State.BOX_DETECTED)
        self.assertEqual(sample(10.4, .2), State.TARGET_ALIGNMENT)
        self.assertEqual(sample(10.4, grace + .01), State.FAILSAFE)
        self.assertFalse(self.m._land_requested)
        self.m.step()
        self.assertTrue(self.m._land_requested)
        self.push(mode="LAND")
        self.assertEqual(self.m.step(), State.EMERGENCY)
        self.assertIn("10.40V", self.m.status_reason)
        self.assertIn("FAILSAFE", self.m.status_reason)
        self.assertTrue(self.f.movement.emergency_latched)

    def test_grid_hint_interrupts_pass_but_never_approaches_until_confirmed(self):
        self.prepare_grid()
        self.btn.trigger_simulated_hold()
        self.assertEqual(self.m.step(), State.SEARCHING)
        self.observe(visible=False)
        self.push()
        candidate = BoxCandidate((400, 220, 40, 40), (420, 240), .9, "mock")
        self.m._vision_queue.put(VisionDetectionEvent(
            self.t, ConfirmedBoxResult(False, 1, 5, True, candidate),
            GroundOffsetEstimate(6, 2, math.hypot(6, 2), 6.75), 640, 480,
            tentative=True, box_ne=(6, 2)))
        self.assertEqual(self.m.step(), State.SEARCHING)
        self.assertEqual(self.f.master.velocity_targets[-1][2:5], (0, 0, 0))
        self.assertGreater(self.f.master.velocity_targets[-1][5], 0)
        self.assertFalse(self.m._box_coord_locked)
        self.assertEqual(self.observe(6, 2), State.BOX_DETECTED)
        self.assertEqual(self.observe(6, 2), State.TARGET_ALIGNMENT)
        self.assertFalse(self.m._land_requested)

    def test_normal_grid_does_not_land_on_baro_dip_wind_or_single_qr_vote(self):
        defaults = legacy_mount()
        self.base = replace(self.base, mission=defaults.mission, control=defaults.control,
                            vision=defaults.vision)
        self.prepare_grid()
        self.btn.trigger_simulated_hold()
        self.assertEqual(self.m.step(), State.SEARCHING)
        # Detect box and settle (box_settle_s=0.5s) into TARGET_ALIGNMENT with multiple step-down heights
        self.assertEqual(self.observe(x=4.5, height=5.5), State.BOX_DETECTED)
        for _ in range(4):
            if self.observe(x=4.5, height=5.5) == State.TARGET_ALIGNMENT:
                break
        self.assertEqual(self.m.state, State.TARGET_ALIGNMENT)
        self.assertGreater(len(self.m._qr_step_altitudes), 1)

        # 1. Brief baro dip below 2.0m scan floor climbs back instead of landing
        self.assertEqual(self.observe(x=4.5, height=1.92), State.TARGET_ALIGNMENT)
        vx, vy, vz, _ = self.f.master.velocity_targets[-1][2:]
        self.assertEqual((vx, vy), (0.0, 0.0))
        self.assertLess(vz, 0.0)
        self.assertFalse(self.m._land_requested)

        # 2. Wind drift (>0.20 m/s) during QR_SCANNING must NOT abort and land
        self.m._state = State.QR_SCANNING
        self.m._trial_scan_started = self.t
        self.m._qr_scan_in_progress = True
        self.push(height=3.0, north=1.5)
        self.f.store._position = replace(self.f.store._position, vn_mps=0.35, ve_mps=0.10, vd_mps=0.05)
        self.assertEqual(self.m.step(), State.QR_SCANNING)
        self.assertFalse(self.m._land_requested)

        # 3. Single-vote (1 < 2) QR decode at higher step descends closer instead of landing
        prev_idx = self.m._qr_step_index
        self.m._qr_queue.put(QrScanCompletedEvent(self.t, DECODE, "crop", 1, 2))
        self.assertEqual(self.m.step(), State.TARGET_ALIGNMENT)
        self.assertEqual(self.m._qr_step_index, prev_idx + 1)
        self.assertFalse(self.m._land_requested)

        # 4. Close-in locked coordinates keep descending forward even if YOLO drops box from FOV
        self.t += 1.0
        self.push(height=2.8, north=2.3)
        self.f.store._attitude = replace(self.f.store._attitude, yaw_rad=0.0)
        self.m._trial_visible = False
        self.assertEqual(self.m.step(), State.TARGET_ALIGNMENT)
        self.assertFalse(self.m._land_requested)

    def test_lost_grid_box_with_fresh_detector_recovers_height_and_resumes(self):
        self.prepare_grid()
        self.btn.trigger_simulated_hold()
        self.assertEqual(self.m.step(), State.SEARCHING)
        self.assertEqual(self.observe(x=5, height=5.5), State.BOX_DETECTED)
        self.assertEqual(self.observe(x=5, height=5.5), State.TARGET_ALIGNMENT)
        for _ in range(20):
            if self.observe(x=5, height=4, visible=False) == State.SEARCHING:
                break
            self.assertEqual(self.f.master.velocity_targets[-1][2:5], (0, 0, 0))
        self.assertEqual(self.m.state, State.SEARCHING)
        self.assertFalse(self.m._box_coord_locked)
        self.assertEqual(self.observe(height=4, visible=False), State.SEARCHING)
        self.assertEqual(self.f.master.velocity_targets[-1][2:4], (0, 0))
        self.assertLess(self.f.master.velocity_targets[-1][4], 0)
        for _ in range(2):
            self.assertEqual(self.observe(height=5.5, visible=False), State.SEARCHING)
        self.assertGreater(math.hypot(*self.f.master.velocity_targets[-1][2:4]), 0)
        self.assertFalse(self.m._land_requested)
        self.assertEqual(self.observe(x=5, height=5.5), State.BOX_DETECTED)

    def test_near_box_uses_forward_descent_from_first_aligned_command(self):
        settings = legacy_mount()
        cmd = qr_trial.guide(settings, 5.5, 2.5, 3.2, 0, 1)
        self.assertGreater(cmd.forward_mps, 0)
        self.assertGreater(cmd.down_mps, 0)
        self.assertAlmostEqual(cmd.forward_mps / cmd.down_mps, (3.2 - 2.25) / 3)
        self.assertAlmostEqual(qr_trial.guide(settings, 3, 2, 1.75, 0, 1).forward_mps, 0)

    def test_grid_waypoint_then_turn_and_descend(self):
        self.prepare_grid()
        self.assertTrue(self.m.enqueue_remote_command("start_mission")[0])
        self.assertEqual(self.m.step(), State.SEARCHING)
        self.assertIn("accepted", self.m.get_gcs_snapshot()["start_result"])
        self.assertEqual(self.observe(age=0.3), State.SEARCHING)  # captured before Start
        self.assertEqual(self.observe(visible=False), State.SEARCHING)
        wp = self.m._last_plan_status.next_waypoint
        vx, vy, vz, _ = self.f.master.velocity_targets[-1][2:]
        self.assertGreater(vx * wp.north_m + vy * wp.east_m, 0)
        self.assertAlmostEqual(vx * wp.east_m - vy * wp.north_m, 0)
        self.assertIn("Commanded", self.m.status_reason)
        self.assertIsNone(self.m.get_gcs_snapshot()["map"]["target_box_ne"])
        self.assertEqual(self.observe(x=6.75, y=0.7), State.BOX_DETECTED)
        self.assertTrue(self.m.get_gcs_snapshot()["vision"]["target_visible"])
        # This fixture has no explicit scan height, so its floor is 3 m.
        self.assertEqual(self.m._qr_step_altitudes, [3])
        self.assertEqual(self.observe(x=6.75, y=0.7), State.TARGET_ALIGNMENT)
        self.observe(x=6.75, y=0.7)
        vx, vy, vz, yaw = self.f.master.velocity_targets[-1][2:]
        self.assertGreater(yaw, 0)
        self.assertEqual((vx, vy, vz), (0, 0, 0))
        for _ in range(4):
            self.observe(x=6.75)
        vx, vy, vz, yaw = self.f.master.velocity_targets[-1][2:]
        self.assertGreater(vx, 0)
        self.assertGreater(vz, 0)
        self.assertEqual(vy, 0)
        self.observe(visible=False)
        self.assertEqual(self.f.master.velocity_targets[-1][2:], (0, 0, 0, 0))
        self.assertFalse(self.m.get_gcs_snapshot()["vision"]["target_visible"])
        self.m.enqueue_remote_command("rtl")
        self.assertEqual(self.m.step(), State.EMERGENCY)
        self.assertIsNone(self.m.get_gcs_snapshot()["map"]["target_box_ne"])

    def test_grid_strip_turns_with_configured_acceleration_and_fence(self):
        self.base = replace(self.base, control=load_settings().control)
        self.prepare_grid()
        self.btn.trigger_simulated_hold()
        self.assertEqual(self.m.step(), State.SEARCHING)
        n = e = yaw = 0.0
        height = 7.0
        # Ideal velocity tracking, with control running faster than inference.
        for i in range(500):
            self.t += .101
            self.f._push_telem(mode="GUIDED", armed=True, alt_m=height, north_m=n, east_m=e)
            self.f.store._attitude = replace(self.f.store._attitude, yaw_rad=yaw)
            if i % 2 == 0:
                self.m._vision_queue.put(VisionDetectionEvent(
                    self.t, ConfirmedBoxResult(False, 0, 5, False, None), None, 640, 480))
            self.assertEqual(self.m.step(), State.SEARCHING)
            self.assertNotIn("Blocked", self.m.status_reason)
            self.assertTrue(self.f.boundary.is_inside_safe(n, e))
            vx, vy, vz, yr = self.f.master.velocity_targets[-1][2:]
            n += .101 * (vx * math.cos(yaw) - vy * math.sin(yaw))
            e += .101 * (vx * math.sin(yaw) + vy * math.cos(yaw))
            yaw += .101 * yr
            height -= .101 * vz
            if self.f.planner.current_waypoint_index >= 3:
                break
        self.assertGreaterEqual(self.f.planner.current_waypoint_index, 3)
        self.assertGreater(self.f.planner.coverage_map.get_stats().visited_cells, 0)

    def test_grid_scan_height_depends_on_qr_resolution_range_and_floor(self):
        s = legacy_mount()
        self.assertEqual(qr_trial.grid_scan_levels(s, 4.05, box_range_m=3.8), [3, 2.5, 2])
        self.assertEqual(qr_trial.grid_scan_levels(s, 4.05, box_range_m=2.85), [2.5, 2])
        small = replace(s, vision=replace(s.vision, qr_size_m=0.12))
        self.assertEqual(qr_trial.grid_scan_levels(small, 5.5, box_range_m=6), [2])
        raised = replace(s, safety=replace(s.safety, min_altitude_m=3.6))
        self.assertEqual(qr_trial.grid_scan_levels(raised, 5.5, box_range_m=5), [3.6])
        self.assertEqual(qr_trial.grid_scan_levels(raised, 3.5, box_range_m=5), [])

    def test_grid_early_lock_noisy_bearings_approach_then_decode(self):
        # Simulated 4.05 m handoff. Alternate the measurement across the
        # heading tolerance at 5 Hz while the control loop runs at 10 Hz.
        defaults = legacy_mount()
        self.base = replace(self.base, mission=defaults.mission, control=defaults.control,
                            vision=defaults.vision)
        self.prepare_grid()
        f, m = self.f, self.m
        h, yaw, dt = 4.05, math.radians(49), .101
        n = e = vn = ve = down = 0.0
        self.push(h)
        self.assertTrue(m.enqueue_remote_command("start_mission")[0])
        self.assertEqual(m.step(), State.SEARCHING)
        self.assertEqual(self.observe(x=10.2, height=h), State.SEARCHING)  # outside selected grid
        bx, by = 3.8 * math.cos(yaw), 3.8 * math.sin(yaw)
        scans = []
        first_motion = None
        candidate = BoxCandidate((290, 215, 60, 50), (320, 240), .95, "mock")
        for tick in range(400):
            self.t += dt
            f._push_telem(mode="GUIDED", armed=True, alt_m=h, north_m=n, east_m=e)
            f.store._attitude = replace(f.store._attitude, yaw_rad=yaw)
            f.store._position = replace(f.store._position, vn_mps=vn, ve_mps=ve, vd_mps=down)
            cy, sy = math.cos(yaw), math.sin(yaw)
            r = math.hypot(bx - n, by - e)
            forward = (bx - n) * cy + (by - e) * sy
            right = (by - e) * cy - (bx - n) * sy
            self.assertTrue(CameraFootprint.project(defaults.camera, h - .25, .85, 45).contains(forward, right))
            if m.state == State.QR_SCANNING:
                self.assertEqual((vn, ve, down), (0, 0, 0))
                scans.append((h, r))
                result = DECODE if h <= 2.1 else None
                m._qr_scan_in_progress = True
                m._qr_queue.put(QrScanCompletedEvent(self.t, result, "crop", 2 if result else 0, 2))
            elif tick % 2 == 0:
                jitter = .32 if tick % 4 == 0 else -.32
                m._vision_queue.put(VisionDetectionEvent(
                    self.t, ConfirmedBoxResult(True, 3, 5, True, candidate),
                    GroundOffsetEstimate(forward, right + jitter, r, h - .25), 640, 480,
                    box_ne=(bx - jitter * sy, by + jitter * cy),
                ))
            state = m.step()
            if state == State.RESULT_VALIDATION:
                break
            vx, vy, down, yr = f.master.velocity_targets[-1][2:]
            if vx > 0 and first_motion is None:
                first_motion = tick * dt
                self.assertIn("Commanded forward", m.status_reason)
            self.assertGreaterEqual(vx, 0)
            self.assertAlmostEqual(vy, 0)
            vn, ve = vx * cy - vy * sy, vx * sy + vy * cy
            self.assertTrue(f.boundary.will_motion_stay_safe(n, e, vn, ve, defaults.control.boundary_lookahead_s))
            n, e, h, yaw = n + vn*dt, e + ve*dt, h - down*dt, yaw + yr*dt
            self.assertGreaterEqual(h, 2)
        self.assertEqual(m.state, State.RESULT_VALIDATION, m.status_reason)
        self.assertLess(first_motion, 3)
        self.assertEqual(len(scans), 3)
        for (alt, distance), target in zip(scans, [3, 2.5, 2]):
            self.assertAlmostEqual(alt, target, delta=.11)
            self.assertAlmostEqual(distance, target - .25, delta=.25)
        self.assertGreater(scans[0][1], scans[1][1])
        self.assertGreater(scans[1][1], scans[2][1])
        self.assertEqual(m.step(), State.MISSION_COMPLETE)
        m.wait_for_evidence()
        self.assertEqual(m.get_gcs_snapshot()["qr"]["two_digit_code"], "42")
        self.assertEqual(m.step(), State.RETURN_OR_LAND)

    def test_grid_near_box_closes_and_decodes_first_burst_with_real_scanner(self):
        from mission.qr_payload_parser import load_qr_rule
        from vision.qr_scanner import QRScanner, cv2, np
        if not hasattr(cv2, "QRCodeEncoder_create"):
            self.skipTest("Requires OpenCV QR encoder")
        s = legacy_mount()
        self.base = replace(self.base, mission=s.mission, control=s.control, vision=s.vision)
        self.prepare_grid()
        m = self.m
        camera = m._camera = mock.MagicMock(spec=FastCamera)
        camera.is_open = True
        m._qr_scanner = QRScanner(s.vision)
        m._qr_rule = load_qr_rule("config/qr_rule.json")
        symbol = cv2.QRCodeEncoder_create().encode("42")[2:-2, 2:-2]
        paper = np.pad(np.repeat(np.repeat(symbol, 6, axis=0), 6, axis=1), 24, constant_values=255)
        side = paper.shape[0] - 1
        src = np.float32([[0, 0], [side, 0], [side, side], [0, side]])
        dst = np.float32([[31, 50], [158, 43], [170, 139], [19, 145]])
        plane = np.full((1520, 2028), 75, dtype=np.uint8)
        plane[665:855, 919:1109] = cv2.warpPerspective(
            paper, cv2.getPerspectiveTransform(src, dst), (190, 190), borderValue=75)

        def capture(**kwargs):
            self.t += .04
            exposure = plane.copy()
            # Independent simulated background sensor noise on each exposure.
            exposure[:12] = np.random.default_rng(int(self.t*100)).integers(
                70, 80, size=exposure[:12].shape, dtype=np.uint8)
            return CapturedFrame(None, self.t, 640, 480, "fast", main_y=exposure,
                                 main_y_timestamp_mono=self.t, main_size=(2028, 1520))

        camera.get_latest_frame.side_effect = capture
        h, n, x = 4.05, 0.0, 2.85
        self.push(h)
        self.assertTrue(m.enqueue_remote_command("start_mission")[0])
        self.assertEqual(m.step(), State.SEARCHING)
        for _ in range(100):
            if self.observe(x=x, height=h, north=n) == State.QR_SCANNING:
                break
            forward, _, down, _ = self.f.master.velocity_targets[-1][2:]
            n += forward * .21
            h -= down * .21
        self.assertEqual(m.state, State.QR_SCANNING, m.status_reason)
        self.assertAlmostEqual(h, 2.5, delta=.11)
        self.assertAlmostEqual(x - n, 2.25, delta=.15)
        self.assertEqual(m.step(), State.QR_SCANNING)
        m._qr_thread.join(timeout=5)
        self.assertEqual(m.step(), State.RESULT_VALIDATION, m.status_reason)
        self.assertEqual(m._pending_qr_event.votes, 2)
        self.assertEqual(m.step(), State.MISSION_COMPLETE)
        m.wait_for_evidence()
        self.assertEqual(m.get_gcs_snapshot()["qr"]["two_digit_code"], "42")
        self.assertEqual(m.step(), State.RETURN_OR_LAND)
        camera.capture_full_res_still.assert_not_called()

    def test_profile_and_readiness(self):
        s = self.f.settings
        self.assertFalse(self.base.mission.qr_trial)
        self.assertEqual(s.navigation.search_altitude_m, 7)
        self.assertEqual(s.vision.qr_step_down_altitudes_m, (7, 5, 4, 3.5, 3))
        self.assertEqual(s.safety.min_altitude_m, 3)
        raised = qr_trial.trial_settings(replace(s, safety=replace(s.safety, min_altitude_m=4.2)))
        self.assertEqual(raised.vision.qr_step_down_altitudes_m, (7, 5, 4.2))
        with mock.patch.object(main, "run_mission_app") as launch:
            self.assertEqual(main.main(["--qr-trial", "--validate-ready"]), 2)
            self.assertEqual(main.main(["--qr-trial", "--gcs-setup"]), 2)
            launch.assert_not_called()

    def test_early_or_unstable_start_never_sends_a_command(self):
        for _ in range(9):
            self.push(6.0)
            self.m.step()
        self.assertEqual(self.m.state, State.ARMED)
        self.btn.trigger_simulated_hold()
        for _ in range(7):
            self.push()
            self.m.step()
        self.assertEqual(self.m.state, State.AWAIT_START)
        self.push(6.4)
        self.btn.trigger_simulated_hold()
        self.assertEqual(self.m.step(), State.AWAIT_START)
        self.assertFalse(self.m.get_gcs_snapshot()["allowed_commands"]["start_mission"])
        self.assertFalse(self.f.master.velocity_targets)

    def test_turn_right_then_hold_on_missing_wrong_or_expired_box(self):
        self.start()
        self.assertEqual(self.observe(age=2), State.SEARCHING)
        self.assertEqual(self.observe(x=29), State.SEARCHING)
        self.assertEqual(self.observe(y=3), State.BOX_DETECTED)
        self.assertEqual(self.observe(y=3), State.TARGET_ALIGNMENT)
        self.observe(y=3)
        packet = self.f.master.velocity_targets[-1]
        self.assertGreater(packet[5], 0)
        self.assertEqual(packet[2:5], (0, 0, 0))
        for args in (dict(y=3, visible=False), dict(y=-2), dict(y=3, age=2)):
            self.observe(**args)
            self.assertEqual(self.f.master.velocity_targets[-1][2:], (0, 0, 0, 0))
        self.t += 3.1
        self.push()
        self.assertEqual(self.m.step(), State.RETURN_OR_LAND)

    def test_dead_detector_blocks_handoff(self):
        self.m._box_detector.is_alive.return_value = False
        for _ in range(12):
            self.push()
            self.m.step()
        self.assertEqual(self.m.state, State.ARMED)
        self.assertFalse(self.f.master.velocity_targets)

    def test_deadline_preempts_every_work_stage_even_with_queued_qr(self):
        self.start()
        self.assertEqual(self.m._settings.mission.max_uav_phase_time_s, 300.0)
        for state in (State.SEARCHING, State.BOX_DETECTED, State.TARGET_ALIGNMENT,
                      State.QR_SCANNING, State.RESULT_VALIDATION):
            with self.subTest(state=state):
                mgr, _ = self.f._make_mgr(self.tmp, camera_calibration=CALIB)
                mgr._state = state
                mgr._home_pos = self.m._home_pos
                mgr._search_start_mono = self.t
                mgr._qr_scan_in_progress = True
                mgr._pending_qr_event = QrScanCompletedEvent(self.t, DECODE, "image", 2, 2)
                mgr._qr_queue.put(mgr._pending_qr_event)
                self.t += 300
                self.f._push_telem(mode="GUIDED", armed=True, alt_m=7, north_m=8)
                # No status poll, browser, mission command or QR completion is needed.
                self.assertEqual(mgr.step(), State.RETURN_OR_LAND)
                self.assertIsNone(mgr._result_thread)
                self.assertEqual(self.f.master.velocity_targets[-1][2:5], (0, 0, 0))
                metrics = mgr.get_gcs_snapshot()["flight_metrics"]
                self.assertTrue(metrics["timer_expired"])
                self.assertTrue(metrics["timer_completed"])
                self.assertFalse(metrics["timer_active"])
                self.assertEqual(metrics["time_remaining_s"], 0)
                self.assertEqual(metrics["search_elapsed_s"], 300)

    def test_no_travel_deduction_and_no_pause_during_hold(self):
        self.start()
        start = self.m._search_start_mono
        self.m._sweep_progress_rad = math.tau
        for elapsed in (180, 299):
            self.t = start + elapsed - .21
            self.assertEqual(self.observe(x=10, north=10, visible=False), State.SEARCHING)
            self.assertEqual(self.m.get_gcs_snapshot()["flight_metrics"]["time_remaining_s"], 300 - elapsed)
        self.m.enqueue_remote_command("hold")
        self.t = start + 299.99
        self.f._push_telem(mode="GUIDED", armed=True, alt_m=7, north_m=10)
        self.assertEqual(self.m.step(), State.SEARCHING)
        self.assertTrue(self.m._remote_hold_active)
        self.t = start + 300
        self.assertEqual(self.m.step(), State.RETURN_OR_LAND)
        self.assertFalse(self.m._remote_hold_active)

    def test_return_tracks_start_location_then_requests_land_once(self):
        # Arming at N=0, Start at N=8 and expiry at N=-4.
        for i in range(11):
            self.push(north=0 if i < 3 else 8)
            self.m.step()
        self.btn.trigger_simulated_hold()
        self.assertEqual(self.m.step(), State.SEARCHING)
        self.assertEqual(self.m._home_pos.north_m, 8)
        self.t += 300
        self.push(north=-4)
        self.assertEqual(self.m.step(), State.RETURN_OR_LAND)
        self.push(north=0)
        self.m.step()
        self.assertGreater(self.f.master.velocity_targets[-1][2], 0)
        self.assertFalse(self.m._land_requested)
        self.push(north=8)
        self.m.step()
        self.m.step()
        self.assertTrue(self.m._land_requested)
        self.assertEqual([c for c, _ in self.f.master.all_commands_long].count(MAV_CMD_NAV_LAND), 1)
        self.assertEqual(self.m.get_gcs_snapshot()["flight_metrics"]["search_elapsed_s"], 300)

    def test_slow_evidence_write_does_not_block_early_return(self):
        self.start()
        self.push(north=8)
        self.m._state = State.RESULT_VALIDATION
        self.m._pending_qr_event = QrScanCompletedEvent(self.t, DECODE, "image", 2, 2)
        release = threading.Event()
        def save(**kwargs):
            release.wait(timeout=2)
            return mock.Mock(result_id=1)
        self.m._result_logger.save_result = save
        try:
            self.assertEqual(self.m.step(), State.MISSION_COMPLETE)
            self.assertEqual(self.m.step(), State.RETURN_OR_LAND)
            self.push(north=8)
            self.m.step()
            self.assertLess(self.f.master.velocity_targets[-1][2], 0)
            self.assertIsNone(self.m.saved_result)
            metrics = self.m.get_gcs_snapshot()["flight_metrics"]
            self.assertTrue(metrics["timer_completed"])
            self.assertFalse(metrics["timer_expired"])
            self.assertGreater(metrics["time_remaining_s"], 299)
        finally:
            release.set()
            self.m.wait_for_evidence()
        self.assertIsNotNone(self.m.saved_result)

    def test_pilot_takeover_at_expiry_has_priority(self):
        self.start()
        self.t += 300
        self.push(mode="LOITER")
        self.assertEqual(self.m.step(), State.EMERGENCY)
        self.assertIn("LOITER while armed", self.m.status_reason)
        self.assertFalse(self.f.master.velocity_targets)
        self.assertFalse(self.m._land_requested)

    def test_missing_height_cannot_trigger_landing_away_from_start(self):
        self.start()
        self.t += 300
        self.push(north=12)
        self.assertEqual(self.m.step(), State.RETURN_OR_LAND)
        self.f.store._position = replace(self.f.store._position, relative_alt_m=None, down_m=None)
        self.m._step_return_or_land(self.f.store.get_snapshot(), self.t)
        self.assertFalse(self.m._land_requested)
        self.assertEqual(self.f.master.velocity_targets[-1][2:5], (0, 0, 0))

    def test_oblique_coverage_and_sweep_across_wrap_then_route(self):
        view = CameraFootprint.project(self.f.settings.camera, 7, 1, 45)
        self.assertAlmostEqual(view.far_m, 16.8995, places=3)
        self.assertFalse(view.contains(0, 0))
        self.assertTrue(view.contains(7, 0))
        self.assertFalse(view.contains(35, 0))
        self.start()
        self.push()
        self.m.step()
        self.assertEqual(self.f.planner.coverage_map.get_stats().visited_cells, 0)
        for degree in range(0, 363, 2):
            self.push()
            angle = math.remainder(math.radians(degree), math.tau)
            self.f.store._attitude = replace(self.f.store._attitude, yaw_rad=angle)
            self.m._vision_queue.put(VisionDetectionEvent(
                self.t, ConfirmedBoxResult(False, 0, 5, False, None), None, 640, 480))
            self.assertEqual(self.m.step(), State.SEARCHING)
            if degree < 360:
                self.assertEqual(self.f.master.velocity_targets[-1][2:5], (0, 0, 0))
                self.assertAlmostEqual(self.f.master.velocity_targets[-1][5], math.radians(8))
        self.assertGreaterEqual(self.m._sweep_progress_rad, math.tau)
        self.assertGreater(math.hypot(*self.f.master.velocity_targets[-1][2:4]), 0)
        self.assertGreater(self.f.planner.coverage_map.get_stats().visited_cells, 0)

    def test_vision_worker_projects_box_top_before_inference_and_skips_duplicates(self):
        self.start()
        self.m._box_detector.detect.return_value = [BoxCandidate((300, 222, 40, 36), (320, 240), .95, "mock")]
        def next_frame(timeout):
            self.push()
            if not frames:
                self.m._stop_event.set()
            else:
                self.m._yolo_pending_frame = CapturedFrame("image", frames.pop(0), 640, 480, "mock")
            return True
        frames = [self.t + offset for offset in (.21, .21, .63, .84)]
        with mock.patch.object(self.m._yolo_frame_event, "wait", side_effect=next_frame):
            self.m._vision_worker_loop()
        self.assertEqual(self.m._box_detector.detect.call_count, 3)
        self.assertEqual(self.m.step(), State.BOX_DETECTED)
        self.assertAlmostEqual(self.m._target_box_ne.north_m, 6.75)

    def test_turn_left_and_fresh_alignment_required_before_descent(self):
        s = self.f.settings
        cmd = qr_trial.guide(s, 7, 5, 6.75, -.3, 5)
        self.assertLess(cmd.yaw_rate_rad_s, 0)
        self.assertEqual((cmd.forward_mps, cmd.down_mps), (0, 0))
        self.assertEqual(qr_trial.guide(s, 7, 5, 6.75, 0, 0.1).phase, "turn")
        self.assertEqual(qr_trial.guide(s, 7, 5, 12, 0, 1).down_mps, 0)
        self.assertEqual(qr_trial.guide(s, 2.9, 3, 2.65, 0, 1).phase, "stop")
        self.assertEqual(qr_trial.guide(s, 4, 3, math.nan, 0, 1).phase, "stop")

    def test_complete_sequence_to_two_votes_at_four_metres(self):
        self.start()
        self.observe()
        self.observe()
        for _ in range(4):
            self.observe()
        self.assertGreater(self.f.master.velocity_targets[-1][2], 0)
        self.assertEqual(self.f.master.velocity_targets[-1][4], 0)
        for level in (7, 5, 4):
            north = 10 - (level - .25)
            for _ in range(8):
                if self.observe(height=level, north=north) == State.QR_SCANNING:
                    break
            self.assertEqual(self.m.state, State.QR_SCANNING)
            self.m._qr_scan_in_progress = True
            self.m._qr_queue.put(QrScanCompletedEvent(self.t, DECODE if level == 4 else None,
                                                       "evidence", 2 if level == 4 else 0, 2))
            if level == 4:
                break
            self.assertEqual(self.m.step(), State.TARGET_ALIGNMENT)
            self.push(level, north)
            self.m.step()
            self.assertEqual(self.f.master.velocity_targets[-1][2:5], (0, 0, 0))
            for _ in range(4):
                self.observe(height=level, north=north)
            packet = self.f.master.velocity_targets[-1]
            self.assertGreater(packet[2], 0)
            self.assertAlmostEqual(packet[2], packet[4])
        self.assertEqual(self.m.step(), State.RESULT_VALIDATION)
        self.assertEqual(self.m.step(), State.MISSION_COMPLETE)
        self.m.wait_for_evidence()
        self.assertIsNotNone(self.m.saved_result)
        self.assertEqual(self.m.step(), State.RETURN_OR_LAND)

    def test_closed_loop_from_left_edge_to_scan_floor(self):
        # Ideal kinematics. Feed each transmitted body velocity back into pose
        # and require a continuous view of the stationary box at every step.
        self.start()
        n = e = yaw = 0.0
        h = 7.0
        s = self.f.settings
        levels = []
        for _ in range(300):
            self.push(h, n)
            self.f.store._attitude = replace(self.f.store._attitude, yaw_rad=yaw)
            self.f.store._position = replace(self.f.store._position, east_m=e)
            dn, de = 12 - n, -6 - e
            cy, sy = math.cos(yaw), math.sin(yaw)
            forward, right = dn * cy + de * sy, -dn * sy + de * cy
            self.assertTrue(CameraFootprint.project(s.camera, h - .25, 1, 45).contains(forward, right))
            if self.m.state == State.QR_SCANNING:
                levels.append(h)
                self.m._qr_scan_in_progress = True
                self.m._qr_queue.put(QrScanCompletedEvent(self.t, None, None, 0, 2))
            else:
                candidate = BoxCandidate((290, 215, 60, 50), (320, 240), .95, "mock")
                self.m._vision_queue.put(VisionDetectionEvent(
                    self.t, ConfirmedBoxResult(True, 3, 5, True, candidate),
                    GroundOffsetEstimate(forward, right, math.hypot(dn, de), h - .25),
                    640, 480, box_ne=(12, -6)))
            if self.m.step() == State.RETURN_OR_LAND:
                break
            vx, vy, down, yaw_rate = self.f.master.velocity_targets[-1][2:]
            if abs(math.atan2(right, forward)) > qr_trial.HEADING_TOLERANCE_RAD:
                self.assertEqual((vx, vy, down), (0, 0, 0))
            n += .21 * (vx * cy - vy * sy)
            e += .21 * (vx * sy + vy * cy)
            yaw += .21 * yaw_rate
            h -= .21 * down
            self.assertGreaterEqual(h, 3)
        self.assertEqual(self.m.state, State.RETURN_OR_LAND)
        self.assertEqual(len(levels), 5, self.m.status_reason)
        for measured, planned in zip(levels, qr_trial.SCAN_LEVELS_M):
            self.assertAlmostEqual(measured, planned, delta=.11)

    def test_land_command_during_validation_and_pilot_override(self):
        self.start()
        self.m._state = State.RESULT_VALIDATION
        self.assertTrue(self.m.enqueue_remote_command("land_now")[0])
        self.push(mode="LOITER")
        self.assertEqual(self.m.step(), State.EMERGENCY)
        self.assertNotIn(MAV_CMD_NAV_LAND, [cmd for cmd, _ in self.f.master.all_commands_long])

    def test_operator_return_during_validation(self):
        self.start()
        self.m._state = State.RESULT_VALIDATION
        self.assertTrue(self.m.enqueue_remote_command("return_guided")[0])
        self.push(north=6)
        self.assertEqual(self.m.step(), State.RETURN_OR_LAND)

    def test_normal_circle_tracks_an_edge_box_to_two_metres(self):
        f = self.f
        s = f.settings = replace(self.base, mission=replace(self.base.mission, qr_scan_altitude_m=2.0))
        f.planner = SearchPlanner(f.boundary, s.camera, s.navigation, s.safety)
        f.movement = MovementController(f.conn, f.store, s.safety, s.control, s.mavlink, f.boundary)
        self.m, self.btn = f._make_mgr(self.tmp, camera_calibration=CALIB)
        self.start()
        self.assertEqual(self.observe(x=30.1, north=24, height=5.5), State.SEARCHING)
        self.assertIsNone(self.m._target_box_ne)
        h, n, x = 5.5, 24.0, 29.98
        self.assertEqual(self.observe(x=x, height=h, north=n), State.BOX_DETECTED)
        self.assertEqual(self.m._qr_step_altitudes, [5.5, 5, 4, 3.5, 3, 2.5, 2])
        scans = []
        for _ in range(300):
            if self.m.state == State.QR_SCANNING:
                scans.append(h)
                self.push(h, n)
                self.m._qr_scan_in_progress = True
                result = DECODE if h <= 2.1 else None
                self.m._qr_queue.put(QrScanCompletedEvent(self.t, result, "image", 2 if result else 0, 2))
                if self.m.step() == State.RESULT_VALIDATION:
                    break
            else:
                self.observe(x=x, height=h, north=n)
            vx, vy, down, _ = f.master.velocity_targets[-1][2:]
            self.assertTrue(f.boundary.will_motion_stay_safe(n, 0, vx, vy, s.control.boundary_lookahead_s))
            n += .21 * vx
            h -= .21 * down
            self.assertGreaterEqual(h, 2)
            self.assertTrue(CameraFootprint.project(s.camera, h - .25, 1, 45).contains(x-n, 0))
        self.assertEqual(self.m.state, State.RESULT_VALIDATION, self.m.status_reason)
        self.assertEqual(len(scans), 7)
        self.assertEqual(self.m.step(), State.MISSION_COMPLETE)
        self.m.wait_for_evidence()
        self.assertEqual(self.m.get_gcs_snapshot()["qr"]["two_digit_code"], "42")

    def test_missing_captures_require_bounded_reacquisition_at_same_height(self):
        self.prepare_grid()
        self.btn.trigger_simulated_hold()
        self.assertEqual(self.m.step(), State.SEARCHING)
        self.assertEqual(self.observe(x=2.75, height=3), State.BOX_DETECTED)
        for attempt in range(self.base.mission.qr_max_scan_attempts):
            for _ in range(12):
                if self.observe(x=2.75, height=3) == State.QR_SCANNING:
                    break
            self.assertEqual(self.m.state, State.QR_SCANNING)
            self.m._qr_scan_in_progress = True
            self.m._qr_queue.put(QrScanCompletedEvent(self.t, None, None, 0, 0))
            self.m.step()
            self.assertEqual(self.m._qr_step_index, 0)
            if attempt + 1 < self.base.mission.qr_max_scan_attempts:
                self.assertEqual(self.m.state, State.TARGET_ALIGNMENT)
                self.assertFalse(self.m._trial_visible)
        self.assertEqual(self.m.state, State.RETURN_OR_LAND)

    def test_low_contrast_main_y_burst_uses_separate_frames(self):
        from vision.qr_scanner import QRScanner, cv2, np
        if not hasattr(cv2, "QRCodeEncoder_create"):
            self.skipTest("Requires OpenCV QR encoder")
        camera = self.m._camera = mock.MagicMock(spec=FastCamera)
        self.m._qr_scanner = QRScanner(self.f.settings.vision)
        self.m._state = State.QR_SCANNING
        # A faint printed code in a simulated high-resolution luminance plane.
        symbol = cv2.QRCodeEncoder_create().encode("42")[2:-2, 2:-2]
        label = np.repeat(np.repeat(symbol, 5, axis=0), 5, axis=1)
        plane = np.full((1520, 2028), 114, dtype=np.uint8)
        plane[708:813, 962:1067] = cv2.GaussianBlur((label/18 + 100).astype(np.uint8), (5, 5), .8)
        def capture(**_kw):
            self.t += .05
            exposure = plane.copy()
            # Independent simulated background sensor noise on each exposure.
            exposure[:12] = np.random.default_rng(int(self.t*100)).integers(
                70, 80, size=exposure[:12].shape, dtype=np.uint8)
            return CapturedFrame(None, self.t, 640, 480, "fast", main_y=exposure,
                                 main_y_timestamp_mono=self.t, main_size=(2028, 1520))
        camera.get_latest_frame.side_effect = capture
        self.m._qr_scan_worker((300, 220, 40, 40), 4, False)
        result = self.m._qr_queue.get_nowait()
        self.assertEqual(result.votes, 2, self.m._qr_attempt_log)
        self.assertEqual(result.decode_result.payload, "42")
        self.assertTrue(any(r["outcome"] == "blurred" for r in self.m._qr_attempt_log))
        camera.capture_full_res_still.assert_not_called()

    def test_no_lower_retry_or_orbit_after_last_scan(self):
        self.start()
        self.observe()
        self.m._state = State.QR_SCANNING
        self.m._qr_scan_in_progress = True
        self.m._qr_step_index = 4
        self.m._qr_queue.put(QrScanCompletedEvent(self.t, None, None, 0, 2))
        self.push(3)
        self.assertEqual(self.m.step(), State.RETURN_OR_LAND)
        self.assertFalse(self.m._qr_alt_heading_tried)

    def test_trace_round_trip_with_decimated_metadata(self):
        from tools.qr_replay import recorded, replay_payloads
        from vision.qr_scanner import cv2, np
        if cv2 is None or np is None:
            self.skipTest("OpenCV required")
        camera = self.m._camera = mock.MagicMock(spec=FastCamera)
        self.m._state = State.QR_SCANNING
        self.m._decode_crop_with_deskew = mock.Mock(return_value=DECODE)
        camera.get_recent_frames.return_value = []
        plane = np.random.default_rng(426).integers(0, 255, (96, 128), dtype=np.uint8)
        originals = []

        def capture(**kw):
            self.t += .04
            exposure = np.random.default_rng(426 + len(originals)).integers(0, 255, plane.shape, dtype=np.uint8)
            originals.append(exposure)
            return CapturedFrame(None, self.t, 64, 48, "fast", main_y=exposure, main_size=(128, 96),
                                 main_y_timestamp_mono=self.t, metadata={"ExposureTime": 3000},
                                 main_metadata={"SensorTimestamp": int(self.t*1e9), "ExposureTime": 1500})

        camera.get_latest_frame.side_effect = capture
        with mock.patch.dict("os.environ", THEOFFLINE_QR_TRACE="1"):
            self.m._qr_scan_worker((20, 14, 24, 20), 4, False)
        writer = self.m._trace_writer
        writer.close()
        self.m._trace_writer = None
        self.assertEqual(writer.stats()["written"], 2)
        records = []
        for row, original in recorded(writer.root):
            self.assertEqual(row["exposure_us"], 1500)
            self.assertEqual(row["crop"], [28, 18, 72, 60])
            self.assertTrue(np.array_equal(original, originals[len(records)]))
            records.append(dict(row, session_id="mock", now_s=row["capture_s"]+row["age_s"]))
        self.assertEqual(list(replay_payloads(records, self.m._qr_rule))[-1]["code"], "42")

    def test_distinct_main_captures_only_and_no_full_frame_votes(self):
        camera = self.m._camera = mock.MagicMock(spec=FastCamera)
        self.m._state = State.QR_SCANNING
        self.m._decode_crop_with_deskew = mock.Mock(return_value=DECODE)
        for repeat in (True, False):
            first = self.t + .01
            def capture(**_kw):
                self.t += .01
                return CapturedFrame("image", self.t, 640, 480, "fast", main_y="plane",
                                     main_y_timestamp_mono=first if repeat else self.t)
            camera.get_latest_frame.side_effect = capture
            with mock.patch("mission.mission_manager.crop_main_y", return_value=("crop", None)):
                self.m._qr_scan_worker((2, 3, 10, 10), 4, False)
            result = self.m._qr_queue.get_nowait()
            self.assertEqual(result.decode_result, None if repeat else DECODE)
            self.assertEqual(result.votes, 1 if repeat else 2)
            camera.set_high_res_qr_mode.assert_called_with(False)
        self.m._qr_scanner.scan_frame.assert_not_called()

    def test_lost_heartbeat_latches_before_queued_land_and_pilot_takeover(self):
        self.start()
        self.m.enqueue_remote_command("land_now")
        self.t += 3
        self.assertEqual(self.m.step(), State.EMERGENCY)
        for mode in ("LOITER", "GUIDED"):
            self.push(mode=mode)
            self.m.step()
            self.assertFalse(self.f.movement.request_land())
            self.assertFalse(self.f.movement.hold_position().sent)
        self.assertNotIn(MAV_CMD_NAV_LAND, [cmd for cmd, _ in self.f.master.all_commands_long])

    def test_slew_cannot_restore_vertical_motion_at_either_limit(self):
        f = self.f
        ctrl = MovementController(f.conn, f.store, f.settings.safety,
                                  replace(f.ctrl_cfg, max_vertical_accel_mps2=1), f.mav_cfg, f.boundary)
        for limit, speed in ((3, 1), (15, -1)):
            ctrl.reset_session()
            self.push(7)
            ctrl.command_velocity(.5, 0, speed)
            self.push(limit)
            outcome = ctrl.command_velocity(.5, 0, -speed)
            self.assertTrue(outcome.altitude_clamped)
            self.assertEqual(f.master.velocity_targets[-1][4], 0)
            self.assertGreater(f.master.velocity_targets[-1][2], 0)

    def test_old_home_height_not_masked_by_fresh_local_position(self):
        self.push()
        snap = self.f.store.get_snapshot()
        snap = replace(snap, position=replace(snap.position, global_timestamp_mono=self.t - 10))
        self.assertIsNone(self.m._current_alt_m(snap))
        self.assertFalse(self.m._evaluate_telemetry_freshness(snap)[2])

    def test_setup_realigns_saved_circle_before_ready(self):
        f = self.f
        f.settings = self.base
        center = local_ne_to_gps(40, 0, f.origin)
        f.boundary = BoundaryManager(BoundaryDefinition(shape="circle", circle_center_gps=center,
                                                        circle_radius_m=30), margin_m=2, origin=None)
        f._push_telem()
        m, _ = f._make_mgr(self.tmp, allow_pending_setup=True)
        self.assertTrue(m._boundary.is_inside_safe(0, 0))
        self.assertEqual(m.step(), State.SELF_CHECK)
        self.assertEqual(m.step(), State.READY)
        self.assertFalse(m._boundary.is_inside_safe(0, 0))
        self.assertTrue(m._boundary.is_inside_safe(40, 0))
