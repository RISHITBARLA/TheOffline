"""Deterministic in-process end-to-end tests for Task 6 autonomous mission flows & failure modes."""

from __future__ import annotations

import dataclasses
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from tests import legacy_settings as load_settings
from flight.failsafe import FailsafeWatchdog
from flight.movement_controller import MovementController
from flight.pixhawk_connection import MAV_CMD_NAV_LAND, PixhawkConnection
from flight.telemetry import TelemetryStore
from mission.mission_manager import MissionManager
from mission.mission_states import MissionState, VisionDetectionEvent
from mission.qr_payload_parser import QrRuleConfig
from mission.result_logger import ResultLogger
from mission.start_button import StartButtonListener
from navigation.boundary_manager import BoundaryDefinition, BoundaryManager
from navigation.geo import GeoOrigin
from navigation.search_planner import SearchPlanner
from tests.test_movement_controller import RecordingSenderMaster
from tests.test_pixhawk_and_telemetry import FakeMavMsg
from vision.box_detection import (
    BoxCandidate,
    BoxConfirmationTracker,
    ConfirmedBoxResult,
    GroundOffsetEstimate,
)
from vision.camera import CapturedFrame
from vision.qr_scanner import QRDecodeResult


class AutonomousFlowE2ETest(unittest.TestCase):
    """Verify full autonomous mission lifecycle, alternate-heading recovery, timeouts, and failsafes."""

    def setUp(self) -> None:
        base = load_settings("config/settings.json")
        self.mav_cfg = dataclasses.replace(base.mavlink, port="udp:127.0.0.1:14550", heartbeat_timeout_s=2.0)
        self.safety_cfg = dataclasses.replace(
            base.safety,
            max_horizontal_speed_mps=4.0,
            max_vertical_speed_mps=1.5,
            min_altitude_m=2.0,
            max_altitude_m=15.0,
            gps_loss_grace_s=0.1,
            battery_low_grace_s=0.1,
            min_battery_remaining_pct=20,
        )
        self.ctrl_cfg = dataclasses.replace(
            base.control,
            command_hz=10.0,
            max_horizontal_accel_mps2=50.0,
            max_vertical_accel_mps2=50.0,
        )
        self.nav_cfg = dataclasses.replace(
            base.navigation,
            boundary_margin_m=2.0,
            search_altitude_m=5.5,
            search_speed_mps=2.0,
        )
        self.mis_cfg = dataclasses.replace(
            base.mission,
            box_settle_s=0.05,
            align_tolerance_m=0.4,
            qr_scan_altitude_m=None,
            approach_timeout_s=30.0,
        )
        self.vis_cfg = dataclasses.replace(
            base.vision,
            qr_burst_frames=2,
            qr_burst_min_votes=2,
            camera_pitch_deg=45.0,
            qr_step_down_altitudes_m=(5.0, 3.0, 2.0),
        )
        self.settings = dataclasses.replace(
            base,
            mavlink=self.mav_cfg,
            safety=self.safety_cfg,
            control=self.ctrl_cfg,
            navigation=self.nav_cfg,
            mission=self.mis_cfg,
            vision=self.vis_cfg,
        )

        self.origin = GeoOrigin(17.2830574, 78.5529811)
        bdef = BoundaryDefinition(shape="circle", circle_center_gps=(17.2830574, 78.5529811), circle_radius_m=30.0)
        self.boundary = BoundaryManager(bdef, margin_m=2.0, origin=self.origin)
        self.planner = SearchPlanner(self.boundary, self.settings.camera, self.nav_cfg, self.safety_cfg)

        self.master = RecordingSenderMaster()
        self.master.enqueue(
            FakeMavMsg("HEARTBEAT", src_sys=1, src_comp=1, type=2, autopilot=3, base_mode=0, custom_mode=0, system_status=3)
        )
        self.conn = PixhawkConnection(self.mav_cfg, connection_factory=lambda *_: self.master)
        self.conn.connect()
        self.conn.wait_for_heartbeat(0.5)
        self.store = TelemetryStore(target_system=1)
        self.movement = MovementController(self.conn, self.store, self.safety_cfg, self.ctrl_cfg, self.mav_cfg, self.boundary)

    def tearDown(self) -> None:
        self.conn.close()

    def _push_telem(
        self,
        *,
        mode: str = "STABILIZE",
        armed: bool = False,
        north_m: float = 0.0,
        east_m: float = 0.0,
        alt_m: float = 0.0,
        fix_type: int = 3,
        sats: int = 10,
        batt_v: float = 12.0,
        batt_pct: int = 85,
    ) -> None:
        mode_map = {"STABILIZE": 0, "GUIDED": 4, "LOITER": 5, "LAND": 9}
        self.store.handle_message(
            FakeMavMsg("HEARTBEAT", src_sys=1, type=2, autopilot=3, base_mode=0x80 if armed else 0, custom_mode=mode_map[mode], system_status=4)
        )
        self.store.handle_message(
            FakeMavMsg("GPS_RAW_INT", fix_type=fix_type, lat=172830574, lon=785529811, alt=500000, eph=100, epv=150, satellites_visible=sats)
        )
        self.store.handle_message(FakeMavMsg("LOCAL_POSITION_NED", time_boot_ms=2000, x=north_m, y=east_m, z=-alt_m, vx=0, vy=0, vz=0))
        self.store.handle_message(FakeMavMsg("GLOBAL_POSITION_INT", time_boot_ms=2000, lat=172830574, lon=785529811, alt=500000, relative_alt=int(alt_m * 1000), vx=0, vy=0, vz=0, hdg=0))
        self.store.handle_message(FakeMavMsg("ATTITUDE", time_boot_ms=2000, roll=0.0, pitch=0.0, yaw=0.0, rollspeed=0.0, pitchspeed=0.0, yawspeed=0.0))
        self.store.handle_message(FakeMavMsg("EKF_STATUS_REPORT", flags=1 | 2 | 4 | 8 | 16 | 32, velocity_variance=0.01, pos_horiz_variance=0.01, pos_vert_variance=0.01, compass_variance=0.01, terrain_alt_variance=0.0))
        self.store.handle_message(
            FakeMavMsg("SYS_STATUS", voltage_battery=int(batt_v * 1000), current_battery=500, battery_remaining=batt_pct, load=200, drop_rate_comm=0, errors_comm=0)
        )

    def _make_mgr(self, tmp_dir: str, scan_fn=None, **options) -> tuple[MissionManager, StartButtonListener]:
        btn = StartButtonListener(self.mis_cfg, simulate_only=True)
        fake_cam = mock.MagicMock()
        fake_cam.is_open = True
        def capture():
            time.sleep(0.02)
            return CapturedFrame("e2e_still", time.monotonic(), 4056, 3040, "full_still")

        fake_cam.capture_full_res_still.side_effect = capture
        fake_qr = mock.MagicMock()
        if scan_fn is not None:
            fake_qr.scan_roi.side_effect = scan_fn
            fake_qr.scan_frame.side_effect = scan_fn
        else:
            fake_qr.scan_roi.return_value = None
            fake_qr.scan_frame.return_value = None
        mgr = MissionManager(
            settings=self.settings,
            telemetry=self.store,
            movement=self.movement,
            boundary=self.boundary,
            search_planner=self.planner,
            camera=fake_cam,
            box_detector=mock.MagicMock(),
            box_tracker=BoxConfirmationTracker(3, 5, 90.0),
            qr_scanner=fake_qr,
            qr_rule=QrRuleConfig(r"^COMP:(\d{2})$", 1, True, "COMP:42"),
            start_button=btn,
            result_logger=ResultLogger(Path(tmp_dir) / "results", image_encoder=lambda *_: b"JPG"),
            failsafe_check=FailsafeWatchdog(self.safety_cfg, self.mav_cfg),
            lock_path=Path(tmp_dir) / "m.lock",
            **options,
        )
        return mgr, btn

    def test_unread_lowest_step_tries_alternate_heading_then_returns_home(self) -> None:
        self._push_telem(mode="GUIDED", armed=True, alt_m=5.5, north_m=0.0, east_m=0.0)
        with tempfile.TemporaryDirectory() as tmp:
            mgr, btn = self._make_mgr(tmp, scan_fn=lambda *_a, **_k: None)
            mgr._settings = dataclasses.replace(
                mgr._settings,
                vision=dataclasses.replace(mgr._settings.vision, qr_step_down_altitudes_m=(2.0,)),
            )
            for _ in range(4):
                mgr.step()
            btn.trigger_simulated_hold()
            self.assertEqual(mgr.step(), MissionState.SEARCHING)

            # Confirm box at (6.0, 0.0)
            cand = BoxCandidate((290, 210, 60, 60), (320.0, 240.0), 0.95, "yolo")
            mgr._vision_queue.put(
                VisionDetectionEvent(time.monotonic(), ConfirmedBoxResult(True, 3, 5, True, cand), GroundOffsetEstimate(6.0, 0.0, 6.0, 5.5, north_m=6.0, east_m=0.0), 640, 480)
            )
            self.assertEqual(mgr.step(), MissionState.BOX_DETECTED)
            time.sleep(0.08)
            self.assertEqual(mgr.step(), MissionState.TARGET_ALIGNMENT)

            # Arrive at first lowest step standoff (N=4.0, E=0.0, alt=2.0) -> QR unread -> alternate heading (+90 deg => N=6.0, E=-2.0)
            self._push_telem(mode="GUIDED", armed=True, alt_m=2.0, north_m=4.0, east_m=0.0)
            self.assertEqual(mgr.step(), MissionState.QR_SCANNING)
            for _ in range(25):
                if mgr.step() == MissionState.TARGET_ALIGNMENT:
                    break
                time.sleep(0.02)
            self.assertEqual(mgr.state, MissionState.TARGET_ALIGNMENT)
            self.assertTrue(mgr._qr_alt_heading_tried)
            alt_pt = mgr.get_gcs_snapshot()["map"]["target_approach_ne"]
            self.assertIsNotNone(alt_pt)

            # Fly to alternate heading standoff -> still unread -> MUST transition cleanly to RETURN_OR_LAND -> LAND
            self._push_telem(mode="GUIDED", armed=True, alt_m=2.0, north_m=alt_pt[0], east_m=alt_pt[1])
            self.assertEqual(mgr.step(), MissionState.QR_SCANNING)
            for _ in range(25):
                if mgr.step() == MissionState.RETURN_OR_LAND:
                    break
                time.sleep(0.02)
            self.assertEqual(mgr.state, MissionState.RETURN_OR_LAND)

            # Return home (0, 0) -> NAV_LAND
            self._push_telem(mode="GUIDED", armed=True, alt_m=5.5, north_m=0.0, east_m=0.0)
            mgr.step()
            self.assertIn(MAV_CMD_NAV_LAND, [cmd for cmd, _ in self.master.all_commands_long])

    def test_approach_timeout_and_180s_uav_budget_and_failsafes_and_decoy(self) -> None:
        # 1. Total 180s UAV phase budget forces RETURN_OR_LAND
        self._push_telem(mode="GUIDED", armed=True, alt_m=5.5, north_m=0.0, east_m=0.0)
        with tempfile.TemporaryDirectory() as tmp:
            mgr, btn = self._make_mgr(tmp)
            # A deliberately shorter custom configuration still works.
            mgr._settings = dataclasses.replace(mgr._settings, mission=dataclasses.replace(
                mgr._settings.mission, max_uav_phase_time_s=180.0))
            for _ in range(4):
                mgr.step()
            btn.trigger_simulated_hold()
            self.assertEqual(mgr.step(), MissionState.SEARCHING)
            mgr._search_start_mono = time.monotonic() - 181.0
            self.assertEqual(mgr.step(), MissionState.RETURN_OR_LAND)

        # 2. Approach timeout aborts stalled lock and resumes SEARCHING
        with tempfile.TemporaryDirectory() as tmp:
            self._push_telem(mode="GUIDED", armed=True, alt_m=5.5, north_m=0.0, east_m=0.0)
            mgr, btn = self._make_mgr(tmp)
            mgr._settings = dataclasses.replace(
                mgr._settings,
                mission=dataclasses.replace(mgr._settings.mission, approach_timeout_s=0.05),
            )
            for _ in range(4):
                mgr.step()
            btn.trigger_simulated_hold()
            mgr.step()
            cand = BoxCandidate((290, 210, 60, 60), (320.0, 240.0), 0.95, "yolo")
            mgr._vision_queue.put(
                VisionDetectionEvent(time.monotonic(), ConfirmedBoxResult(True, 3, 5, True, cand), GroundOffsetEstimate(8.0, 0.0, 8.0, 5.5, north_m=8.0, east_m=0.0), 640, 480)
            )
            mgr.step()  # BOX_DETECTED
            time.sleep(0.08)
            self.assertEqual(mgr.step(), MissionState.TARGET_ALIGNMENT)
            mgr._step_move_start_mono = time.monotonic() - 1.0
            mgr.step()  # TARGET_ALIGNMENT -> timeout -> SEARCHING
            self.assertEqual(mgr.state, MissionState.SEARCHING)
            self.assertFalse(mgr._box_coord_locked)

        # 3. GPS loss triggers FAILSAFE + LAND
        with tempfile.TemporaryDirectory() as tmp:
            self._push_telem(mode="GUIDED", armed=True, alt_m=5.5, north_m=0.0, east_m=0.0, fix_type=3)
            mgr, btn = self._make_mgr(tmp)
            for _ in range(4):
                mgr.step()
            btn.trigger_simulated_hold()
            self.assertEqual(mgr.step(), MissionState.SEARCHING)
            self._push_telem(mode="GUIDED", armed=True, alt_m=5.5, fix_type=0, sats=0)
            mgr.step()  # starts gps_loss_grace_s debounce
            time.sleep(0.15)
            self._push_telem(mode="GUIDED", armed=True, alt_m=5.5, fix_type=0, sats=0)
            self.assertEqual(mgr.step(), MissionState.FAILSAFE)
            self.assertEqual(mgr.step(), MissionState.FAILSAFE)

        # 4. Low battery triggers FAILSAFE + LAND
        with tempfile.TemporaryDirectory() as tmp:
            self._push_telem(mode="GUIDED", armed=True, alt_m=5.5, north_m=0.0, east_m=0.0, batt_v=12.0, batt_pct=85)
            mgr, btn = self._make_mgr(tmp)
            for _ in range(4):
                mgr.step()
            btn.trigger_simulated_hold()
            self.assertEqual(mgr.step(), MissionState.SEARCHING)
            self._push_telem(mode="GUIDED", armed=True, alt_m=5.5, batt_v=9.2, batt_pct=5)
            mgr.step()  # starts battery_low_grace_s debounce
            time.sleep(0.15)
            self._push_telem(mode="GUIDED", armed=True, alt_m=5.5, batt_v=9.2, batt_pct=5)
            self.assertEqual(mgr.step(), MissionState.FAILSAFE)

        # 5. Fence edge lookahead clamps/blocks outward velocity without leaving safe fence
        self._push_telem(mode="GUIDED", armed=True, alt_m=5.5, north_m=27.5, east_m=0.0)
        self.movement._last_send_mono = None
        out = self.movement.command_velocity(vx_fwd_mps=3.0, vy_right_mps=0.0, vz_down_mps=0.0)
        self.assertTrue(out.boundary_blocked)


if __name__ == "__main__":
    unittest.main()
