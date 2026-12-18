"""Unit tests for Stage 9 Pi-side failsafe watchdogs and MissionManager integration."""

from __future__ import annotations

import dataclasses
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from core.config_loader import load_settings
from flight.failsafe import FailsafeAction, FailsafeReason, FailsafeWatchdog
from flight.movement_controller import MovementController
from flight.pixhawk_connection import PixhawkConnection
from flight.telemetry import TelemetryStore
from mission.mission_manager import MissionManager
from mission.mission_states import MissionState
from mission.qr_payload_parser import QrRuleConfig
from mission.result_logger import ResultLogger
from mission.start_button import StartButtonListener
from navigation.boundary_manager import BoundaryDefinition, BoundaryManager
from navigation.geo import GeoOrigin
from navigation.search_planner import SearchPlanner
from tests.test_movement_controller import RecordingSenderMaster
from tests.test_pixhawk_and_telemetry import FakeMavMsg
from vision.box_detection import BoxConfirmationTracker


class FailsafeWatchdogTest(unittest.TestCase):
    """Verify debounced watchdogs for heartbeat loss, GPS, battery, and mode change."""

    def setUp(self) -> None:
        self.settings = load_settings("config/settings.json")
        self.mav_cfg = dataclasses.replace(
            self.settings.mavlink,
            port="udp:127.0.0.1:14550",
            heartbeat_timeout_s=2.0,
        )
        self.safety_cfg = dataclasses.replace(
            self.settings.safety,
            min_gps_fix_type=3,
            min_satellites=6,
            max_hdop=2.0,
            min_battery_remaining_pct=20,
            gps_loss_grace_s=1.0,
            battery_low_grace_s=1.0,
            telemetry_stale_timeout_s=2.0,
        )
        assert self.safety_cfg.min_battery_voltage_v is not None
        assert self.safety_cfg.battery_full_voltage_v is not None
        self.healthy_volt_mv = int(round((self.safety_cfg.battery_full_voltage_v - 0.2) * 1000))
        self.low_volt_mv = int(round((self.safety_cfg.min_battery_voltage_v - 0.5) * 1000))
        self.store = TelemetryStore(target_system=1)
        self._push_healthy()

    def _push_healthy(
        self,
        mode: str = "GUIDED",
        fix_type: int = 3,
        sats: int = 10,
        hdop: float = 1.0,
        volt_mv: int | None = None,
        rem_pct: int = 80,
        ekf_flags: int = 1 | 2 | 4 | 8 | 16 | 32,
    ) -> None:
        if volt_mv is None:
            volt_mv = self.healthy_volt_mv
        mode_map = {"STABILIZE": 0, "GUIDED": 4, "LOITER": 5, "RTL": 6, "LAND": 9}
        self.store.handle_message(
            FakeMavMsg("HEARTBEAT", src_sys=1, type=2, autopilot=3, base_mode=0x80, custom_mode=mode_map[mode], system_status=4)
        )
        self.store.handle_message(
            FakeMavMsg("GPS_RAW_INT", fix_type=fix_type, lat=129716000, lon=775946000, alt=900000, eph=int(hdop * 100), epv=150, satellites_visible=sats)
        )
        self.store.handle_message(FakeMavMsg("LOCAL_POSITION_NED", time_boot_ms=1000, x=0.0, y=0.0, z=-5.0, vx=0, vy=0, vz=0))
        self.store.handle_message(FakeMavMsg("GLOBAL_POSITION_INT", time_boot_ms=1000, lat=129716000, lon=775946000,
                                             alt=900000, relative_alt=5000, vx=0, vy=0, vz=0, hdg=0))
        self.store.handle_message(FakeMavMsg("ATTITUDE", time_boot_ms=1000, roll=0.0, pitch=0.0, yaw=0.0, rollspeed=0.0, pitchspeed=0.0, yawspeed=0.0))
        self.store.handle_message(
            FakeMavMsg("EKF_STATUS_REPORT", flags=ekf_flags, velocity_variance=0.01, pos_horiz_variance=0.01, pos_vert_variance=0.01, compass_variance=0.01, terrain_alt_variance=0.0)
        )
        self.store.handle_message(
            FakeMavMsg("SYS_STATUS", voltage_battery=volt_mv, current_battery=500, battery_remaining=rem_pct, load=200, drop_rate_comm=0, errors_comm=0)
        )

    def test_healthy_snapshot_does_not_trigger(self) -> None:
        wd = FailsafeWatchdog(self.safety_cfg, self.mav_cfg)
        dec = wd.evaluate(self.store.get_snapshot(), MissionState.SEARCHING)
        self.assertFalse(dec.triggered)
        self.assertEqual(dec.action, FailsafeAction.NONE)

    def test_mode_change_triggers_immediate_emergency_stop(self) -> None:
        wd = FailsafeWatchdog(self.safety_cfg, self.mav_cfg)
        self._push_healthy(mode="RTL")
        dec = wd.evaluate(self.store.get_snapshot(), MissionState.SEARCHING)
        self.assertTrue(dec.triggered)
        self.assertEqual(dec.reason, FailsafeReason.MODE_CHANGE)
        self.assertEqual(dec.action, FailsafeAction.EMERGENCY_STOP)

    def test_heartbeat_loss_triggers_emergency_stop_in_active_flight(self) -> None:
        wd = FailsafeWatchdog(self.safety_cfg, self.mav_cfg)
        snap = self.store.get_snapshot()
        # Simulate aged heartbeat > heartbeat_timeout_s
        aged_snap = dataclasses.replace(snap, captured_mono=snap.captured_mono + 5.0)
        dec = wd.evaluate(aged_snap, MissionState.SEARCHING, now_mono=aged_snap.captured_mono)
        self.assertTrue(dec.triggered)
        self.assertEqual(dec.reason, FailsafeReason.HEARTBEAT_LOSS)
        self.assertEqual(dec.action, FailsafeAction.EMERGENCY_STOP)

    def test_gps_quality_loss_debounces_and_triggers_hold_and_land(self) -> None:
        gps_safety = dataclasses.replace(self.safety_cfg, telemetry_stale_timeout_s=10.0)
        wd = FailsafeWatchdog(gps_safety, self.mav_cfg)
        self._push_healthy(fix_type=1, sats=2)
        t0 = time.monotonic()

        # Within grace window (0.2s < 1.0s) -> does not trigger yet
        dec1 = wd.evaluate(self.store.get_snapshot(), MissionState.SEARCHING, now_mono=t0)
        self.assertFalse(dec1.triggered)

        # Transient recovery clears debounce timer
        self._push_healthy(fix_type=3, sats=9)
        dec_ok = wd.evaluate(self.store.get_snapshot(), MissionState.SEARCHING, now_mono=t0 + 0.5)
        self.assertFalse(dec_ok.triggered)

        # Sustained loss past 1.0s triggers HOLD_AND_LAND
        self._push_healthy(fix_type=1, sats=2)
        wd.evaluate(self.store.get_snapshot(), MissionState.SEARCHING, now_mono=t0 + 1.0)
        dec2 = wd.evaluate(self.store.get_snapshot(), MissionState.SEARCHING, now_mono=t0 + 2.1)
        self.assertTrue(dec2.triggered)
        self.assertEqual(dec2.reason, FailsafeReason.GPS_QUALITY_LOSS)
        self.assertEqual(dec2.action, FailsafeAction.HOLD_AND_LAND)

    def test_low_battery_debounces_and_triggers_hold_and_land(self) -> None:
        wd = FailsafeWatchdog(self.safety_cfg, self.mav_cfg)
        self._push_healthy(volt_mv=self.low_volt_mv, rem_pct=15)
        t0 = time.monotonic()
        self.assertFalse(wd.evaluate(self.store.get_snapshot(), MissionState.SEARCHING, now_mono=t0).triggered)
        dec = wd.evaluate(self.store.get_snapshot(), MissionState.SEARCHING, now_mono=t0 + 1.1)
        self.assertTrue(dec.triggered)
        self.assertEqual(dec.reason, FailsafeReason.LOW_BATTERY)
        self.assertEqual(dec.action, FailsafeAction.HOLD_AND_LAND)

    def test_sitl_helper_rejects_non_sitl_ports(self) -> None:
        from tools.sim_only.sitl_helper import SitlOnlyError, validate_sitl_port

        validate_sitl_port("tcp:127.0.0.1:5762")
        validate_sitl_port("udp:127.0.0.1:14550")
        for bad_port in ("/dev/serial0", "/dev/ttyAMA0", "udp:192.168.26.28:14550", "tcp:10.0.0.5:5762", "tcp:127.0.0.1.evil:5762"):
            with self.assertRaises(SitlOnlyError):
                validate_sitl_port(bad_port)

    def test_watchdog_wired_into_mission_manager_transitions_to_failsafe(self) -> None:
        safety = dataclasses.replace(
            self.safety_cfg,
            max_horizontal_speed_mps=3.0,
            max_vertical_speed_mps=1.0,
            min_altitude_m=2.0,
            max_altitude_m=15.0,
            battery_low_grace_s=0.05,
        )
        ctrl_cfg = dataclasses.replace(self.settings.control, command_hz=10.0)
        nav_cfg = dataclasses.replace(self.settings.navigation, boundary_margin_m=2.0, search_altitude_m=5.0, search_speed_mps=2.0)
        settings = dataclasses.replace(self.settings, mavlink=self.mav_cfg, safety=safety, control=ctrl_cfg, navigation=nav_cfg)

        origin = GeoOrigin(12.9716, 77.5946)
        bdef = BoundaryDefinition(shape="circle", circle_center_gps=(12.9716, 77.5946), circle_radius_m=30.0)
        boundary = BoundaryManager(bdef, margin_m=2.0, origin=origin)
        planner = SearchPlanner(boundary, settings.camera, nav_cfg, safety)

        master = RecordingSenderMaster()
        master.enqueue(FakeMavMsg("HEARTBEAT", src_sys=1, src_comp=1, type=2, autopilot=3, base_mode=0x80, custom_mode=4, system_status=4))
        conn = PixhawkConnection(self.mav_cfg, connection_factory=lambda *_: master)
        conn.connect()
        conn.wait_for_heartbeat(timeout_s=0.5)
        try:
            movement = MovementController(conn, self.store, safety, ctrl_cfg, self.mav_cfg, boundary)
            wd = FailsafeWatchdog(safety, self.mav_cfg)
            fake_cam = mock.MagicMock()
            fake_cam.is_open = True
            btn = StartButtonListener(settings.mission, simulate_only=True)
            with tempfile.TemporaryDirectory() as tmp:
                mgr = MissionManager(
                    settings=settings,
                    telemetry=self.store,
                    movement=movement,
                    boundary=boundary,
                    search_planner=planner,
                    camera=fake_cam,
                    box_detector=mock.MagicMock(),
                    box_tracker=BoxConfirmationTracker(3, 5, 90.0),
                    qr_scanner=mock.MagicMock(),
                    qr_rule=QrRuleConfig(r"^(\d{2})$", 1, True, "42"),
                    start_button=btn,
                    result_logger=ResultLogger(Path(tmp) / "results", image_encoder=lambda *_: b"JPG"),
                    failsafe_check=wd,
                )
                for _ in range(4):
                    mgr.step()
                btn.trigger_simulated_hold()
                self.assertEqual(mgr.step(), MissionState.SEARCHING)

                # Trigger low battery past grace period (derived from config battery_cells)
                self._push_healthy(volt_mv=self.low_volt_mv, rem_pct=10)
                mgr.step()
                time.sleep(0.08)
                self.assertEqual(mgr.step(), MissionState.FAILSAFE)
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()
