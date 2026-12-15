"""Unit tests for Stage 7 MovementController safety guards, clamping, and boundary checks."""

from __future__ import annotations

import dataclasses
import math
import time
import unittest

from core.config_loader import ConfigError, load_settings
from flight.movement_controller import MovementController
from flight.pixhawk_connection import (
    MAV_CMD_NAV_LAND,
    MAV_FRAME_BODY_OFFSET_NED,
    PixhawkConnection,
    TYPEMASK_VELOCITY_AND_YAW_RATE,
    TYPEMASK_VELOCITY_ONLY,
)
from flight.telemetry import TelemetryStore
from navigation.boundary_manager import BoundaryDefinition, BoundaryManager
from navigation.geo import GeoOrigin
from tests.test_pixhawk_and_telemetry import FakeMavMaster, FakeMavMsg


class RecordingSenderMaster(FakeMavMaster):
    """Extends FakeMavMaster to record SET_POSITION_TARGET_LOCAL_NED & LAND packets."""

    def __init__(self) -> None:
        super().__init__()
        self.velocity_targets: list[tuple[int, int, float, float, float, float]] = []
        self.mav.set_position_target_local_ned_send = self._record_vel  # type: ignore[attr-defined]
        orig_cmd_long = self.mav.command_long_send
        self.all_commands_long: list[tuple[int, float]] = []

        def wrapped_cmd(
            target_sys: int,
            target_comp: int,
            command: int,
            confirmation: int,
            p1: float,
            p2: float,
            p3: float,
            p4: float,
            p5: float,
            p6: float,
            p7: float,
        ) -> None:
            self.all_commands_long.append((command, p1))
            orig_cmd_long(target_sys, target_comp, command, confirmation, p1, p2, p3, p4, p5, p6, p7)

        self.mav.command_long_send = wrapped_cmd  # type: ignore[method-assign]

    def _record_vel(
        self,
        time_boot_ms: int,
        target_system: int,
        target_component: int,
        coordinate_frame: int,
        type_mask: int,
        x: float,
        y: float,
        z: float,
        vx: float,
        vy: float,
        vz: float,
        afx: float,
        afy: float,
        afz: float,
        yaw: float,
        yaw_rate: float,
    ) -> None:
        self.velocity_targets.append((coordinate_frame, type_mask, vx, vy, vz, yaw_rate))


class MovementControllerTest(unittest.TestCase):
    """Verify velocity-only commands, clamping, boundary stops, rate limits, and GUIDED guard."""

    def setUp(self) -> None:
        self.settings = load_settings("config/settings.json")
        self.mav_cfg = dataclasses.replace(
            self.settings.mavlink,
            port="udp:127.0.0.1:14550",
            heartbeat_timeout_s=2.0,
        )
        self.safety_cfg = dataclasses.replace(
            self.settings.safety,
            max_horizontal_speed_mps=3.0,
            max_vertical_speed_mps=1.0,
            min_altitude_m=2.0,
            max_altitude_m=15.0,
        )
        self.ctrl_cfg = dataclasses.replace(
            self.settings.control,
            command_hz=10.0,
            max_yaw_rate_deg_s=30.0,
            max_horizontal_accel_mps2=50.0,  # high for single-step clamping tests unless testing slew
            max_vertical_accel_mps2=50.0,
            boundary_lookahead_s=1.0,
        )
        self.origin = GeoOrigin(12.9716, 77.5946)
        bdef = BoundaryDefinition(shape="circle", circle_center_gps=(12.9716, 77.5946), circle_radius_m=25.0)
        self.boundary = BoundaryManager(bdef, margin_m=5.0, origin=self.origin)  # safe radius = 20m

        self.master = RecordingSenderMaster()
        self.master.enqueue(
            FakeMavMsg("HEARTBEAT", src_sys=1, src_comp=1, type=2, autopilot=3, base_mode=0x80, custom_mode=4, system_status=4)
        )
        self.conn = PixhawkConnection(self.mav_cfg, connection_factory=lambda *_: self.master)
        self.conn.connect()
        self.conn.wait_for_heartbeat(timeout_s=0.5)

        self.store = TelemetryStore(target_system=1)
        self._push_telemetry(mode="GUIDED", armed=True, north_m=0.0, east_m=0.0, alt_m=5.0, yaw_rad=0.0)

    def tearDown(self) -> None:
        self.conn.close()

    def _push_telemetry(
        self,
        mode: str = "GUIDED",
        armed: bool = True,
        north_m: float = 0.0,
        east_m: float = 0.0,
        alt_m: float = 5.0,
        yaw_rad: float = 0.0,
    ) -> None:
        mode_map = {"STABILIZE": 0, "GUIDED": 4, "LOITER": 5, "LAND": 9}
        self.store.handle_message(
            FakeMavMsg(
                "HEARTBEAT",
                src_sys=1,
                type=2,
                autopilot=3,
                base_mode=0x80 if armed else 0,
                custom_mode=mode_map[mode],
                system_status=4,
            )
        )
        self.store.handle_message(
            FakeMavMsg("LOCAL_POSITION_NED", time_boot_ms=1000, x=north_m, y=east_m, z=-alt_m, vx=0, vy=0, vz=0)
        )
        self.store.handle_message(
            FakeMavMsg("GLOBAL_POSITION_INT", time_boot_ms=1000, lat=129716000, lon=775946000, alt=900000, relative_alt=int(alt_m * 1000), vx=0, vy=0, vz=0, hdg=int(math.degrees(yaw_rad) % 360 * 100))
        )
        self.store.handle_message(
            FakeMavMsg("ATTITUDE", time_boot_ms=1000, roll=0.0, pitch=0.0, yaw=yaw_rad, rollspeed=0.0, pitchspeed=0.0, yawspeed=0.0)
        )

    def test_unset_safety_todo_limits_fail_loudly(self) -> None:
        unset_safety = dataclasses.replace(
            self.settings.safety,
            max_horizontal_speed_mps=None,
            max_vertical_speed_mps=None,
            min_altitude_m=None,
            max_altitude_m=None,
        )
        with self.assertRaises(ConfigError):
            MovementController(
                self.conn,
                self.store,
                unset_safety,
                self.ctrl_cfg,
                self.mav_cfg,
                self.boundary,
            )

    def test_mode_guard_and_permanent_emergency_latch(self) -> None:
        ctrl = MovementController(self.conn, self.store, self.safety_cfg, self.ctrl_cfg, self.mav_cfg, self.boundary)

        # Disarmed must fail even in GUIDED
        self._push_telemetry(mode="GUIDED", armed=False)
        res_disarmed = ctrl.command_velocity(1.0, 0.0)
        self.assertFalse(res_disarmed.sent)
        self.assertFalse(ctrl.emergency_latched)

        # Armed + GUIDED succeeds and uses BODY_OFFSET_NED + velocity-only mask
        self._push_telemetry(mode="GUIDED", armed=True)
        res_ok = ctrl.command_velocity(1.5, 0.0)
        self.assertTrue(res_ok.sent)
        self.assertEqual(self.master.velocity_targets[-1][0], MAV_FRAME_BODY_OFFSET_NED)
        self.assertEqual(self.master.velocity_targets[-1][1], TYPEMASK_VELOCITY_ONLY)

        # Pilot switches mode away from GUIDED -> immediate EMERGENCY latch, never auto-switches back!
        self._push_telemetry(mode="LOITER", armed=True)
        res_loiter = ctrl.command_velocity(1.0, 0.0)
        self.assertFalse(res_loiter.sent)
        self.assertTrue(ctrl.emergency_latched)

        # Even if mode goes back to GUIDED, controller stays latched stopped until explicit reset
        self._push_telemetry(mode="GUIDED", armed=True)
        res_after = ctrl.command_velocity(1.0, 0.0)
        self.assertFalse(res_after.sent)
        self.assertTrue(ctrl.emergency_latched)
        # Ensure zero SET_MODE commands were ever sent
        self.assertEqual([cmd for cmd, _ in self.master.all_commands_long], [])

    def test_horizontal_vector_and_vertical_altitude_clamping(self) -> None:
        ctrl = MovementController(self.conn, self.store, self.safety_cfg, self.ctrl_cfg, self.mav_cfg, self.boundary)

        # Request (4, 4) -> norm 5.66 > 3.0 -> proportionally scaled to (2.121, 2.121)
        res = ctrl.command_velocity(4.0, 4.0, vz_down_mps=-5.0)
        self.assertTrue(res.sent)
        self.assertTrue(res.speed_clamped)
        self.assertAlmostEqual(math.hypot(res.vx_fwd_mps, res.vy_right_mps), 3.0, places=5)
        self.assertAlmostEqual(res.vx_fwd_mps, res.vy_right_mps, places=5)
        self.assertAlmostEqual(res.vz_down_mps, -1.0, places=5)

        # At ceiling altitude (15.0 m), upward command (vz < 0) must be clamped to 0.0
        time.sleep(0.11)
        self._push_telemetry(mode="GUIDED", armed=True, alt_m=15.0)
        res_ceil = ctrl.command_velocity(0.0, 0.0, vz_down_mps=-0.8)
        self.assertTrue(res_ceil.altitude_clamped)
        self.assertAlmostEqual(res_ceil.vz_down_mps, 0.0, places=5)

        # At floor altitude (2.0 m), downward command (vz > 0) must be clamped to 0.0
        time.sleep(0.11)
        self._push_telemetry(mode="GUIDED", armed=True, alt_m=2.0)
        res_floor = ctrl.command_velocity(0.0, 0.0, vz_down_mps=0.8)
        self.assertTrue(res_floor.altitude_clamped)
        self.assertAlmostEqual(res_floor.vz_down_mps, 0.0, places=5)

    def test_boundary_check_blocks_command_and_sends_zero_velocity(self) -> None:
        ctrl = MovementController(self.conn, self.store, self.safety_cfg, self.ctrl_cfg, self.mav_cfg, self.boundary)

        # Drone at 18.5m North facing North (yaw=0); safe radius is 20.0m.
        # Commanding 2.5 m/s forward over 1.0s lookahead predicts 21.0m North -> UNSAFE -> sends (0,0,0)!
        self._push_telemetry(mode="GUIDED", armed=True, north_m=18.5, east_m=0.0, yaw_rad=0.0)
        res = ctrl.command_velocity(2.5, 0.0, 0.0)
        self.assertTrue(res.sent)
        self.assertTrue(res.boundary_blocked)
        self.assertEqual((res.vx_fwd_mps, res.vy_right_mps, res.vz_down_mps), (0.0, 0.0, 0.0))
        self.assertEqual(self.master.velocity_targets[-1], (MAV_FRAME_BODY_OFFSET_NED, TYPEMASK_VELOCITY_ONLY, 0.0, 0.0, 0.0, 0.0))

    def test_rate_limiting_slew_rate_yaw_and_land(self) -> None:
        slew_ctrl_cfg = dataclasses.replace(self.ctrl_cfg, max_horizontal_accel_mps2=2.0)
        ctrl = MovementController(self.conn, self.store, self.safety_cfg, slew_ctrl_cfg, self.mav_cfg, self.boundary)

        first = ctrl.command_velocity(0.0, 0.0, 0.0)
        self.assertTrue(first.sent)

        # Immediate second call within 10 Hz window must be rate-limited
        too_fast = ctrl.command_velocity(2.0, 0.0, 0.0)
        self.assertFalse(too_fast.sent)
        self.assertTrue(too_fast.rate_limited)

        time.sleep(0.11)
        slew = ctrl.command_velocity(3.0, 0.0, 0.0)
        self.assertTrue(slew.sent)
        # Slewed from 0.0 over ~0.11s at 2.0 m/s^2 -> < 1.0 m/s (not instant jump to 3.0)
        self.assertLess(slew.vx_fwd_mps, 1.0)

        # Hold bypasses slew and immediately commands 0.0
        hold = ctrl.hold_position()
        self.assertTrue(hold.sent)
        self.assertEqual((hold.vx_fwd_mps, hold.vy_right_mps), (0.0, 0.0))

        # Yaw command uses TYPEMASK_VELOCITY_AND_YAW_RATE and clamps yaw rate to 30 deg/s
        time.sleep(0.11)
        yaw_res = ctrl.set_yaw_rate(math.radians(90.0))
        self.assertTrue(yaw_res.sent)
        self.assertEqual(self.master.velocity_targets[-1][1], TYPEMASK_VELOCITY_AND_YAW_RATE)
        self.assertAlmostEqual(yaw_res.yaw_rate_rad_s, math.radians(30.0), places=5)

        # Safe LAND sends MAV_CMD_NAV_LAND (21)
        self.assertTrue(ctrl.request_land())
        self.assertIn(MAV_CMD_NAV_LAND, [cmd for cmd, _ in self.master.all_commands_long])

    def test_fly_toward_ne_and_yaw_toward_heading(self) -> None:
        ctrl = MovementController(self.conn, self.store, self.safety_cfg, self.ctrl_cfg, self.mav_cfg, self.boundary)
        # Facing East (yaw = +90 deg), target is 10m North -> body RIGHT is South, body LEFT (-vy) is North!
        self._push_telemetry(mode="GUIDED", armed=True, north_m=0.0, east_m=0.0, alt_m=5.0, yaw_rad=math.pi / 2.0)
        res = ctrl.fly_toward_ne(target_north_m=10.0, target_east_m=0.0, target_alt_m=6.0, cruise_speed_mps=2.0)
        self.assertTrue(res.sent)
        self.assertAlmostEqual(res.vx_fwd_mps, 0.0, places=4)
        self.assertAlmostEqual(res.vy_right_mps, -2.0, places=4)
        self.assertLess(res.vz_down_mps, 0.0)  # climbing up toward 6.0m

        time.sleep(0.11)
        yaw_res = ctrl.yaw_toward_heading(0.0)  # turn CCW toward North -> negative yaw_rate
        self.assertTrue(yaw_res.sent)
        self.assertLess(yaw_res.yaw_rate_rad_s, 0.0)


if __name__ == "__main__":
    unittest.main()
