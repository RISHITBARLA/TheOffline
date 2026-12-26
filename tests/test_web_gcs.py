"""Unit and HTTP integration tests for Stage 11 Offline Web GCS and 5 GHz AP script."""

from __future__ import annotations

import dataclasses
import json
import os
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

import main as app_main
from core.config_loader import load_settings
from flight.movement_controller import MovementController
from flight.pixhawk_connection import (
    ARDUPILOT_CUSTOM_MODE_RTL,
    DISARMED_MANUAL_MODES,
    MAV_CMD_DO_SET_MODE,
    PixhawkConnection,
)
from flight.telemetry import TelemetryService, TelemetryStore
from mission.mission_manager import MissionManager
from mission.mission_states import MissionState
from mission.qr_payload_parser import QrRuleConfig
from mission.result_logger import ResultLogger
from mission.start_button import StartButtonListener
from mission.web_gcs import (
    LatestPreviewBuffer,
    WebGcsServer,
    finalize_preflight_checklist,
    inspect_offline_tiles,
    parse_geofence_payload,
    parse_vcgencmd_throttled,
)
from navigation.boundary_manager import BoundaryDefinition, BoundaryManager
from navigation.geo import GeoOrigin
from navigation.search_planner import SearchPlanner
from tests.test_movement_controller import RecordingSenderMaster
from tests.test_pixhawk_and_telemetry import FakeMavMsg
from tools.cache_offline_tiles import compute_tile_list, lat_lon_to_tile_xy
from vision.box_detection import BoxCandidate, BoxConfirmationTracker
from vision.camera import CapturedFrame
from vision.qr_scanner import QRDecodeResult


_DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _http_get_bytes(url: str) -> tuple[int, bytes]:
    with _DIRECT_OPENER.open(urllib.request.Request(url, method="GET"), timeout=3.0) as resp:
        return (resp.status, resp.read())


def _http_json(url: str, payload: dict | None = None) -> tuple[int, dict]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with _DIRECT_OPENER.open(req, timeout=3.0) as resp:
            return (resp.status, json.loads(resp.read().decode("utf-8")))
    except urllib.error.HTTPError as exc:
        body = json.loads(exc.read().decode("utf-8"))
        exc.close()
        return (exc.code, body)


class WebGcsUnitAndIntegrationTest(unittest.TestCase):
    """Verify 1-slot preview, 3 geofence parsers, disarmed locks, RTL, and offline UI."""

    def setUp(self) -> None:
        base = load_settings("config/settings.json")
        self.mav_cfg = dataclasses.replace(base.mavlink, port="udp:127.0.0.1:14550", heartbeat_timeout_s=2.0)
        self.safety_cfg = dataclasses.replace(
            base.safety,
            max_horizontal_speed_mps=4.0,
            max_vertical_speed_mps=1.5,
            min_altitude_m=2.0,
            max_altitude_m=20.0,
            min_battery_remaining_pct=20,
        )
        self.ctrl_cfg = dataclasses.replace(base.control, command_hz=10.0)
        self.nav_cfg = dataclasses.replace(
            base.navigation,
            boundary_margin_m=2.0,
            search_altitude_m=5.0,
            search_speed_mps=2.0,
        )
        self.settings = dataclasses.replace(
            base,
            mavlink=self.mav_cfg,
            safety=self.safety_cfg,
            control=self.ctrl_cfg,
            navigation=self.nav_cfg,
        )
        self.master = RecordingSenderMaster()
        self.master.enqueue(FakeMavMsg("HEARTBEAT", src_sys=1, src_comp=1, type=2, autopilot=3, base_mode=0, custom_mode=0, system_status=3))
        self.conn = PixhawkConnection(self.mav_cfg, connection_factory=lambda *_: self.master)
        self.conn.connect()
        self.conn.wait_for_heartbeat(timeout_s=0.5)
        self.store = TelemetryStore(target_system=1)

    def tearDown(self) -> None:
        self.conn.close()

    def _push_telem(self, mode: str = "STABILIZE", armed: bool = False, alt_m: float = 0.0) -> None:
        modes = {"STABILIZE": 0, "GUIDED": 4, "LOITER": 5, "RTL": 6, "LAND": 9}
        self.store.handle_message(
            FakeMavMsg("HEARTBEAT", src_sys=1, type=2, autopilot=3, base_mode=0x80 if armed else 0, custom_mode=modes[mode], system_status=4)
        )
        self.store.handle_message(FakeMavMsg("GPS_RAW_INT", fix_type=3, lat=129716000, lon=775946000, alt=900000, eph=100, epv=150, satellites_visible=10))
        self.store.handle_message(FakeMavMsg("LOCAL_POSITION_NED", time_boot_ms=2000, x=0.0, y=0.0, z=-alt_m, vx=0, vy=0, vz=0))
        self.store.handle_message(FakeMavMsg("GLOBAL_POSITION_INT", time_boot_ms=2000, lat=129716000, lon=775946000, alt=900000, relative_alt=int(alt_m * 1000), vx=0, vy=0, vz=0, hdg=0))
        self.store.handle_message(FakeMavMsg("ATTITUDE", time_boot_ms=2000, roll=0.0, pitch=0.0, yaw=0.0, rollspeed=0.0, pitchspeed=0.0, yawspeed=0.0))
        self.store.handle_message(FakeMavMsg("EKF_STATUS_REPORT", flags=1 | 2 | 4 | 8 | 16 | 32, velocity_variance=0.01, pos_horiz_variance=0.01, pos_vert_variance=0.01, compass_variance=0.01, terrain_alt_variance=0.0))
        self.store.handle_message(FakeMavMsg("SYS_STATUS", voltage_battery=12000, current_battery=100, battery_remaining=90, load=200, drop_rate_comm=0, errors_comm=0))

    def _launch_manager(self, code="cbd610a5b208") -> MissionManager:
        # Simulate distinct dashboard samples even on coarse Windows clocks.
        self.launch_status_time = time.monotonic() - 1.0
        self._push_telem()
        self.store.handle_message(FakeMavMsg("EXTENDED_SYS_STATE", landed_state=1))
        self.store.handle_message(FakeMavMsg("RC_CHANNELS", chancount=8, chan3_raw=1000))
        boundary = BoundaryManager(
            BoundaryDefinition(shape="circle", circle_center_gps=(12.9716, 77.5946), circle_radius_m=30),
            margin_m=2, origin=GeoOrigin(12.9716, 77.5946),
        )
        movement = MovementController(self.conn, self.store, self.safety_cfg, self.ctrl_cfg, self.mav_cfg, boundary)
        planner = SearchPlanner(boundary, self.settings.camera, self.nav_cfg, self.safety_cfg)
        mgr = MissionManager(
            dataclasses.replace(self.settings, inspection=None), self.store, movement, boundary, planner, mock.Mock(is_open=True),
            mock.Mock(), BoxConfirmationTracker(3, 5, 90.0), mock.Mock(),
            QrRuleConfig(r"^(\d{2})$", 1, True, "42"),
            StartButtonListener(self.settings.mission, simulate_only=True), mock.Mock(),
            web_launch_code=code,
        )
        self.assertEqual(mgr.step(), MissionState.SELF_CHECK)
        self.assertEqual(mgr.step(), MissionState.READY)
        return mgr

    def _launch_request(self, mgr, command):
        self.launch_status_time += 0.05
        return mgr.enqueue_remote_command(command, launch_code="cbd610a5b208", confirmed=True,
                                          status_time=self.launch_status_time)

    def test_web_launch_fixed_commands_and_independent_landing(self):
        mgr = self._launch_manager()
        gcs = WebGcsServer(mgr, self.settings.mission, host="127.0.0.1", port=0)
        gcs.start()
        self.addCleanup(gcs.stop)
        url = f"http://127.0.0.1:{gcs.server_address[1]}"
        html = _http_get_bytes(url)[1].decode()
        for label in ("Set GUIDED", "Arm", "Disarm", "Take off 5 m"):
            self.assertIn(f">{label}</button>", html)

        def submit(cmd, **fields):
            snapshot = _http_json(url + "/api/status")[1]
            body = dict(command=cmd, launch_code="cbd610a5b208", confirmed=True,
                        status_time=snapshot["timestamp_mono"])
            self.assertNotIn(body["launch_code"], json.dumps(snapshot) + html)
            return _http_json(url + "/api/command", {**body, **fields})[0]

        send = self.master.mav.command_long_send = mock.Mock(wraps=self.master.mav.command_long_send)
        self.assertEqual(submit("arm"), 409)
        self.assertEqual(submit("mode_guided", confirmed=False), 409)
        self.assertEqual(submit("mode_guided", launch_code="wrong"), 409)
        self.assertEqual(submit("mode_guided", status_time=time.monotonic() - 10), 409)
        self.assertEqual(submit("mode_guided"), 200)
        self.assertEqual(submit("mode_guided"), 409)
        send.assert_not_called()
        mgr.step()
        send.assert_called_once_with(1, 1, 176, 0, 1, 4, 0, 0, 0, 0, 0)
        self.store.handle_message(FakeMavMsg("COMMAND_ACK", command=176, result=0))
        mgr.step()
        self.assertEqual(submit("arm"), 409)  # ACK does not confirm mode.
        self._push_telem("GUIDED")
        mgr.step()
        self.assertEqual(submit("arm"), 200)
        mgr.step()
        send.assert_called_with(1, 1, 400, 0, 1, 0, 0, 0, 0, 0, 0)
        self.assertEqual(submit("takeoff_5m"), 409)
        self._push_telem("GUIDED", True)
        self.assertEqual(mgr.step(), MissionState.ARMED)
        self.assertEqual(submit("takeoff_5m", altitude_m=10), 400)
        self.assertEqual(submit("takeoff_5m"), 200)
        mgr.step()
        send.assert_called_with(1, 1, 22, 0, 0, 0, 0, 0, 0, 0, 5.0)
        self.assertEqual(submit("disarm"), 409)
        self._push_telem("GUIDED", True, 2.3)
        self.store.handle_message(FakeMavMsg("EXTENDED_SYS_STATE", landed_state=3))
        self.assertEqual(mgr.step(), MissionState.ARMED)
        self.assertFalse(mgr.get_gcs_snapshot()["allowed_commands"]["start_mission"])
        self._push_telem("GUIDED", True, 5)
        self.store.handle_message(FakeMavMsg("EXTENDED_SYS_STATE", landed_state=2))
        self.assertEqual(mgr.step(), MissionState.AWAIT_START)
        self.assertEqual(mgr.step(), MissionState.AWAIT_START)
        self.assertTrue(mgr.get_gcs_snapshot()["allowed_commands"]["start_mission"])
        self.assertEqual(submit("disarm"), 409)
        self.assertEqual(submit("takeoff_5m"), 409)
        self.assertEqual(send.call_count, 3)
        self.assertEqual(_http_json(url + "/api/command", {"command": "land_now"})[0], 200)
        mgr.step()
        self.assertEqual(send.call_args.args[2], 21)
        self.assertFalse(mgr.get_gcs_snapshot()["allowed_commands"]["start_mission"])
        self.assertFalse(self.master.velocity_targets)
        self._push_telem("LAND", True)
        self.store.handle_message(FakeMavMsg("EXTENDED_SYS_STATE", landed_state=1))
        mgr.step()
        self.assertNotIn("airborne", mgr.get_gcs_snapshot()["launch"]["result"])
        self.assertEqual(submit("disarm"), 200)
        mgr.step()
        send.assert_called_with(1, 1, 400, 0, 0, 0, 0, 0, 0, 0, 0)
        self._push_telem("LAND", False)
        self.assertEqual(mgr.step(), MissionState.READY)
        self.assertIn("DISARMED", mgr.get_gcs_snapshot()["launch"]["result"])

    def test_disabled_checks_warning_survives_status_refresh(self):
        mgr = self._launch_manager()
        self.store.handle_message(FakeMavMsg("STATUSTEXT", text="Warning: Arming Checks Disabled"))
        self._push_telem("GUIDED")
        self.assertFalse(self._launch_request(mgr, "arm")[0])
        self._push_telem("GUIDED", True, 5)
        mgr.step()
        mgr.step()
        status = mgr.get_gcs_snapshot()
        self.assertIn("checks disabled", status["start_blocker"])
        self.assertFalse(status["allowed_commands"]["start_mission"])
        self.assertFalse(status["preflight_base"][0]["go"])
        self.assertTrue(status["allowed_commands"]["land_now"])
        self.assertFalse(self.master.velocity_targets)

    def test_ground_readback_and_health_required_to_clear_disabled_checks(self):
        for name, disabled, restored in [("ARMING_CHECK", 0, 1), ("ARMING_SKIPCHK", 32, 0)]:
            with self.subTest(name=name):
                self.store = TelemetryStore(target_system=1)
                mgr = self._launch_manager()
                self._push_telem("GUIDED")
                service = TelemetryService(self.conn, self.mav_cfg, store=self.store)
                self.master.mav.parameter_reads.clear()
                service._check_arming_configuration(time.monotonic())
                self.assertIn((1, 1, name.encode(), -1), self.master.mav.parameter_reads)

                def param(value, comp=1):
                    self.store.handle_message(FakeMavMsg("PARAM_VALUE", src_comp=comp,
                                                         param_id=name.encode(), param_value=value))

                def healthy():
                    self.store.handle_message(FakeMavMsg(
                        "SYS_STATUS", onboard_control_sensors_present=1 << 28,
                        onboard_control_sensors_health=1 << 28, voltage_battery=12000,
                        current_battery=100, battery_remaining=90, load=100, drop_rate_comm=0, errors_comm=0))

                param(disabled)
                param(restored, comp=190)
                healthy()
                self.assertIn(name, mgr.get_gcs_snapshot()["launch"]["blockers"]["arm"])
                self._push_telem("GUIDED", True, 4.1)
                self.master.mav.parameter_reads.clear()
                service._check_arming_configuration(time.monotonic() + 6)
                self.assertFalse(self.master.mav.parameter_reads)
                param(restored)
                healthy()
                self.assertTrue(self.store.get_snapshot().arming_checks_disabled)
                self._push_telem("GUIDED")
                healthy()
                self.assertFalse(mgr.get_gcs_snapshot()["allowed_commands"]["arm"])
                param(restored)
                self.assertTrue(self.store.get_snapshot().arming_checks_disabled)
                time.sleep(.025)
                healthy()
                self.assertTrue(mgr.get_gcs_snapshot()["allowed_commands"]["arm"])
                self.assertFalse(self.master.mav.commands)

    def test_web_launch_disabled_by_default(self):
        mgr = self._launch_manager(code=None)
        self.assertFalse(app_main.parse_args([]).web_launch)
        self.assertTrue(app_main.parse_args(["--web-launch"]).web_launch)
        for cmd in ("mode_guided", "arm", "disarm", "takeoff_5m"):
            self.assertFalse(mgr.get_gcs_snapshot()["allowed_commands"][cmd])
            self.assertFalse(self._launch_request(mgr, cmd)[0])
            mgr.step()
        self.assertFalse(self.master.mav.commands)

    def test_launch_rechecks_rc_fence_limits_and_prearm_at_dispatch(self):
        mgr = self._launch_manager()
        self._push_telem("GUIDED")
        self.assertTrue(self._launch_request(mgr, "arm")[0])
        self.store.handle_message(FakeMavMsg("RC_CHANNELS", chancount=8, chan3_raw=940))
        mgr.step()
        self.assertIn("RC link", mgr.get_gcs_snapshot()["launch"]["result"])
        self.store.handle_message(FakeMavMsg("RC_CHANNELS", chancount=8, chan3_raw=1000))
        self.assertTrue(self._launch_request(mgr, "arm")[0])
        self.store.handle_message(FakeMavMsg("LOCAL_POSITION_NED", x=50, y=0, z=0, vx=0, vy=0, vz=0, time_boot_ms=1))
        mgr.step()
        self.assertIn("geofence", mgr.get_gcs_snapshot()["launch"]["result"])
        self._push_telem("GUIDED")
        mgr._movement.update_safety_limits_disarmed(dataclasses.replace(self.safety_cfg, max_altitude_m=4))
        self.assertFalse(self._launch_request(mgr, "arm")[0])
        mgr._movement.update_safety_limits_disarmed(self.safety_cfg)
        self.assertTrue(self._launch_request(mgr, "arm")[0])
        self.store.handle_message(FakeMavMsg("STATUSTEXT", text="PreArm: RC failsafe"))
        mgr.step()
        self.assertIn("RC failsafe", mgr.get_gcs_snapshot()["launch"]["result"])
        self.assertFalse(self.master.mav.commands)

    def test_disarm_requires_current_ground_confirmation_from_target(self):
        mgr = self._launch_manager()
        self._push_telem("GUIDED", True)
        mgr.step()
        for state in (0, 2, 3, 4):
            self.store.handle_message(FakeMavMsg("EXTENDED_SYS_STATE", landed_state=state))
            self.store.handle_message(FakeMavMsg("EXTENDED_SYS_STATE", src_sys=9, landed_state=1))
            self.assertFalse(self._launch_request(mgr, "disarm")[0])
        self.store.handle_message(FakeMavMsg("EXTENDED_SYS_STATE", landed_state=1))
        self.assertTrue(self._launch_request(mgr, "disarm")[0])
        self._push_telem("GUIDED", True, 2.5)
        mgr.step()
        self.assertFalse(self.master.mav.commands)
        self._push_telem("GUIDED", True)
        self.store._last_rx_mono["EXTENDED_SYS_STATE"] -= 2
        self.assertFalse(self._launch_request(mgr, "disarm")[0])
        self.assertFalse(self._launch_request(mgr, "takeoff_5m")[0])

    def test_web_launch_respects_pixhawk_health_and_low_battery(self):
        mgr = self._launch_manager()
        self._push_telem("GUIDED")
        rc, prearm = 1 << 16, 1 << 28
        for health, millivolts, reason in [(rc, 12000, "pre-arm"), (prearm, 12000, "RC link"),
                                           (rc | prearm, 9000, "battery")]:
            self.store.handle_message(FakeMavMsg(
                "SYS_STATUS", onboard_control_sensors_present=rc | prearm,
                onboard_control_sensors_health=health, voltage_battery=millivolts,
                current_battery=100, battery_remaining=90, load=100, drop_rate_comm=0, errors_comm=0,
            ))
            ok, message = self._launch_request(mgr, "arm")
            self.assertFalse(ok)
            self.assertIn(reason, message)
        self.assertFalse(self.master.mav.commands)

    def test_old_arm_text_is_history_not_a_second_launch_gate(self):
        mgr = self._launch_manager()
        self._push_telem("GUIDED")
        for text in ("PreArm: Need 3D Fix", "Arm: Mode not armable", "Disarm: normal"):
            self.store.handle_message(FakeMavMsg("STATUSTEXT", text=text))
        status = mgr.get_gcs_snapshot()
        self.assertIn("PreArm: Need 3D Fix", status["telemetry"]["statustext_recent"])
        self.assertIsNone(status["readiness"]["prearm_warning"])
        self.assertTrue(status["readiness"]["outdoor_ready"])
        self.assertTrue(status["allowed_commands"]["arm"])
        self.assertTrue(self._launch_request(mgr, "arm")[0])
        self.store.handle_message(FakeMavMsg("STATUSTEXT", text="PreArm: Need 3D Fix"))
        mgr.step()
        self.assertEqual(self.master.all_commands_long, [(400, 1.0)])
        self._push_telem("GUIDED", True)
        mgr.step()
        self.assertTrue(mgr.get_gcs_snapshot()["allowed_commands"]["takeoff_5m"])

    def test_active_fault_at_dispatch_and_subsequent_recovery(self):
        mgr = self._launch_manager()
        self._push_telem("GUIDED")
        self.store.handle_message(FakeMavMsg("STATUSTEXT", src_comp=190, text="PreArm: RC failsafe"))
        self.assertTrue(self._launch_request(mgr, "arm")[0])
        rc, prearm = 1 << 16, 1 << 28
        def health(bits):
            self.store.handle_message(FakeMavMsg(
                "SYS_STATUS", onboard_control_sensors_present=rc | prearm,
                onboard_control_sensors_health=bits, voltage_battery=12000,
                current_battery=100, battery_remaining=90, load=100, drop_rate_comm=0, errors_comm=0,
            ))
        health(rc)
        mgr.step()
        self.assertFalse(self.master.mav.commands)
        self.assertFalse(mgr.get_gcs_snapshot()["allowed_commands"]["arm"])
        self.store.handle_message(FakeMavMsg("STATUSTEXT", text="PreArm: RC failsafe"))
        self.store.handle_message(FakeMavMsg("STATUSTEXT", text="PreArm: Hardware safety switch"))
        self.store.handle_message(FakeMavMsg("STATUSTEXT", text="Radio Failsafe Cleared"))
        self.assertIn("safety switch", mgr.get_gcs_snapshot()["launch"]["blockers"]["arm"])
        health(rc | prearm)
        self.assertTrue(mgr.get_gcs_snapshot()["allowed_commands"]["arm"])
        mgr.step()
        self.assertFalse(self.master.mav.commands)  # Recovery cannot replay a rejected request.

    def test_web_launch_land_preempts_takeoff_and_watchdog_preempts_arm(self):
        mgr = self._launch_manager()
        self._push_telem("GUIDED", True)
        mgr.step()
        self.assertTrue(self._launch_request(mgr, "takeoff_5m")[0])
        self.assertTrue(mgr.enqueue_remote_command("land_now")[0])
        mgr.step()
        self.assertEqual(self.master.all_commands_long, [(21, 0.0)])
        self._push_telem("GUIDED", False)
        mgr.step()
        self.assertTrue(self._launch_request(mgr, "arm")[0])
        mgr._failsafe_check = lambda *_: "Watchdog test"
        self.assertEqual(mgr.step(), MissionState.FAILSAFE)
        self.assertFalse(mgr.get_gcs_snapshot()["launch"]["pending"])
        self.assertEqual(self.master.all_commands_long, [(21, 0.0)])

    def test_launch_denial_expiry_and_override_never_retry(self):
        mgr = self._launch_manager()
        self._push_telem("GUIDED")
        self.assertTrue(self._launch_request(mgr, "arm")[0])
        mgr.step()
        self.store.handle_message(FakeMavMsg("COMMAND_ACK", command=400, result=2))
        mgr.step()
        self.assertIn("DENIED", mgr.get_gcs_snapshot()["launch"]["result"])
        self.assertFalse(mgr.enqueue_remote_command("arm", launch_code="cbd610a5b208", confirmed=True,
                                                    status_time=self.launch_status_time)[0])
        self.assertTrue(self._launch_request(mgr, "arm")[0])
        with mock.patch("time.monotonic", return_value=time.monotonic() + 1.1):
            mgr.step()
        self.assertIn("expired", mgr.get_gcs_snapshot()["launch"]["result"])
        self.assertEqual(len(self.master.mav.commands), 1)
        self._push_telem("GUIDED", True)
        mgr.step()
        self.assertTrue(self._launch_request(mgr, "takeoff_5m")[0])
        mgr.step()
        self._push_telem("LOITER", True, 2)
        self.assertEqual(mgr.step(), MissionState.EMERGENCY)
        self._push_telem("GUIDED", True, 5)
        self.assertEqual(mgr.step(), MissionState.EMERGENCY)
        self.assertFalse(self._launch_request(mgr, "mode_guided")[0])
        self.assertEqual(len(self.master.mav.commands), 2)

    def test_preview_buffer_keeps_only_newest_frame(self) -> None:
        buf = LatestPreviewBuffer(fps=10.0, jpeg_quality=55, max_width=400)
        buf.publish_jpeg(b"frame_1")
        buf.publish_jpeg(b"frame_2")
        buf.publish_jpeg(b"frame_3")
        seq, jpg = buf.get_latest()
        self.assertEqual(seq, 3)
        self.assertEqual(jpg, b"frame_3")

    def test_geofence_parser_supports_circle_diameter_polygon_and_clickable_grid(self) -> None:
        c_def, orig1 = parse_geofence_payload({"shape": "circle", "center_lat": 12.9716, "center_lon": 77.5946, "diameter_m": 60.0})
        self.assertEqual(c_def.shape, "circle")
        self.assertEqual(c_def.circle_radius_m, 30.0)
        self.assertIsNone(orig1)

        p_def, _ = parse_geofence_payload(
            {
                "shape": "polygon",
                "vertices": [[12.9718, 77.5944], [12.9718, 77.5948], [12.9714, 77.5948], [12.9714, 77.5944]],
            }
        )
        self.assertEqual(p_def.shape, "polygon")
        self.assertEqual(len(p_def.polygon_vertices_gps), 4)

        origin = GeoOrigin(12.9716, 77.5946)
        gp_def, gp_orig = parse_geofence_payload(
            {
                "shape": "grid_polygon",
                "vertices_ne": [[20.0, -20.0], [20.0, 20.0], [-20.0, 20.0], [-20.0, -20.0]],
            },
            fallback_origin=origin,
        )
        self.assertEqual(gp_def.shape, "polygon")
        self.assertEqual(len(gp_def.polygon_vertices_gps), 4)
        self.assertEqual(gp_orig, origin)

        gc_def, gc_orig = parse_geofence_payload(
            {"shape": "grid_circle", "center_ne": [10.0, 5.0], "diameter_m": 50.0},
            fallback_origin=origin,
        )
        self.assertEqual(gc_def.shape, "circle")
        self.assertEqual(gc_def.circle_radius_m, 25.0)
        self.assertEqual(gc_orig, origin)

        with self.assertRaises(ValueError):
            parse_geofence_payload({"shape": "polygon", "vertices": [[12.97, 77.59], [12.98, 77.60]]})

    def test_web_gcs_flow_geofence_start_hold_resume_and_rtl(self) -> None:
        self._push_telem(mode="STABILIZE", armed=False, alt_m=0.0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = dataclasses.replace(
                self.settings.project,
                boundary_config=root / "boundary.json",
                qr_rule_config=root / "qr_rule.json",
            )
            mis = dataclasses.replace(self.settings.mission, results_dir=root / "results", recorder_enabled=False)
            log_cfg = dataclasses.replace(self.settings.logging, log_dir=root / "logs")
            settings = dataclasses.replace(self.settings, project=proj, mission=mis, logging=log_cfg)

            movement = MovementController(
                self.conn,
                self.store,
                self.safety_cfg,
                self.ctrl_cfg,
                self.mav_cfg,
                boundary=None,
                allow_pending_boundary=True,
            )
            fake_cam = mock.MagicMock()
            fake_cam.is_open = True
            btn = StartButtonListener(mis, simulate_only=True)
            mgr = MissionManager(
                settings=settings,
                telemetry=self.store,
                movement=movement,
                boundary=None,
                search_planner=None,
                camera=fake_cam,
                box_detector=mock.MagicMock(),
                box_tracker=BoxConfirmationTracker(3, 5, 90.0),
                qr_scanner=mock.MagicMock(),
                qr_rule=QrRuleConfig(r"^COMP:(\d{2})$", 1, True, "COMP:42"),
                start_button=btn,
                result_logger=ResultLogger(root / "results", image_encoder=lambda *_: b"JPG"),
                lock_path=root / "mission.lock",
                allow_pending_boundary=True,
            )

            # Boot -> SELF_CHECK waits cleanly while allow_pending_boundary=True
            self.assertEqual(mgr.step(), MissionState.SELF_CHECK)
            self.assertEqual(mgr.step(), MissionState.SELF_CHECK)

            gcs = WebGcsServer(mgr, mis, host="127.0.0.1", port=0)
            gcs.start()
            try:
                gcs.preview_buffer.publish_jpeg(b"\xff\xd8\xff\xe0TEST_JPEG\xff\xd9")
                addr = gcs.server_address
                assert addr is not None
                base_url = f"http://127.0.0.1:{addr[1]}"

                # 1. Offline HTML page + snapshot check (no external URLs)
                html_code, html_bytes = _http_get_bytes(f"{base_url}/")
                self.assertEqual(html_code, 200)
                html = html_bytes.decode("utf-8")
                self.assertIn("OFFLINE DRONE GCS", html)
                self.assertIn("RTL (Pixhawk)", html)
                self.assertIn("Clickable Map Grid", html)
                self.assertIn("'^(\\\\d{2})$'", html)
                self.assertIn("STABILIZE", html)
                self.assertIn("ALT_HOLD", html)
                self.assertIn("LOITER", html)
                self.assertIn("Plain 2-Digit QR (e.g. 12)", html)
                self.assertIn("Prefixed QR (COMP:12)", html)
                self.assertIn("Return to Start &amp; Land", html)
                self.assertNotIn("https://", html)
                self.assertNotIn("http://", html)

                snap_code, snap_bytes = _http_get_bytes(f"{base_url}/snapshot.jpg")
                self.assertEqual(snap_code, 200)
                self.assertTrue(snap_bytes.startswith(b"\xff\xd8\xff"))

                # 2. Apply geofence from clickable map grid -> transitions SELF_CHECK -> READY
                code, res = _http_json(
                    f"{base_url}/api/geofence",
                    {
                        "shape": "grid_polygon",
                        "vertices_ne": [[25.0, -25.0], [25.0, 25.0], [-25.0, 25.0], [-25.0, -25.0]],
                    },
                )
                self.assertEqual(code, 200, res)
                self.assertTrue(res["ok"])
                self.assertTrue((root / "boundary.json").is_file())
                self.assertEqual(mgr.step(), MissionState.READY)

                st_code, snap = _http_json(f"{base_url}/api/status")
                self.assertEqual(st_code, 200)
                self.assertEqual(snap["mission_state"], "READY")
                self.assertGreater(len(snap["map"]["waypoints"]), 0)
                self.assertTrue(snap["allowed_commands"]["set_geofence"])

                # 3. Arm + climb in GUIDED -> geofence edits MUST be rejected (409), Start allowed
                self._push_telem(mode="GUIDED", armed=True, alt_m=5.0)
                mgr.step()  # READY -> ARMED
                mgr.step()  # ARMED -> AWAIT_START
                self.assertEqual(mgr.state, MissionState.AWAIT_START)

                bad_code, bad_res = _http_json(
                    f"{base_url}/api/geofence",
                    {"shape": "circle", "center_lat": 12.9716, "center_lon": 77.5946, "radius_m": 25.0},
                )
                self.assertEqual(bad_code, 409)
                self.assertFalse(bad_res["ok"])

                cmd_code, cmd_res = _http_json(f"{base_url}/api/command", {"command": "start_mission"})
                self.assertEqual(cmd_code, 200)
                self.assertEqual(mgr.step(), MissionState.SEARCHING)

                # 4. Hold & Resume from Web UI
                self.assertEqual(_http_json(f"{base_url}/api/command", {"command": "hold"})[0], 200)
                mgr.step()
                self.assertTrue(mgr.get_gcs_snapshot()["remote_hold_active"])

                self.assertEqual(_http_json(f"{base_url}/api/command", {"command": "resume"})[0], 200)
                mgr.step()
                self.assertFalse(mgr.get_gcs_snapshot()["remote_hold_active"])

                # 5. Hardware RTL command -> MAV_CMD_DO_SET_MODE (mode 6 RTL) & permanent EMERGENCY latch
                rtl_code, rtl_res = _http_json(f"{base_url}/api/command", {"command": "rtl"})
                self.assertEqual(rtl_code, 200, rtl_res)
                self.assertEqual(mgr.step(), MissionState.EMERGENCY)
                self.assertTrue(movement.emergency_latched)
                rtl_cmds = [cmd for cmd in self.master.mav.commands if cmd[2] == MAV_CMD_DO_SET_MODE]
                self.assertEqual(len(rtl_cmds), 1)
                self.assertEqual(rtl_cmds[0][3], 1.0)
                self.assertEqual(rtl_cmds[0][4], float(ARDUPILOT_CUSTOM_MODE_RTL))
                after = mgr.get_gcs_snapshot()
                self.assertEqual(after["flight_metrics"]["stop_source"], "GCS_RTL")
                self.assertEqual(after["telemetry"]["mode"], "GUIDED")
            finally:
                gcs.stop()

    def test_wifi_hotspot_5g_script_and_standby_geofence_cli_guard(self) -> None:
        raw = Path("scripts/wifi_hotspot_5g.sh").read_bytes()
        self.assertNotIn(b"\r\n", raw, "scripts/wifi_hotspot_5g.sh must use LF line endings for Linux")
        text = raw.decode("utf-8")
        self.assertIn("nmcli", text)
        self.assertIn("802-11-wireless.band a", text)
        self.assertIn("10.42.0.1/24", text)

        # Bare default main() and --validate-ready must still exit 2 on repo defaults
        self.assertEqual(app_main.main(["--validate-ready"]), 2)
        self.assertEqual(app_main.main([]), 2)

    def test_gcs_setup_edits_flight_limits_qr_rule_and_geofence_only_while_disarmed(self) -> None:
        self._push_telem(mode="STABILIZE", armed=False, alt_m=0.0)
        raw_base = load_settings("config/settings.json")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_dir = root / "config"
            cfg_dir.mkdir(parents=True, exist_ok=True)
            s_json = json.loads(Path("config/settings.json").read_text(encoding="utf-8"))
            s_json["project"]["boundary_config"] = str(cfg_dir / "boundary.json")
            s_json["project"]["qr_rule_config"] = str(cfg_dir / "qr_rule.json")
            s_json["project"]["camera_calib_config"] = str(cfg_dir / "camera_calib.json")
            s_json["mavlink"]["port"] = "udp:127.0.0.1:14550"
            s_json["logging"]["log_dir"] = str(root / "logs")
            s_json["mission"]["results_dir"] = str(root / "results")
            s_json["mission"]["recorder_enabled"] = False
            s_json["safety"]["max_horizontal_speed_mps"] = None
            s_json["safety"]["max_vertical_speed_mps"] = None
            s_json["safety"]["min_altitude_m"] = None
            s_json["safety"]["max_altitude_m"] = None
            s_json["navigation"]["boundary_margin_m"] = None
            s_json["navigation"]["search_altitude_m"] = None
            s_json["navigation"]["search_speed_mps"] = None
            s_path = cfg_dir / "settings.json"
            s_path.write_text(json.dumps(s_json, indent=2), encoding="utf-8")
            (cfg_dir / "boundary.json").write_text(Path("config/boundary.json").read_text(encoding="utf-8"), encoding="utf-8")
            (cfg_dir / "qr_rule.json").write_text(
                json.dumps({"regex": None, "capture_group": 1, "case_sensitive": True, "example_payload": None}),
                encoding="utf-8",
            )
            (cfg_dir / "camera_calib.json").write_text(Path("config/camera_calib.json").read_text(encoding="utf-8"), encoding="utf-8")

            settings = load_settings(s_path, project_root=root)
            movement = MovementController(
                self.conn,
                self.store,
                settings.safety,
                settings.control,
                settings.mavlink,
                boundary=None,
                allow_pending_boundary=True,
                allow_pending_limits=True,
            )
            # Pending limits must refuse any velocity command
            out = movement.command_velocity(0.5, 0.0, 0.0)
            self.assertFalse(out.sent)

            fake_cam = mock.MagicMock()
            fake_cam.is_open = True
            btn = StartButtonListener(settings.mission, simulate_only=True)
            mgr = MissionManager(
                settings=settings,
                telemetry=self.store,
                movement=movement,
                boundary=None,
                search_planner=None,
                camera=fake_cam,
                box_detector=mock.MagicMock(),
                box_tracker=BoxConfirmationTracker(3, 5, 90.0),
                qr_scanner=mock.MagicMock(),
                qr_rule=QrRuleConfig(regex=None, capture_group=1, case_sensitive=True, example_payload=None),
                start_button=btn,
                result_logger=ResultLogger(root / "results", image_encoder=lambda *_: b"JPG"),
                lock_path=root / "mission.lock",
                allow_pending_boundary=True,
                allow_pending_setup=True,
            )

            self.assertEqual(mgr.step(), MissionState.SELF_CHECK)
            self.assertEqual(mgr.step(), MissionState.SELF_CHECK)
            self.assertIn("QR Rule", mgr.status_reason)
            self.assertIn("Flight Limits", mgr.status_reason)

            gcs = WebGcsServer(mgr, settings.mission, host="127.0.0.1", port=0)
            gcs.start()
            try:
                addr = gcs.server_address
                assert addr is not None
                base_url = f"http://127.0.0.1:{addr[1]}"

                # 1. Dry-test QR regex endpoint
                tcode, tres = _http_json(
                    f"{base_url}/api/test_qr_regex",
                    {"qr_regex": r"^(\d{2})$", "qr_capture_group": 1, "case_sensitive": True, "sample_text": "11"},
                )
                self.assertEqual(tcode, 200, tres)
                self.assertTrue(tres["ok"])
                self.assertIn("11", tres["message"])

                # 2. Invalid flight limits (search_speed > max_horizontal_speed) -> 400
                bad_c, bad_r = _http_json(
                    f"{base_url}/api/flight_config",
                    {
                        "max_horizontal_speed_mps": 2.0,
                        "search_speed_mps": 3.5,
                        "max_vertical_speed_mps": 1.0,
                        "min_altitude_m": 2.0,
                        "search_altitude_m": 4.0,
                        "max_altitude_m": 12.0,
                        "boundary_margin_m": 2.0,
                        "qr_regex": r"^(\d{2})$",
                        "qr_capture_group": 1,
                        "case_sensitive": True,
                    },
                )
                self.assertEqual(bad_c, 400, bad_r)

                # 3. Valid flight limits & QR rule -> saves JSONs, still waits in SELF_CHECK for geofence
                ok_c, ok_r = _http_json(
                    f"{base_url}/api/flight_config",
                    {
                        "max_horizontal_speed_mps": 2.5,
                        "search_speed_mps": 1.5,
                        "max_vertical_speed_mps": 1.0,
                        "min_altitude_m": 2.0,
                        "search_altitude_m": 4.0,
                        "max_altitude_m": 12.0,
                        "boundary_margin_m": 2.0,
                        "qr_regex": r"^(\d{2})$",
                        "qr_capture_group": 1,
                        "case_sensitive": True,
                        "example_payload": "11",
                    },
                )
                self.assertEqual(ok_c, 200, ok_r)
                self.assertEqual(mgr.step(), MissionState.SELF_CHECK)
                self.assertIn("Geofence", mgr.status_reason)

                # 4. Set geofence via UI -> SELF_CHECK advances to READY
                g_c, g_r = _http_json(
                    f"{base_url}/api/geofence",
                    {
                        "shape": "grid_polygon",
                        "vertices_ne": [[20.0, -20.0], [20.0, 20.0], [-20.0, 20.0], [-20.0, -20.0]],
                    },
                )
                self.assertEqual(g_c, 200, g_r)
                self.assertEqual(mgr.step(), MissionState.READY)
                reloaded = load_settings(s_path, project_root=root)
                self.assertEqual(reloaded.safety.max_horizontal_speed_mps, 2.5)
                self.assertEqual(reloaded.navigation.search_altitude_m, 4.0)

                # 5. Arming locks flight_config edits (409 Conflict)
                self._push_telem(mode="GUIDED", armed=True, alt_m=5.0)
                mgr.step()
                lock_c, lock_r = _http_json(
                    f"{base_url}/api/flight_config",
                    {
                        "max_horizontal_speed_mps": 2.5,
                        "search_speed_mps": 1.5,
                        "max_vertical_speed_mps": 1.0,
                        "min_altitude_m": 2.0,
                        "search_altitude_m": 4.0,
                        "max_altitude_m": 12.0,
                        "boundary_margin_m": 2.0,
                        "qr_regex": r"^(\d{2})$",
                    },
                )
                self.assertEqual(lock_c, 409, lock_r)
            finally:
                gcs.stop()
                del raw_base

    def test_disarmed_manual_modes_reject_guided_and_lock_when_armed(self) -> None:
        with self.assertRaises(ValueError):
            self.conn.send_manual_mode_disarmed("GUIDED")
        with self.assertRaises(ValueError):
            self.conn.send_manual_mode_disarmed("LAND")

        self._push_telem(mode="STABILIZE", armed=False, alt_m=0.0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = dataclasses.replace(
                self.settings.project,
                boundary_config=root / "boundary.json",
                qr_rule_config=root / "qr_rule.json",
            )
            mis = dataclasses.replace(self.settings.mission, results_dir=root / "results", recorder_enabled=False)
            log_cfg = dataclasses.replace(self.settings.logging, log_dir=root / "logs")
            settings = dataclasses.replace(self.settings, project=proj, mission=mis, logging=log_cfg)

            movement = MovementController(
                self.conn,
                self.store,
                self.safety_cfg,
                self.ctrl_cfg,
                self.mav_cfg,
                boundary=None,
                allow_pending_boundary=True,
                allow_pending_limits=True,
            )
            fake_cam = mock.MagicMock()
            fake_cam.is_open = True
            btn = StartButtonListener(mis, simulate_only=True)
            mgr = MissionManager(
                settings=settings,
                telemetry=self.store,
                movement=movement,
                boundary=None,
                search_planner=None,
                camera=fake_cam,
                box_detector=mock.MagicMock(),
                box_tracker=BoxConfirmationTracker(3, 5, 90.0),
                qr_scanner=mock.MagicMock(),
                qr_rule=QrRuleConfig(r"^(\d{2})$", 1, True, "12"),
                start_button=btn,
                result_logger=ResultLogger(root / "results", image_encoder=lambda *_: b"JPG"),
                lock_path=root / "mission.lock",
                allow_pending_boundary=True,
                allow_pending_setup=True,
            )
            self.assertEqual(mgr.step(), MissionState.SELF_CHECK)

            gcs = WebGcsServer(mgr, mis, host="127.0.0.1", port=0)
            gcs.start()
            try:
                addr = gcs.server_address
                assert addr is not None
                base_url = f"http://127.0.0.1:{addr[1]}"

                st_code, st = _http_json(f"{base_url}/api/status")
                self.assertEqual(st_code, 200)
                self.assertTrue(st["allowed_commands"]["set_manual_mode"])

                expected_modes = [
                    ("mode_alt_hold", DISARMED_MANUAL_MODES["ALT_HOLD"]),
                    ("mode_loiter", DISARMED_MANUAL_MODES["LOITER"]),
                    ("mode_stabilize", DISARMED_MANUAL_MODES["STABILIZE"]),
                ]
                for idx, (cmd_name, expected_id) in enumerate(expected_modes, start=1):
                    c_code, c_res = _http_json(f"{base_url}/api/command", {"command": cmd_name})
                    self.assertEqual(c_code, 200, c_res)
                    mgr.step()
                    mode_cmds = [cmd for cmd in self.master.mav.commands if cmd[2] == MAV_CMD_DO_SET_MODE]
                    self.assertEqual(len(mode_cmds), idx)
                    self.assertEqual(mode_cmds[-1][3], 1.0)
                    self.assertEqual(mode_cmds[-1][4], float(expected_id))
                    self.assertNotEqual(mode_cmds[-1][4], 4.0)  # Never GUIDED

                # Once armed, manual mode buttons must lock out with HTTP 409
                self._push_telem(mode="STABILIZE", armed=True, alt_m=0.1)
                mgr.step()
                st2_code, st2 = _http_json(f"{base_url}/api/status")
                self.assertEqual(st2_code, 200)
                self.assertFalse(st2["allowed_commands"]["set_manual_mode"])

                before_count = len(self.master.mav.commands)
                lock_code, lock_res = _http_json(f"{base_url}/api/command", {"command": "mode_alt_hold"})
                self.assertEqual(lock_code, 409, lock_res)
                mgr.step()
                self.assertEqual(len(self.master.mav.commands), before_count)
            finally:
                gcs.stop()

    def test_live_qr_preview_decodes_before_flight_and_serves_cached_tiles(self) -> None:
        import time

        tx, ty = lat_lon_to_tile_xy(12.9716, 77.5946, 18)
        self.assertGreaterEqual(tx, 0)
        self.assertLess(tx, 1 << 18)
        self.assertGreaterEqual(ty, 0)
        self.assertLess(ty, 1 << 18)
        tile_list = compute_tile_list(12.9716, 77.5946, 0.2, 18, 18)
        self.assertIn((18, tx, ty), tile_list)

        try:
            import numpy as np  # type: ignore

            frame_img: object = np.zeros((240, 320, 3), dtype=np.uint8)
        except ImportError:
            frame_img = "synthetic_frame"

        self._push_telem(mode="STABILIZE", armed=False, alt_m=0.0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tiles_dir = root / "tiles"
            sample_tile = tiles_dir / "18" / "123" / "456.png"
            sample_tile.parent.mkdir(parents=True, exist_ok=True)
            tile_bytes = b"\x89PNG\r\n\x1a\nFAKE_TILE"
            sample_tile.write_bytes(tile_bytes)

            proj = dataclasses.replace(
                self.settings.project,
                boundary_config=root / "boundary.json",
                qr_rule_config=root / "qr_rule.json",
            )
            mis = dataclasses.replace(self.settings.mission, results_dir=root / "results", recorder_enabled=False)
            log_cfg = dataclasses.replace(self.settings.logging, log_dir=root / "logs")
            settings = dataclasses.replace(self.settings, project=proj, mission=mis, logging=log_cfg)

            movement = MovementController(
                self.conn,
                self.store,
                self.safety_cfg,
                self.ctrl_cfg,
                self.mav_cfg,
                boundary=None,
                allow_pending_boundary=True,
                allow_pending_limits=True,
            )
            fake_cam = mock.MagicMock()
            fake_cam.is_open = True
            fake_cam.is_streaming = True
            fake_cam.get_latest_frame.side_effect = lambda **_kwargs: CapturedFrame(
                image=frame_img,
                timestamp_mono=time.monotonic(),
                width=640,
                height=480,
                stream_mode="lores",
            )
            fake_box = mock.MagicMock()
            fake_box.detect.return_value = []
            fake_qr = mock.MagicMock()
            fake_qr.scan_frame.return_value = QRDecodeResult(
                payload="12",
                decoder="pyzbar",
                variant="gray",
                bbox=(100, 100, 80, 80),
                decode_time_ms=8.5,
            )
            btn = StartButtonListener(mis, simulate_only=True)
            mgr = MissionManager(
                settings=settings,
                telemetry=self.store,
                movement=movement,
                boundary=None,
                search_planner=None,
                camera=fake_cam,
                box_detector=fake_box,
                box_tracker=BoxConfirmationTracker(3, 5, 90.0),
                qr_scanner=fake_qr,
                qr_rule=QrRuleConfig(r"^(\d{2})$", 1, True, "12"),
                start_button=btn,
                result_logger=ResultLogger(root / "results", image_encoder=lambda *_: b"JPG"),
                lock_path=root / "mission.lock",
                allow_pending_boundary=True,
                allow_pending_setup=True,
            )
            self.assertEqual(mgr.step(), MissionState.SELF_CHECK)

            gcs = WebGcsServer(mgr, mis, host="127.0.0.1", port=0, tiles_dir=tiles_dir)
            gcs.start()
            mgr.start_background_workers()
            try:
                addr = gcs.server_address
                assert addr is not None
                base_url = f"http://127.0.0.1:{addr[1]}"

                deadline = time.monotonic() + 3.0
                latest_status: dict = {}
                while time.monotonic() < deadline:
                    _, latest_status = _http_json(f"{base_url}/api/status")
                    if latest_status.get("qr", {}).get("live_qr_text") == "12":
                        break
                    time.sleep(0.05)

                self.assertIsNone(latest_status["qr"]["live_qr_text"])
                self.assertIsNone(latest_status["qr"]["live_qr_code"])
                self.assertEqual(latest_status["qr"]["preview_scans"], 0)
                self.assertEqual(latest_status["qr"]["qr_attempts"], 0)
                self.assertIsNone(latest_status["qr"]["two_digit_code"])
                self.assertEqual(latest_status["qr_batch_status"]["qr_mode"], "BURST_CAPTURE_ONLY")
                self.assertFalse(latest_status["qr_batch_status"]["live_qr_preview_enabled"])
                fake_qr.scan_frame.assert_not_called()
                self.assertTrue(latest_status["map"]["tiles_cached"])

                t_code, t_body = _http_get_bytes(f"{base_url}/tiles/18/123/456.png")
                self.assertEqual(t_code, 200)
                self.assertEqual(t_body, tile_bytes)

                with self.assertRaises(urllib.error.HTTPError) as missing_exc:
                    _http_get_bytes(f"{base_url}/tiles/18/123/999.png")
                self.assertEqual(missing_exc.exception.code, 404)
                missing_exc.exception.close()

                with self.assertRaises(urllib.error.HTTPError) as bad_exc:
                    _http_get_bytes(f"{base_url}/tiles/../../etc/passwd")
                self.assertEqual(bad_exc.exception.code, 404)
                bad_exc.exception.close()
            finally:
                mgr.stop()
                gcs.stop()

    def test_simultaneous_box_roi_qr_decode_and_prearm_status(self) -> None:
        import time

        self._push_telem(mode="STABILIZE", armed=False, alt_m=0.0)
        self.store.handle_message(
            FakeMavMsg(
                "RC_CHANNELS",
                chancount=8,
                chan1_raw=1500,
                chan2_raw=1500,
                chan3_raw=960,
                chan4_raw=1500,
                chan5_raw=1500,
                chan6_raw=1000,
                chan7_raw=1000,
                chan8_raw=1000,
                rssi=200,
            )
        )
        self.store.handle_message(FakeMavMsg("STATUSTEXT", severity=4, text="PreArm: Need 3D Fix"))

        try:
            import numpy as np  # type: ignore

            frame_img: object = np.zeros((240, 320, 3), dtype=np.uint8)
        except ImportError:
            frame_img = "synthetic_frame"

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = dataclasses.replace(
                self.settings.project,
                boundary_config=root / "boundary.json",
                qr_rule_config=root / "qr_rule.json",
            )
            mis = dataclasses.replace(self.settings.mission, results_dir=root / "results", recorder_enabled=False)
            log_cfg = dataclasses.replace(self.settings.logging, log_dir=root / "logs")
            settings = dataclasses.replace(self.settings, project=proj, mission=mis, logging=log_cfg)

            movement = MovementController(
                self.conn,
                self.store,
                self.safety_cfg,
                self.ctrl_cfg,
                self.mav_cfg,
                boundary=None,
                allow_pending_boundary=True,
                allow_pending_limits=True,
            )
            fake_cam = mock.MagicMock()
            fake_cam.is_open = True
            fake_cam.is_streaming = True
            fake_cam.get_latest_frame.side_effect = lambda **_kwargs: CapturedFrame(
                image=frame_img,
                timestamp_mono=time.monotonic(),
                width=640,
                height=480,
                stream_mode="lores",
            )
            fake_box = mock.MagicMock()
            fake_box.detect.return_value = [
                BoxCandidate(
                    bbox=(120, 80, 140, 110),
                    center_px=(190.0, 135.0),
                    confidence=0.9,
                    source="classical_a3_box",
                    a3_sheet_bbox=(150, 100, 80, 60),
                )
            ]
            fake_qr = mock.MagicMock()
            fake_qr.scan_roi.return_value = QRDecodeResult(
                payload="12",
                decoder="pyzbar",
                variant="upscale",
                bbox=(160, 110, 50, 50),
                decode_time_ms=6.0,
            )
            fake_qr.scan_frame.return_value = None

            btn = StartButtonListener(mis, simulate_only=True)
            mgr = MissionManager(
                settings=settings,
                telemetry=self.store,
                movement=movement,
                boundary=None,
                search_planner=None,
                camera=fake_cam,
                box_detector=fake_box,
                box_tracker=BoxConfirmationTracker(3, 5, 90.0),
                qr_scanner=fake_qr,
                qr_rule=QrRuleConfig(r"^(\d{2})$", 1, True, "12"),
                start_button=btn,
                result_logger=ResultLogger(root / "results", image_encoder=lambda *_: b"JPG"),
                lock_path=root / "mission.lock",
                allow_pending_boundary=True,
                allow_pending_setup=True,
            )
            self.assertEqual(mgr.step(), MissionState.SELF_CHECK)

            gcs = WebGcsServer(mgr, mis, host="127.0.0.1", port=0)
            gcs.start()
            mgr.start_background_workers()
            try:
                addr = gcs.server_address
                assert addr is not None
                base_url = f"http://127.0.0.1:{addr[1]}"

                h_code, h_bytes = _http_get_bytes(f"{base_url}/")
                self.assertEqual(h_code, 200)
                html = h_bytes.decode("utf-8")
                self.assertIn("Quick 40m Fence at Drone GPS", html)
                self.assertIn("armStatusBanner", html)
                self.assertIn("RC FAILSAFE CAUSE", html)

                deadline = time.monotonic() + 3.0
                latest_status: dict = {}
                while time.monotonic() < deadline:
                    _, latest_status = _http_json(f"{base_url}/api/status")
                    if (
                        latest_status.get("qr", {}).get("live_qr_text") == "12"
                        and latest_status.get("vision", {}).get("box_hits", 0) >= 1
                    ):
                        break
                    time.sleep(0.05)

                self.assertGreaterEqual(latest_status["vision"]["box_hits"], 1)
                self.assertIsNone(latest_status["qr"]["live_qr_text"])
                self.assertIsNone(latest_status["qr"]["live_qr_code"])
                self.assertEqual(latest_status["qr"]["preview_scans"], 0)
                self.assertEqual(latest_status["qr"]["qr_attempts"], 0)
                self.assertIsNone(latest_status["qr"]["two_digit_code"])
                self.assertEqual(latest_status["qr_batch_status"]["qr_mode"], "BURST_CAPTURE_ONLY")
                self.assertFalse(latest_status["qr_batch_status"]["live_qr_preview_enabled"])
                self.assertEqual(latest_status["telemetry"]["prearm_warning"], "PreArm: Need 3D Fix")
                self.assertEqual(latest_status["telemetry"]["rc"]["ch3_thr_us"], 960)
                self.assertEqual(latest_status["telemetry"]["rc"]["ch5_mode_us"], 1500)
                fake_qr.scan_roi.assert_not_called()
                fake_qr.scan_frame.assert_not_called()

                self._push_telem(mode="STABILIZE", armed=True, alt_m=0.0)
                _, armed_status = _http_json(f"{base_url}/api/status")
                self.assertTrue(armed_status["telemetry"]["armed"])
                self.assertIsNone(armed_status["telemetry"]["prearm_warning"])
            finally:
                mgr.stop()
                gcs.stop()

    def test_power_messages_distinguish_throttle_and_voltage(self):
        for mask, detail in (("0x0", "OK"), ("0x1", "undervoltage now"),
                             ("0x50000", "History only"), ("0x50005", "undervoltage now"),
                             ("0x10000", "undervoltage since boot"), ("0x4", "throttling now")):
            health = parse_vcgencmd_throttled("throttled=" + mask)
            row = finalize_preflight_checklist([], {}, health)["checks"][-1]
            self.assertIn(detail, row["detail"])
            self.assertEqual(row["go"], mask == "0x0")

    def test_pi_health_throttle_decoder_and_cockpit_telemetry_metrics(self) -> None:
        # 1. Pure bitmask decoder for vcgencmd get_throttled
        ok_res = parse_vcgencmd_throttled("throttled=0x0\n")
        self.assertEqual(ok_res["throttled_hex"], "0x0")
        self.assertTrue(ok_res["power_ok"])
        self.assertFalse(ok_res["under_voltage_now"])

        active_uv = parse_vcgencmd_throttled("throttled=0x50005")
        self.assertEqual(active_uv["throttled_hex"], "0x50005")
        self.assertFalse(active_uv["power_ok"])
        self.assertTrue(active_uv["under_voltage_now"])
        self.assertTrue(active_uv["throttled_now"])
        self.assertTrue(active_uv["under_voltage_occurred"])
        self.assertTrue(active_uv["throttled_occurred"])

        past_uv = parse_vcgencmd_throttled("throttled=0x50000")
        self.assertFalse(past_uv["under_voltage_now"])
        self.assertTrue(past_uv["under_voltage_occurred"])
        self.assertFalse(past_uv["power_ok"])

        none_res = parse_vcgencmd_throttled(None)
        self.assertIsNone(none_res["throttled_hex"])
        self.assertTrue(none_res["power_ok"])

        # 2. Enriched cockpit telemetry, flight trail, fence margin, per-cell V, Pi health
        self._push_telem(mode="STABILIZE", armed=False, alt_m=0.0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = dataclasses.replace(
                self.settings.project,
                boundary_config=root / "boundary.json",
                qr_rule_config=root / "qr_rule.json",
            )
            mis = dataclasses.replace(self.settings.mission, results_dir=root / "results", recorder_enabled=False)
            log_cfg = dataclasses.replace(self.settings.logging, log_dir=root / "logs")
            nav_cfg = dataclasses.replace(self.nav_cfg, max_search_time_s=300.0)
            safety_cfg = dataclasses.replace(self.safety_cfg, battery_cells=3)
            settings = dataclasses.replace(
                self.settings,
                project=proj,
                mission=mis,
                logging=log_cfg,
                navigation=nav_cfg,
                safety=safety_cfg,
            )

            movement = MovementController(
                self.conn,
                self.store,
                safety_cfg,
                self.ctrl_cfg,
                self.mav_cfg,
                boundary=None,
                allow_pending_boundary=True,
            )
            fake_cam = mock.MagicMock()
            fake_cam.is_open = True
            btn = StartButtonListener(mis, simulate_only=True)
            mgr = MissionManager(
                settings=settings,
                telemetry=self.store,
                movement=movement,
                boundary=None,
                search_planner=None,
                camera=fake_cam,
                box_detector=mock.MagicMock(),
                box_tracker=BoxConfirmationTracker(3, 5, 90.0),
                qr_scanner=mock.MagicMock(),
                qr_rule=QrRuleConfig(r"^(\d{2})$", 1, True, "12"),
                start_button=btn,
                result_logger=ResultLogger(root / "results", image_encoder=lambda *_: b"JPG"),
                lock_path=root / "mission.lock",
                allow_pending_boundary=True,
            )
            self.assertEqual(mgr.step(), MissionState.SELF_CHECK)

            gcs = WebGcsServer(mgr, mis, host="127.0.0.1", port=0)
            gcs.start()
            try:
                addr = gcs.server_address
                assert addr is not None
                base_url = f"http://127.0.0.1:{addr[1]}"

                # Verify new zero-scroll cockpit elements & strict offline HTML
                h_code, h_bytes = _http_get_bytes(f"{base_url}/")
                self.assertEqual(h_code, 200)
                html = h_bytes.decode("utf-8")
                for token in (
                    "piHealthBadge",
                    "topTimerPill",
                    "ADDC 5:00 Timer",
                    "instAltVal",
                    "instDistHome",
                    "instTimerVal",
                    "syncAddcTimerFromBackend",
                    "btnTimerStart",
                    "btnTimerPrep",
                    "btnTimerReset",
                    "btnTimerSound",
                    "toggleAddcMissionTimer",
                    "startAddcPrepTimer",
                    "STALE (",
                    "rcCh3Fill",
                    "mainTabMap",
                    "mainTabSetup",
                    "mainTabLogs",
                    "chkRings",
                    "btnMapCenter",
                    "toggleCamFullscreen",
                ):
                    self.assertIn(token, html)
                self.assertNotIn("https://", html)
                self.assertNotIn("http://", html)

                # The Pi timer is idle until mission start. Prep stays separate.
                self.assertNotIn("PAST 3:00 UAV", html)
                _, pre_st = _http_json(f"{base_url}/api/status")
                self.assertFalse(pre_st["flight_metrics"]["timer_active"])
                self.assertFalse(pre_st["flight_metrics"]["timer_completed"])
                self.assertEqual(pre_st["flight_metrics"]["max_search_time_s"], 300.0)
                self.assertEqual(pre_st["flight_metrics"]["uav_phase_target_s"], 300.0)
                self.assertEqual(pre_st["flight_metrics"]["mission_limit_s"], 300.0)
                self.assertEqual(pre_st["flight_metrics"]["time_remaining_s"], 300.0)
                self.assertFalse(pre_st["flight_metrics"]["timer_expired"])
                self.assertEqual(pre_st["flight_metrics"]["prep_window_s"], 120.0)

                # Set a 30m radius circle fence (safe radius = 28m)
                g_code, _ = _http_json(
                    f"{base_url}/api/geofence",
                    {"shape": "grid_circle", "center_ne": [0.0, 0.0], "radius_m": 30.0},
                )
                self.assertEqual(g_code, 200)
                self.assertEqual(mgr.step(), MissionState.READY)

                # Arm in GUIDED, move North by 6 m with upward climb rate (-0.75 m/s NED vz => +0.75 climb)
                self._push_telem(mode="GUIDED", armed=True, alt_m=5.0)
                mgr.step()  # READY -> ARMED
                mgr.step()  # ARMED -> AWAIT_START
                _http_json(f"{base_url}/api/command", {"command": "start_mission"})
                mgr.step()  # AWAIT_START -> SEARCHING

                self.store.handle_message(
                    FakeMavMsg("LOCAL_POSITION_NED", time_boot_ms=3000, x=6.0, y=0.0, z=-5.0, vx=1.0, vy=0.0, vz=-0.75)
                )
                mgr.step()

                s_code, st = _http_json(f"{base_url}/api/status")
                self.assertEqual(s_code, 200)
                self.assertAlmostEqual(st["telemetry"]["position"]["climb_rate_mps"], 0.75, places=2)
                self.assertAlmostEqual(st["telemetry"]["position"]["target_alt_m"], 5.0, places=2)
                self.assertEqual(st["telemetry"]["battery"]["cells"], 3)
                self.assertAlmostEqual(st["telemetry"]["battery"]["per_cell_v"], 4.0, places=2)
                self.assertAlmostEqual(st["flight_metrics"]["distance_from_home_m"], 6.0, places=1)
                self.assertAlmostEqual(st["flight_metrics"]["distance_to_fence_m"], 22.0, places=1)
                self.assertIsNotNone(st["flight_metrics"]["time_remaining_s"])
                self.assertTrue(st["flight_metrics"]["timer_active"])
                self.assertFalse(st["flight_metrics"]["timer_completed"])
                self.assertGreaterEqual(len(st["map"]["flight_trail"]), 2)
                self.assertEqual(st["map"]["flight_trail"][-1], [6.0, 0.0])
                self.assertIn("system", st)
                self.assertIn("power_ok", st["system"])

                # Trigger RTL -> freezes mission timer cleanly (timer_completed=True, timer_active=False)
                _http_json(f"{base_url}/api/command", {"command": "rtl"})
                mgr.step()
                _, done_st = _http_json(f"{base_url}/api/status")
                self.assertFalse(done_st["flight_metrics"]["timer_active"])
                self.assertTrue(done_st["flight_metrics"]["timer_completed"])
            finally:
                gcs.stop()

    def test_offline_tiles_cwd_independence_coverage_check_and_missing_message(self) -> None:
        repo_tiles = Path(__file__).resolve().parent.parent / "data" / "map_tiles"
        inv_inside = inspect_offline_tiles(repo_tiles, drone_gps=(17.2830574, 78.5529811))
        if inv_inside["tiles_count"] > 0:
            self.assertTrue(inv_inside["tiles_cached"])
            self.assertTrue(inv_inside["tiles_covers_drone"])
            self.assertLess(inv_inside["tiles_distance_km"], 0.1)
            inv_far = inspect_offline_tiles(repo_tiles, drone_gps=(12.9716, 77.5946))
            self.assertFalse(inv_far["tiles_covers_drone"])
            self.assertGreater(inv_far["tiles_distance_km"], 100.0)

        self._push_telem(mode="STABILIZE", armed=False, alt_m=0.0)
        self.store.handle_message(
            FakeMavMsg("GLOBAL_POSITION_INT", time_boot_ms=2000, lat=172830574, lon=785529811, alt=500000, relative_alt=0, vx=0, vy=0, vz=0, hdg=0)
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            other_cwd = root / "elsewhere"
            other_cwd.mkdir(parents=True, exist_ok=True)
            tiles_dir = root / "tiles"
            tile_file = tiles_dir / "18" / "188294" / "118422.jpg"
            tile_file.parent.mkdir(parents=True, exist_ok=True)
            jpg_bytes = b"\xff\xd8\xff\xe0FAKE_JPG_TILE\xff\xd9"
            tile_file.write_bytes(jpg_bytes)
            (tiles_dir / "index.json").write_text(
                json.dumps(
                    {
                        "source": "satellite",
                        "center_lat": 17.2830574,
                        "center_lon": 78.5529811,
                        "radius_km": 3.0,
                        "min_zoom": 14,
                        "max_zoom": 18,
                    }
                ),
                encoding="utf-8",
            )

            proj = dataclasses.replace(
                self.settings.project,
                boundary_config=root / "boundary.json",
                qr_rule_config=root / "qr_rule.json",
            )
            mis = dataclasses.replace(self.settings.mission, results_dir=root / "results", recorder_enabled=False)
            log_cfg = dataclasses.replace(self.settings.logging, log_dir=root / "logs")
            settings = dataclasses.replace(self.settings, project=proj, mission=mis, logging=log_cfg)
            movement = MovementController(
                self.conn, self.store, self.safety_cfg, self.ctrl_cfg, self.mav_cfg, boundary=None, allow_pending_boundary=True
            )
            fake_cam = mock.MagicMock()
            fake_cam.is_open = True
            btn = StartButtonListener(mis, simulate_only=True)
            mgr = MissionManager(
                settings=settings,
                telemetry=self.store,
                movement=movement,
                boundary=None,
                search_planner=None,
                camera=fake_cam,
                box_detector=mock.MagicMock(),
                box_tracker=BoxConfirmationTracker(3, 5, 90.0),
                qr_scanner=mock.MagicMock(),
                qr_rule=QrRuleConfig(r"^(\d{2})$", 1, True, "12"),
                start_button=btn,
                result_logger=ResultLogger(root / "results", image_encoder=lambda *_: b"JPG"),
                lock_path=root / "mission.lock",
                allow_pending_boundary=True,
            )

            prev_cwd = Path.cwd()
            try:
                os.chdir(other_cwd)
                gcs = WebGcsServer(mgr, mis, host="127.0.0.1", port=0, tiles_dir=tiles_dir)
                gcs.start()
                try:
                    addr = gcs.server_address
                    assert addr is not None
                    base_url = f"http://127.0.0.1:{addr[1]}"

                    _, html_b = _http_get_bytes(f"{base_url}/")
                    html = html_b.decode("utf-8")
                    self.assertIn("tile missing", html)
                    self.assertNotIn("http://", html)
                    self.assertNotIn("https://", html)

                    t_code, t_body = _http_get_bytes(f"{base_url}/tiles/18/188294/118422.png")
                    self.assertEqual(t_code, 200)
                    self.assertEqual(t_body, jpg_bytes)

                    st_code, st = _http_json(f"{base_url}/api/status")
                    self.assertEqual(st_code, 200)
                    self.assertEqual(st["map"]["tiles_count"], 1)
                    self.assertTrue(st["map"]["tiles_covers_drone"])
                finally:
                    gcs.stop()
            finally:
                os.chdir(prev_cwd)

    def test_preflight_go_no_go_11_checks_and_ui_tab(self) -> None:
        self._push_telem(mode="STABILIZE", armed=False, alt_m=0.0)
        self.store.handle_message(
            FakeMavMsg("GLOBAL_POSITION_INT", time_boot_ms=2000, lat=172830574, lon=785529811, alt=500000, relative_alt=0, vx=0, vy=0, vz=0, hdg=0)
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tiles_dir = root / "tiles"
            tile_file = tiles_dir / "18" / "188294" / "118422.png"
            tile_file.parent.mkdir(parents=True, exist_ok=True)
            tile_file.write_bytes(b"\x89PNG\r\n\x1a\nFAKE")
            (tiles_dir / "index.json").write_text(
                json.dumps({"center_lat": 17.2830574, "center_lon": 78.5529811, "radius_km": 3.0}),
                encoding="utf-8",
            )
            proj = dataclasses.replace(
                self.settings.project,
                boundary_config=root / "boundary.json",
                qr_rule_config=root / "qr_rule.json",
            )
            mis = dataclasses.replace(self.settings.mission, results_dir=root / "results", recorder_enabled=False)
            log_cfg = dataclasses.replace(self.settings.logging, log_dir=root / "logs")
            settings = dataclasses.replace(self.settings, project=proj, mission=mis, logging=log_cfg)
            movement = MovementController(
                self.conn, self.store, self.safety_cfg, self.ctrl_cfg, self.mav_cfg, boundary=None, allow_pending_boundary=True
            )
            fake_cam = mock.MagicMock()
            fake_cam.is_open = True
            fake_cam.get_status.return_value = {"backend": "fast", "profile": "primary_2028x1520_YUV420_40fps", "measured_fps": 39.8}
            btn = StartButtonListener(mis, simulate_only=True)
            mgr = MissionManager(
                settings=settings,
                telemetry=self.store,
                movement=movement,
                boundary=None,
                search_planner=None,
                camera=fake_cam,
                box_detector=mock.MagicMock(),
                box_tracker=BoxConfirmationTracker(3, 5, 90.0),
                qr_scanner=mock.MagicMock(),
                qr_rule=QrRuleConfig(r"^(\d{2})$", 1, True, "12"),
                start_button=btn,
                result_logger=ResultLogger(root / "results", image_encoder=lambda *_: b"JPG"),
                lock_path=root / "mission.lock",
                allow_pending_boundary=True,
            )
            mgr.step()

            gcs = WebGcsServer(mgr, mis, host="127.0.0.1", port=0, tiles_dir=tiles_dir)
            gcs.start()
            try:
                addr = gcs.server_address
                assert addr is not None
                base_url = f"http://127.0.0.1:{addr[1]}"

                _, h_bytes = _http_get_bytes(f"{base_url}/")
                html = h_bytes.decode("utf-8")
                self.assertIn("mainTabPreflight", html)
                self.assertIn("Pre-Flight GO / NO-GO", html)
                self.assertNotIn("PIXHAWK PRE-ARM BLOCKER", html)
                self.assertNotIn("mkPill('PreArm'", html)
                self.assertIn("preflightTableBody", html)
                self.assertNotIn("http://", html)
                self.assertNotIn("https://", html)

                _http_json(
                    f"{base_url}/api/geofence",
                    {"shape": "grid_cells", "cell_size_m": 5, "cells": [[r, c] for r in range(-2, 2) for c in range(-2, 2)]},
                )
                with mock.patch.object(gcs, "_get_pi_health", return_value=parse_vcgencmd_throttled("throttled=0x0")):
                    _, st_go = _http_json(f"{base_url}/api/status")
                pf = st_go["preflight"]
                expected_ids = [
                    "telemetry_fresh",
                    "gps_ekf",
                    "battery",
                    "camera_fps",
                    "detector_alive",
                    "qr_rule",
                    "fence_set",
                    "drone_inside_fence",
                    "tiles_present",
                    "disk_space",
                    "no_under_voltage",
                ]
                self.assertEqual([c["id"] for c in pf["checks"]], expected_ids)
                self.assertTrue(pf["overall_go"], pf)
                self.assertEqual(pf["go_count"], 11)

                with mock.patch.object(
                    gcs,
                    "_get_pi_health",
                    return_value={"cpu_percent": 20.0, "temp_c": 45.0, "under_voltage_now": True, "throttled_hex": "0x50005", "power_ok": False},
                ):
                    _, st_uv = _http_json(f"{base_url}/api/status")
                    by_id = {c["id"]: c for c in st_uv["preflight"]["checks"]}
                    self.assertFalse(st_uv["preflight"]["overall_go"])
                    self.assertFalse(by_id["no_under_voltage"]["go"])

                self.store.handle_message(FakeMavMsg("LOCAL_POSITION_NED", time_boot_ms=3000, x=50.0, y=0.0, z=0.0, vx=0, vy=0, vz=0))
                _, st_out = _http_json(f"{base_url}/api/status")
                by_id_out = {c["id"]: c for c in st_out["preflight"]["checks"]}
                self.assertFalse(by_id_out["drone_inside_fence"]["go"])
            finally:
                gcs.stop()


if __name__ == "__main__":
    unittest.main()
