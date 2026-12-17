"""Unit tests for Task 4 strictly read-only Pixhawk bench tools."""

from __future__ import annotations

import dataclasses
import json
import tempfile
import time
import unittest
from pathlib import Path

from core.config_loader import load_settings
from core.logging_setup import DroneClock
from flight.pixhawk_connection import PixhawkConnection
from flight.telemetry import TelemetryStore
from tests.test_pixhawk_and_telemetry import FakeMavMsg
from tools.bench_failsafe_check import BenchStateTracker
from tools.read_pixhawk_params import (
    BENCH_FAILSAFE_PARAMS,
    TELEM2_SERIAL_AND_MAV_PARAMS,
    RecordedParam,
    assess_bench_params,
    identify_telem2_mav_prefix,
    read_parameters,
    write_param_files,
)


class _ParamMavProxy:
    def __init__(self, values: dict[str, float | tuple[bytes, float]]) -> None:
        self._values = values
        self.requested: list[str] = []
        self.param_set_calls: list[str] = []
        self.owner: _ParamMaster | None = None

    def param_request_read_send(self, target_sys: int, target_comp: int, param_id: bytes, param_index: int) -> None:
        del target_sys, target_comp, param_index
        name = param_id.decode("ascii", errors="replace").split("\x00", 1)[0]
        self.requested.append(name)
        if name in self._values and self.owner is not None:
            raw_entry = self._values[name]
            if isinstance(raw_entry, tuple):
                pid_wire, val = raw_entry
            else:
                pid_wire, val = name, raw_entry
            self.owner.queue.append(
                FakeMavMsg("PARAM_VALUE", param_id=pid_wire, param_value=float(val), param_type=9, param_index=0)
            )

    def param_set_send(self, *args: object) -> None:
        self.param_set_calls.append(str(args))
        raise AssertionError("Read-only parameter reader must NEVER call param_set_send!")


class _ParamMaster:
    def __init__(self, values: dict[str, float | tuple[bytes, float]]) -> None:
        self.target_system = 1
        self.target_component = 1
        self.queue: list[FakeMavMsg] = [
            FakeMavMsg("HEARTBEAT", src_sys=1, src_comp=1, type=2, autopilot=3, base_mode=0, custom_mode=0, system_status=3)
        ]
        self.mav = _ParamMavProxy(values)
        self.mav.owner = self

    def recv_match(self, blocking: bool = False, timeout: float | None = None) -> FakeMavMsg | None:
        del blocking, timeout
        return self.queue.pop(0) if self.queue else None

    def close(self) -> None:
        self.queue.clear()


class ReadPixhawkParamsTest(unittest.TestCase):
    """Verify read-only MAVLink parameter reading, warnings, and report files."""

    def test_reads_all_required_params_including_bytes_ids_and_writes_files(self) -> None:
        settings = load_settings("config/settings.json")
        mav_cfg = dataclasses.replace(settings.mavlink, port="udp:127.0.0.1:14550")
        sample_values: dict[str, float | tuple[bytes, float]] = {
            "FS_THR_ENABLE": (b"FS_THR_ENABLE\x00\x00\x00", 1.0),
            "FS_GCS_ENABLE": 0.0,  # triggers advisory warning without writing anything
            "FS_GCS_TIMEOUT": 5.0,
            "FS_EKF_ACTION": 1.0,
            "BATT_FS_LOW_ACT": 2.0,
            "BATT_FS_CRT_ACT": 1.0,
            "FENCE_ENABLE": 1.0,
            "FENCE_TYPE": 3.0,
            "FENCE_RADIUS": 50.0,
            "FENCE_ALT_MAX": 15.0,
            "FENCE_ACTION": 4.0,
            "FENCE_MARGIN": 2.0,
            "FENCE_OPTIONS": 0.0,
            "FENCE_ALT_MAX_TP": 1.0,
            "SYSID_MYGCS": 255.0,
            # Intentionally omit GUID_TIMEOUT to test graceful MISSING reporting
        }
        master = _ParamMaster(sample_values)
        conn = PixhawkConnection(mav_cfg, connection_factory=lambda *_: master)
        store = TelemetryStore(clock=DroneClock())
        conn.connect()
        try:
            conn.wait_for_heartbeat(timeout_s=0.5)
            records = read_parameters(
                conn,
                store,
                BENCH_FAILSAFE_PARAMS,
                retries=1,
                per_param_timeout_s=0.1,
            )
            self.assertEqual(master.mav.param_set_calls, [])
            self.assertEqual(records["FS_THR_ENABLE"].formatted_value(), "1")
            self.assertEqual(records["FS_GCS_ENABLE"].formatted_value(), "0")
            self.assertEqual(records["SYSID_MYGCS"].formatted_value(), "255")
            self.assertFalse(records["GUID_TIMEOUT"].found)
            self.assertEqual(records["GUID_TIMEOUT"].formatted_value(), "MISSING")

            notes = assess_bench_params(records, expected_gcs_sysid=255, pi_max_altitude_m=10.0)
            self.assertTrue(any("FS_GCS_ENABLE=0" in n for n in notes))
            self.assertTrue(any("GUID_TIMEOUT" in n for n in notes))
            self.assertFalse(any("FENCE_" in n for n in notes))

            with tempfile.TemporaryDirectory() as tmp:
                md_path, json_path = write_param_files(
                    records,
                    notes,
                    Path(tmp) / "pixhawk_failsafe_params.md",
                    "mono=+0001.000s",
                    "/dev/serial0",
                    57600,
                )
                md_text = md_path.read_text(encoding="utf-8")
                json_data = json.loads(json_path.read_text(encoding="utf-8"))
                for name in BENCH_FAILSAFE_PARAMS:
                    self.assertIn(name, md_text)
                    self.assertIn(name, json_data["parameters"])
                self.assertTrue(json_data["read_only"])
        finally:
            conn.close()

    def test_reads_ardupilot_47_telem2_mavn_stream_params(self) -> None:
        settings = load_settings("config/settings.json")
        mav_cfg = dataclasses.replace(settings.mavlink, port="udp:127.0.0.1:14550")
        sample_values: dict[str, float | tuple[bytes, float]] = {
            "SERIAL0_PROTOCOL": 2.0,
            "SERIAL1_PROTOCOL": 2.0,
            "SERIAL2_PROTOCOL": 2.0,
            "SERIAL2_BAUD": 57.0,
            "MAV3_EXT_STAT": 2.0,
            "MAV3_EXTRA1": 10.0,
            "MAV3_EXTRA2": 2.0,
            "MAV3_EXTRA3": 2.0,
            "MAV3_POSITION": 5.0,
            "MAV3_RAW_SENS": 2.0,
            "MAV3_RC_CHAN": 2.0,
            "MAV3_OPTIONS": 0.0,
        }
        master = _ParamMaster(sample_values)
        conn = PixhawkConnection(mav_cfg, connection_factory=lambda *_: master)
        store = TelemetryStore(clock=DroneClock())
        conn.connect()
        try:
            conn.wait_for_heartbeat(timeout_s=0.5)
            recs = read_parameters(conn, store, TELEM2_SERIAL_AND_MAV_PARAMS, retries=1, per_param_timeout_s=0.1)
            prefix, notes = identify_telem2_mav_prefix(recs)
            self.assertEqual(prefix, "MAV3_")
            self.assertTrue(any("ArduPilot 4.7+" in n and "MAV3_*" in n for n in notes))
            self.assertEqual(recs["MAV3_POSITION"].formatted_value(), "5")
            self.assertEqual(recs["SERIAL2_BAUD"].formatted_value(), "57")
        finally:
            conn.close()

    def test_fence_param_advisory_warnings(self) -> None:
        bad_records = {
            "FENCE_ENABLE": RecordedParam("FENCE_ENABLE", True, 1.0, 9, ""),
            "FENCE_TYPE": RecordedParam("FENCE_TYPE", True, 1.0, 9, ""),
            "FENCE_RADIUS": RecordedParam("FENCE_RADIUS", True, 25.0, 9, ""),
            "FENCE_ALT_MAX": RecordedParam("FENCE_ALT_MAX", True, 10.0, 9, ""),
            "FENCE_ACTION": RecordedParam("FENCE_ACTION", True, 0.0, 9, ""),
            "FENCE_MARGIN": RecordedParam("FENCE_MARGIN", True, 25.0, 9, ""),
            "FENCE_OPTIONS": RecordedParam("FENCE_OPTIONS", True, 1.0, 9, ""),
            "FENCE_ALT_MAX_TP": RecordedParam("FENCE_ALT_MAX_TP", True, 0.0, 9, ""),
        }
        notes = assess_bench_params(bad_records, expected_gcs_sysid=255, pi_max_altitude_m=10.0)
        self.assertTrue(any("FENCE_TYPE=1" in n for n in notes))
        self.assertTrue(any("FENCE_ACTION=0" in n for n in notes))
        self.assertTrue(any("FENCE_RADIUS=25m" in n for n in notes))
        self.assertTrue(any("FENCE_MARGIN=25m" in n for n in notes))
        self.assertTrue(any("FENCE_ALT_MAX=10m" in n for n in notes))
        self.assertTrue(any("FENCE_OPTIONS=1" in n for n in notes))
        self.assertTrue(any("FENCE_ALT_MAX_TP=0" in n for n in notes))


class BenchFailsafeTrackerTest(unittest.TestCase):
    """Verify BenchStateTracker detects mode flips, UART loss, GPS loss, and STATUSTEXT."""

    def setUp(self) -> None:
        self.settings = load_settings("config/settings.json")
        self.mav_cfg = dataclasses.replace(self.settings.mavlink, heartbeat_timeout_s=2.0)
        self.safety_cfg = dataclasses.replace(self.settings.safety, telemetry_stale_timeout_s=2.0, gps_loss_grace_s=0.0)
        self.store = TelemetryStore(target_system=1)
        self.tracker = BenchStateTracker(self.safety_cfg, self.mav_cfg, clock=DroneClock())

    def _push(
        self,
        mode: str = "STABILIZE",
        armed: bool = False,
        fix_type: int = 3,
        sats: int = 9,
        volt_mv: int = 12100,
    ) -> None:
        mode_map = {"STABILIZE": 0, "GUIDED": 4, "LOITER": 5, "RTL": 6}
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
            FakeMavMsg("GPS_RAW_INT", fix_type=fix_type, lat=129716000, lon=775946000, alt=900000, eph=100, epv=150, satellites_visible=sats)
        )
        self.store.handle_message(FakeMavMsg("LOCAL_POSITION_NED", time_boot_ms=1000, x=0.0, y=0.0, z=0.0, vx=0, vy=0, vz=0))
        self.store.handle_message(FakeMavMsg("ATTITUDE", time_boot_ms=1000, roll=0.0, pitch=0.0, yaw=0.0, rollspeed=0.0, pitchspeed=0.0, yawspeed=0.0))
        self.store.handle_message(
            FakeMavMsg("EKF_STATUS_REPORT", flags=1 | 2 | 4 | 8 | 16 | 32, velocity_variance=0.01, pos_horiz_variance=0.01, pos_vert_variance=0.01, compass_variance=0.01, terrain_alt_variance=0.0)
        )
        self.store.handle_message(
            FakeMavMsg("SYS_STATUS", voltage_battery=volt_mv, current_battery=100, battery_remaining=90, load=200, drop_rate_comm=0, errors_comm=0)
        )

    def test_tracks_mode_flip_uart_unplug_gps_unplug_and_statustext(self) -> None:
        self._push(mode="GUIDED", armed=False, fix_type=3, sats=9)
        t0 = time.monotonic()
        init_events = self.tracker.update(self.store.get_snapshot(), self.store.recent_statustexts(), now_mono=t0)
        self.assertTrue(any("INITIAL MODE: GUIDED" in e for e in init_events))
        self.assertTrue(any("Entered GUIDED" in e for e in init_events))

        # 1. Flip switch out of GUIDED -> LOITER + STATUSTEXT
        self._push(mode="LOITER")
        self.store.handle_message(FakeMavMsg("STATUSTEXT", severity=4, text="Radio Failsafe"))
        ev_mode = self.tracker.update(self.store.get_snapshot(), self.store.recent_statustexts(), now_mono=t0 + 0.2)
        self.assertTrue(any("MODE CHANGED: GUIDED -> LOITER" in e for e in ev_mode))
        self.assertTrue(any("MODE_CHANGE -> EMERGENCY_STOP" in e for e in ev_mode))
        self.assertTrue(any("STATUSTEXT: Radio Failsafe" in e for e in ev_mode))

        # Re-enter GUIDED -> resets bench observer for next test
        self._push(mode="GUIDED")
        ev_reset = self.tracker.update(self.store.get_snapshot(), self.store.recent_statustexts(), now_mono=t0 + 0.3)
        self.assertTrue(any("Re-entered GUIDED" in e for e in ev_reset))

        # 2. Simulate unplugging UART wire -> heartbeat age > heartbeat_timeout_s
        snap = self.store.get_snapshot()
        aged_snap = dataclasses.replace(snap, captured_mono=snap.captured_mono + 3.0)
        ev_hb = self.tracker.update(aged_snap, self.store.recent_statustexts(), now_mono=aged_snap.captured_mono)
        self.assertTrue(any("HEARTBEAT LOST" in e for e in ev_hb))
        self.assertTrue(any("HEARTBEAT_LOSS -> EMERGENCY_STOP" in e for e in ev_hb))

        # 3. Reconnect UART + unplug GPS
        self._push(mode="GUIDED", fix_type=0, sats=0)
        ev_gps = self.tracker.update(self.store.get_snapshot(), self.store.recent_statustexts(), now_mono=time.monotonic())
        self.assertTrue(any("HEARTBEAT RECOVERED" in e for e in ev_gps))
        self.assertTrue(any("GPS FIX: NO_GPS" in e for e in ev_gps))
        self.assertTrue(any("GPS_QUALITY_LOSS -> HOLD_AND_LAND" in e for e in ev_gps))

        line = self.tracker.format_status_line(self.store.get_snapshot())
        self.assertIn("MODE=GUIDED", line)
        self.assertIn("GPS=NO_GPS", line)


if __name__ == "__main__":
    unittest.main()
