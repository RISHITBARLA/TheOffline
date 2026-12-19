"""Unit tests for Stage 2 Pixhawk connection and telemetry decoding (mocked MAVLink)."""

from __future__ import annotations

import math
import tempfile
import threading
import time
import unittest
from collections import deque
from pathlib import Path
from unittest import mock

from core.config_loader import load_settings
from core.logging_setup import DroneClock
from flight.pixhawk_connection import (
    MAV_AUTOPILOT_INVALID,
    MAV_CMD_SET_MESSAGE_INTERVAL,
    MAV_STATE_ACTIVE,
    MAV_TYPE_GCS,
    REQUIRED_TELEMETRY_STREAMS,
    PixhawkConnection,
    PixhawkConnectionError,
    check_serial_port_holders,
)
from flight.telemetry import GPS_SOURCE_FRESH_S, TelemetryService, TelemetryStore


class FakeMavMsg:
    """Minimal MAVLink message stand-in matching PyMAVLink's message API."""

    def __init__(self, msg_type: str, src_sys: int = 1, src_comp: int = 1, **fields: object) -> None:
        self._msg_type = msg_type
        self._src_sys = src_sys
        self._src_comp = src_comp
        for key, value in fields.items():
            setattr(self, key, value)

    def get_type(self) -> str:
        return self._msg_type

    def get_srcSystem(self) -> int:
        return self._src_sys

    def get_srcComponent(self) -> int:
        return self._src_comp


class FakeMavSender:
    """Records outgoing MAVLink calls made through master.mav.*."""

    def __init__(self, master: FakeMavMaster) -> None:
        self._master = master
        self.heartbeats: list[tuple[int, int, int, int, int]] = []
        self.commands: list[tuple[int, int, int, float, float]] = []
        self.parameter_reads: list[tuple[int, int, bytes, int]] = []

    def param_request_read_send(self, system: int, component: int, name: bytes, index: int) -> None:
        self.parameter_reads.append((system, component, name, index))

    def heartbeat_send(
        self,
        mav_type: int,
        autopilot: int,
        base_mode: int,
        custom_mode: int,
        system_status: int,
    ) -> None:
        self.heartbeats.append((mav_type, autopilot, base_mode, custom_mode, system_status))

    def command_long_send(
        self,
        target_system: int,
        target_component: int,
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
        self.commands.append((target_system, target_component, command, p1, p2))
        if command == MAV_CMD_SET_MESSAGE_INTERVAL:
            self._master.enqueue(
                FakeMavMsg(
                    "COMMAND_ACK",
                    command=MAV_CMD_SET_MESSAGE_INTERVAL,
                    result=0,
                )
            )


class FakeMavMaster:
    """Thread-safe in-memory MAVLink connection mock."""

    def __init__(self) -> None:
        self._queue: deque[FakeMavMsg] = deque()
        self._lock = threading.Lock()
        self.mav = FakeMavSender(self)
        self.target_system = 0
        self.target_component = 0
        self.closed = False

    def enqueue(self, msg: FakeMavMsg) -> None:
        with self._lock:
            self._queue.append(msg)

    def recv_match(self, blocking: bool = False, timeout: float = 0.0) -> FakeMavMsg | None:
        deadline = time.monotonic() + (timeout if blocking else 0.0)
        while True:
            with self._lock:
                if self._queue:
                    return self._queue.popleft()
            if not blocking or time.monotonic() >= deadline:
                return None
            time.sleep(0.005)

    def close(self) -> None:
        self.closed = True


class PixhawkAndTelemetryTest(unittest.TestCase):
    """Verify Stage 2 handshake, GCS heartbeat, interval requests, and decoding."""

    def setUp(self) -> None:
        settings = load_settings("config/settings.json")
        # Use a UDP-style test port string so connect() does not look for /dev/serial0 on dev laptop.
        self.mav_cfg = type(settings.mavlink)(
            port="udp:127.0.0.1:14550",
            baud=settings.mavlink.baud,
            source_system=settings.mavlink.source_system,
            source_component=settings.mavlink.source_component,
            expected_target_system=settings.mavlink.expected_target_system,
            connect_timeout_s=0.5,
            heartbeat_timeout_s=1.0,
            gcs_heartbeat_hz=10.0,
            read_timeout_s=0.02,
            request_interval_retries=1,
            command_ack_timeout_s=0.2,
            telemetry_rates_hz=settings.mavlink.telemetry_rates_hz,
        )

    def test_wait_for_heartbeat_ignores_gcs_and_locks_autopilot(self) -> None:
        master = FakeMavMaster()
        master.enqueue(
            FakeMavMsg(
                "HEARTBEAT",
                src_sys=255,
                src_comp=190,
                type=MAV_TYPE_GCS,
                autopilot=MAV_AUTOPILOT_INVALID,
                base_mode=0,
                custom_mode=0,
                system_status=4,
            )
        )
        master.enqueue(
            FakeMavMsg(
                "HEARTBEAT",
                src_sys=1,
                src_comp=1,
                type=2,  # MAV_TYPE_QUADROTOR
                autopilot=3,  # MAV_AUTOPILOT_ARDUPILOTMEGA
                base_mode=0,
                custom_mode=4,  # GUIDED
                system_status=3,
                mavlink_version=3,
            )
        )

        conn = PixhawkConnection(self.mav_cfg, connection_factory=lambda *_: master)
        conn.connect()
        endpoint = conn.wait_for_heartbeat(timeout_s=0.5)
        self.assertEqual(endpoint.system_id, 1)
        self.assertEqual(endpoint.component_id, 1)
        self.assertEqual(endpoint.mavlink_version, 3)

        conn.send_gcs_heartbeat()
        self.assertEqual(
            master.mav.heartbeats,
            [(MAV_TYPE_GCS, MAV_AUTOPILOT_INVALID, 0, 0, MAV_STATE_ACTIVE)],
        )

        acks = conn.request_configured_telemetry_intervals()
        for required in (
            "HEARTBEAT",
            "GLOBAL_POSITION_INT",
            "LOCAL_POSITION_NED",
            "ATTITUDE",
            "GPS_RAW_INT",
            "SYS_STATUS",
            "EKF_STATUS_REPORT",
            "RC_CHANNELS",
        ):
            self.assertEqual(acks.get(required), 0)

        # Verify GLOBAL_POSITION_INT (id=33) interval at 5 Hz -> 200000 us
        gpi_cmds = [c for c in master.mav.commands if c[2] == MAV_CMD_SET_MESSAGE_INTERVAL and c[3] == 33.0]
        self.assertEqual(len(gpi_cmds), 1)
        self.assertEqual(gpi_cmds[0][4], 200000.0)

        conn.close()
        self.assertTrue(master.closed)

    def test_wait_for_heartbeat_timeout_raises(self) -> None:
        master = FakeMavMaster()
        conn = PixhawkConnection(self.mav_cfg, connection_factory=lambda *_: master)
        conn.connect()
        with self.assertRaises(PixhawkConnectionError):
            conn.wait_for_heartbeat(timeout_s=0.1)
        conn.close()

    def test_telemetry_store_decodes_all_streams_and_unknown_sentinels(self) -> None:
        clock = DroneClock()
        store = TelemetryStore(clock=clock, target_system=1)

        # Should ignore GCS heartbeats
        store.handle_message(
            FakeMavMsg(
                "HEARTBEAT",
                src_sys=255,
                type=MAV_TYPE_GCS,
                autopilot=MAV_AUTOPILOT_INVALID,
                base_mode=0x80,
                custom_mode=4,
                system_status=4,
            )
        )
        self.assertIsNone(store.get_mode())

        # Valid autopilot heartbeat (GUIDED, armed=True)
        store.handle_message(
            FakeMavMsg(
                "HEARTBEAT",
                src_sys=1,
                type=2,
                autopilot=3,
                base_mode=0x81,
                custom_mode=4,
                system_status=4,
            )
        )
        self.assertEqual(store.get_mode(), "GUIDED")
        self.assertTrue(store.is_armed())

        # GPS with unknown HDOP sentinel 65535
        store.handle_message(
            FakeMavMsg(
                "GPS_RAW_INT",
                fix_type=3,
                lat=129715987,
                lon=775945627,
                alt=920000,
                eph=65535,
                epv=180,
                satellites_visible=11,
            )
        )
        gps = store.get_gps()
        self.assertIsNotNone(gps)
        assert gps is not None
        self.assertEqual(gps.fix_type, 3)
        self.assertEqual(gps.fix_type_name, "3D_FIX")
        self.assertEqual(gps.satellites_visible, 11)
        self.assertIsNone(gps.hdop)
        self.assertAlmostEqual(gps.vdop or 0.0, 1.8)

        store.handle_message(
            FakeMavMsg(
                "GLOBAL_POSITION_INT",
                time_boot_ms=12345,
                lat=129716000,
                lon=775946000,
                alt=920500,
                relative_alt=15200,
                vx=150,
                vy=-50,
                vz=10,
                hdg=18050,
            )
        )
        store.handle_message(
            FakeMavMsg(
                "LOCAL_POSITION_NED",
                time_boot_ms=12350,
                x=10.5,
                y=-4.2,
                z=-15.2,
                vx=1.5,
                vy=-0.5,
                vz=0.1,
            )
        )
        pos = store.get_position()
        self.assertIsNotNone(pos)
        assert pos is not None
        self.assertAlmostEqual(pos.relative_alt_m or 0.0, 15.2)
        self.assertAlmostEqual(pos.heading_deg or 0.0, 180.5)
        self.assertAlmostEqual(pos.north_m or 0.0, 10.5)
        self.assertAlmostEqual(pos.down_m or 0.0, -15.2)

        store.handle_message(
            FakeMavMsg(
                "ATTITUDE",
                time_boot_ms=12360,
                roll=math.radians(5.0),
                pitch=math.radians(-3.0),
                yaw=math.radians(90.0),
                rollspeed=0.01,
                pitchspeed=-0.02,
                yawspeed=0.03,
            )
        )
        att = store.get_attitude()
        self.assertIsNotNone(att)
        assert att is not None
        self.assertAlmostEqual(att.roll_deg, 5.0, places=4)
        self.assertAlmostEqual(att.yaw_deg, 90.0, places=4)

        store.handle_message(
            FakeMavMsg(
                "SYS_STATUS",
                voltage_battery=15840,
                current_battery=-1,
                battery_remaining=82,
                load=250,
                drop_rate_comm=10,
                errors_comm=0,
            )
        )
        bat = store.get_battery()
        self.assertIsNotNone(bat)
        assert bat is not None
        self.assertAlmostEqual(bat.voltage_v or 0.0, 15.84)
        self.assertIsNone(bat.current_a)
        self.assertEqual(bat.remaining_pct, 82)

        store.handle_message(
            FakeMavMsg(
                "EKF_STATUS_REPORT",
                flags=1 | 2 | 4 | 8 | 16 | 32,
                velocity_variance=0.02,
                pos_horiz_variance=0.03,
                pos_vert_variance=0.01,
                compass_variance=0.04,
                terrain_alt_variance=0.0,
            )
        )
        ekf = store.get_ekf()
        self.assertIsNotNone(ekf)
        assert ekf is not None
        self.assertTrue(ekf.attitude_ok)
        self.assertTrue(ekf.pos_horiz_abs_ok)
        self.assertFalse(ekf.uninitialized)

        store.handle_message(
            FakeMavMsg(
                "RC_CHANNELS",
                chancount=8,
                chan1_raw=1500,
                chan2_raw=1500,
                chan3_raw=960,
                chan4_raw=1500,
                chan5_raw=1800,
                chan6_raw=1000,
                chan7_raw=1000,
                chan8_raw=1000,
                rssi=210,
            )
        )
        rc = store.get_rc()
        self.assertIsNotNone(rc)
        assert rc is not None
        self.assertEqual(rc.chan3_throttle_us, 960)
        self.assertEqual(rc.chan5_mode_us, 1800)
        self.assertEqual(rc.rssi, 210)

        store.handle_message(
            FakeMavMsg(
                "AUTOPILOT_VERSION",
                flight_sw_version=(4 << 24) | (5 << 16) | (7 << 8) | 255,
                capabilities=0,
            )
        )
        snap = store.get_snapshot()
        self.assertIsNotNone(snap.autopilot_version)
        assert snap.autopilot_version is not None
        self.assertEqual(snap.autopilot_version.formatted, "4.5.7-official")

    def test_telemetry_service_runs_background_loops_and_stops_cleanly(self) -> None:
        master = FakeMavMaster()
        master.enqueue(
            FakeMavMsg(
                "HEARTBEAT",
                src_sys=1,
                src_comp=1,
                type=2,
                autopilot=3,
                base_mode=0,
                custom_mode=4,
                system_status=4,
            )
        )
        conn = PixhawkConnection(self.mav_cfg, connection_factory=lambda *_: master)
        conn.connect()
        conn.wait_for_heartbeat(timeout_s=0.5)

        store = TelemetryStore(target_system=1)
        service = TelemetryService(conn, self.mav_cfg, store=store)
        service.start()

        master.enqueue(
            FakeMavMsg(
                "HEARTBEAT",
                src_sys=1,
                src_comp=1,
                type=2,
                autopilot=3,
                base_mode=0,
                custom_mode=5,  # LOITER
                system_status=4,
            )
        )
        time.sleep(0.25)
        service.stop()
        conn.close()

        self.assertEqual(store.get_mode(), "LOITER")
        self.assertGreaterEqual(len(master.mav.heartbeats), 1)

    def test_primary_voltage_ignores_other_packs_and_does_not_refresh_on_unknown(self):
        store = TelemetryStore(target_system=1)
        store.handle_message(FakeMavMsg("HEARTBEAT", type=2, autopilot=3, base_mode=0,
                                        custom_mode=4, system_status=4))
        with mock.patch("time.monotonic", return_value=100.0) as clock:
            store.handle_message(FakeMavMsg("SYS_STATUS", voltage_battery=12400, current_battery=50,
                                            battery_remaining=91, load=100, drop_rate_comm=0, errors_comm=0))
            for fields in (dict(id=1), dict(id=0, src_comp=42)):
                store.handle_message(FakeMavMsg("BATTERY_STATUS", voltages=[10000], **fields))
            self.assertEqual(store.get_battery().voltage_v, 12.4)
            self.assertEqual(store.get_battery().voltage_source, "SYS_STATUS")
            clock.return_value = 101.0
            store.handle_message(FakeMavMsg("BATTERY_STATUS", id=0, voltages=[12395] + [65535]*9))
            bat = store.get_battery()
            self.assertEqual((bat.sys_voltage_v, bat.pack_voltage_v), (12.4, 12.395))
            self.assertEqual(bat.voltage_source, "BATTERY_STATUS")
            for t in (102, 104, 105):
                clock.return_value = t
                store.handle_message(FakeMavMsg("BATTERY_STATUS", id=0, voltages=[65535]*10))
                self.assertEqual(store.get_battery().timestamp_mono, 101.0)
            clock.return_value = 107
            store.handle_message(FakeMavMsg("BATTERY_STATUS", id=0, voltages=[65535]*10))
            self.assertIsNone(store.get_battery().voltage_v)

    def test_battery_status_vfr_hud_reconnect_and_silent_stream_rerequest(self) -> None:
        clock = DroneClock()
        store = TelemetryStore(clock=clock, target_system=1)

        # Decode BATTERY_STATUS when SYS_STATUS had unknown 65535 voltage
        store.handle_message(
            FakeMavMsg(
                "SYS_STATUS",
                voltage_battery=65535,
                current_battery=-1,
                battery_remaining=-1,
                load=120,
                drop_rate_comm=0,
                errors_comm=0,
            )
        )
        self.assertIsNone(store.get_battery().voltage_v)
        store.handle_message(
            FakeMavMsg(
                "BATTERY_STATUS",
                voltages=[3920, 3910, 3930, 65535, 65535],
                current_battery=840,
                battery_remaining=78,
            )
        )
        bat = store.get_battery()
        self.assertIsNotNone(bat)
        assert bat is not None
        self.assertAlmostEqual(bat.voltage_v or 0.0, 11.76, places=2)
        self.assertAlmostEqual(bat.current_a or 0.0, 8.4, places=2)
        self.assertEqual(bat.remaining_pct, 78)

        # Decode VFR_HUD
        store.handle_message(
            FakeMavMsg(
                "VFR_HUD",
                airspeed=1.1,
                groundspeed=2.4,
                heading=135,
                throttle=42,
                alt=5.25,
                climb=0.35,
            )
        )
        hud = store.get_vfr_hud()
        self.assertIsNotNone(hud)
        assert hud is not None
        self.assertAlmostEqual(hud.alt_m, 5.25, places=2)
        self.assertAlmostEqual(hud.groundspeed_mps, 2.4, places=2)
        self.assertEqual(hud.heading_deg, 135)

        # Verify reconnect & silent stream MAV_CMD_SET_MESSAGE_INTERVAL (511) requests
        master = FakeMavMaster()
        master.enqueue(
            FakeMavMsg("HEARTBEAT", src_sys=1, src_comp=1, type=2, autopilot=3, base_mode=0, custom_mode=4, system_status=4)
        )
        conn = PixhawkConnection(self.mav_cfg, connection_factory=lambda *_: master)
        conn.connect()
        conn.wait_for_heartbeat(timeout_s=0.5)
        try:
            service = TelemetryService(conn, self.mav_cfg, store=store)
            t0 = time.monotonic()
            store.handle_message(
                FakeMavMsg("HEARTBEAT", src_sys=1, src_comp=1, type=2, autopilot=3, base_mode=0, custom_mode=4, system_status=4)
            )
            req_init = service.check_and_request_streams(now_mono=t0 + 0.05)
            for sname in REQUIRED_TELEMETRY_STREAMS:
                self.assertIn(sname, req_init)

            # Simulate VFR_HUD going silent (> 4.0s) while heartbeat stays fresh -> re-requests VFR_HUD
            before_cmds = len(master.mav.commands)
            t_silent = t0 + 6.0
            with mock.patch("flight.telemetry.time.monotonic", return_value=t_silent):
                store.handle_message(
                    FakeMavMsg("HEARTBEAT", src_sys=1, src_comp=1, type=2, autopilot=3, base_mode=0, custom_mode=4, system_status=4)
                )
            req_silent = service.check_and_request_streams(now_mono=t_silent)
            self.assertIn("VFR_HUD", req_silent)
            self.assertGreater(len(master.mav.commands), before_cmds)

            # Simulate Pixhawk reconnect after heartbeat gap -> re-requests ALL streams
            store.handle_message(
                FakeMavMsg("HEARTBEAT", src_sys=1, src_comp=1, type=2, autopilot=3, base_mode=0, custom_mode=4, system_status=4)
            )
            snap_hb = store.get_snapshot()
            assert snap_hb.heartbeat is not None
            service._last_hb_seen_mono = snap_hb.heartbeat.timestamp_mono - (self.mav_cfg.heartbeat_timeout_s + 2.0)
            req_reconn = service.check_and_request_streams(now_mono=snap_hb.heartbeat.timestamp_mono + 0.05)
            for sname in REQUIRED_TELEMETRY_STREAMS:
                self.assertIn(sname, req_reconn)
        finally:
            conn.close()

    def test_serial_port_holder_conflict_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc_root = Path(tmp) / "proc"
            fd_dir = proc_root / "99999" / "fd"
            fd_dir.mkdir(parents=True, exist_ok=True)
            (fd_dir / "3").write_text("", encoding="utf-8")
            (proc_root / "99999" / "cmdline").write_bytes(b"python3\x00main.py\x00")
            with mock.patch("flight.pixhawk_connection.os.readlink", return_value="/dev/serial0"):
                holders = check_serial_port_holders("/dev/serial0", proc_root=proc_root)
            self.assertEqual(len(holders), 1)
            self.assertIn("pid=99999", holders[0])
            self.assertIn("main.py", holders[0])

    def test_gps2_raw_fallback_and_staleness_behavior(self) -> None:
        clock = DroneClock()

        # 1. GPS_RAW_INT arrives with NO_GPS, then GPS2_RAW arrives with 3D_FIX -> selects GPS2
        store_a = TelemetryStore(clock=clock, target_system=1)
        t0 = 1000.0
        with mock.patch("flight.telemetry.time.monotonic", return_value=t0):
            store_a.handle_message(
                FakeMavMsg(
                    "GPS_RAW_INT",
                    fix_type=0,
                    lat=0,
                    lon=0,
                    alt=0,
                    eph=65535,
                    epv=65535,
                    satellites_visible=0,
                )
            )
            store_a.handle_message(
                FakeMavMsg(
                    "GPS2_RAW",
                    fix_type=3,
                    lat=172832384,
                    lon=785537654,
                    alt=530800,
                    eph=110,
                    epv=170,
                    satellites_visible=12,
                )
            )
            gps = store_a.get_gps()
            snap = store_a.get_snapshot()
        assert gps is not None and snap.gps is not None
        self.assertEqual(gps.source, "GPS2")
        self.assertEqual(gps.fix_type, 3)
        self.assertEqual(gps.satellites_visible, 12)
        self.assertAlmostEqual(gps.hdop or 0.0, 1.1)
        self.assertEqual(snap.gps.source, "GPS2")
        self.assertEqual(snap.gps.fix_type, 3)

        # Reverse arrival order: GPS2_RAW (3D_FIX) first, then GPS_RAW_INT (NO_GPS) -> still keeps GPS2
        store_b = TelemetryStore(clock=clock, target_system=1)
        with mock.patch("flight.telemetry.time.monotonic", return_value=t0):
            store_b.handle_message(
                FakeMavMsg(
                    "GPS2_RAW",
                    fix_type=3,
                    lat=172832384,
                    lon=785537654,
                    alt=530800,
                    eph=110,
                    epv=170,
                    satellites_visible=12,
                )
            )
            store_b.handle_message(
                FakeMavMsg(
                    "GPS_RAW_INT",
                    fix_type=0,
                    lat=0,
                    lon=0,
                    alt=0,
                    eph=65535,
                    epv=65535,
                    satellites_visible=0,
                )
            )
            gps_b = store_b.get_gps()
            snap_b = store_b.get_snapshot()
        assert gps_b is not None and snap_b.gps is not None
        self.assertEqual(gps_b.source, "GPS2")
        self.assertEqual(gps_b.fix_type, 3)
        self.assertEqual(snap_b.gps.source, "GPS2")

        # 2. Both GPS1 and GPS2 have 3D_FIX -> prefers primary GPS1
        with mock.patch("flight.telemetry.time.monotonic", return_value=t0 + 0.5):
            store_b.handle_message(
                FakeMavMsg(
                    "GPS_RAW_INT",
                    fix_type=3,
                    lat=172832400,
                    lon=785537700,
                    alt=530900,
                    eph=95,
                    epv=150,
                    satellites_visible=10,
                )
            )
            gps_both = store_b.get_gps()
        assert gps_both is not None
        self.assertEqual(gps_both.source, "GPS1")
        self.assertEqual(gps_both.satellites_visible, 10)

        # 3a. GPS2 degrades to NO_FIX while GPS1 reports NO_GPS -> degrades immediately
        store_c = TelemetryStore(clock=clock, target_system=1)
        with mock.patch("flight.telemetry.time.monotonic", return_value=t0):
            store_c.handle_message(
                FakeMavMsg(
                    "GPS2_RAW",
                    fix_type=3,
                    lat=172832384,
                    lon=785537654,
                    alt=530800,
                    eph=110,
                    epv=170,
                    satellites_visible=12,
                )
            )
            store_c.handle_message(
                FakeMavMsg(
                    "GPS_RAW_INT",
                    fix_type=0,
                    lat=0,
                    lon=0,
                    alt=0,
                    eph=65535,
                    epv=65535,
                    satellites_visible=0,
                )
            )
        with mock.patch("flight.telemetry.time.monotonic", return_value=t0 + 1.0):
            store_c.handle_message(
                FakeMavMsg(
                    "GPS2_RAW",
                    fix_type=1,
                    lat=0,
                    lon=0,
                    alt=0,
                    eph=65535,
                    epv=65535,
                    satellites_visible=3,
                )
            )
            gps_deg = store_c.get_gps()
        assert gps_deg is not None
        self.assertEqual(gps_deg.fix_type, 1)
        self.assertEqual(gps_deg.fix_type_name, "NO_FIX")

        # 3b. GPS2 stops arriving (> GPS_SOURCE_FRESH_S) while fresh GPS1 keeps reporting NO_GPS -> drops stale GPS2
        with mock.patch("flight.telemetry.time.monotonic", return_value=t0 + 2.0):
            store_c.handle_message(
                FakeMavMsg(
                    "GPS2_RAW",
                    fix_type=3,
                    lat=172832384,
                    lon=785537654,
                    alt=530800,
                    eph=110,
                    epv=170,
                    satellites_visible=12,
                )
            )
        t_expired = t0 + 2.0 + GPS_SOURCE_FRESH_S + 0.5
        with mock.patch("flight.telemetry.time.monotonic", return_value=t_expired):
            store_c.handle_message(
                FakeMavMsg(
                    "GPS_RAW_INT",
                    fix_type=0,
                    lat=0,
                    lon=0,
                    alt=0,
                    eph=65535,
                    epv=65535,
                    satellites_visible=0,
                )
            )
            gps_exp = store_c.get_gps()
        assert gps_exp is not None
        self.assertEqual(gps_exp.source, "GPS1")
        self.assertEqual(gps_exp.fix_type, 0)
        self.assertEqual(gps_exp.fix_type_name, "NO_GPS")


if __name__ == "__main__":
    unittest.main()
