"""Thread-safe MAVLink telemetry decoder and background receiver service.

Decodes incoming MAVLink messages into immutable snapshots so flight, mission,
and safety code can read the latest GPS, position, attitude, mode, armed state,
battery, and EKF status without blocking on serial I/O.

References:
- ArduCopter flight mode numbers:
  https://ardupilot.org/copter/docs/parameters.html#fltmode1
- MAVLink Common Message Set:
  https://mavlink.io/en/messages/common.html
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any, Sequence

from core.config_loader import MavlinkConfig
from core.logging_setup import DroneClock, get_drone_clock
from flight.pixhawk_connection import (
    MAV_AUTOPILOT_INVALID,
    MAV_TYPE_GCS,
    REQUIRED_TELEMETRY_STREAMS,
    PixhawkConnection,
)

LOGGER = logging.getLogger(__name__)

# Bitmask on HEARTBEAT.base_mode indicating whether motors are armed (read-only check).
MAV_MODE_FLAG_SAFETY_ARMED = 0x80
MAV_LANDED_STATE_ON_GROUND = 1
MAV_LANDED_STATE_IN_AIR = 2
MAV_SYS_STATUS_PREARM_CHECK = 1 << 28
MAV_SYS_STATUS_SENSOR_RC_RECEIVER = 1 << 16
# Older Copter firmware selects checks. Newer firmware selects checks to skip.
ALL_CHECKS = {"ARMING_CHECK": 1, "ARMING_SKIPCHK": 0}

# Older Copter parameters are in cm and cm/s. Newer names carry SI units.
RTL_PARAMETERS = ("RTL_ALT_TYPE", "RALLY_TOTAL", "RTL_ALT", "RTL_ALT_M", "RTL_CLIMB_MIN",
                  "RTL_CLIMB_MIN_M", "RTL_ALT_FINAL", "RTL_ALT_FINAL_M", "RTL_SPEED", "RTL_SPEED_MS",
                  "WPNAV_SPEED", "WP_SPD", "WPNAV_SPEED_UP", "WP_SPD_UP", "WPNAV_SPEED_DN", "WP_SPD_DN")

COPTER_MODE_NAMES: dict[int, str] = {
    0: "STABILIZE",
    1: "ACRO",
    2: "ALT_HOLD",
    3: "AUTO",
    4: "GUIDED",
    5: "LOITER",
    6: "RTL",
    7: "CIRCLE",
    9: "LAND",
    11: "DRIFT",
    13: "SPORT",
    14: "FLIP",
    15: "AUTOTUNE",
    16: "POSHOLD",
    17: "BRAKE",
    18: "THROW",
    19: "AVOID_ADSB",
    20: "GUIDED_NOGPS",
    21: "SMART_RTL",
    22: "FLOWHOLD",
    23: "FOLLOW",
    24: "ZIGZAG",
    25: "SYSTEMID",
    26: "AUTOROTATE",
    27: "AUTO_RTL",
}

MAV_STATE_NAMES: dict[int, str] = {
    0: "UNINIT",
    1: "BOOT",
    2: "CALIBRATING",
    3: "STANDBY",
    4: "ACTIVE",
    5: "CRITICAL",
    6: "EMERGENCY",
    7: "POWEROFF",
    8: "FLIGHT_TERMINATION",
}

GPS_FIX_TYPE_NAMES: dict[int, str] = {
    0: "NO_GPS",
    1: "NO_FIX",
    2: "2D_FIX",
    3: "3D_FIX",
    4: "DGPS",
    5: "RTK_FLOAT",
    6: "RTK_FIXED",
    7: "STATIC",
    8: "PPP",
}

FIRMWARE_VERSION_TYPES: dict[int, str] = {
    0: "dev",
    64: "alpha",
    128: "beta",
    192: "rc",
    255: "official",
}


@dataclass(frozen=True)
class HeartbeatState:
    """Latest autopilot mode and armed state from HEARTBEAT."""

    mode: str
    custom_mode: int
    base_mode: int
    armed: bool
    system_status: int
    system_status_name: str
    mav_type: int
    autopilot: int
    timestamp_mono: float
    system_id: int | None = None
    component_id: int | None = None


GPS_SOURCE_FRESH_S = 5.0


@dataclass(frozen=True)
class GpsState:
    """Latest raw GPS fix quality from GPS_RAW_INT / GPS2_RAW."""

    fix_type: int
    fix_type_name: str
    satellites_visible: int | None
    hdop: float | None
    vdop: float | None
    lat_deg: float | None
    lon_deg: float | None
    alt_amsl_m: float | None
    timestamp_mono: float
    source: str = "GPS1"


@dataclass(frozen=True)
class PositionState:
    """Latest fused global and local NED position/velocity estimates."""

    lat_deg: float | None = None
    lon_deg: float | None = None
    alt_amsl_m: float | None = None
    relative_alt_m: float | None = None
    global_vx_mps: float | None = None
    global_vy_mps: float | None = None
    global_vz_mps: float | None = None
    heading_deg: float | None = None
    global_time_boot_ms: int | None = None
    global_timestamp_mono: float | None = None
    north_m: float | None = None
    east_m: float | None = None
    down_m: float | None = None
    vn_mps: float | None = None
    ve_mps: float | None = None
    vd_mps: float | None = None
    local_time_boot_ms: int | None = None
    local_timestamp_mono: float | None = None


@dataclass(frozen=True)
class AttitudeState:
    """Latest vehicle attitude angles and angular rates from ATTITUDE."""

    roll_rad: float
    pitch_rad: float
    yaw_rad: float
    roll_deg: float
    pitch_deg: float
    yaw_deg: float
    rollspeed_rad_s: float
    pitchspeed_rad_s: float
    yawspeed_rad_s: float
    time_boot_ms: int
    timestamp_mono: float


@dataclass(frozen=True)
class BatteryState:
    """Primary pack and system health. The timestamp follows the voltage sample."""

    voltage_v: float | None
    current_a: float | None
    remaining_pct: int | None
    load_pct: float
    drop_rate_comm_pct: float
    errors_comm: int
    timestamp_mono: float
    voltage_source: str | None = None
    sys_voltage_v: float | None = None
    pack_voltage_v: float | None = None


@dataclass(frozen=True)
class EkfState:
    """Latest EKF health flags and innovation variances from EKF_STATUS_REPORT."""

    flags: int
    attitude_ok: bool
    velocity_horiz_ok: bool
    velocity_vert_ok: bool
    pos_horiz_rel_ok: bool
    pos_horiz_abs_ok: bool
    pos_vert_abs_ok: bool
    const_pos_mode: bool
    pred_pos_horiz_abs_ok: bool
    uninitialized: bool
    velocity_variance: float
    pos_horiz_variance: float
    pos_vert_variance: float
    compass_variance: float
    terrain_alt_variance: float
    airspeed_variance: float
    timestamp_mono: float


@dataclass(frozen=True)
class AutopilotVersionState:
    """Decoded ArduPilot firmware version from AUTOPILOT_VERSION."""

    major: int
    minor: int
    patch: int
    version_type: str
    capabilities: int
    timestamp_mono: float

    @property
    def formatted(self) -> str:
        """Return a human-readable firmware version string."""
        return f"{self.major}.{self.minor}.{self.patch}-{self.version_type}"


@dataclass(frozen=True)
class RcChannelsState:
    """Latest PWM values from MAVLink RC_CHANNELS (read-only TX diagnostics)."""

    chancount: int
    channels_raw: tuple[int, ...]
    rssi: int | None
    timestamp_mono: float

    @property
    def chan3_throttle_us(self) -> int | None:
        return self.channels_raw[2] if len(self.channels_raw) >= 3 else None

    @property
    def chan5_mode_us(self) -> int | None:
        return self.channels_raw[4] if len(self.channels_raw) >= 5 else None


@dataclass(frozen=True)
class VfrHudState:
    """Latest airspeed, groundspeed, heading, throttle, baro/rel alt, and climb from VFR_HUD."""

    airspeed_mps: float
    groundspeed_mps: float
    heading_deg: int
    throttle_pct: int
    alt_m: float
    climb_mps: float
    timestamp_mono: float


@dataclass(frozen=True)
class TelemetrySnapshot:
    """Consistent, thread-safe snapshot of all latest telemetry fields."""

    captured_mono: float
    heartbeat: HeartbeatState | None
    gps: GpsState | None
    position: PositionState | None
    attitude: AttitudeState | None
    battery: BatteryState | None
    ekf: EkfState | None
    autopilot_version: AutopilotVersionState | None
    last_statustext: str | None
    message_counts: dict[str, int] = field(default_factory=dict)
    rc: RcChannelsState | None = None
    vfr_hud: VfrHudState | None = None
    stream_last_rx_mono: dict[str, float] = field(default_factory=dict)
    rtl_parameters: dict[str, float] = field(default_factory=dict)
    armed_home_gps: tuple[float, float, float] | None = None
    home_gps: tuple[float, float, float] | None = None
    landed_state: int | None = None
    prearm_healthy: bool | None = None
    rc_healthy: bool | None = None
    prearm_warning: str | None = None
    command_acks: dict[int, tuple[float, int]] = field(default_factory=dict)
    launch_interlock: str | None = None
    arming_checks_disabled: bool = False
    arming_parameters: dict[str, int] = field(default_factory=dict)

    def rtl_blocker(self, safety) -> str | None:
        """Check return destination policy and configured targets without writing FC parameters."""
        values = self.rtl_parameters
        if values.get("RALLY_TOTAL") != 0 or values.get("RTL_ALT_TYPE") != 0:
            return "Require verified home-relative RTL and zero rally points"

        def metres(current, legacy):
            return values[current] if current in values else values.get(legacy, math.nan) / 100

        altitude = metres("RTL_ALT_M", "RTL_ALT")
        climb = metres("RTL_CLIMB_MIN_M", "RTL_CLIMB_MIN")
        final = metres("RTL_ALT_FINAL_M", "RTL_ALT_FINAL")
        speed = metres("RTL_SPEED_MS", "RTL_SPEED") or metres("WP_SPD", "WPNAV_SPEED")
        up = metres("WP_SPD_UP", "WPNAV_SPEED_UP")
        down = metres("WP_SPD_DN", "WPNAV_SPEED_DN")
        height, _ = self.control_altitude(safety.telemetry_stale_timeout_s)
        if (height is None or not 0 <= climb <= safety.max_altitude_m - height
                or not safety.min_altitude_m <= altitude <= safety.max_altitude_m or final != 0):
            return "Check RTL altitude, minimum climb and automatic landing parameters"
        if (not 0 < speed <= safety.max_horizontal_speed_mps or not 0 < up <= safety.max_vertical_speed_mps
                or not 0 < down <= safety.max_vertical_speed_mps):
            return "Check RTL and waypoint speed limits"
        return None

    @property
    def launch_health_blocker(self) -> str | None:
        """Use reported health for launch. Ordinary status text is diagnostic history."""
        if self.arming_checks_disabled:
            for name, value in self.arming_parameters.items():
                if value != ALL_CHECKS[name]:
                    return (f"Pixhawk {name}={value}. Restore all checks ({name}={ALL_CHECKS[name]}) "
                            "in Mission Planner while disarmed, then verify ground health.")
            return "Pixhawk reported arming checks disabled. Restore all checks in Mission Planner and verify on the ground."
        if self.launch_interlock:
            return self.launch_interlock
        if self.heartbeat and not self.heartbeat.armed and self.prearm_healthy is False:
            return self.prearm_warning or "Pixhawk pre-arm checks have not passed. Check Events & Diagnostics."
        return None

    @property
    def heartbeat_age_s(self) -> float | None:
        """Seconds elapsed since the last autopilot HEARTBEAT, or None if never seen."""
        if self.heartbeat is None:
            return None
        return max(0.0, self.captured_mono - self.heartbeat.timestamp_mono)

    def position_pair_fresh(self, timeout_s: float) -> bool:
        """Both coordinates used to estimate the local origin must be current."""
        pos = self.position
        return bool(pos and all(
            ts is not None and 0 <= self.captured_mono - ts <= timeout_s
            for ts in (pos.global_timestamp_mono, pos.local_timestamp_mono)
        ))

    def control_altitude(self, timeout_s: float) -> tuple[float | None, float | None]:
        """Return height and age from the same stream. Never substitute MSL altitude."""
        pos = self.position
        if pos is None:
            return None, None
        if pos.relative_alt_m is not None:
            value, ts = pos.relative_alt_m, pos.global_timestamp_mono
        elif pos.down_m is not None:
            value, ts = -pos.down_m, pos.local_timestamp_mono
        else:
            return None, None
        if ts is None or not math.isfinite(value):
            return None, None
        age = self.captured_mono - ts
        return (value if 0 <= age <= timeout_s else None), age

    def stream_age_s(self, msg_type: str) -> float | None:
        """Seconds since ``msg_type`` was last received, or None if never seen."""
        ts = self.stream_last_rx_mono.get(msg_type)
        if ts is None:
            return None
        return max(0.0, self.captured_mono - ts)

    def stream_ages_s(self, msg_types: Sequence[str] | None = None) -> dict[str, float | None]:
        """Return per-message age map for ``msg_types`` (or all observed stream types)."""
        keys = msg_types if msg_types is not None else sorted(self.stream_last_rx_mono.keys())
        return {
            name: (None if name not in self.stream_last_rx_mono else round(max(0.0, self.captured_mono - self.stream_last_rx_mono[name]), 2))
            for name in keys
        }


def _decode_statustext(raw_text: Any) -> str:
    if isinstance(raw_text, bytes):
        return raw_text.decode("utf-8", errors="replace").rstrip("\x00").strip()
    return str(raw_text).rstrip("\x00").strip()


class TelemetryStore:
    """Thread-safe container that decodes and retains latest MAVLink telemetry."""

    def __init__(
        self,
        clock: DroneClock | None = None,
        target_system: int | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._clock = clock if clock is not None else get_drone_clock()
        self._target_system = target_system
        self._heartbeat: HeartbeatState | None = None
        self._gps: GpsState | None = None
        self._gps1: GpsState | None = None
        self._gps2: GpsState | None = None
        self._position: PositionState | None = None
        self._attitude: AttitudeState | None = None
        self._battery: BatteryState | None = None
        self._ekf: EkfState | None = None
        self._autopilot_version: AutopilotVersionState | None = None
        self._rc: RcChannelsState | None = None
        self._vfr_hud: VfrHudState | None = None
        self._statustexts: deque[str] = deque(maxlen=20)
        self._counts: Counter[str] = Counter()
        self._last_rx_mono: dict[str, float] = {}
        self._armed_home_gps = None
        self._rtl_parameters = {}
        self._home_gps = None
        self._landed_state: int | None = None
        self._prearm_healthy: bool | None = None
        self._rc_healthy: bool | None = None
        self._prearm_warning: tuple[float, str] | None = None
        self._launch_faults: dict[str, tuple[float, str]] = {}
        self._arming_checks_disabled = False
        self._arming_parameters: dict[str, int] = {}
        self._arming_readback_mono: float | None = None
        self._command_acks: dict[int, tuple[float, int]] = {}

    def set_target_system(self, target_system: int) -> None:
        """Restrict HEARTBEAT updates to a specific autopilot system ID."""
        with self._lock:
            self._target_system = target_system

    def handle_message(self, msg: Any) -> None:
        """Decode one PyMAVLink message and update stored state."""
        if msg is None:
            return
        msg_type = msg.get_type()
        if msg_type == "BAD_DATA":
            return

        now_mono = time.monotonic()

        if msg_type == "HEARTBEAT":
            self._handle_heartbeat(msg, now_mono)
            return

        with self._lock:
            if self._target_system is not None and msg.get_srcSystem() != self._target_system:
                return
            # This aircraft uses the Pixhawk's first battery monitor. Other
            # packs must not replace its voltage or refresh its sample age.
            if msg_type == "BATTERY_STATUS" and getattr(msg, "id", 0) != 0:
                return
            if msg_type in {"HOME_POSITION", "EXTENDED_SYS_STATE", "COMMAND_ACK", "SYS_STATUS", "BATTERY_STATUS", "RC_CHANNELS", "PARAM_VALUE"}:
                hb = self._heartbeat
                if hb is None and msg_type in {"HOME_POSITION", "EXTENDED_SYS_STATE", "COMMAND_ACK", "PARAM_VALUE"}:
                    return
                if hb and (msg.get_srcSystem(), msg.get_srcComponent()) != (hb.system_id, hb.component_id):
                    return
            self._counts[msg_type] += 1
            self._last_rx_mono[msg_type] = now_mono
            if msg_type == "HOME_POSITION":
                self._home_gps = None
                lat, lon, alt = float(msg.latitude), float(msg.longitude), float(msg.altitude)
                if (hb.armed and -900000000 <= lat <= 900000000 and -1800000000 <= lon <= 1800000000
                        and (lat or lon) and -1000000 <= alt <= 10000000):
                    self._home_gps = (lat / 1e7, lon / 1e7, alt / 1000)
                    if self._armed_home_gps is None:
                        self._armed_home_gps = self._home_gps
            elif msg_type == "EXTENDED_SYS_STATE":
                self._landed_state = int(msg.landed_state)
            elif msg_type == "PARAM_VALUE":
                name = _decode_statustext(msg.param_id)
                if name in RTL_PARAMETERS:
                    self._rtl_parameters[name] = float(msg.param_value)
                if name in ALL_CHECKS:
                    value = float(msg.param_value)
                    if not value.is_integer() or not 0 <= value <= 0xFFFFFFFF:
                        return
                    self._arming_parameters[name] = int(value)
                    if value != ALL_CHECKS[name]:
                        self._arming_checks_disabled = True
                        self._arming_readback_mono = None
                    elif self._on_ground_disarmed(now_mono) and self._arming_parameters == {name: int(value)}:
                        self._arming_readback_mono = now_mono
            elif msg_type == "COMMAND_ACK":
                self._command_acks[int(msg.command)] = (now_mono, int(msg.result))

        if msg_type == "GPS_RAW_INT":
            self._handle_gps_raw_int(msg, now_mono)
        elif msg_type == "GPS2_RAW":
            self._handle_gps2_raw(msg, now_mono)
        elif msg_type == "GLOBAL_POSITION_INT":
            self._handle_global_position_int(msg, now_mono)
        elif msg_type == "LOCAL_POSITION_NED":
            self._handle_local_position_ned(msg, now_mono)
        elif msg_type == "ATTITUDE":
            self._handle_attitude(msg, now_mono)
        elif msg_type == "SYS_STATUS":
            self._handle_sys_status(msg, now_mono)
        elif msg_type == "BATTERY_STATUS":
            self._handle_battery_status(msg, now_mono)
        elif msg_type == "VFR_HUD":
            self._handle_vfr_hud(msg, now_mono)
        elif msg_type == "EKF_STATUS_REPORT":
            self._handle_ekf_status_report(msg, now_mono)
        elif msg_type == "SYSTEM_TIME":
            self._handle_system_time(msg)
        elif msg_type == "AUTOPILOT_VERSION":
            self._handle_autopilot_version(msg, now_mono)
        elif msg_type == "RC_CHANNELS":
            self._handle_rc_channels(msg, now_mono)
        elif msg_type == "STATUSTEXT":
            self._handle_statustext(msg)

    def _on_ground_disarmed(self, now: float) -> bool:
        return bool(self._heartbeat and not self._heartbeat.armed
                    and 0 <= now - self._heartbeat.timestamp_mono <= 2.0
                    and self._landed_state == MAV_LANDED_STATE_ON_GROUND
                    and 0 <= now - self._last_rx_mono.get("EXTENDED_SYS_STATE", -math.inf) <= 1.5)

    def _handle_heartbeat(self, msg: Any, now_mono: float) -> None:
        mav_type = int(getattr(msg, "type", MAV_TYPE_GCS))
        autopilot = int(getattr(msg, "autopilot", MAV_AUTOPILOT_INVALID))
        if mav_type == MAV_TYPE_GCS or autopilot == MAV_AUTOPILOT_INVALID:
            return

        src_sys = int(msg.get_srcSystem()) if hasattr(msg, "get_srcSystem") else None
        src_comp = int(msg.get_srcComponent()) if hasattr(msg, "get_srcComponent") else None
        with self._lock:
            if self._target_system is not None and src_sys is not None and src_sys != self._target_system:
                return
            custom_mode = int(msg.custom_mode)
            base_mode = int(msg.base_mode)
            sys_status = int(msg.system_status)
            state = HeartbeatState(
                mode=COPTER_MODE_NAMES.get(custom_mode, f"UNKNOWN({custom_mode})"),
                custom_mode=custom_mode,
                base_mode=base_mode,
                armed=bool(base_mode & MAV_MODE_FLAG_SAFETY_ARMED),
                system_status=sys_status,
                system_status_name=MAV_STATE_NAMES.get(sys_status, f"STATE_{sys_status}"),
                mav_type=mav_type,
                autopilot=autopilot,
                timestamp_mono=now_mono,
                system_id=src_sys,
                component_id=src_comp,
            )
            if not state.armed or not self._heartbeat or not self._heartbeat.armed:
                self._home_gps = self._armed_home_gps = None
                if state.armed:
                    self._rtl_parameters.clear()
            self._heartbeat = state
            if state.armed:
                self._arming_readback_mono = None
                self._prearm_warning = None
            self._counts["HEARTBEAT"] += 1
            self._last_rx_mono["HEARTBEAT"] = now_mono

    def _parse_gps_raw(self, msg: Any, now_mono: float, source: str) -> GpsState:
        fix_type = int(msg.fix_type)
        sats_raw = int(msg.satellites_visible)
        eph_raw = int(msg.eph)
        epv_raw = int(msg.epv)
        has_fix = fix_type >= 2
        return GpsState(
            fix_type=fix_type,
            fix_type_name=GPS_FIX_TYPE_NAMES.get(fix_type, f"FIX_{fix_type}"),
            satellites_visible=None if sats_raw == 255 else sats_raw,
            hdop=None if eph_raw == 65535 else eph_raw / 100.0,
            vdop=None if epv_raw == 65535 else epv_raw / 100.0,
            lat_deg=msg.lat / 1e7 if has_fix else None,
            lon_deg=msg.lon / 1e7 if has_fix else None,
            alt_amsl_m=msg.alt / 1000.0 if has_fix else None,
            timestamp_mono=now_mono,
            source=source,
        )

    def _select_best_gps_locked(self, now_mono: float) -> GpsState | None:
        g1 = self._gps1
        g2 = self._gps2
        if g1 is None:
            return g2
        if g2 is None:
            return g1

        f1 = (now_mono - g1.timestamp_mono) <= GPS_SOURCE_FRESH_S
        f2 = (now_mono - g2.timestamp_mono) <= GPS_SOURCE_FRESH_S
        if f1 != f2:
            return g1 if f1 else g2
        if not f1 and not f2:
            return g1 if g1.timestamp_mono >= g2.timestamp_mono else g2

        if g1.fix_type != g2.fix_type:
            return g1 if g1.fix_type > g2.fix_type else g2
        if g1.fix_type < 2 and (g2.satellites_visible or -1) > (g1.satellites_visible or -1):
            return g2
        return g1

    def _handle_gps_raw_int(self, msg: Any, now_mono: float) -> None:
        gps1 = self._parse_gps_raw(msg, now_mono, "GPS1")
        with self._lock:
            self._gps1 = gps1
            self._gps = self._select_best_gps_locked(now_mono)

    def _handle_gps2_raw(self, msg: Any, now_mono: float) -> None:
        gps2 = self._parse_gps_raw(msg, now_mono, "GPS2")
        with self._lock:
            self._gps2 = gps2
            self._gps = self._select_best_gps_locked(now_mono)

    def _handle_global_position_int(self, msg: Any, now_mono: float) -> None:
        boot_ms = int(msg.time_boot_ms)
        self._clock.update_pixhawk_boot_ms(boot_ms)
        hdg_raw = int(msg.hdg)
        with self._lock:
            prev = self._position or PositionState()
            self._position = PositionState(
                lat_deg=msg.lat / 1e7,
                lon_deg=msg.lon / 1e7,
                alt_amsl_m=msg.alt / 1000.0,
                relative_alt_m=msg.relative_alt / 1000.0,
                global_vx_mps=msg.vx / 100.0,
                global_vy_mps=msg.vy / 100.0,
                global_vz_mps=msg.vz / 100.0,
                heading_deg=None if hdg_raw == 65535 else hdg_raw / 100.0,
                global_time_boot_ms=boot_ms,
                global_timestamp_mono=now_mono,
                north_m=prev.north_m,
                east_m=prev.east_m,
                down_m=prev.down_m,
                vn_mps=prev.vn_mps,
                ve_mps=prev.ve_mps,
                vd_mps=prev.vd_mps,
                local_time_boot_ms=prev.local_time_boot_ms,
                local_timestamp_mono=prev.local_timestamp_mono,
            )

    def _handle_local_position_ned(self, msg: Any, now_mono: float) -> None:
        boot_ms = int(msg.time_boot_ms)
        self._clock.update_pixhawk_boot_ms(boot_ms)
        with self._lock:
            prev = self._position or PositionState()
            self._position = PositionState(
                lat_deg=prev.lat_deg,
                lon_deg=prev.lon_deg,
                alt_amsl_m=prev.alt_amsl_m,
                relative_alt_m=prev.relative_alt_m,
                global_vx_mps=prev.global_vx_mps,
                global_vy_mps=prev.global_vy_mps,
                global_vz_mps=prev.global_vz_mps,
                heading_deg=prev.heading_deg,
                global_time_boot_ms=prev.global_time_boot_ms,
                global_timestamp_mono=prev.global_timestamp_mono,
                north_m=float(msg.x),
                east_m=float(msg.y),
                down_m=float(msg.z),
                vn_mps=float(msg.vx),
                ve_mps=float(msg.vy),
                vd_mps=float(msg.vz),
                local_time_boot_ms=boot_ms,
                local_timestamp_mono=now_mono,
            )

    def _handle_attitude(self, msg: Any, now_mono: float) -> None:
        boot_ms = int(msg.time_boot_ms)
        self._clock.update_pixhawk_boot_ms(boot_ms)
        roll_rad = float(msg.roll)
        pitch_rad = float(msg.pitch)
        yaw_rad = float(msg.yaw)
        att = AttitudeState(
            roll_rad=roll_rad,
            pitch_rad=pitch_rad,
            yaw_rad=yaw_rad,
            roll_deg=math.degrees(roll_rad),
            pitch_deg=math.degrees(pitch_rad),
            yaw_deg=math.degrees(yaw_rad),
            rollspeed_rad_s=float(msg.rollspeed),
            pitchspeed_rad_s=float(msg.pitchspeed),
            yawspeed_rad_s=float(msg.yawspeed),
            time_boot_ms=boot_ms,
            timestamp_mono=now_mono,
        )
        with self._lock:
            self._attitude = att

    def _handle_sys_status(self, msg: Any, now_mono: float) -> None:
        volt_mv = int(msg.voltage_battery)
        curr_ca = int(msg.current_battery)
        rem_pct = int(msg.battery_remaining)
        volt_v = None if (volt_mv == 65535 or volt_mv <= 0) else volt_mv / 1000.0
        curr_a = None if curr_ca < 0 else curr_ca / 100.0
        rem = None if rem_pct < 0 else rem_pct
        present = int(getattr(msg, "onboard_control_sensors_present", 0))
        health = int(getattr(msg, "onboard_control_sensors_health", 0))
        with self._lock:
            self._prearm_healthy = bool(health & MAV_SYS_STATUS_PREARM_CHECK) if present & MAV_SYS_STATUS_PREARM_CHECK else None
            self._rc_healthy = bool(health & MAV_SYS_STATUS_SENSOR_RC_RECEIVER) if present & MAV_SYS_STATUS_SENSOR_RC_RECEIVER else None
            if self._prearm_healthy is True:
                # An armed SYS_STATUS always reports healthy. Only a later,
                # disarmed health report can confirm a corrected setting.
                if (self._arming_checks_disabled and self._arming_readback_mono is not None
                        and 0 < now_mono - self._arming_readback_mono <= 5.0
                        and self._on_ground_disarmed(now_mono)):
                    self._arming_checks_disabled = False
                    LOGGER.info("Pixhawk arming checks verified on ground after parameter readback.")
                self._prearm_warning = None
                self._launch_faults.pop("switch", None)
            if self._rc_healthy is True:
                self._launch_faults.pop("rc", None)
            self._update_battery_locked(now_mono, volt_v, curr_a, rem, sys_status=msg)

    def _handle_battery_status(self, msg: Any, now_mono: float) -> None:
        raw_cells = getattr(msg, "voltages", ()) or ()
        valid_mv = [int(v) for v in raw_cells if 0 < int(v) < 65535]
        volt_v = round(sum(valid_mv) / 1000.0, 3) if valid_mv else None
        curr_ca = int(getattr(msg, "current_battery", -1))
        rem_pct = int(getattr(msg, "battery_remaining", -1))
        curr_a = None if curr_ca < 0 else curr_ca / 100.0
        rem = None if rem_pct < 0 else rem_pct
        with self._lock:
            self._update_battery_locked(now_mono, volt_v, curr_a, rem)

    def _update_battery_locked(
        self, now: float, voltage: float | None, current: float | None, remaining: int | None,
        *, sys_status: Any = None,
    ) -> None:
        prev = self._battery
        recent = prev if prev and now - prev.timestamp_mono < 5.0 else None
        source = "SYS_STATUS" if sys_status is not None else "BATTERY_STATUS"
        self._battery = BatteryState(
            voltage_v=voltage if voltage is not None or not recent else recent.voltage_v,
            current_a=current if current is not None or not recent else recent.current_a,
            remaining_pct=remaining if remaining is not None or not recent else recent.remaining_pct,
            load_pct=float(sys_status.load) / 10.0 if sys_status is not None else (prev.load_pct if prev else 0.0),
            drop_rate_comm_pct=(float(sys_status.drop_rate_comm) / 100.0 if sys_status is not None
                                else prev.drop_rate_comm_pct if prev else 0.0),
            errors_comm=int(sys_status.errors_comm) if sys_status is not None else (prev.errors_comm if prev else 0),
            timestamp_mono=now if voltage is not None or not prev else prev.timestamp_mono,
            voltage_source=source if voltage is not None else (recent.voltage_source if recent else None),
            sys_voltage_v=voltage if sys_status is not None else (prev.sys_voltage_v if prev else None),
            pack_voltage_v=voltage if sys_status is None else (prev.pack_voltage_v if prev else None),
        )

    def _handle_vfr_hud(self, msg: Any, now_mono: float) -> None:
        hud = VfrHudState(
            airspeed_mps=float(getattr(msg, "airspeed", 0.0)),
            groundspeed_mps=float(getattr(msg, "groundspeed", 0.0)),
            heading_deg=int(getattr(msg, "heading", 0)),
            throttle_pct=int(getattr(msg, "throttle", 0)),
            alt_m=float(getattr(msg, "alt", 0.0)),
            climb_mps=float(getattr(msg, "climb", 0.0)),
            timestamp_mono=now_mono,
        )
        with self._lock:
            self._vfr_hud = hud

    def _handle_ekf_status_report(self, msg: Any, now_mono: float) -> None:
        flags = int(msg.flags)
        ekf = EkfState(
            flags=flags,
            attitude_ok=bool(flags & 1),
            velocity_horiz_ok=bool(flags & 2),
            velocity_vert_ok=bool(flags & 4),
            pos_horiz_rel_ok=bool(flags & 8),
            pos_horiz_abs_ok=bool(flags & 16),
            pos_vert_abs_ok=bool(flags & 32),
            const_pos_mode=bool(flags & 128),
            pred_pos_horiz_abs_ok=bool(flags & 512),
            uninitialized=bool(flags & 1024),
            velocity_variance=float(msg.velocity_variance),
            pos_horiz_variance=float(msg.pos_horiz_variance),
            pos_vert_variance=float(msg.pos_vert_variance),
            compass_variance=float(msg.compass_variance),
            terrain_alt_variance=float(msg.terrain_alt_variance),
            airspeed_variance=float(getattr(msg, "airspeed_variance", 0.0)),
            timestamp_mono=now_mono,
        )
        with self._lock:
            self._ekf = ekf

    def _handle_system_time(self, msg: Any) -> None:
        self._clock.update_pixhawk_boot_ms(int(msg.time_boot_ms))
        self._clock.update_gps_unix_usec(int(msg.time_unix_usec))

    def _handle_autopilot_version(self, msg: Any, now_mono: float) -> None:
        ver = int(msg.flight_sw_version)
        major = (ver >> 24) & 0xFF
        minor = (ver >> 16) & 0xFF
        patch = (ver >> 8) & 0xFF
        vtype_id = ver & 0xFF
        vtype = FIRMWARE_VERSION_TYPES.get(vtype_id, f"type_{vtype_id}")
        info = AutopilotVersionState(
            major=major,
            minor=minor,
            patch=patch,
            version_type=vtype,
            capabilities=int(msg.capabilities),
            timestamp_mono=now_mono,
        )
        with self._lock:
            self._autopilot_version = info

    def _handle_rc_channels(self, msg: Any, now_mono: float) -> None:
        raw_vals = tuple(int(getattr(msg, f"chan{i}_raw", 0)) for i in range(1, 9))
        rssi_raw = int(getattr(msg, "rssi", 255))
        rc = RcChannelsState(
            chancount=int(getattr(msg, "chancount", 0)),
            channels_raw=raw_vals,
            rssi=None if rssi_raw == 255 else rssi_raw,
            timestamp_mono=now_mono,
        )
        with self._lock:
            self._rc = rc

    def _handle_statustext(self, msg: Any) -> None:
        text = _decode_statustext(getattr(msg, "text", ""))
        severity = int(getattr(msg, "severity", 6))
        if not text:
            return
        with self._lock:
            self._statustexts.append(text)
            hb = self._heartbeat
            if hb and (msg.get_srcSystem(), msg.get_srcComponent()) == (hb.system_id, hb.component_id):
                message = text.strip().lower()
                if message.removeprefix("warning:").strip() == "arming checks disabled":
                    self._arming_checks_disabled = True
                    self._arming_readback_mono = None
                if message.startswith(("prearm:", "arm:", "arming checks")) and not hb.armed:
                    self._prearm_warning = (time.monotonic(), text)
                # Keep explicit RC/switch faults independent of old Arm messages.
                fault = message.removeprefix("prearm:").removeprefix("arm:").strip()
                if fault.startswith(("radio failsafe", "rc failsafe")):
                    if fault.endswith(("cleared", "resolved", "off")):
                        self._launch_faults.pop("rc", None)
                    else:
                        self._launch_faults["rc"] = (time.monotonic(), text)
                elif fault.startswith(("check safety switch", "hardware safety switch")):
                    self._launch_faults["switch"] = (time.monotonic(), text)
        if severity <= 4:
            LOGGER.warning("Pixhawk STATUSTEXT (sev=%d): %s", severity, text)
        else:
            LOGGER.info("Pixhawk STATUSTEXT (sev=%d): %s", severity, text)

    def get_snapshot(self) -> TelemetrySnapshot:
        """Return an immutable snapshot of all current telemetry values."""
        now_mono = time.monotonic()
        with self._lock:
            gps = self._select_best_gps_locked(now_mono)
            self._gps = gps
            return TelemetrySnapshot(
                captured_mono=now_mono,
                heartbeat=self._heartbeat,
                gps=gps,
                position=self._position,
                attitude=self._attitude,
                battery=self._battery,
                ekf=self._ekf,
                autopilot_version=self._autopilot_version,
                last_statustext=self._statustexts[-1] if self._statustexts else None,
                message_counts=dict(self._counts),
                rc=self._rc,
                vfr_hud=self._vfr_hud,
                stream_last_rx_mono=dict(self._last_rx_mono),
                home_gps=self._home_gps,
                armed_home_gps=self._armed_home_gps,
                rtl_parameters=dict(self._rtl_parameters),
                landed_state=self._landed_state,
                prearm_healthy=self._prearm_healthy,
                rc_healthy=self._rc_healthy,
                arming_checks_disabled=self._arming_checks_disabled,
                arming_parameters=dict(self._arming_parameters),
                prearm_warning=(self._prearm_warning[1] if self._prearm_warning
                                and now_mono - self._prearm_warning[0] <= 10.0 else None),
                launch_interlock=next((msg for ts, msg in self._launch_faults.values()
                                       if now_mono - ts <= 10.0), None),
                command_acks=dict(self._command_acks),
            )

    def get_mode(self) -> str | None:
        """Return latest ArduCopter flight mode name (e.g. 'GUIDED'), or None."""
        with self._lock:
            return None if self._heartbeat is None else self._heartbeat.mode

    def is_armed(self) -> bool | None:
        """Return latest armed state from Pixhawk HEARTBEAT, or None if unseen."""
        with self._lock:
            return None if self._heartbeat is None else self._heartbeat.armed

    def get_gps(self) -> GpsState | None:
        """Return latest GPS fix, satellites, and HDOP snapshot."""
        now_mono = time.monotonic()
        with self._lock:
            self._gps = self._select_best_gps_locked(now_mono)
            return self._gps

    def get_position(self) -> PositionState | None:
        """Return latest global/local NED position snapshot."""
        with self._lock:
            return self._position

    def get_attitude(self) -> AttitudeState | None:
        """Return latest roll/pitch/yaw attitude snapshot."""
        with self._lock:
            return self._attitude

    def get_battery(self) -> BatteryState | None:
        """Return latest battery voltage, current, and remaining % snapshot."""
        with self._lock:
            return self._battery

    def get_ekf(self) -> EkfState | None:
        """Return latest EKF status report snapshot."""
        with self._lock:
            return self._ekf

    def get_rc(self) -> RcChannelsState | None:
        """Return latest RC_CHANNELS PWM snapshot."""
        with self._lock:
            return self._rc

    def get_vfr_hud(self) -> VfrHudState | None:
        """Return latest VFR_HUD snapshot."""
        with self._lock:
            return self._vfr_hud

    def heartbeat_age_s(self) -> float | None:
        """Return seconds since last autopilot heartbeat, or None if unseen."""
        with self._lock:
            if self._heartbeat is None:
                return None
            return max(0.0, time.monotonic() - self._heartbeat.timestamp_mono)

    def recent_statustexts(self) -> list[str]:
        """Return a copy of recent Pixhawk STATUSTEXT messages."""
        with self._lock:
            return list(self._statustexts)


class TelemetryService:
    """Runs background MAVLink receive and 1 Hz GCS heartbeat threads."""

    def __init__(
        self,
        connection: PixhawkConnection,
        config: MavlinkConfig,
        store: TelemetryStore | None = None,
        enable_gcs_heartbeat: bool = True,
    ) -> None:
        self._connection = connection
        self._config = config
        self.store = store if store is not None else TelemetryStore()
        self._enable_gcs_heartbeat = enable_gcs_heartbeat
        self._stop_event = threading.Event()
        self._rx_thread: threading.Thread | None = None
        self._hb_thread: threading.Thread | None = None
        self._last_hb_seen_mono: float | None = None
        self._last_hb_sys_id: int | None = None
        self._initial_streams_requested: bool = False
        self._last_stream_req_mono: dict[str, float] = {}
        self._next_arming_read = 0.0

    @property
    def is_running(self) -> bool:
        """Return True while background telemetry threads are active."""
        return (
            self._rx_thread is not None
            and self._rx_thread.is_alive()
            and not self._stop_event.is_set()
        )

    def start(self) -> None:
        """Start background receiver and GCS heartbeat threads."""
        if self._rx_thread is not None and self._rx_thread.is_alive():
            LOGGER.debug("TelemetryService already running.")
            return

        endpoint = self._connection.endpoint
        if endpoint is not None:
            self.store.set_target_system(endpoint.system_id)

        self._stop_event.clear()
        self._rx_thread = threading.Thread(
            target=self._receive_loop,
            name="mavlink-rx",
            daemon=True,
        )
        self._rx_thread.start()
        if self._enable_gcs_heartbeat:
            self._hb_thread = threading.Thread(
                target=self._gcs_heartbeat_loop,
                name="mavlink-gcs-hb",
                daemon=True,
            )
            self._hb_thread.start()
            LOGGER.info("TelemetryService started (GCS heartbeat=%.1f Hz).", self._config.gcs_heartbeat_hz)
        else:
            self._hb_thread = None
            LOGGER.info("TelemetryService started (RX-only; GCS heartbeat disabled).")

    def stop(self, join_timeout_s: float = 2.0) -> None:
        """Signal background threads to stop and wait cleanly for exit."""
        self._stop_event.set()
        for thread in (self._hb_thread, self._rx_thread):
            if thread is not None and thread.is_alive():
                thread.join(timeout=join_timeout_s)
        self._hb_thread = None
        self._rx_thread = None
        LOGGER.info("TelemetryService stopped.")

    def _receive_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                msg = self._connection.receive_message(timeout_s=self._config.read_timeout_s)
                if msg is not None:
                    self.store.handle_message(msg)
            except Exception:
                LOGGER.exception("Unexpected error in MAVLink receive loop.")
                self._stop_event.wait(0.2)

    def check_and_request_streams(self, now_mono: float | None = None) -> list[str]:
        """Request/re-request MAV_CMD_SET_MESSAGE_INTERVAL (511) on connect, reconnect, or silent stream.

        Returns list of stream names requested during this pass.
        """
        if not self._connection.is_connected:
            return []

        snap = self.store.get_snapshot()
        hb = snap.heartbeat
        if hb is None:
            return []

        now = time.monotonic() if now_mono is None else float(now_mono)
        hb_age = max(0.0, now - hb.timestamp_mono)
        if hb_age > self._config.heartbeat_timeout_s:
            # Wait until fresh heartbeat resumes before treating it as reconnect.
            return []

        streams_to_watch: dict[str, float] = {}
        for name, rate in self._config.telemetry_rates_hz.items():
            key = str(name).strip().upper()
            if key != "HEARTBEAT" and float(rate) > 0.0:
                streams_to_watch[key] = float(rate)
        for req_name in REQUIRED_TELEMETRY_STREAMS:
            if req_name not in streams_to_watch:
                streams_to_watch[req_name] = 2.0

        reconnected = False
        if not self._initial_streams_requested:
            reconnected = True
        elif self._last_hb_seen_mono is not None and (hb.timestamp_mono - self._last_hb_seen_mono) > self._config.heartbeat_timeout_s:
            reconnected = True
        elif self._last_hb_sys_id is not None and hb.system_id is not None and hb.system_id != self._last_hb_sys_id:
            reconnected = True

        self._last_hb_seen_mono = hb.timestamp_mono
        if hb.system_id is not None:
            self._last_hb_sys_id = hb.system_id
            if (
                self._connection.endpoint is None
                or self._connection.endpoint.system_id != hb.system_id
            ):
                self._connection.update_endpoint_from_heartbeat(
                    system_id=hb.system_id,
                    component_id=hb.component_id or 1,
                    mav_type=hb.mav_type,
                    autopilot=hb.autopilot,
                )
                self.store.set_target_system(hb.system_id)

        requested: list[str] = []
        if reconnected:
            reason = "initial connect" if not self._initial_streams_requested else "Pixhawk reconnect"
            self._initial_streams_requested = True
            LOGGER.info("Requesting all %d required telemetry streams via MAV_CMD_SET_MESSAGE_INTERVAL (%s).", len(streams_to_watch), reason)
            for idx, (msg_name, rate_hz) in enumerate(streams_to_watch.items()):
                try:
                    self._connection.send_single_message_interval_nonblocking(msg_name, rate_hz)
                    self._last_stream_req_mono[msg_name] = now
                    requested.append(msg_name)
                    if idx < len(streams_to_watch) - 1:
                        time.sleep(0.01)
                except Exception:
                    LOGGER.debug("Failed sending initial/reconnect interval request for %s.", msg_name)
            return requested

        # Per-stream silence detection while connected
        for msg_name, rate_hz in streams_to_watch.items():
            last_req = self._last_stream_req_mono.get(msg_name, 0.0)
            if (now - last_req) < 5.0:
                continue
            last_rx = snap.stream_last_rx_mono.get(msg_name)
            silence_limit = max(4.0, 4.0 / max(0.25, rate_hz))
            if last_rx is None or (now - last_rx) > silence_limit:
                try:
                    self._connection.send_single_message_interval_nonblocking(msg_name, rate_hz)
                    self._last_stream_req_mono[msg_name] = now
                    requested.append(msg_name)
                    LOGGER.info(
                        "Re-requested silent stream %s (%.1f Hz; last_rx=%s).",
                        msg_name,
                        rate_hz,
                        "never" if last_rx is None else f"{now - last_rx:.1f}s ago",
                    )
                except Exception:
                    LOGGER.debug("Failed re-requesting silent stream %s.", msg_name)
        return requested

    def _check_arming_configuration(self, now: float) -> None:
        snap = self.store.get_snapshot()
        if (now < self._next_arming_read or not snap.heartbeat or snap.heartbeat.armed
                or snap.heartbeat_age_s is None or snap.heartbeat_age_s > 2.0
                or snap.heartbeat.autopilot != 3):
            return
        self._next_arming_read = now + 5.0
        for name in snap.arming_parameters or ALL_CHECKS:
            try:
                self._connection.request_param_read(name)
            except Exception:
                LOGGER.warning("Could not request Pixhawk parameter %s. Keeping existing checks.", name,
                               exc_info=True)

    def _gcs_heartbeat_loop(self) -> None:
        period_s = 1.0 / self._config.gcs_heartbeat_hz
        while not self._stop_event.is_set():
            started = time.monotonic()
            try:
                self._connection.send_gcs_heartbeat()
                self.check_and_request_streams(now_mono=started)
                self._check_arming_configuration(started)
                hb = self.store.get_snapshot().heartbeat
                if hb and hb.armed and started - getattr(self, "_last_home_request", -math.inf) >= .9:
                    self._last_home_request = started
                    self._connection.request_home_position()
                    if started - getattr(self, "_last_rtl_read", -math.inf) >= 10:
                        self._last_rtl_read = started
                        for name in RTL_PARAMETERS:
                            self._connection.request_param_read(name)
            except Exception:
                LOGGER.exception("Failed sending 1 Hz GCS HEARTBEAT.")
            elapsed = time.monotonic() - started
            wait_s = max(0.05, period_s - elapsed)
            self._stop_event.wait(wait_s)
