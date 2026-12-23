"""MAVLink connection manager for Pixhawk 2.4.8 over UART or SITL.

References:
- ArduPilot Raspberry Pi via MAVLink:
  https://ardupilot.org/dev/docs/raspberry-pi-via-mavlink.html
- ArduPilot Requesting Data (MAV_CMD_SET_MESSAGE_INTERVAL):
  https://ardupilot.org/dev/docs/mavlink-requesting-data.html

Opening the link and requesting telemetry never commands flight. The operator
launch interface has fixed packets and no force, RC override or actuator option.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

# Ensure MAVLink 2 framing is active (required for MAV_CMD_SET_MESSAGE_INTERVAL
# and MAVLink 2 extension fields such as EKF_STATUS_REPORT).
os.environ.setdefault("MAVLINK20", "1")

try:
    from pymavlink import mavutil
except ImportError:  # pragma: no cover - verified in Raspberry Pi venv
    mavutil = None

from core.config_loader import MavlinkConfig

LOGGER = logging.getLogger(__name__)

# Official MAVLink / ArduPilot constants (common.xml & ardupilotmega.xml)
MAV_TYPE_GCS = 6
MAV_AUTOPILOT_INVALID = 8
MAV_STATE_ACTIVE = 4
MAV_FRAME_BODY_OFFSET_NED = 9
MAV_CMD_NAV_LAND = 21
MAV_CMD_NAV_TAKEOFF = 22
MAV_CMD_COMPONENT_ARM_DISARM = 400
WEB_TAKEOFF_M = 5.0
ARDUPILOT_CUSTOM_MODE_GUIDED = 4
MAV_CMD_DO_SET_MODE = 176
MAV_CMD_SET_MESSAGE_INTERVAL = 511
MAV_CMD_REQUEST_MESSAGE = 512
MAV_MODE_FLAG_CUSTOM_MODE_ENABLED = 1
ARDUPILOT_CUSTOM_MODE_RTL = 6
DISARMED_MANUAL_MODES: dict[str, int] = {
    "STABILIZE": 0,
    "ALT_HOLD": 2,
    "LOITER": 5,
}

# Position target type masks (ArduPilot Copter Guided Mode docs):
#   Ignore pos (1+2+4=7) + ignore accel (64+128+256=448) + ignore yaw (1024) = 1479
#   Add ignore yaw_rate (2048) -> 3527
TYPEMASK_VELOCITY_ONLY = 3527
TYPEMASK_VELOCITY_AND_YAW_RATE = 1479

MAV_RESULT_NAMES: dict[int, str] = {
    0: "ACCEPTED",
    1: "TEMPORARILY_REJECTED",
    2: "DENIED",
    3: "UNSUPPORTED",
    4: "FAILED",
    5: "IN_PROGRESS",
    6: "CANCELLED",
}

MESSAGE_NAME_TO_ID: dict[str, int] = {
    "HEARTBEAT": 0,
    "SYS_STATUS": 1,
    "SYSTEM_TIME": 2,
    "GPS_RAW_INT": 24,
    "GPS2_RAW": 124,
    "ATTITUDE": 30,
    "LOCAL_POSITION_NED": 32,
    "GLOBAL_POSITION_INT": 33,
    "RC_CHANNELS": 65,
    "VFR_HUD": 74,
    "BATTERY_STATUS": 147,
    "AUTOPILOT_VERSION": 148,
    "EKF_STATUS_REPORT": 193,
    "EXTENDED_SYS_STATE": 245,
}

REQUIRED_TELEMETRY_STREAMS: tuple[str, ...] = (
    "SYS_STATUS",
    "BATTERY_STATUS",
    "ATTITUDE",
    "GLOBAL_POSITION_INT",
    "LOCAL_POSITION_NED",
    "GPS_RAW_INT",
    "VFR_HUD",
    "RC_CHANNELS",
    "EKF_STATUS_REPORT",
)


def check_serial_port_holders(port: str, proc_root: Path = Path("/proc")) -> list[str]:
    """Return descriptions of any OTHER process currently holding ``port`` open via ``/proc/*/fd``."""
    if not port.startswith("/dev/") or not proc_root.is_dir():
        return []
    try:
        target_resolved = str(Path(port).resolve())
    except OSError:
        target_resolved = port
    target_names = {port, target_resolved}
    my_pid = str(os.getpid())
    holders: list[str] = []
    try:
        proc_entries = list(proc_root.iterdir())
    except OSError:
        return []

    for pid_dir in proc_entries:
        pid = pid_dir.name
        if not pid.isdigit() or pid == my_pid:
            continue
        fd_dir = pid_dir / "fd"
        try:
            fds = list(fd_dir.iterdir())
        except OSError:
            continue
        matched = False
        for fd in fds:
            try:
                link_target = os.readlink(fd)
            except OSError:
                continue
            if link_target in target_names:
                matched = True
                break
        if matched:
            cmdline = ""
            try:
                raw_cmd = (pid_dir / "cmdline").read_bytes()
                cmdline = raw_cmd.replace(b"\x00", b" ").decode("utf-8", errors="replace").strip()
            except OSError:
                cmdline = ""
            if not cmdline:
                try:
                    cmdline = (pid_dir / "comm").read_text(encoding="utf-8", errors="replace").strip()
                except OSError:
                    cmdline = "unknown"
            holders.append(f"pid={pid} cmd={cmdline}")
    return holders


class PixhawkConnectionError(Exception):
    """Raised when opening, waiting for heartbeat, or configuring the MAVLink link fails."""


@dataclass(frozen=True)
class HeartbeatEndpoint:
    """Identity of the autopilot discovered during initial heartbeat handshake."""

    system_id: int
    component_id: int
    mav_type: int
    autopilot: int
    mavlink_version: int


def _default_connection_factory(
    port: str,
    baud: int,
    source_system: int,
    source_component: int,
) -> Any:
    """Create a PyMAVLink connection using the ardupilotmega dialect."""
    if mavutil is None:
        raise PixhawkConnectionError(
            "pymavlink is not installed in this Python environment. "
            "Activate the Pi venv and run: pip install -r requirements.txt"
        )
    return mavutil.mavlink_connection(
        device=port,
        baud=baud,
        source_system=source_system,
        source_component=source_component,
        dialect="ardupilotmega",
        autoreconnect=False,
    )


def resolve_message_id(msg_name: str) -> int:
    """Resolve a MAVLink message name (e.g. 'GLOBAL_POSITION_INT') to its numeric ID."""
    key = msg_name.strip().upper()
    if key in MESSAGE_NAME_TO_ID:
        return MESSAGE_NAME_TO_ID[key]
    if mavutil is not None:
        attr = f"MAVLINK_MSG_ID_{key}"
        msg_id = getattr(mavutil.mavlink, attr, None)
        if isinstance(msg_id, int):
            return msg_id
    raise PixhawkConnectionError(f"Unknown MAVLink message name in config: '{msg_name}'")


class PixhawkConnection:
    """Thread-safe MAVLink link wrapper with a single receiver and serialized writes."""

    def __init__(
        self,
        config: MavlinkConfig,
        connection_factory: Callable[[str, int, int, int], Any] | None = None,
        allow_shared_port: bool = False,
    ) -> None:
        self._config = config
        self._factory = connection_factory or _default_connection_factory
        self._allow_shared_port = bool(allow_shared_port)
        self._master: Any = None
        self._tx_lock = threading.Lock()
        self._endpoint: HeartbeatEndpoint | None = None
        self._last_rx_err_text: str | None = None
        self._last_rx_err_mono: float = 0.0

    @property
    def port(self) -> str:
        """Return configured MAVLink URI or serial device path."""
        return self._config.port

    @property
    def is_connected(self) -> bool:
        """Return True if the underlying MAVLink transport is open."""
        return self._master is not None

    @property
    def endpoint(self) -> HeartbeatEndpoint | None:
        """Return discovered autopilot endpoint metadata, or None before handshake."""
        return self._endpoint

    def connect(self) -> None:
        """Open the serial port or MAVLink URI specified in ``MavlinkConfig``."""
        if self._master is not None:
            LOGGER.debug("MAVLink link already open; skipping reconnect.")
            return

        port = self._config.port
        if port.startswith("/dev/") and not Path(port).exists():
            raise PixhawkConnectionError(
                f"Serial device '{port}' does not exist. "
                "On Raspberry Pi, verify UART is enabled (raspi-config -> Interface Options -> Serial Port) "
                "and Pixhawk TELEM2 is wired to GPIO14/15."
            )
        if port.startswith("/dev/") and not self._allow_shared_port:
            holders = check_serial_port_holders(port)
            if holders:
                raise PixhawkConnectionError(
                    f"Serial device '{port}' is already in use by another process: {'; '.join(holders)}. "
                    "Stop the competing service (e.g. drone-mission.service / mavproxy / serial-getty) before starting."
                )

        LOGGER.info(
            "Opening MAVLink link on '%s' (baud=%d, src_sys=%d, src_comp=%d)",
            port,
            self._config.baud,
            self._config.source_system,
            self._config.source_component,
        )
        try:
            self._master = self._factory(
                port,
                self._config.baud,
                self._config.source_system,
                self._config.source_component,
            )
        except Exception as exc:
            self._master = None
            raise PixhawkConnectionError(
                f"Failed to open MAVLink port '{port}' at {self._config.baud} baud: {exc}"
            ) from exc

    def close(self) -> None:
        """Close the MAVLink transport cleanly."""
        master = self._master
        self._master = None
        self._endpoint = None
        if master is not None:
            try:
                master.close()
                LOGGER.info("MAVLink link closed.")
            except Exception as exc:  # pragma: no cover - defensive cleanup
                LOGGER.warning("Error closing MAVLink link: %s", exc)

    def _require_master(self) -> Any:
        if self._master is None:
            raise PixhawkConnectionError("MAVLink connection is not open. Call connect() first.")
        return self._master

    def receive_message(self, timeout_s: float | None = None) -> Any | None:
        """Read the next MAVLink message or return None on timeout.

        Should be called from a single receiver thread at a time.
        """
        master = self._require_master()
        wait_s = self._config.read_timeout_s if timeout_s is None else max(0.0, timeout_s)
        try:
            msg = master.recv_match(blocking=wait_s > 0, timeout=wait_s)
            self._last_rx_err_text = None
            return msg
        except Exception as exc:
            err_text = str(exc)
            now = time.monotonic()
            if err_text != self._last_rx_err_text or (now - self._last_rx_err_mono) >= 2.0:
                LOGGER.error("MAVLink receive error: %s", err_text)
                self._last_rx_err_text = err_text
                self._last_rx_err_mono = now
            time.sleep(0.05)
            return None

    def wait_for_heartbeat(
        self,
        timeout_s: float | None = None,
        on_other_message: Callable[[Any], None] | None = None,
    ) -> HeartbeatEndpoint:
        """Wait for an autopilot HEARTBEAT, ignoring GCS/non-autopilot heartbeats."""
        master = self._require_master()
        limit_s = self._config.connect_timeout_s if timeout_s is None else timeout_s
        deadline = time.monotonic() + limit_s

        LOGGER.info("Waiting up to %.1fs for Pixhawk autopilot HEARTBEAT...", limit_s)
        while time.monotonic() < deadline:
            remaining = max(0.05, min(0.5, deadline - time.monotonic()))
            msg = self.receive_message(timeout_s=remaining)
            if msg is None:
                continue

            msg_type = msg.get_type()
            if msg_type == "BAD_DATA":
                continue

            if msg_type != "HEARTBEAT":
                if on_other_message is not None:
                    on_other_message(msg)
                continue

            # Skip GCS / invalid autopilot heartbeats (including our own if echoed).
            if getattr(msg, "type", MAV_TYPE_GCS) == MAV_TYPE_GCS:
                continue
            if getattr(msg, "autopilot", MAV_AUTOPILOT_INVALID) == MAV_AUTOPILOT_INVALID:
                continue

            src_sys = int(msg.get_srcSystem())
            src_comp = int(msg.get_srcComponent())
            expected_sys = self._config.expected_target_system
            if expected_sys is not None and src_sys != expected_sys:
                LOGGER.debug(
                    "Ignoring heartbeat from sys=%d (expected_target_system=%d).",
                    src_sys,
                    expected_sys,
                )
                continue

            master.target_system = src_sys
            master.target_component = src_comp
            endpoint = HeartbeatEndpoint(
                system_id=src_sys,
                component_id=src_comp,
                mav_type=int(msg.type),
                autopilot=int(msg.autopilot),
                mavlink_version=int(getattr(msg, "mavlink_version", 0)),
            )
            self._endpoint = endpoint
            if on_other_message is not None:
                on_other_message(msg)

            LOGGER.info(
                "Autopilot HEARTBEAT received: sys=%d, comp=%d, type=%d, autopilot=%d, mavlink_v=%d",
                endpoint.system_id,
                endpoint.component_id,
                endpoint.mav_type,
                endpoint.autopilot,
                endpoint.mavlink_version,
            )
            return endpoint

        raise PixhawkConnectionError(
            f"Timed out after {limit_s:.1f}s waiting for Pixhawk HEARTBEAT on '{self._config.port}' "
            f"(baud={self._config.baud}). Check SERIAL2_PROTOCOL=2, SERIAL2_BAUD, and TX/RX wiring."
        )

    def send_gcs_heartbeat(self) -> None:
        """Send a 1 Hz GCS HEARTBEAT so Pixhawk sees an active companion/GCS link."""
        master = self._require_master()
        with self._tx_lock:
            master.mav.heartbeat_send(
                MAV_TYPE_GCS,
                MAV_AUTOPILOT_INVALID,
                0,
                0,
                MAV_STATE_ACTIVE,
            )

    def request_message_interval(
        self,
        msg_name: str,
        rate_hz: float,
        on_message: Callable[[Any], None] | None = None,
    ) -> int | None:
        """Request a telemetry message rate via MAV_CMD_SET_MESSAGE_INTERVAL (511).

        Returns the MAV_RESULT integer from COMMAND_ACK if received within timeout, else None.
        """
        master = self._require_master()
        target_sys, target_comp = self._target_ids()

        msg_id = resolve_message_id(msg_name)
        interval_us = -1.0 if rate_hz <= 0.0 else float(int(round(1_000_000.0 / rate_hz)))

        for attempt in range(1, self._config.request_interval_retries + 1):
            with self._tx_lock:
                master.mav.command_long_send(
                    target_sys,
                    target_comp,
                    MAV_CMD_SET_MESSAGE_INTERVAL,
                    0,  # confirmation
                    float(msg_id),
                    interval_us,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                )

            deadline = time.monotonic() + self._config.command_ack_timeout_s
            while time.monotonic() < deadline:
                rem = max(0.02, deadline - time.monotonic())
                msg = self.receive_message(timeout_s=min(0.1, rem))
                if msg is None:
                    continue
                if msg.get_type() == "COMMAND_ACK" and int(msg.command) == MAV_CMD_SET_MESSAGE_INTERVAL:
                    result = int(msg.result)
                    result_name = MAV_RESULT_NAMES.get(result, f"UNKNOWN({result})")
                    if result == 0:
                        LOGGER.info("Requested %s (id=%d) at %.1f Hz -> %s", msg_name, msg_id, rate_hz, result_name)
                    else:
                        LOGGER.warning(
                            "Requested %s (id=%d) at %.1f Hz -> %s (may be fixed-rate or unsupported)",
                            msg_name,
                            msg_id,
                            rate_hz,
                            result_name,
                        )
                    return result
                if on_message is not None and msg.get_type() != "BAD_DATA":
                    on_message(msg)

            LOGGER.debug(
                "No COMMAND_ACK for %s (attempt %d/%d).",
                msg_name,
                attempt,
                self._config.request_interval_retries,
            )

        LOGGER.warning("No COMMAND_ACK received for %s (id=%d) at %.1f Hz.", msg_name, msg_id, rate_hz)
        return None

    def request_configured_telemetry_intervals(
        self,
        on_message: Callable[[Any], None] | None = None,
    ) -> dict[str, int | None]:
        """Request all message intervals defined in ``config/settings.json``."""
        results: dict[str, int | None] = {}
        for msg_name, rate_hz in self._config.telemetry_rates_hz.items():
            results[msg_name] = self.request_message_interval(msg_name, rate_hz, on_message=on_message)
        return results

    def update_endpoint_from_heartbeat(
        self,
        system_id: int,
        component_id: int = 1,
        mav_type: int = 2,
        autopilot: int = 3,
        mavlink_version: int = 3,
    ) -> HeartbeatEndpoint:
        """Update target autopilot system/component IDs upon heartbeat discovery or reconnect."""
        endpoint = HeartbeatEndpoint(
            system_id=int(system_id),
            component_id=int(component_id),
            mav_type=int(mav_type),
            autopilot=int(autopilot),
            mavlink_version=int(mavlink_version),
        )
        self._endpoint = endpoint
        if self._master is not None:
            self._master.target_system = endpoint.system_id
            self._master.target_component = endpoint.component_id
        return endpoint

    def send_single_message_interval_nonblocking(self, msg_name: str, rate_hz: float) -> None:
        """Send one MAV_CMD_SET_MESSAGE_INTERVAL (511) packet without reading serial RX."""
        master = self._require_master()
        target_sys, target_comp = self._target_ids()
        msg_id = resolve_message_id(msg_name)
        interval_us = -1.0 if rate_hz <= 0.0 else float(int(round(1_000_000.0 / rate_hz)))
        with self._tx_lock:
            master.mav.command_long_send(
                target_sys,
                target_comp,
                MAV_CMD_SET_MESSAGE_INTERVAL,
                0,
                float(msg_id),
                interval_us,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            )

    def send_configured_telemetry_intervals_nonblocking(
        self,
        pace_s: float = 0.015,
        extra_streams: Sequence[str] = REQUIRED_TELEMETRY_STREAMS,
    ) -> list[str]:
        """Send MAV_CMD_SET_MESSAGE_INTERVAL packets without reading serial RX (thread-safe alongside TelemetryService)."""
        requests: dict[str, float] = {}
        for name, rate in self._config.telemetry_rates_hz.items():
            requests[str(name).strip().upper()] = float(rate)
        for req_name in extra_streams:
            key = str(req_name).strip().upper()
            if key not in requests:
                requests[key] = 2.0

        sent: list[str] = []
        for idx, (msg_name, rate_hz) in enumerate(requests.items()):
            self.send_single_message_interval_nonblocking(msg_name, rate_hz)
            sent.append(msg_name)
            if pace_s > 0.0 and idx < len(requests) - 1:
                time.sleep(pace_s)
        return sent

    def request_home_position(self) -> None:
        """Ask the connected autopilot for HOME_POSITION (242), without changing home."""
        master = self._require_master()
        system, component = self._target_ids()
        with self._tx_lock:
            master.mav.command_long_send(system, component, MAV_CMD_REQUEST_MESSAGE, 0,
                                         242., 0., 0., 0., 0., 0., 0.)

    def request_autopilot_version(self) -> None:
        """Send a read-only MAV_CMD_REQUEST_MESSAGE for AUTOPILOT_VERSION (msg 148)."""
        master = self._require_master()
        target_sys, target_comp = self._target_ids()
        msg_id = MESSAGE_NAME_TO_ID["AUTOPILOT_VERSION"]
        with self._tx_lock:
            master.mav.command_long_send(
                target_sys,
                target_comp,
                MAV_CMD_REQUEST_MESSAGE,
                0,
                float(msg_id),
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            )

    def request_param_read(self, param_name: str) -> None:
        """Send a strictly read-only MAVLink PARAM_REQUEST_READ for `param_name`."""
        master = self._require_master()
        target_sys, target_comp = self._target_ids()
        encoded = param_name.strip().upper().encode("ascii")[:16]
        with self._tx_lock:
            master.mav.param_request_read_send(
                target_sys,
                target_comp,
                encoded,
                -1,
            )

    def _target_ids(self) -> tuple[int, int]:
        master = self._require_master()
        endpoint = self._endpoint
        target_sys = endpoint.system_id if endpoint is not None else int(getattr(master, "target_system", 1) or 1)
        target_comp = (
            endpoint.component_id if endpoint is not None else int(getattr(master, "target_component", 1) or 1)
        )
        return target_sys, target_comp

    def send_velocity_body_offset_ned(
        self,
        vx_fwd_mps: float,
        vy_right_mps: float,
        vz_down_mps: float,
        yaw_rate_rad_s: float = 0.0,
        use_yaw_rate: bool = False,
    ) -> None:
        """Send Guided-mode velocity-only SET_POSITION_TARGET_LOCAL_NED in BODY_OFFSET_NED."""
        master = self._require_master()
        target_sys, target_comp = self._target_ids()
        type_mask = TYPEMASK_VELOCITY_AND_YAW_RATE if use_yaw_rate else TYPEMASK_VELOCITY_ONLY
        yaw_rate = float(yaw_rate_rad_s) if use_yaw_rate else 0.0
        with self._tx_lock:
            master.mav.set_position_target_local_ned_send(
                0,
                target_sys,
                target_comp,
                MAV_FRAME_BODY_OFFSET_NED,
                type_mask,
                0.0,
                0.0,
                0.0,
                float(vx_fwd_mps),
                float(vy_right_mps),
                float(vz_down_mps),
                0.0,
                0.0,
                0.0,
                0.0,
                yaw_rate,
            )

    def send_land_command(self) -> None:
        """Send MAV_CMD_NAV_LAND (21) to safely land the aircraft at its current position."""
        master = self._require_master()
        target_sys, target_comp = self._target_ids()
        with self._tx_lock:
            master.mav.command_long_send(
                target_sys,
                target_comp,
                MAV_CMD_NAV_LAND,
                0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            )

    def send_rtl_command(self) -> None:
        """Send MAV_CMD_DO_SET_MODE (176) requesting ArduCopter RTL mode (custom_mode=6).

        Safety: This method ONLY ever requests RTL (never GUIDED, arming, or takeoff).
        """
        master = self._require_master()
        target_sys, target_comp = self._target_ids()
        with self._tx_lock:
            master.mav.command_long_send(
                target_sys,
                target_comp,
                MAV_CMD_DO_SET_MODE,
                0,
                float(MAV_MODE_FLAG_CUSTOM_MODE_ENABLED),
                float(ARDUPILOT_CUSTOM_MODE_RTL),
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            )

    def send_web_launch_command(self, action: str) -> int:
        """Transmit one operator request. Return the command ID for asynchronous ACK tracking."""
        endpoint = self._endpoint
        if endpoint is None or endpoint.autopilot != 3 or endpoint.mav_type != 2:
            raise PixhawkConnectionError("Expected an identified ArduPilot quadcopter.")
        if action == "mode_guided":
            cmd = MAV_CMD_DO_SET_MODE
            p1, p2, p7 = float(MAV_MODE_FLAG_CUSTOM_MODE_ENABLED), float(ARDUPILOT_CUSTOM_MODE_GUIDED), 0.0
        elif action in {"arm", "disarm"}:
            cmd = MAV_CMD_COMPONENT_ARM_DISARM
            # param2 stays zero so the autopilot can refuse either request.
            p1, p2, p7 = float(action == "arm"), 0.0, 0.0
        elif action == "takeoff_5m":
            cmd = MAV_CMD_NAV_TAKEOFF
            p1, p2, p7 = 0.0, 0.0, WEB_TAKEOFF_M
        else:
            raise ValueError("Unknown web launch command.")
        master = self._require_master()
        with self._tx_lock:
            master.mav.command_long_send(
                endpoint.system_id, endpoint.component_id, cmd, 0, p1, p2, 0.0, 0.0, 0.0, 0.0, p7,
            )
        return cmd

    def send_manual_mode_disarmed(self, mode_name: str) -> None:
        """Send MAV_CMD_DO_SET_MODE (176) for STABILIZE, ALT_HOLD, or LOITER only.

        The manual bench controls cannot select GUIDED.
        """
        key = mode_name.strip().upper()
        if key not in DISARMED_MANUAL_MODES:
            raise ValueError(
                f"Disarmed mode switch only permits {sorted(DISARMED_MANUAL_MODES)}, refused {mode_name!r}."
            )
        custom_mode = DISARMED_MANUAL_MODES[key]
        master = self._require_master()
        target_sys, target_comp = self._target_ids()
        with self._tx_lock:
            master.mav.command_long_send(
                target_sys,
                target_comp,
                MAV_CMD_DO_SET_MODE,
                0,
                float(MAV_MODE_FLAG_CUSTOM_MODE_ENABLED),
                float(custom_mode),
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            )
