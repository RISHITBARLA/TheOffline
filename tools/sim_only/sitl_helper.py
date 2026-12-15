"""SITL-only MAVLink helpers for unattended automated simulation scenarios.

SAFETY NOTICE:
- This module is ONLY for localhost ArduPilot SITL (`tcp:127.0.0.1` or `udp:127.0.0.1`).
- It MUST remain in `tools/sim_only/` and explicitly allow-listed by exact path in
  `tests/test_safety_no_arming.py`. Runtime code (`flight/`, `mission/`, `navigation/`,
  `vision/`, `core/`, `main.py`) NEVER imports or uses arming/takeoff helpers.
"""

from __future__ import annotations

import logging
import time

from flight.pixhawk_connection import PixhawkConnection
from flight.telemetry import COPTER_MODE_NAMES, TelemetryStore

LOGGER = logging.getLogger("tools.sim_only.sitl_helper")

MAV_CMD_DO_SET_MODE = 176
MAV_CMD_COMPONENT_ARM_DISARM = 400
MAV_CMD_NAV_TAKEOFF = 22
MAV_MODE_FLAG_CUSTOM_MODE_ENABLED = 1

_NAME_TO_COPTER_MODE: dict[str, int] = {name: code for code, name in COPTER_MODE_NAMES.items()}


class SitlOnlyError(RuntimeError):
    """Raised when a SITL-only helper is invoked on a non-SITL connection."""


def validate_sitl_port(port: str) -> None:
    """Refuse to execute unless `port` points to localhost ArduPilot SITL."""
    cleaned = port.strip()
    allowed_prefixes = (
        "tcp:127.0.0.1:",
        "udp:127.0.0.1:",
        "udpin:127.0.0.1:",
        "udpout:127.0.0.1:",
    )
    if cleaned in {"tcp:127.0.0.1", "udp:127.0.0.1"} or cleaned.startswith(allowed_prefixes):
        return
    raise SitlOnlyError(
        "REFUSED: tools/sim_only/sitl_helper.py ONLY runs against localhost SITL "
        f"(tcp:127.0.0.1:* or udp:127.0.0.1:*). Refused port='{port}'."
    )


def _require_sitl_conn(conn: PixhawkConnection) -> None:
    validate_sitl_port(conn.port)


def set_sitl_param(conn: PixhawkConnection, name: str, value: float) -> None:
    """Send MAVLink PARAM_SET to localhost SITL only."""
    _require_sitl_conn(conn)
    master = conn._require_master()  # noqa: SLF001 - SITL harness only
    target_sys, target_comp = conn._target_ids()  # noqa: SLF001
    with conn._tx_lock:  # noqa: SLF001
        master.mav.param_set_send(
            target_sys,
            target_comp,
            name.encode("ascii"),
            float(value),
            9,  # MAV_PARAM_TYPE_REAL32
        )


def set_sitl_mode(
    conn: PixhawkConnection,
    store: TelemetryStore,
    mode_name: str = "GUIDED",
    timeout_s: float = 10.0,
) -> None:
    """Switch localhost SITL mode (e.g. GUIDED or LOITER) and wait for HEARTBEAT confirmation."""
    _require_sitl_conn(conn)
    upper = mode_name.strip().upper()
    if upper not in _NAME_TO_COPTER_MODE:
        raise ValueError(f"Unknown ArduCopter mode '{mode_name}'.")
    custom_mode = _NAME_TO_COPTER_MODE[upper]

    master = conn._require_master()  # noqa: SLF001
    target_sys, target_comp = conn._target_ids()  # noqa: SLF001
    deadline = time.monotonic() + timeout_s
    last_send = 0.0
    while time.monotonic() < deadline:
        if store.get_mode() == upper:
            return
        now = time.monotonic()
        if (now - last_send) >= 0.8:
            with conn._tx_lock:  # noqa: SLF001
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
            last_send = now
        time.sleep(0.15)
    raise TimeoutError(f"Timed out waiting for SITL mode '{upper}' (current={store.get_mode()}).")


def sitl_arm(
    conn: PixhawkConnection,
    store: TelemetryStore,
    timeout_s: float = 20.0,
) -> None:
    """Arm localhost SITL only, waiting for HEARTBEAT armed confirmation."""
    _require_sitl_conn(conn)
    master = conn._require_master()  # noqa: SLF001
    target_sys, target_comp = conn._target_ids()  # noqa: SLF001
    deadline = time.monotonic() + timeout_s
    last_send = 0.0
    while time.monotonic() < deadline:
        hb = store.get_snapshot().heartbeat
        if hb is not None and hb.armed:
            return
        now = time.monotonic()
        if (now - last_send) >= 1.5:
            with conn._tx_lock:  # noqa: SLF001
                master.mav.command_long_send(
                    target_sys,
                    target_comp,
                    MAV_CMD_COMPONENT_ARM_DISARM,
                    0,
                    1.0,  # arm
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                )
            last_send = now
        time.sleep(0.2)
    raise TimeoutError("Timed out waiting for SITL vehicle to arm.")


def sitl_takeoff(
    conn: PixhawkConnection,
    store: TelemetryStore,
    target_alt_m: float = 5.0,
    timeout_s: float = 25.0,
) -> None:
    """Send SITL MAV_CMD_NAV_TAKEOFF and wait until vehicle reaches target altitude."""
    _require_sitl_conn(conn)
    if target_alt_m <= 0.5:
        raise ValueError(f"target_alt_m must be > 0.5 m, got {target_alt_m}")
    master = conn._require_master()  # noqa: SLF001
    target_sys, target_comp = conn._target_ids()  # noqa: SLF001

    with conn._tx_lock:  # noqa: SLF001
        master.mav.command_long_send(
            target_sys,
            target_comp,
            MAV_CMD_NAV_TAKEOFF,
            0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            float(target_alt_m),
        )

    deadline = time.monotonic() + timeout_s
    reach_alt = target_alt_m * 0.8
    while time.monotonic() < deadline:
        snap = store.get_snapshot()
        pos = snap.position
        alt = pos.relative_alt_m if pos is not None else None
        if alt is not None and alt >= reach_alt:
            return
        time.sleep(0.2)
    raise TimeoutError(f"Timed out waiting for SITL takeoff to >= {reach_alt:.1f}m.")


def send_sitl_heartbeat(conn: PixhawkConnection, source_system: int) -> None:
    """Send a single GCS HEARTBEAT from `source_system` to localhost SITL only."""
    _require_sitl_conn(conn)
    master = conn._require_master()  # noqa: SLF001
    with conn._tx_lock:  # noqa: SLF001
        prev_sys = master.mav.srcSystem
        try:
            master.mav.srcSystem = int(source_system)
            master.mav.heartbeat_send(6, 8, 0, 0, 4)  # MAV_TYPE_GCS, MAV_AUTOPILOT_INVALID, MAV_STATE_ACTIVE
        finally:
            master.mav.srcSystem = prev_sys


def prepare_sitl_hover(
    conn: PixhawkConnection,
    store: TelemetryStore,
    target_alt_m: float = 5.0,
    gps_timeout_s: float = 30.0,
    takeoff_timeout_s: float = 30.0,
) -> None:
    """Ensure localhost SITL has GPS 3D fix, EKF local position, GUIDED mode, armed, and airborne."""
    _require_sitl_conn(conn)

    # 1. Wait for GPS 3D fix + LOCAL_POSITION_NED + ATTITUDE
    deadline = time.monotonic() + gps_timeout_s
    while time.monotonic() < deadline:
        snap = store.get_snapshot()
        gps = snap.gps
        pos = snap.position
        if (
            snap.heartbeat is not None
            and gps is not None
            and gps.fix_type >= 3
            and pos is not None
            and pos.north_m is not None
            and pos.lat_deg is not None
            and snap.attitude is not None
            and (snap.ekf is None or snap.ekf.pos_horiz_abs_ok)
        ):
            break
        time.sleep(0.25)
    else:
        raise TimeoutError("Timed out waiting for SITL GPS 3D fix and EKF local position.")

    # 2. If previous scenario left vehicle actively landing (or near ground in RTL), wait for touchdown & disarm
    snap = store.get_snapshot()
    hb = snap.heartbeat
    pos = snap.position
    rel_alt_now = (pos.relative_alt_m or 0.0) if pos else 0.0
    if hb is not None and hb.armed and (hb.mode == "LAND" or (hb.mode == "RTL" and rel_alt_now < 2.0)):
        LOGGER.info("Waiting for previous %s touchdown and disarm in SITL...", hb.mode)
        land_deadline = time.monotonic() + 25.0
        while time.monotonic() < land_deadline:
            hb_now = store.get_snapshot().heartbeat
            if hb_now is not None and not hb_now.armed:
                break
            time.sleep(0.3)

    # 3. Switch to GUIDED
    snap = store.get_snapshot()
    hb = snap.heartbeat
    if hb is None or hb.mode != "GUIDED":
        LOGGER.info("Switching SITL to GUIDED (was %s)...", hb.mode if hb else "NONE")
        set_sitl_mode(conn, store, "GUIDED", timeout_s=10.0)
        time.sleep(0.4)

    # 4. Already airborne in GUIDED?
    snap = store.get_snapshot()
    hb = snap.heartbeat
    pos = snap.position
    rel_alt = (pos.relative_alt_m or 0.0) if pos else 0.0
    if hb is not None and hb.armed and rel_alt >= max(1.5, target_alt_m * 0.7):
        return

    # 5. Arm and take off in SITL
    if hb is None or not hb.armed:
        LOGGER.info("Arming SITL vehicle...")
        sitl_arm(conn, store, timeout_s=20.0)
        time.sleep(0.4)

    snap = store.get_snapshot()
    pos = snap.position
    rel_alt = (pos.relative_alt_m or 0.0) if pos else 0.0
    if rel_alt < max(1.5, target_alt_m * 0.7):
        LOGGER.info("Commanding SITL takeoff to %.1fm...", target_alt_m)
        sitl_takeoff(conn, store, target_alt_m=target_alt_m, timeout_s=takeoff_timeout_s)
        time.sleep(0.5)
