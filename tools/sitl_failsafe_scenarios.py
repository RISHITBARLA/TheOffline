"""Stage 9 ArduPilot SITL scenario test runner for all 7 failure modes.

Scenarios verified:
  1. boundary_reached - Boundary lookahead forces zero velocity before safe margin exit
  2. low_battery      - SIM_BATT_VOLTAGE drop triggers LOW_BATTERY failsafe (HOLD_AND_LAND)
  3. gps_failure      - SIM_GPS1_ENABLE=0 / SIM_GPS_DISABLE=1 triggers GPS_QUALITY_LOSS
  4. pi_crash         - Stopping GCS heartbeat triggers SITL FS_GCS_ENABLE failsafe
  5. mavlink_loss     - Closed MAVLink RX link triggers HEARTBEAT_LOSS (EMERGENCY_STOP)
  6. rc_loss          - SIM_RC_FAIL=1 triggers ArduPilot RC failsafe -> EMERGENCY_STOP
  7. pilot_override   - Pilot switching mode away from GUIDED latches permanent EMERGENCY

SAFETY: NEVER arms, NEVER takes off, and NEVER switches mode to GUIDED.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import sys
import time
from pathlib import Path
from typing import Callable

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core.config_loader import ConfigError, load_settings
from core.logging_setup import close_logging, get_drone_clock, setup_logging
from flight.failsafe import FailsafeAction, FailsafeReason, FailsafeWatchdog
from flight.movement_controller import MovementController
from flight.pixhawk_connection import PixhawkConnection, PixhawkConnectionError
from flight.telemetry import TelemetryService, TelemetryStore
from mission.mission_states import MissionState
from navigation.boundary_manager import BoundaryDefinition, BoundaryManager
from navigation.geo import estimate_ekf_origin

LOGGER = logging.getLogger("tools.sitl_failsafe_scenarios")

ALL_SCENARIOS = (
    "boundary_reached",
    "low_battery",
    "gps_failure",
    "pi_crash",
    "mavlink_loss",
    "rc_loss",
    "pilot_override",
)


def _set_sitl_param(conn: PixhawkConnection, name: str, value: float) -> None:
    """Send MAVLink PARAM_SET to ArduPilot SITL (simulation testing only)."""
    master = conn._require_master()  # noqa: SLF001 - SITL test harness only
    target_sys, target_comp = conn._target_ids()  # noqa: SLF001
    with conn._tx_lock:  # noqa: SLF001
        master.mav.param_set_send(
            target_sys,
            target_comp,
            name.encode("ascii"),
            float(value),
            9,  # MAV_PARAM_TYPE_REAL32
        )


def _wait_for_guided_hover(
    store: TelemetryStore,
    guided_name: str = "GUIDED",
    timeout_s: float = 90.0,
) -> None:
    deadline = time.monotonic() + timeout_s
    printed = False
    while time.monotonic() < deadline:
        snap = store.get_snapshot()
        hb = snap.heartbeat
        pos = snap.position
        gps = snap.gps
        if (
            hb is not None
            and hb.mode == guided_name
            and hb.armed
            and pos is not None
            and pos.north_m is not None
            and pos.lat_deg is not None
            and (pos.relative_alt_m or 0.0) >= 1.5
            and snap.attitude is not None
            and gps is not None
            and gps.fix_type >= 3
        ):
            return
        if not printed:
            mode_s = hb.mode if hb else "NONE"
            armed_s = "YES" if (hb and hb.armed) else "NO"
            alt_s = f"{pos.relative_alt_m:.1f}m" if (pos and pos.relative_alt_m is not None) else "?"
            fix_s = str(gps.fix_type) if gps else "?"
            print(
                f"  Waiting for SITL pilot readiness (now: mode={mode_s}, armed={armed_s}, alt={alt_s}, fix={fix_s});\n"
                "  need mode=GUIDED, armed=YES, alt >= 1.5m (in MAVProxy run: `mode guided`, `arm throttle`, `takeoff 5`)..."
            )
            printed = True
        time.sleep(0.5)
    raise TimeoutError("Timed out waiting for SITL vehicle in GUIDED hover with GPS 3D fix.")


def _make_boundary_at_drone(store: TelemetryStore, radius_m: float = 20.0, margin_m: float = 5.0) -> BoundaryManager:
    snap = store.get_snapshot()
    pos = snap.position
    assert (
        pos is not None
        and pos.lat_deg is not None
        and pos.lon_deg is not None
        and pos.north_m is not None
        and pos.east_m is not None
    )
    origin = estimate_ekf_origin(pos.lat_deg, pos.lon_deg, pos.north_m, pos.east_m)
    bdef = BoundaryDefinition(
        shape="circle",
        circle_center_gps=(pos.lat_deg, pos.lon_deg),
        circle_radius_m=radius_m,
    )
    return BoundaryManager(bdef, margin_m=margin_m, origin=origin)


def _scenario_boundary_reached(conn: PixhawkConnection, store: TelemetryStore, settings: object) -> bool:
    cfg = settings  # AppSettings
    safety = dataclasses.replace(
        cfg.safety, max_horizontal_speed_mps=2.5, max_vertical_speed_mps=1.0, min_altitude_m=1.0, max_altitude_m=20.0
    )
    boundary = _make_boundary_at_drone(store, radius_m=20.0, margin_m=5.0)
    ctrl = MovementController(conn, store, safety, cfg.control, cfg.mavlink, boundary)
    watchdog = FailsafeWatchdog(safety, cfg.mavlink)

    start_snap = store.get_snapshot()
    start_pos = start_snap.position
    end_t = time.monotonic() + 18.0
    while time.monotonic() < end_t:
        snap = store.get_snapshot()
        dec = watchdog.evaluate(snap, MissionState.SEARCHING)
        if dec.triggered:
            print(f"  Unexpected watchdog during boundary test: {dec.detail}")
            return False
        out = ctrl.command_velocity(2.5, 0.0, 0.0)
        if out.boundary_blocked:
            pos = snap.position
            moved_m = 0.0
            if pos and start_pos and pos.north_m is not None and pos.east_m is not None and start_pos.north_m is not None and start_pos.east_m is not None:
                import math

                moved_m = math.hypot(pos.north_m - start_pos.north_m, pos.east_m - start_pos.east_m)
            print(
                f"  PASS [boundary_reached]: {out.reason} "
                f"(moved={moved_m:.1f}m, cmd={out.vx_fwd_mps:.2f}, {out.vy_right_mps:.2f})"
            )
            ctrl.hold_position()
            return True
        time.sleep(0.1)
    print("  FAIL [boundary_reached]: Did not hit boundary within 18s.")
    return False


def _scenario_low_battery(conn: PixhawkConnection, store: TelemetryStore, settings: object) -> bool:
    cfg = settings
    safety = dataclasses.replace(
        cfg.safety,
        max_horizontal_speed_mps=2.0,
        max_vertical_speed_mps=1.0,
        min_altitude_m=1.0,
        max_altitude_m=20.0,
        min_battery_voltage_v=11.8,
        battery_low_grace_s=1.0,
    )
    boundary = _make_boundary_at_drone(store)
    ctrl = MovementController(conn, store, safety, cfg.control, cfg.mavlink, boundary)
    watchdog = FailsafeWatchdog(safety, cfg.mavlink)

    try:
        # 11.2V trips Pi's 11.8V reserve threshold while staying above ArduCopter's 10.5V pre-arm lockout
        _set_sitl_param(conn, "SIM_BATT_VOLTAGE", 11.2)
        end_t = time.monotonic() + 10.0
        while time.monotonic() < end_t:
            snap = store.get_snapshot()
            dec = watchdog.evaluate(snap, MissionState.SEARCHING)
            if dec.triggered and dec.reason == FailsafeReason.LOW_BATTERY:
                ctrl.hold_position()
                ctrl.request_land()
                print(f"  PASS [low_battery]: {dec.detail} -> action={dec.action.value}")
                return True
            ctrl.hold_position()
            time.sleep(0.1)
        print("  FAIL [low_battery]: LOW_BATTERY watchdog did not trigger within 10s.")
        return False
    finally:
        _set_sitl_param(conn, "SIM_BATT_VOLTAGE", 12.6)
        time.sleep(0.25)


def _scenario_gps_failure(conn: PixhawkConnection, store: TelemetryStore, settings: object) -> bool:
    cfg = settings
    safety = dataclasses.replace(
        cfg.safety,
        max_horizontal_speed_mps=2.0,
        max_vertical_speed_mps=1.0,
        min_altitude_m=1.0,
        max_altitude_m=20.0,
        gps_loss_grace_s=1.0,
    )
    boundary = _make_boundary_at_drone(store)
    ctrl = MovementController(conn, store, safety, cfg.control, cfg.mavlink, boundary)
    watchdog = FailsafeWatchdog(safety, cfg.mavlink)

    try:
        _set_sitl_param(conn, "SIM_GPS1_ENABLE", 0.0)
        _set_sitl_param(conn, "SIM_GPS_DISABLE", 1.0)
        end_t = time.monotonic() + 10.0
        while time.monotonic() < end_t:
            snap = store.get_snapshot()
            dec = watchdog.evaluate(snap, MissionState.SEARCHING)
            if dec.triggered and dec.reason == FailsafeReason.GPS_QUALITY_LOSS:
                ctrl.hold_position()
                ctrl.request_land()
                print(f"  PASS [gps_failure]: {dec.detail} -> action={dec.action.value}")
                return True
            time.sleep(0.1)
        print("  FAIL [gps_failure]: GPS_QUALITY_LOSS did not trigger within 10s.")
        return False
    finally:
        _set_sitl_param(conn, "SIM_GPS1_ENABLE", 1.0)
        _set_sitl_param(conn, "SIM_GPS_DISABLE", 0.0)
        time.sleep(0.25)


def _scenario_pi_crash(
    conn: PixhawkConnection,
    store: TelemetryStore,
    service: TelemetryService,
    settings: object,
) -> bool:
    """Stop Pi GCS heartbeat to verify SITL FS_GCS_ENABLE takes safe control."""
    cfg = settings
    _set_sitl_param(conn, "FS_GCS_ENABLE", 1.0)
    _set_sitl_param(conn, "FS_GCS_TIMEOUT", 3.0)
    # Pause ONLY the GCS heartbeat transmitter thread to simulate companion crash
    if service._hb_thread is not None:  # noqa: SLF001
        service._stop_event.set()  # noqa: SLF001
        service._hb_thread.join(timeout=2.0)  # noqa: SLF001
        # Restart RX only so we can observe ArduPilot's GCS failsafe reaction
        service._stop_event.clear()  # noqa: SLF001
        import threading

        service._hb_thread = None  # noqa: SLF001
        service._rx_thread = threading.Thread(target=service._receive_loop, daemon=True)  # noqa: SLF001
        service._rx_thread.start()  # noqa: SLF001

    print(
        "  Simulated Pi crash (stopped 1 Hz GCS HEARTBEAT); waiting up to 12s for SITL FS_GCS reaction...\n"
        "  (Note: if MAVProxy is open, pause MAVProxy heartbeat with `set heartbeat 0`, then restore `set heartbeat 1` after.)"
    )
    end_t = time.monotonic() + 12.0
    try:
        while time.monotonic() < end_t:
            mode = store.get_mode()
            if mode is not None and mode != cfg.safety.guided_mode_name:
                print(f"  PASS [pi_crash]: ArduPilot automatically entered {mode} after GCS heartbeat loss.")
                return True
            time.sleep(0.2)
        print("  FAIL [pi_crash]: SITL did not leave GUIDED within 10s (check FS_GCS_ENABLE).")
        return False
    finally:
        service.stop()
        service.start()


def _scenario_mavlink_loss(
    conn: PixhawkConnection,
    store: TelemetryStore,
    service: TelemetryService,
    settings: object,
) -> bool:
    cfg = settings
    mav_short = dataclasses.replace(cfg.mavlink, heartbeat_timeout_s=1.5)
    safety = dataclasses.replace(
        cfg.safety, max_horizontal_speed_mps=2.0, max_vertical_speed_mps=1.0, min_altitude_m=1.0, max_altitude_m=20.0
    )
    boundary = _make_boundary_at_drone(store)
    ctrl = MovementController(conn, store, safety, cfg.control, mav_short, boundary)
    watchdog = FailsafeWatchdog(safety, mav_short)

    # Simulate severed UART/MAVLink receive link by stopping TelemetryService RX loop
    service.stop()
    print("  Simulated MAVLink loss (stopped RX); waiting > 1.5s heartbeat timeout...")
    time.sleep(1.7)
    snap = store.get_snapshot()
    dec = watchdog.evaluate(snap, MissionState.SEARCHING)
    out = ctrl.command_velocity(1.0, 0.0, 0.0)
    if dec.triggered and dec.reason == FailsafeReason.HEARTBEAT_LOSS and dec.action == FailsafeAction.EMERGENCY_STOP and not out.sent:
        print(f"  PASS [mavlink_loss]: {dec.detail}; MovementController refused command ({out.reason})")
        return True
    print("  FAIL [mavlink_loss]: Watchdog/controller did not halt on heartbeat loss.")
    return False


def _scenario_rc_loss(conn: PixhawkConnection, store: TelemetryStore, settings: object) -> bool:
    cfg = settings
    safety = dataclasses.replace(
        cfg.safety, max_horizontal_speed_mps=2.0, max_vertical_speed_mps=1.0, min_altitude_m=1.0, max_altitude_m=20.0
    )
    boundary = _make_boundary_at_drone(store)
    ctrl = MovementController(conn, store, safety, cfg.control, cfg.mavlink, boundary)
    watchdog = FailsafeWatchdog(safety, cfg.mavlink)

    try:
        _set_sitl_param(conn, "FS_THR_ENABLE", 1.0)
        _set_sitl_param(conn, "SIM_RC_FAIL", 1.0)
        ctrl.command_velocity(0.5, 0.0, 0.0)  # engage GUIDED session
        end_t = time.monotonic() + 10.0
        while time.monotonic() < end_t:
            snap = store.get_snapshot()
            dec = watchdog.evaluate(snap, MissionState.SEARCHING)
            out = ctrl.command_velocity(0.5, 0.0, 0.0)
            if dec.triggered and dec.reason == FailsafeReason.MODE_CHANGE and out.emergency_latched:
                print(f"  PASS [rc_loss]: {dec.detail}; EMERGENCY latched cleanly.")
                return True
            time.sleep(0.15)
        print("  FAIL [rc_loss]: SITL RC failsafe did not trigger mode change within 10s.")
        return False
    finally:
        _set_sitl_param(conn, "SIM_RC_FAIL", 0.0)
        time.sleep(0.25)


def _scenario_pilot_override(conn: PixhawkConnection, store: TelemetryStore, settings: object) -> bool:
    cfg = settings
    safety = dataclasses.replace(
        cfg.safety, max_horizontal_speed_mps=2.0, max_vertical_speed_mps=1.0, min_altitude_m=1.0, max_altitude_m=20.0
    )
    boundary = _make_boundary_at_drone(store)
    ctrl = MovementController(conn, store, safety, cfg.control, cfg.mavlink, boundary)
    watchdog = FailsafeWatchdog(safety, cfg.mavlink)

    ctrl.command_velocity(0.5, 0.0, 0.0)  # engage GUIDED session
    print("  ACTION REQUIRED: Switch SITL away from GUIDED now (in MAVProxy type `mode loiter`) within 25s...")
    end_t = time.monotonic() + 25.0
    while time.monotonic() < end_t:
        snap = store.get_snapshot()
        dec = watchdog.evaluate(snap, MissionState.SEARCHING)
        out = ctrl.command_velocity(0.5, 0.0, 0.0)
        if dec.triggered and dec.reason == FailsafeReason.MODE_CHANGE and out.emergency_latched and not out.sent:
            print(f"  PASS [pilot_override]: {dec.detail}; permanent EMERGENCY latched.")
            return True
        time.sleep(0.15)
    print("  FAIL [pilot_override]: Mode did not change away from GUIDED within 25s.")
    return False


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI options for Stage 9 SITL failsafe scenario tests."""
    parser = argparse.ArgumentParser(description="Run Stage 9 SITL failsafe scenario verification.")
    parser.add_argument("--config", default="config/settings.json", help="Path to settings.json")
    parser.add_argument("--port", default="tcp:127.0.0.1:5762", help="SITL MAVLink URI (default: tcp:127.0.0.1:5762)")
    parser.add_argument("--allow-serial", action="store_true", help="Allow serial port (props-off bench ONLY)")
    parser.add_argument(
        "--scenario",
        default="all",
        choices=["all", *ALL_SCENARIOS],
        help="Which scenario to execute (default: all)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run selected Stage 9 SITL failure scenarios."""
    args = parse_args(argv)
    if args.port.startswith("/dev/") and not args.allow_serial:
        print("REFUSED: Stage 9 scenario tests must run in SITL first.", file=sys.stderr)
        return 2

    try:
        settings = load_settings(args.config)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    mav_cfg = dataclasses.replace(settings.mavlink, port=args.port)
    run_log = setup_logging(settings.logging, run_tag="sitl_failsafe")
    print(f"Stage 9 SITL failsafe scenario runner starting on {mav_cfg.port} (log: {run_log.name})")

    targets = list(ALL_SCENARIOS) if args.scenario == "all" else [args.scenario]
    results: dict[str, bool] = {}

    for name in targets:
        print(f"\n=== SCENARIO: {name} ===")
        conn = PixhawkConnection(mav_cfg)
        store = TelemetryStore(clock=get_drone_clock())
        service = TelemetryService(conn, mav_cfg, store=store)
        try:
            conn.connect()
            endpoint = conn.wait_for_heartbeat(on_other_message=store.handle_message)
            store.set_target_system(endpoint.system_id)
            conn.send_gcs_heartbeat()
            conn.request_configured_telemetry_intervals(on_message=store.handle_message)
            service.start()
            _wait_for_guided_hover(store, settings.safety.guided_mode_name)

            dispatch: dict[str, Callable[[], bool]] = {
                "boundary_reached": lambda: _scenario_boundary_reached(conn, store, settings),
                "low_battery": lambda: _scenario_low_battery(conn, store, settings),
                "gps_failure": lambda: _scenario_gps_failure(conn, store, settings),
                "pi_crash": lambda: _scenario_pi_crash(conn, store, service, settings),
                "mavlink_loss": lambda: _scenario_mavlink_loss(conn, store, service, settings),
                "rc_loss": lambda: _scenario_rc_loss(conn, store, settings),
                "pilot_override": lambda: _scenario_pilot_override(conn, store, settings),
            }
            results[name] = dispatch[name]()
        except (PixhawkConnectionError, TimeoutError) as exc:
            print(f"  ERROR [{name}]: {exc}", file=sys.stderr)
            results[name] = False
        finally:
            service.stop()
            conn.close()

    print("\n" + "=" * 64)
    print("STAGE 9 SITL FAILSAFE SCENARIO SUMMARY")
    print("=" * 64)
    all_passed = True
    for name in targets:
        ok = results.get(name, False)
        all_passed = all_passed and ok
        print(f"  {name:<20}: {'PASS' if ok else 'FAIL'}")
    print("=" * 64)

    close_logging()
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
