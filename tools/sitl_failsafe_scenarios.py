"""Stage 9 ArduPilot SITL unattended scenario runner for all 7 failure modes.

Scenarios verified automatically in localhost ArduPilot SITL:
  1. boundary_reached - Boundary lookahead forces zero velocity before safe margin exit
  2. low_battery      - Config-derived battery drop triggers LOW_BATTERY (HOLD_AND_LAND)
  3. gps_failure      - SIM_GPS1_ENABLE=0 / SIM_GPS_DISABLE=1 triggers GPS_QUALITY_LOSS
  4. pi_crash         - Stopping GCS heartbeat triggers SITL FS_GCS_ENABLE failsafe
  5. mavlink_loss     - Closed MAVLink RX link triggers HEARTBEAT_LOSS (EMERGENCY_STOP)
  6. rc_loss          - SIM_RC_FAIL=1 triggers ArduPilot RC failsafe -> EMERGENCY_STOP
  7. pilot_override   - Simulated switch out of GUIDED latches permanent EMERGENCY

SAFETY:
- Refuses any non-SITL port (uses tools/sim_only/sitl_helper.py).
- Battery thresholds come from config/settings.json (`battery_cells` & `min_battery_voltage_v`).
- Uses `estimate_ekf_origin` so boundary checks always align with ArduPilot EKF origin.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import math
import sys
import threading
import time
from pathlib import Path
from typing import Callable

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core.config_loader import AppSettings, ConfigError, load_settings
from core.logging_setup import close_logging, get_drone_clock, setup_logging
from flight.failsafe import FailsafeAction, FailsafeReason, FailsafeWatchdog
from flight.movement_controller import MovementController
from flight.pixhawk_connection import PixhawkConnection, PixhawkConnectionError
from flight.telemetry import TelemetryService, TelemetryStore
from mission.mission_states import MissionState
from navigation.boundary_manager import BoundaryDefinition, BoundaryManager
from navigation.geo import estimate_ekf_origin
from tools.sim_only.sitl_helper import (
    SitlOnlyError,
    prepare_sitl_hover,
    send_sitl_heartbeat,
    set_sitl_mode,
    set_sitl_param,
    validate_sitl_port,
)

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


@dataclasses.dataclass(frozen=True)
class ScenarioOutcome:
    """Recorded PASS/FAIL result and observed telemetry detail for one scenario."""

    name: str
    passed: bool
    observed: str


def _make_boundary_at_drone(
    store: TelemetryStore,
    radius_m: float = 20.0,
    margin_m: float = 5.0,
) -> BoundaryManager:
    """Create a synthetic safe circle centered at the drone's current EKF-aligned position."""
    snap = store.get_snapshot()
    pos = snap.position
    if (
        pos is None
        or pos.lat_deg is None
        or pos.lon_deg is None
        or pos.north_m is None
        or pos.east_m is None
    ):
        raise RuntimeError("Missing GPS or LOCAL_POSITION_NED for EKF-origin boundary alignment.")

    origin = estimate_ekf_origin(pos.lat_deg, pos.lon_deg, pos.north_m, pos.east_m)
    bdef = BoundaryDefinition(
        shape="circle",
        circle_center_gps=(pos.lat_deg, pos.lon_deg),
        circle_radius_m=radius_m,
    )
    return BoundaryManager(bdef, margin_m=margin_m, origin=origin)


def _derive_sitl_safety(settings: AppSettings) -> object:
    """Derive test flight safety limits from AppSettings (config-driven battery thresholds)."""
    base = settings.safety
    if base.battery_cells is None or base.min_battery_voltage_v is None or base.battery_full_voltage_v is None:
        raise ConfigError(
            "config/settings.json must configure safety.battery_cells so battery thresholds can be derived."
        )
    return dataclasses.replace(
        base,
        max_horizontal_speed_mps=base.max_horizontal_speed_mps or 2.5,
        max_vertical_speed_mps=base.max_vertical_speed_mps or 1.0,
        min_altitude_m=base.min_altitude_m or 1.0,
        max_altitude_m=base.max_altitude_m or 25.0,
    )


def _scenario_boundary_reached(
    conn: PixhawkConnection,
    store: TelemetryStore,
    settings: AppSettings,
) -> ScenarioOutcome:
    safety = _derive_sitl_safety(settings)
    boundary = _make_boundary_at_drone(store, radius_m=20.0, margin_m=5.0)
    ctrl = MovementController(conn, store, safety, settings.control, settings.mavlink, boundary)
    watchdog = FailsafeWatchdog(safety, settings.mavlink)

    start_pos = store.get_snapshot().position
    end_t = time.monotonic() + 20.0
    while time.monotonic() < end_t:
        snap = store.get_snapshot()
        dec = watchdog.evaluate(snap, MissionState.SEARCHING)
        if dec.triggered:
            return ScenarioOutcome("boundary_reached", False, f"Unexpected watchdog: {dec.detail}")
        out = ctrl.command_velocity(2.5, 0.0, 0.0)
        if out.boundary_blocked:
            pos = snap.position
            moved_m = 0.0
            if (
                pos is not None
                and start_pos is not None
                and pos.north_m is not None
                and pos.east_m is not None
                and start_pos.north_m is not None
                and start_pos.east_m is not None
            ):
                moved_m = math.hypot(pos.north_m - start_pos.north_m, pos.east_m - start_pos.east_m)
            ctrl.hold_position()
            alt_m = (pos.relative_alt_m or 0.0) if pos else 0.0
            obs = f"moved={moved_m:.1f}m, alt={alt_m:.1f}m, cmd=({out.vx_fwd_mps:.2f}, {out.vy_right_mps:.2f}), {out.reason}"
            return ScenarioOutcome("boundary_reached", moved_m > 1.0, obs)
        time.sleep(0.1)
    return ScenarioOutcome("boundary_reached", False, "Did not reach synthetic boundary within 20s")


def _scenario_low_battery(
    conn: PixhawkConnection,
    store: TelemetryStore,
    settings: AppSettings,
) -> ScenarioOutcome:
    base_safety = _derive_sitl_safety(settings)
    safety = dataclasses.replace(base_safety, battery_low_grace_s=1.0)
    min_batt_v = safety.min_battery_voltage_v
    full_batt_v = safety.battery_full_voltage_v
    assert min_batt_v is not None and full_batt_v is not None

    # Drop 0.5V below configured pack reserve (derived from battery_cells * battery_reserve_cell_v)
    sim_drop_v = round(max(1.0, min_batt_v - 0.5), 2)
    boundary = _make_boundary_at_drone(store)
    ctrl = MovementController(conn, store, safety, settings.control, settings.mavlink, boundary)
    watchdog = FailsafeWatchdog(safety, settings.mavlink)

    try:
        if safety.battery_capacity_mah is not None:
            set_sitl_param(conn, "BATT_CAPACITY", float(safety.battery_capacity_mah))
        set_sitl_param(conn, "SIM_BATT_VOLTAGE", sim_drop_v)
        end_t = time.monotonic() + 12.0
        while time.monotonic() < end_t:
            snap = store.get_snapshot()
            dec = watchdog.evaluate(snap, MissionState.SEARCHING)
            if dec.triggered and dec.reason == FailsafeReason.LOW_BATTERY:
                ctrl.hold_position()
                ctrl.request_land()
                v_now = snap.battery.voltage_v if snap.battery else None
                obs = (
                    f"{safety.battery_cells}S pack voltage={v_now}V <= reserve={min_batt_v:.2f}V "
                    f"-> action={dec.action.value}"
                )
                return ScenarioOutcome("low_battery", True, obs)
            ctrl.hold_position()
            time.sleep(0.1)
        return ScenarioOutcome(
            "low_battery",
            False,
            f"LOW_BATTERY watchdog did not trigger within 12s (reserve={min_batt_v:.2f}V)",
        )
    finally:
        set_sitl_param(conn, "SIM_BATT_VOLTAGE", full_batt_v)
        recover_deadline = time.monotonic() + 5.0
        while time.monotonic() < recover_deadline:
            bat = store.get_snapshot().battery
            if bat is not None and bat.voltage_v is not None and bat.voltage_v > min_batt_v + 0.3:
                break
            time.sleep(0.2)


def _scenario_gps_failure(
    conn: PixhawkConnection,
    store: TelemetryStore,
    settings: AppSettings,
) -> ScenarioOutcome:
    base_safety = _derive_sitl_safety(settings)
    safety = dataclasses.replace(base_safety, gps_loss_grace_s=1.0)
    boundary = _make_boundary_at_drone(store)
    ctrl = MovementController(conn, store, safety, settings.control, settings.mavlink, boundary)
    watchdog = FailsafeWatchdog(safety, settings.mavlink)

    try:
        set_sitl_param(conn, "SIM_GPS1_ENABLE", 0.0)
        set_sitl_param(conn, "SIM_GPS_DISABLE", 1.0)
        end_t = time.monotonic() + 12.0
        while time.monotonic() < end_t:
            snap = store.get_snapshot()
            dec = watchdog.evaluate(snap, MissionState.SEARCHING)
            if dec.triggered and dec.reason == FailsafeReason.GPS_QUALITY_LOSS:
                ctrl.hold_position()
                ctrl.request_land()
                fix_name = snap.gps.fix_type_name if snap.gps else "NONE"
                return ScenarioOutcome(
                    "gps_failure",
                    True,
                    f"GPS fix={fix_name}, detail='{dec.detail}' -> action={dec.action.value}",
                )
            time.sleep(0.1)
        return ScenarioOutcome("gps_failure", False, "GPS_QUALITY_LOSS did not trigger within 12s")
    finally:
        set_sitl_param(conn, "SIM_GPS1_ENABLE", 1.0)
        set_sitl_param(conn, "SIM_GPS_DISABLE", 0.0)
        gps_recover_deadline = time.monotonic() + 12.0
        while time.monotonic() < gps_recover_deadline:
            gps = store.get_snapshot().gps
            if gps is not None and gps.fix_type >= 3:
                break
            time.sleep(0.25)


def _scenario_pi_crash(
    conn: PixhawkConnection,
    store: TelemetryStore,
    service: TelemetryService,
    settings: AppSettings,
) -> ScenarioOutcome:
    """Simulate companion crash by stopping dedicated SYSID_MYGCS heartbeats."""
    companion_mygcs = 250
    try:
        set_sitl_param(conn, "FS_GCS_ENABLE", 1.0)
        set_sitl_param(conn, "FS_GCS_TIMEOUT", 3.0)
        set_sitl_param(conn, "SYSID_MYGCS", float(companion_mygcs))

        # Pause normal TelemetryService heartbeat thread while keeping RX thread alive
        if service._hb_thread is not None:  # noqa: SLF001
            service._stop_event.set()  # noqa: SLF001
            service._hb_thread.join(timeout=2.0)  # noqa: SLF001
            service._stop_event.clear()  # noqa: SLF001
            service._hb_thread = None  # noqa: SLF001
            service._rx_thread = threading.Thread(target=service._receive_loop, daemon=True)  # noqa: SLF001
            service._rx_thread.start()  # noqa: SLF001

        # Establish active heartbeat lock on SYSID_MYGCS=250 (isolated from MAVProxy sysid=255), then stop
        for _ in range(3):
            send_sitl_heartbeat(conn, companion_mygcs)
            time.sleep(0.8)

        end_t = time.monotonic() + 12.0
        while time.monotonic() < end_t:
            mode = store.get_mode()
            if mode is not None and mode != settings.safety.guided_mode_name:
                return ScenarioOutcome(
                    "pi_crash",
                    True,
                    f"ArduPilot FS_GCS activated -> mode='{mode}' after GCS heartbeat stopped",
                )
            time.sleep(0.2)
        return ScenarioOutcome("pi_crash", False, f"SITL stayed in mode='{store.get_mode()}' past 12s")
    finally:
        set_sitl_param(conn, "SYSID_MYGCS", float(settings.mavlink.source_system))
        time.sleep(0.2)
        service.stop()
        service.start()


def _scenario_mavlink_loss(
    conn: PixhawkConnection,
    store: TelemetryStore,
    service: TelemetryService,
    settings: AppSettings,
) -> ScenarioOutcome:
    safety = _derive_sitl_safety(settings)
    hb_timeout = min(settings.mavlink.heartbeat_timeout_s, 1.5)
    mav_short = dataclasses.replace(settings.mavlink, heartbeat_timeout_s=hb_timeout)
    boundary = _make_boundary_at_drone(store)
    ctrl = MovementController(conn, store, safety, settings.control, mav_short, boundary)
    watchdog = FailsafeWatchdog(safety, mav_short)

    service.stop()
    time.sleep(hb_timeout + 0.35)
    snap = store.get_snapshot()
    dec = watchdog.evaluate(snap, MissionState.SEARCHING)
    out = ctrl.command_velocity(1.0, 0.0, 0.0)
    if (
        dec.triggered
        and dec.reason == FailsafeReason.HEARTBEAT_LOSS
        and dec.action == FailsafeAction.EMERGENCY_STOP
        and not out.sent
    ):
        return ScenarioOutcome(
            "mavlink_loss",
            True,
            f"hb_age={snap.heartbeat_age_s:.2f}s > {hb_timeout:.1f}s -> {dec.action.value}; motion blocked",
        )
    return ScenarioOutcome("mavlink_loss", False, f"Unexpected response: {dec.detail}; out={out.reason}")


def _scenario_rc_loss(
    conn: PixhawkConnection,
    store: TelemetryStore,
    settings: AppSettings,
) -> ScenarioOutcome:
    safety = _derive_sitl_safety(settings)
    boundary = _make_boundary_at_drone(store)
    ctrl = MovementController(conn, store, safety, settings.control, settings.mavlink, boundary)
    watchdog = FailsafeWatchdog(safety, settings.mavlink)

    try:
        set_sitl_param(conn, "FS_THR_ENABLE", 1.0)
        set_sitl_param(conn, "SIM_RC_FAIL", 1.0)
        ctrl.command_velocity(0.5, 0.0, 0.0)
        end_t = time.monotonic() + 12.0
        while time.monotonic() < end_t:
            snap = store.get_snapshot()
            dec = watchdog.evaluate(snap, MissionState.SEARCHING)
            out = ctrl.command_velocity(0.5, 0.0, 0.0)
            if dec.triggered and dec.reason == FailsafeReason.MODE_CHANGE and out.emergency_latched:
                mode_now = store.get_mode()
                return ScenarioOutcome(
                    "rc_loss",
                    True,
                    f"RC loss triggered SITL mode='{mode_now}'; emergency_latched={out.emergency_latched}, sent={out.sent}",
                )
            time.sleep(0.15)
        return ScenarioOutcome("rc_loss", False, "SITL RC failsafe did not change mode within 12s")
    finally:
        set_sitl_param(conn, "SIM_RC_FAIL", 0.0)
        time.sleep(1.5)


def _scenario_pilot_override(
    conn: PixhawkConnection,
    store: TelemetryStore,
    settings: AppSettings,
) -> ScenarioOutcome:
    safety = _derive_sitl_safety(settings)
    boundary = _make_boundary_at_drone(store)
    ctrl = MovementController(conn, store, safety, settings.control, settings.mavlink, boundary)
    watchdog = FailsafeWatchdog(safety, settings.mavlink)

    start_out = ctrl.command_velocity(0.5, 0.0, 0.0)
    if not start_out.sent:
        return ScenarioOutcome("pilot_override", False, f"Failed to start GUIDED leg: {start_out.reason}")

    # Inject simulated RC switch flip out of GUIDED -> LOITER (unattended via sitl_helper)
    set_sitl_mode(conn, store, "LOITER", timeout_s=10.0)
    snap = store.get_snapshot()
    dec = watchdog.evaluate(snap, MissionState.SEARCHING)
    out = ctrl.command_velocity(0.5, 0.0, 0.0)
    out_repeat = ctrl.command_velocity(0.5, 0.0, 0.0)
    if (
        dec.triggered
        and dec.reason == FailsafeReason.MODE_CHANGE
        and dec.action == FailsafeAction.EMERGENCY_STOP
        and out.emergency_latched
        and not out.sent
        and not out_repeat.sent
    ):
        return ScenarioOutcome(
            "pilot_override",
            True,
            f"mode='{store.get_mode()}', action={dec.action.value}, emergency_latched={out_repeat.emergency_latched}",
        )
    return ScenarioOutcome("pilot_override", False, f"Override check failed: dec={dec.detail}, out={out.reason}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI options for Stage 9 unattended SITL failsafe scenario tests."""
    parser = argparse.ArgumentParser(description="Run Stage 9 unattended SITL failsafe verification.")
    parser.add_argument("--config", default="config/settings.json", help="Path to settings.json")
    parser.add_argument("--port", default="tcp:127.0.0.1:5762", help="SITL MAVLink URI (default: tcp:127.0.0.1:5762)")
    parser.add_argument("--hover-alt", type=float, default=5.0, help="Target SITL hover altitude in metres")
    parser.add_argument(
        "--scenario",
        default="all",
        choices=["all", *ALL_SCENARIOS],
        help="Which scenario to execute (default: all)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run selected Stage 9 SITL failure scenarios unattended."""
    args = parse_args(argv)
    try:
        validate_sitl_port(args.port)
        settings = load_settings(args.config)
    except (SitlOnlyError, ConfigError) as exc:
        print(f"Configuration/safety error: {exc}", file=sys.stderr)
        return 2

    mav_cfg = dataclasses.replace(settings.mavlink, port=args.port)
    run_log = setup_logging(settings.logging, run_tag="sitl_failsafe")
    print(
        f"Stage 9 unattended SITL runner starting on {mav_cfg.port} "
        f"(battery={settings.safety.battery_cells}S {settings.safety.battery_capacity_mah}mAh, "
        f"reserve={settings.safety.min_battery_voltage_v}V, log={run_log.name})"
    )

    targets = list(ALL_SCENARIOS) if args.scenario == "all" else [args.scenario]
    outcomes: dict[str, ScenarioOutcome] = {}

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

            prepare_sitl_hover(conn, store, target_alt_m=args.hover_alt)

            dispatch: dict[str, Callable[[], ScenarioOutcome]] = {
                "boundary_reached": lambda: _scenario_boundary_reached(conn, store, settings),
                "low_battery": lambda: _scenario_low_battery(conn, store, settings),
                "gps_failure": lambda: _scenario_gps_failure(conn, store, settings),
                "pi_crash": lambda: _scenario_pi_crash(conn, store, service, settings),
                "mavlink_loss": lambda: _scenario_mavlink_loss(conn, store, service, settings),
                "rc_loss": lambda: _scenario_rc_loss(conn, store, settings),
                "pilot_override": lambda: _scenario_pilot_override(conn, store, settings),
            }
            res = dispatch[name]()
            outcomes[name] = res
            tag = "PASS" if res.passed else "FAIL"
            print(f"  {tag} [{res.name}]: {res.observed}")
        except (PixhawkConnectionError, SitlOnlyError, TimeoutError, RuntimeError, ConfigError) as exc:
            err_outcome = ScenarioOutcome(name=name, passed=False, observed=f"ERROR: {exc}")
            outcomes[name] = err_outcome
            print(f"  FAIL [{name}]: {err_outcome.observed}", file=sys.stderr)
        finally:
            service.stop()
            conn.close()

    print("\n" + "=" * 84)
    print("STAGE 9 UNATTENDED SITL FAILSAFE SUMMARY")
    print("=" * 84)
    print(f"  {'Scenario':<18} | {'Status':<6} | Observed State")
    print("-" * 84)
    all_passed = True
    for name in targets:
        out = outcomes.get(name, ScenarioOutcome(name, False, "Not executed"))
        all_passed = all_passed and out.passed
        status_str = "PASS" if out.passed else "FAIL"
        print(f"  {out.name:<18} | {status_str:<6} | {out.observed}")
    print("=" * 84)

    close_logging()
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
