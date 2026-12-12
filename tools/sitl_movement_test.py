"""Stage 7 ArduPilot SITL verification script for MovementController.

SAFETY: This script NEVER arms, NEVER takes off, and NEVER switches mode to GUIDED.
Before running, start ArduPilot SITL and act as the RC pilot in MAVProxy:
  1. mode guided
  2. arm throttle
  3. takeoff 5

Then run this script against SITL:
  python3 -m tools.sitl_movement_test --port udp:127.0.0.1:14550
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import math
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core.config_loader import ConfigError, load_settings
from core.logging_setup import close_logging, get_drone_clock, setup_logging
from flight.movement_controller import MovementController
from flight.pixhawk_connection import PixhawkConnection, PixhawkConnectionError
from flight.telemetry import TelemetryService, TelemetryStore
from navigation.boundary_manager import BoundaryDefinition, BoundaryManager
from navigation.geo import estimate_ekf_origin

LOGGER = logging.getLogger("tools.sitl_movement_test")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI flags for SITL movement verification."""
    parser = argparse.ArgumentParser(
        description="Test MovementController safely in ArduPilot SITL (Stage 7)."
    )
    parser.add_argument("--config", default="config/settings.json", help="Path to settings.json")
    parser.add_argument(
        "--port",
        default="tcp:127.0.0.1:5762",
        help="SITL MAVLink URI (default: tcp:127.0.0.1:5762). Refuses /dev/serial0 unless --allow-serial is set.",
    )
    parser.add_argument(
        "--allow-serial",
        action="store_true",
        help="Allow running against a serial port (ONLY for props-off bench tests after SITL).",
    )
    parser.add_argument("--max-horiz-speed", type=float, default=2.0, help="SITL test max horizontal speed (m/s)")
    parser.add_argument("--max-vert-speed", type=float, default=1.0, help="SITL test max vertical speed (m/s)")
    parser.add_argument("--min-alt", type=float, default=1.5, help="SITL test min altitude (m)")
    parser.add_argument("--max-alt", type=float, default=15.0, help="SITL test max altitude (m)")
    parser.add_argument("--boundary-radius", type=float, default=25.0, help="Synthetic SITL circle radius (m)")
    parser.add_argument("--boundary-margin", type=float, default=5.0, help="Synthetic SITL inward margin (m)")
    parser.add_argument(
        "--land-at-end",
        action="store_true",
        help="Request MAV_CMD_NAV_LAND at the end of the SITL test.",
    )
    return parser.parse_args(argv)


def _run_step(
    label: str,
    duration_s: float,
    hz: float,
    store: TelemetryStore,
    fn: object,
) -> None:
    print(f"\n[STEP] {label} ({duration_s:.1f}s @ {hz:.1f} Hz)")
    period = 1.0 / hz
    end_t = time.monotonic() + duration_s
    last_print = 0.0
    while time.monotonic() < end_t:
        t0 = time.monotonic()
        outcome = fn()  # type: ignore[operator]
        if (t0 - last_print) >= 0.5 or outcome.boundary_blocked or outcome.emergency_latched:
            snap = store.get_snapshot()
            pos = snap.position
            n_str = f"{pos.north_m:+.2f}" if pos and pos.north_m is not None else "?"
            e_str = f"{pos.east_m:+.2f}" if pos and pos.east_m is not None else "?"
            alt_str = f"{pos.relative_alt_m:.2f}" if pos and pos.relative_alt_m is not None else "?"
            print(
                f"  pos=({n_str}N, {e_str}E, alt={alt_str}m) | "
                f"cmd=({outcome.vx_fwd_mps:+.2f}, {outcome.vy_right_mps:+.2f}, {outcome.vz_down_mps:+.2f}, "
                f"yr={math.degrees(outcome.yaw_rate_rad_s):+.1f}deg/s) | "
                f"sent={outcome.sent} clamped={outcome.speed_clamped} "
                f"boundary_blocked={outcome.boundary_blocked} emergency={outcome.emergency_latched}"
            )
            last_print = t0
            if outcome.boundary_blocked or outcome.emergency_latched:
                if outcome.emergency_latched:
                    return
                # Hold briefly once boundary is reached so user sees the stop clearly
                if outcome.boundary_blocked:
                    time.sleep(0.2)
                    return
        time.sleep(max(0.0, period - (time.monotonic() - t0)))


def main(argv: list[str] | None = None) -> int:
    """Execute staged SITL movement verification without ever arming or taking off."""
    args = parse_args(argv)
    if args.port.startswith("/dev/") and not args.allow_serial:
        print(
            "REFUSED: Stage 7 test script targets ArduPilot SITL by default. "
            "Test in SITL first, or pass --allow-serial ONLY with props removed.",
            file=sys.stderr,
        )
        return 2

    try:
        settings = load_settings(args.config)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    mav_cfg = dataclasses.replace(settings.mavlink, port=args.port)
    safety_cfg = dataclasses.replace(
        settings.safety,
        max_horizontal_speed_mps=args.max_horiz_speed,
        max_vertical_speed_mps=args.max_vert_speed,
        min_altitude_m=args.min_alt,
        max_altitude_m=args.max_alt,
    )

    run_log = setup_logging(settings.logging, run_tag="sitl_test")
    print(f"Stage 7 SITL test starting on {mav_cfg.port} (log: {run_log.name})")
    print("SAFETY: This script NEVER arms, takes off, or changes mode to GUIDED.")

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

        print("Waiting for pilot/SITL operator: mode=GUIDED, armed=YES, LOCAL_POSITION_NED ready...")
        ready_deadline = time.monotonic() + 120.0
        while time.monotonic() < ready_deadline:
            snap = store.get_snapshot()
            if (
                snap.heartbeat is not None
                and snap.heartbeat.mode == safety_cfg.guided_mode_name
                and snap.heartbeat.armed
                and snap.position is not None
                and snap.position.lat_deg is not None
                and snap.position.north_m is not None
                and snap.attitude is not None
            ):
                break
            time.sleep(0.5)
        else:
            print("Timed out waiting for GUIDED + armed + EKF local position in SITL.", file=sys.stderr)
            return 1

        snap0 = store.get_snapshot()
        assert (
            snap0.position is not None
            and snap0.position.lat_deg is not None
            and snap0.position.lon_deg is not None
            and snap0.position.north_m is not None
            and snap0.position.east_m is not None
        )
        origin = estimate_ekf_origin(
            snap0.position.lat_deg,
            snap0.position.lon_deg,
            snap0.position.north_m,
            snap0.position.east_m,
        )
        bdef = BoundaryDefinition(
            shape="circle",
            circle_center_gps=(snap0.position.lat_deg, snap0.position.lon_deg),
            circle_radius_m=args.boundary_radius,
        )
        boundary = BoundaryManager(bdef, margin_m=args.boundary_margin, origin=origin)
        ctrl = MovementController(
            connection=conn,
            telemetry=store,
            safety_cfg=safety_cfg,
            control_cfg=settings.control,
            mavlink_cfg=mav_cfg,
            boundary=boundary,
        )

        hz = settings.control.command_hz
        # 1. Speed clamping + gentle forward leg
        _run_step(
            f"1) Speed clamping (request 9.0 m/s -> clamped <= {args.max_horiz_speed} m/s)",
            duration_s=2.0,
            hz=hz,
            store=store,
            fn=lambda: ctrl.command_velocity(9.0, 0.0, 0.0),
        )
        # 2. Hold position
        _run_step("2) Zero-velocity hold", duration_s=1.5, hz=hz, store=store, fn=ctrl.hold_position)
        # 3. Yaw rotation
        _run_step(
            "3) Clamped yaw rate (+25 deg/s)",
            duration_s=2.0,
            hz=hz,
            store=store,
            fn=lambda: ctrl.set_yaw_rate(math.radians(25.0)),
        )
        _run_step("4) Hold after yaw", duration_s=1.0, hz=hz, store=store, fn=ctrl.hold_position)
        # 4. Boundary check test: fly forward toward synthetic edge until boundary_blocked triggers
        _run_step(
            f"5) Boundary check test (fly forward toward {args.boundary_radius - args.boundary_margin:.1f}m safe edge)",
            duration_s=18.0,
            hz=hz,
            store=store,
            fn=lambda: ctrl.command_velocity(args.max_horiz_speed, 0.0, 0.0),
        )
        _run_step("6) Hold at boundary", duration_s=1.5, hz=hz, store=store, fn=ctrl.hold_position)

        if args.land_at_end:
            ctrl.request_land()

        print("\nSITL movement test sequence complete!")
        print("Now test pilot override: switch SITL to LOITER (`mode loiter`) and verify emergency stop.")
        return 0

    except KeyboardInterrupt:
        print("\nInterrupted by user. Stopping cleanly...")
        return 0
    except (PixhawkConnectionError, ConfigError) as exc:
        LOGGER.error("SITL test error: %s", exc)
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        service.stop()
        conn.close()
        close_logging()


if __name__ == "__main__":
    raise SystemExit(main())
