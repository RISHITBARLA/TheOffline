"""Stage 2 read-only Pixhawk telemetry & heartbeat link diagnostic tool.

Connects to Pixhawk over UART (default /dev/serial0), waits for an autopilot
HEARTBEAT, sends a 1 Hz GCS HEARTBEAT, requests telemetry message intervals via
MAV_CMD_SET_MESSAGE_INTERVAL, and prints live telemetry plus measured message
rates.

SAFETY: Strictly read-only telemetry check. Sends NO arming, NO takeoff, and
NO movement commands.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import sys
import time
from pathlib import Path

# Allow running either as `python -m tools.link_check` or `python tools/link_check.py`.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core.config_loader import ConfigError, MavlinkConfig, load_settings
from core.logging_setup import close_logging, get_drone_clock, setup_logging
from flight.pixhawk_connection import (
    MAV_RESULT_NAMES,
    PixhawkConnection,
    PixhawkConnectionError,
)
from flight.telemetry import TelemetryService, TelemetrySnapshot, TelemetryStore

LOGGER = logging.getLogger("tools.link_check")

REQUIRED_MESSAGES = (
    "HEARTBEAT",
    "GLOBAL_POSITION_INT",
    "LOCAL_POSITION_NED",
    "ATTITUDE",
    "GPS_RAW_INT",
    "SYS_STATUS",
    "EKF_STATUS_REPORT",
)


def _fmt_opt(value: float | int | None, fmt: str = ".2f", suffix: str = "") -> str:
    if value is None:
        return "N/A"
    return f"{format(value, fmt)}{suffix}"


def format_snapshot(snap: TelemetrySnapshot) -> str:
    """Format a TelemetrySnapshot into a concise beginner-friendly status block."""
    hb = snap.heartbeat
    gps = snap.gps
    pos = snap.position
    att = snap.attitude
    bat = snap.battery
    ekf = snap.ekf
    fw = snap.autopilot_version

    mode_str = hb.mode if hb else "NONE"
    armed_str = ("YES" if hb.armed else "NO") if hb else "UNKNOWN"
    hb_age_str = _fmt_opt(snap.heartbeat_age_s, ".2f", "s")
    fw_str = fw.formatted if fw else "waiting..."

    if gps:
        gps_str = (
            f"{gps.fix_type_name} | sats={_fmt_opt(gps.satellites_visible, 'd')} "
            f"| hdop={_fmt_opt(gps.hdop, '.2f')}"
        )
    else:
        gps_str = "waiting..."

    if pos and pos.lat_deg is not None:
        global_str = (
            f"lat={pos.lat_deg:.7f}, lon={pos.lon_deg:.7f}, "
            f"rel_alt={_fmt_opt(pos.relative_alt_m, '.2f', 'm')}, "
            f"hdg={_fmt_opt(pos.heading_deg, '.1f', 'deg')}"
        )
    else:
        global_str = "waiting..."

    if pos and pos.north_m is not None:
        local_str = (
            f"N={_fmt_opt(pos.north_m, '.2f', 'm')}, "
            f"E={_fmt_opt(pos.east_m, '.2f', 'm')}, "
            f"D={_fmt_opt(pos.down_m, '.2f', 'm')}"
        )
    else:
        local_str = "waiting... (normal indoors without EKF origin)"

    if att:
        att_str = (
            f"roll={att.roll_deg:+.1f}deg, "
            f"pitch={att.pitch_deg:+.1f}deg, "
            f"yaw={att.yaw_deg:+.1f}deg"
        )
    else:
        att_str = "waiting..."

    if bat:
        bat_str = (
            f"{_fmt_opt(bat.voltage_v, '.2f', 'V')} | "
            f"{_fmt_opt(bat.current_a, '.2f', 'A')} | "
            f"rem={_fmt_opt(bat.remaining_pct, 'd', '%')}"
        )
    else:
        bat_str = "waiting..."

    if ekf:
        ekf_str = (
            f"flags=0x{ekf.flags:03X} "
            f"(att={ekf.attitude_ok}, velH={ekf.velocity_horiz_ok}, "
            f"posRel={ekf.pos_horiz_rel_ok}, posAbs={ekf.pos_horiz_abs_ok}, "
            f"altAbs={ekf.pos_vert_abs_ok})"
        )
    else:
        ekf_str = "waiting..."

    lines = [
        f"  Mode/Armed : {mode_str} | armed={armed_str} | hb_age={hb_age_str} | fw={fw_str}",
        f"  GPS        : {gps_str}",
        f"  Global Pos : {global_str}",
        f"  Local NED  : {local_str}",
        f"  Attitude   : {att_str}",
        f"  Battery    : {bat_str}",
        f"  EKF        : {ekf_str}",
    ]
    if snap.last_statustext:
        lines.append(f"  StatusText : {snap.last_statustext}")
    return "\n".join(lines)


def _print_summary(
    snap: TelemetrySnapshot,
    elapsed_s: float,
    mav_cfg: MavlinkConfig,
    ack_results: dict[str, int | None],
) -> None:
    print("\n" + "=" * 72)
    print(f"LINK CHECK SUMMARY (sampled {elapsed_s:.1f}s on {mav_cfg.port} @ {mav_cfg.baud} baud)")
    print("=" * 72)
    print(f"{'Message':<24} {'Req Hz':>8} {'ACK':>14} {'Count':>8} {'Meas Hz':>9}")
    print("-" * 72)

    all_names = list(mav_cfg.telemetry_rates_hz.keys())
    for req in REQUIRED_MESSAGES:
        if req not in all_names:
            all_names.append(req)

    missing_required: list[str] = []
    for name in all_names:
        req_hz = mav_cfg.telemetry_rates_hz.get(name, 0.0)
        ack_code = ack_results.get(name)
        ack_str = "NO_ACK" if ack_code is None else MAV_RESULT_NAMES.get(ack_code, str(ack_code))
        count = snap.message_counts.get(name, 0)
        meas_hz = count / max(elapsed_s, 0.1)
        print(f"{name:<24} {req_hz:>8.1f} {ack_str:>14} {count:>8d} {meas_hz:>9.2f}")
        if name in REQUIRED_MESSAGES and count == 0:
            missing_required.append(name)

    extra_msgs = [k for k in sorted(snap.message_counts) if k not in all_names]
    if extra_msgs:
        print("-" * 72)
        print("Other messages seen:", ", ".join(f"{k}({snap.message_counts[k]})" for k in extra_msgs))

    print("-" * 72)
    if not missing_required:
        print("RESULT: PASS - All 7 required telemetry streams were received.")
    else:
        print(f"RESULT: PARTIAL - Missing streams: {', '.join(missing_required)}")
        if "LOCAL_POSITION_NED" in missing_required:
            print(
                "  Hint: LOCAL_POSITION_NED is often silent indoors until GPS locks and sets EKF origin."
            )
        if any(ack_results.get(m) == 3 for m in missing_required):
            print(
                "  Hint: ArduPilot returned UNSUPPORTED for MAV_CMD_SET_MESSAGE_INTERVAL on some streams; "
                "check ArduCopter firmware version and SR2_* stream parameters."
            )
    print("=" * 72)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options for the Pixhawk link check."""
    parser = argparse.ArgumentParser(
        description="Read-only Pixhawk MAVLink link and telemetry check (Stage 2)."
    )
    parser.add_argument(
        "--config",
        default="config/settings.json",
        help="Path to settings.json (default: config/settings.json)",
    )
    parser.add_argument(
        "--port",
        default=None,
        help="Optional override for mavlink.port (e.g. /dev/serial0 or udp:127.0.0.1:14550)",
    )
    parser.add_argument(
        "--baud",
        type=int,
        default=None,
        help="Optional override for mavlink.baud (e.g. 921600 or 115200)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=10.0,
        help="How many seconds to sample live telemetry (default: 10.0)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the Stage 2 Pixhawk connection and telemetry check."""
    args = parse_args(argv)

    try:
        settings = load_settings(args.config)
    except ConfigError as exc:
        print(f"ERROR loading configuration: {exc}", file=sys.stderr)
        return 2

    mav_cfg = settings.mavlink
    if args.port is not None:
        mav_cfg = dataclasses.replace(mav_cfg, port=args.port)
    if args.baud is not None:
        mav_cfg = dataclasses.replace(mav_cfg, baud=args.baud)

    run_log = setup_logging(settings.logging, run_tag="link_check")
    print(f"Read-only Pixhawk link check starting (log: {run_log})")
    print("SAFETY: Read-only mode. No arming, no takeoff, no movement commands.")

    conn = PixhawkConnection(mav_cfg)
    store = TelemetryStore(clock=get_drone_clock())
    service = TelemetryService(conn, mav_cfg, store=store)

    ack_results: dict[str, int | None] = {}
    sample_start = time.monotonic()

    try:
        conn.connect()
        endpoint = conn.wait_for_heartbeat(on_other_message=store.handle_message)
        store.set_target_system(endpoint.system_id)
        conn.send_gcs_heartbeat()
        conn.request_autopilot_version()
        ack_results = conn.request_configured_telemetry_intervals(on_message=store.handle_message)

        service.start()
        sample_start = time.monotonic()
        end_time = sample_start + max(1.0, args.duration)

        while time.monotonic() < end_time:
            time.sleep(1.0)
            snap = store.get_snapshot()
            elapsed = time.monotonic() - sample_start
            print(f"\n--- Telemetry @ t=+{elapsed:.1f}s ---")
            print(format_snapshot(snap))

        final_snap = store.get_snapshot()
        elapsed_total = time.monotonic() - sample_start
        _print_summary(final_snap, elapsed_total, mav_cfg, ack_results)
        return 0 if final_snap.heartbeat is not None else 1

    except KeyboardInterrupt:
        print("\nInterrupted by user (Ctrl+C). Shutting down cleanly...")
        return 0
    except PixhawkConnectionError as exc:
        LOGGER.error("Pixhawk connection error: %s", exc)
        print(f"\nCONNECTION ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        LOGGER.exception("Unexpected error during link_check: %s", exc)
        print(f"\nUNEXPECTED ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        service.stop()
        conn.close()
        close_logging()


if __name__ == "__main__":
    raise SystemExit(main())
