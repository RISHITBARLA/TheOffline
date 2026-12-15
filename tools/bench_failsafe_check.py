"""Strictly READ-ONLY real-Pixhawk bench failsafe observer (PROPS OFF).

Connects to the Pixhawk, streams live telemetry (mode, armed state, GPS fix,
battery voltage vs derived config reserve, heartbeat age), evaluates the Pi-side
FailsafeWatchdog passively, and prints/logs every state change and Pixhawk
STATUSTEXT immediately with a monotonic/Pixhawk/GPS timestamp.

Use this while props are REMOVED to verify what both the Pixhawk (ArduCopter 4.7.2)
and the Pi do when you:
  1. Switch off the RC transmitter
  2. Flip the RC mode switch out of GUIDED
  3. Unplug the Pi TELEM2 UART wire (and plug it back in)
  4. Unplug the GPS module
  5. Drop battery voltage below the derived 3S reserve

SAFETY: Strictly read-only. NEVER arms, NEVER takes off, NEVER changes parameters,
and NEVER sends movement or mode commands.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core.config_loader import ConfigError, MavlinkConfig, SafetyConfig, load_settings
from core.logging_setup import DroneClock, close_logging, get_drone_clock, setup_logging
from flight.failsafe import FailsafeWatchdog
from flight.pixhawk_connection import PixhawkConnection, PixhawkConnectionError
from flight.telemetry import TelemetryService, TelemetrySnapshot, TelemetryStore
from mission.mission_states import MissionState

LOGGER = logging.getLogger("tools.bench_failsafe_check")


class BenchStateTracker:
    """Detects and formats telemetry, watchdog, and STATUSTEXT transitions for bench logs."""

    def __init__(
        self,
        safety_cfg: SafetyConfig,
        mavlink_cfg: MavlinkConfig,
        clock: DroneClock | None = None,
    ) -> None:
        self._safety = safety_cfg
        self._mav = mavlink_cfg
        self._clock = clock if clock is not None else get_drone_clock()
        self._watchdog = FailsafeWatchdog(safety_cfg, mavlink_cfg)

        self._guided_observed = False
        self._last_mode: str | None = None
        self._last_armed: bool | None = None
        self._last_hb_lost: bool | None = None
        self._last_gps_fix: int | None = None
        self._last_gps_sats: int | None = None
        self._last_gps_stale: bool | None = None
        self._last_ekf_ok: tuple[bool, bool] | None = None
        self._last_batt_low: bool | None = None
        self._last_batt_v: float | None = None
        self._last_wd_key: tuple[bool, str, str] | None = None
        self._seen_statustext_count = 0

    def update(
        self,
        snap: TelemetrySnapshot,
        statustexts: list[str] | None = None,
        now_mono: float | None = None,
    ) -> list[str]:
        """Compare `snap` against previous state and return timestamped change messages."""
        now = time.monotonic() if now_mono is None else now_mono
        ts = self._clock.format_timestamp()
        events: list[str] = []

        hb = snap.heartbeat
        mode = hb.mode if hb is not None else None
        armed = hb.armed if hb is not None else None
        hb_lost = (
            hb is None
            or snap.heartbeat_age_s is None
            or snap.heartbeat_age_s > self._mav.heartbeat_timeout_s
        )

        # 1. Heartbeat link loss / recovery
        if self._last_hb_lost is not None and hb_lost != self._last_hb_lost:
            if hb_lost:
                age_s = f"{snap.heartbeat_age_s:.2f}s" if snap.heartbeat_age_s is not None else "NONE"
                events.append(
                    f"[CHANGE {ts}] HEARTBEAT LOST (age={age_s} > {self._mav.heartbeat_timeout_s:.1f}s) "
                    "— Pixhawk cable unplugged or link down!"
                )
            else:
                events.append(
                    f"[CHANGE {ts}] HEARTBEAT RECOVERED (mode={mode}, armed={'YES' if armed else 'NO'})"
                )
        self._last_hb_lost = hb_lost

        # 2. Mode transitions & passive watchdog GUIDED arming
        if mode != self._last_mode:
            if self._last_mode is None:
                events.append(f"[CHANGE {ts}] INITIAL MODE: {mode}")
            else:
                events.append(f"[CHANGE {ts}] MODE CHANGED: {self._last_mode} -> {mode}")

            if mode == self._safety.guided_mode_name:
                if self._guided_observed:
                    self._watchdog.reset()
                    self._last_wd_key = None
                    events.append(
                        f"[CHANGE {ts}] Re-entered {self._safety.guided_mode_name} "
                        "(bench watchdog reset for next test; real flight latches EMERGENCY permanently)"
                    )
                else:
                    events.append(
                        f"[CHANGE {ts}] Entered {self._safety.guided_mode_name} "
                        "(passive bench watchdog active — read-only, zero commands sent)"
                    )
                self._guided_observed = True
            self._last_mode = mode

        # 3. Armed / Disarmed transitions
        if armed is not None and armed != self._last_armed:
            state_lbl = "ARMED (CONFIRM PROPS REMOVED!)" if armed else "DISARMED"
            if self._last_armed is None:
                events.append(f"[CHANGE {ts}] INITIAL ARMED STATE: {state_lbl}")
            else:
                events.append(f"[CHANGE {ts}] ARMED STATE CHANGED: {state_lbl}")
            self._last_armed = armed

        # 4. GPS status & staleness
        gps = snap.gps
        gps_stale = (
            gps is None or (now - gps.timestamp_mono) > self._safety.telemetry_stale_timeout_s
        )
        if self._last_gps_stale is not None and gps_stale != self._last_gps_stale:
            if gps_stale:
                events.append(
                    f"[CHANGE {ts}] GPS TELEMETRY STALE/LOST (> {self._safety.telemetry_stale_timeout_s:.1f}s without GPS_RAW_INT)"
                )
            else:
                events.append(
                    f"[CHANGE {ts}] GPS TELEMETRY RECOVERED (fix={gps.fix_type_name if gps else 'NONE'}, sats={gps.satellites_visible if gps else '?'})"
                )
        self._last_gps_stale = gps_stale

        if gps is not None:
            if self._last_gps_fix is None or gps.fix_type != self._last_gps_fix:
                events.append(
                    f"[CHANGE {ts}] GPS FIX: {gps.fix_type_name} (sats={gps.satellites_visible}, hdop={gps.hdop})"
                )
                self._last_gps_fix = gps.fix_type
            sats = gps.satellites_visible
            if sats is not None and (
                self._last_gps_sats is None
                or abs(sats - self._last_gps_sats) >= 2
                or (sats < self._safety.min_satellites <= self._last_gps_sats)
                or (sats >= self._safety.min_satellites > self._last_gps_sats)
            ):
                if self._last_gps_sats is not None:
                    events.append(
                        f"[CHANGE {ts}] GPS SATELLITES: {self._last_gps_sats} -> {sats} (fix={gps.fix_type_name})"
                    )
                self._last_gps_sats = sats

        # 5. EKF health changes
        ekf = snap.ekf
        if ekf is not None:
            ekf_pair = (ekf.attitude_ok, ekf.pos_horiz_abs_ok)
            if self._last_ekf_ok is not None and ekf_pair != self._last_ekf_ok:
                events.append(
                    f"[CHANGE {ts}] EKF HEALTH CHANGED: attitude_ok={ekf.attitude_ok}, "
                    f"pos_horiz_abs_ok={ekf.pos_horiz_abs_ok} (flags=0x{ekf.flags:03X})"
                )
            self._last_ekf_ok = ekf_pair

        # 6. Battery voltage / reserve threshold transitions
        bat = snap.battery
        if bat is not None and bat.voltage_v is not None and bat.voltage_v > 0.0:
            res_v = self._safety.min_battery_voltage_v
            batt_low = bool(res_v is not None and bat.voltage_v <= res_v)
            if self._last_batt_low is not None and batt_low != self._last_batt_low:
                tag = "LOW_RESERVE_BREACHED" if batt_low else "RECOVERED_ABOVE_RESERVE"
                events.append(
                    f"[CHANGE {ts}] BATTERY {tag}: {bat.voltage_v:.2f}V (reserve={res_v:.2f}V)"
                )
            elif self._last_batt_v is not None and abs(bat.voltage_v - self._last_batt_v) >= 0.30:
                events.append(f"[CHANGE {ts}] BATTERY VOLTAGE: {self._last_batt_v:.2f}V -> {bat.voltage_v:.2f}V")
            self._last_batt_low = batt_low
            self._last_batt_v = bat.voltage_v

        # 7. Passive FailsafeWatchdog evaluation
        eval_state = MissionState.SEARCHING if self._guided_observed else MissionState.READY
        decision = self._watchdog.evaluate(snap, eval_state, now_mono=now)
        wd_key = (decision.triggered, decision.reason.value, decision.action.value)
        if wd_key != self._last_wd_key:
            if decision.triggered:
                events.append(
                    f"[CHANGE {ts}] PI WATCHDOG TRIGGERED [{decision.reason.value} -> {decision.action.value}]: "
                    f"{decision.detail}"
                )
            elif self._last_wd_key is not None and self._last_wd_key[0]:
                events.append(f"[CHANGE {ts}] PI WATCHDOG CLEARED: OK")
            self._last_wd_key = wd_key

        # 8. Pixhawk STATUSTEXT messages (Radio Failsafe, GCS Failsafe, GPS/EKF notices)
        if statustexts is not None and len(statustexts) > self._seen_statustext_count:
            for msg_text in statustexts[self._seen_statustext_count :]:
                events.append(f"[PIXHAWK {ts}] STATUSTEXT: {msg_text}")
            self._seen_statustext_count = len(statustexts)

        return events

    def format_status_line(self, snap: TelemetrySnapshot, now_mono: float | None = None) -> str:
        """Render a concise one-line live telemetry summary for periodic printing."""
        now = time.monotonic() if now_mono is None else now_mono
        hb = snap.heartbeat
        mode = hb.mode if hb else "NONE"
        armed = "ARMED" if (hb and hb.armed) else "DISARMED"

        gps = snap.gps
        if gps is None:
            gps_str = "NONE"
        else:
            stale = (now - gps.timestamp_mono) > self._safety.telemetry_stale_timeout_s
            sats = "?" if gps.satellites_visible is None else str(gps.satellites_visible)
            hdop = "?" if gps.hdop is None else f"{gps.hdop:.1f}"
            gps_str = f"{gps.fix_type_name}{'(STALE)' if stale else ''}(sats={sats},hdop={hdop})"

        bat = snap.battery
        res_v = self._safety.min_battery_voltage_v
        if bat is None or bat.voltage_v is None:
            batt_str = "NONE"
        else:
            rem = f",{bat.remaining_pct}%" if bat.remaining_pct is not None else ""
            res_note = f"/res={res_v:.2f}V" if res_v is not None else ""
            batt_str = f"{bat.voltage_v:.2f}V{res_note}{rem}"

        hb_age = snap.heartbeat_age_s
        hb_str = "NONE" if hb_age is None else f"{hb_age:.2f}s"
        wd = self._watchdog.last_decision
        wd_str = f"{wd.reason.value}->{wd.action.value}" if wd.triggered else "OK"

        return (
            f"MODE={mode:<9} | ARM={armed:<8} | GPS={gps_str:<26} | "
            f"BATT={batt_str:<18} | HB_AGE={hb_str:<6} | PI_WD={wd_str}"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the read-only real-Pixhawk bench failsafe observer."""
    parser = argparse.ArgumentParser(
        description="Read-only Pixhawk bench failsafe observer (PROPS OFF)."
    )
    parser.add_argument("--config", default="config/settings.json", help="Path to settings.json")
    parser.add_argument("--port", default=None, help="Override MAVLink port/URI")
    parser.add_argument("--baud", type=int, default=None, help="Override baud rate")
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="Run duration in seconds (0 = run continuously until Ctrl+C)",
    )
    parser.add_argument(
        "--status-interval",
        type=float,
        default=2.0,
        help="Periodic telemetry summary interval in seconds (default: 2.0)",
    )
    parser.add_argument(
        "--no-gcs-heartbeat",
        action="store_true",
        help="Disable 1 Hz Pi GCS HEARTBEAT (pure passive listen; Pixhawk FS_GCS will not see Pi)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run read-only live bench failsafe monitor and event logger."""
    args = parse_args(argv)
    try:
        settings = load_settings(args.config)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    mav_cfg = dataclasses.replace(
        settings.mavlink,
        port=args.port if args.port is not None else settings.mavlink.port,
        baud=args.baud if args.baud is not None else settings.mavlink.baud,
    )
    run_log = setup_logging(settings.logging, run_tag="bench_failsafe")
    print("=" * 84)
    print("REAL-PIXHAWK BENCH FAILSAFE MONITOR (STRICTLY READ-ONLY)")
    print("WARNING: VERIFY ALL PROPELLERS ARE REMOVED BEFORE POWERING BATTERY!")
    print(f"Port: {mav_cfg.port} @ {mav_cfg.baud} baud | Log: {run_log.name}")
    print(
        f"Battery config: {settings.safety.battery_cells}S {settings.safety.battery_capacity_mah}mAh | "
        f"Derived reserve={settings.safety.min_battery_voltage_v}V | HB timeout={mav_cfg.heartbeat_timeout_s}s"
    )
    print(
        "GCS heartbeat: "
        + ("DISABLED (pure passive)" if args.no_gcs_heartbeat else f"ACTIVE ({mav_cfg.gcs_heartbeat_hz:.1f} Hz, sysid={mav_cfg.source_system})")
    )
    print("Press Ctrl+C to stop.")
    print("=" * 84)

    conn = PixhawkConnection(mav_cfg)
    store = TelemetryStore(clock=get_drone_clock())
    service = TelemetryService(
        conn,
        mav_cfg,
        store=store,
        enable_gcs_heartbeat=not args.no_gcs_heartbeat,
    )
    tracker = BenchStateTracker(settings.safety, mav_cfg, clock=get_drone_clock())

    try:
        conn.connect()
        endpoint = conn.wait_for_heartbeat(on_other_message=store.handle_message)
        store.set_target_system(endpoint.system_id)
        if not args.no_gcs_heartbeat:
            conn.send_gcs_heartbeat()
        conn.request_configured_telemetry_intervals(on_message=store.handle_message)
        conn.request_autopilot_version()

        service.start()

        start_mono = time.monotonic()
        last_status = 0.0
        while args.duration <= 0.0 or (time.monotonic() - start_mono) < args.duration:
            now = time.monotonic()
            snap = store.get_snapshot()
            events = tracker.update(snap, store.recent_statustexts(), now_mono=now)
            for evt in events:
                LOGGER.warning("%s", evt)
                print(evt)

            if (now - last_status) >= max(0.2, args.status_interval):
                line = tracker.format_status_line(snap, now_mono=now)
                LOGGER.info("STATUS: %s", line)
                print(f"[{get_drone_clock().format_timestamp()}] {line}")
                last_status = now

            time.sleep(0.1)

        return 0
    except KeyboardInterrupt:
        print("\nStopped by user (Ctrl+C).")
        return 0
    except PixhawkConnectionError as exc:
        print(f"CONNECTION ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        service.stop()
        conn.close()
        close_logging()


if __name__ == "__main__":
    raise SystemExit(main())
