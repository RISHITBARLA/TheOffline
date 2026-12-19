"""Strictly READ-ONLY Pixhawk failsafe parameter dumper for bench verification.

Reads the competition/bench failsafe parameters over MAVLink (`PARAM_REQUEST_READ`)
and saves both a human-readable text table and a JSON record without modifying
any parameter on the Pixhawk.

SAFETY: Strictly read-only. Never sends PARAM_SET, never arms, never commands flight.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core.config_loader import ConfigError, load_settings
from core.logging_setup import close_logging, get_drone_clock, setup_logging
from flight.pixhawk_connection import PixhawkConnection, PixhawkConnectionError
from flight.telemetry import TelemetryStore

LOGGER = logging.getLogger("tools.read_pixhawk_params")

BENCH_FAILSAFE_PARAMS: tuple[str, ...] = (
    "FS_THR_ENABLE",
    "FS_GCS_ENABLE",
    "FS_GCS_TIMEOUT",
    "FS_EKF_ACTION",
    "BATT_FS_LOW_ACT",
    "BATT_FS_CRT_ACT",
    "BATT_MONITOR",
    "BATT_VOLT_MULT",
    "BATT_LOW_VOLT",
    "BATT_CRT_VOLT",
    "BATT_LOW_TIMER",
    "BATT_LOW_MAH",
    "BATT_CRT_MAH",
    "FENCE_ENABLE",
    "FENCE_TYPE",
    "FENCE_RADIUS",
    "FENCE_ALT_MAX",
    "FENCE_ACTION",
    "FENCE_MARGIN",
    "FENCE_OPTIONS",
    "FENCE_ALT_MAX_TP",
    "GUID_TIMEOUT",
    "SYSID_MYGCS",
)

TELEM2_SERIAL_AND_MAV_PARAMS: tuple[str, ...] = (
    "AHRS_EKF_TYPE",
    "EK3_ENABLE",
    "EK3_SRC1_POSXY",
    "EK3_SRC1_VELXY",
    "EK3_SRC1_YAW",
    "EK3_GPS_CHECK",
    "GPS1_TYPE",
    "SERIAL0_PROTOCOL",
    "SERIAL1_PROTOCOL",
    "SERIAL2_PROTOCOL",
    "SERIAL2_BAUD",
    "MAV2_EXT_STAT",
    "MAV2_EXTRA1",
    "MAV2_EXTRA2",
    "MAV2_EXTRA3",
    "MAV2_POSITION",
    "MAV2_RAW_SENS",
    "MAV2_RC_CHAN",
    "MAV2_OPTIONS",
    "MAV3_EXT_STAT",
    "MAV3_EXTRA1",
    "MAV3_EXTRA2",
    "MAV3_EXTRA3",
    "MAV3_POSITION",
    "MAV3_RAW_SENS",
    "MAV3_RC_CHAN",
    "MAV3_OPTIONS",
    "SR2_EXT_STAT",
    "SR2_EXTRA1",
    "SR2_EXTRA2",
    "SR2_EXTRA3",
    "SR2_POSITION",
    "SR2_RAW_SENS",
    "SR2_RC_CHAN",
)

PARAM_DESCRIPTIONS: dict[str, str] = {
    "FS_THR_ENABLE": "RC throttle loss failsafe (0=Disabled, 1=RTL, 3=Land, 4=SmartRTL/RTL)",
    "FS_GCS_ENABLE": "GCS heartbeat failsafe (0=Disabled, 1=RTL, 5=Land)",
    "FS_GCS_TIMEOUT": "Seconds without GCS heartbeat before FS_GCS triggers",
    "FS_EKF_ACTION": "EKF failsafe action (1=Land, 2=AltHold, 3=Land even in Stabilize)",
    "BATT_FS_LOW_ACT": "Low battery failsafe action (0=None, 1=Land, 2=RTL)",
    "BATT_FS_CRT_ACT": "Critical battery failsafe action (0=None, 1=Land, 2=RTL)",
    "BATT_MONITOR": "Primary power monitor type",
    "BATT_VOLT_MULT": "Analog power monitor voltage multiplier",
    "BATT_LOW_VOLT": "Low pack voltage threshold (V)",
    "BATT_CRT_VOLT": "Critical pack voltage threshold (V)",
    "BATT_LOW_TIMER": "Low voltage delay (s)",
    "BATT_LOW_MAH": "Low remaining capacity threshold (mAh)",
    "BATT_CRT_MAH": "Critical remaining capacity threshold (mAh)",
    "FENCE_ENABLE": "ArduPilot onboard geofence enabled (0=Disabled, 1=Enabled)",
    "FENCE_TYPE": "Onboard fence bitmask (1=MaxAlt, 2=Circle, 3=MaxAlt+Circle, 4=Polygon)",
    "FENCE_RADIUS": "Onboard circular geofence radius in metres (>= 50 m recommended; must exceed Pi boundary & FENCE_MARGIN)",
    "FENCE_ALT_MAX": "Onboard max altitude fence in metres (should sit above Pi safety.max_altitude_m, e.g. 15 m vs 10 m)",
    "FENCE_ACTION": "Onboard fence breach action (0=ReportOnly, 1=RTL or Land, 4=Brake or Land)",
    "FENCE_MARGIN": "Onboard fence margin in metres (must be < FENCE_RADIUS)",
    "FENCE_OPTIONS": "Bit 0 restricts mode changes during fence breach recovery",
    "FENCE_ALT_MAX_TP": "Onboard max-alt reference (1 = above home)",
    "GUID_TIMEOUT": "Guided-mode velocity target timeout (seconds)",
    "SYSID_MYGCS": "Expected GCS MAVLink system ID (Pi uses settings.mavlink.source_system)",
    "SERIAL0_PROTOCOL": "USB/SERIAL0 protocol (2 = MAVLink 2)",
    "SERIAL1_PROTOCOL": "TELEM1/SERIAL1 protocol (2 = MAVLink 2)",
    "SERIAL2_PROTOCOL": "TELEM2/SERIAL2 protocol (must be 2 = MAVLink 2 for Pi)",
    "SERIAL2_BAUD": "TELEM2/SERIAL2 baud code (57 = 57600, 115 = 115200)",
    "MAV2_EXT_STAT": "ArduPilot 4.7 stream group 2 extended status Hz (SYS_STATUS / GPS / VFR)",
    "MAV2_EXTRA1": "ArduPilot 4.7 stream group 2 ATTITUDE Hz",
    "MAV2_EXTRA2": "ArduPilot 4.7 stream group 2 VFR_HUD Hz",
    "MAV2_EXTRA3": "ArduPilot 4.7 stream group 2 BATTERY_STATUS / EKF Hz",
    "MAV2_POSITION": "ArduPilot 4.7 stream group 2 GLOBAL_POSITION_INT / LOCAL_POSITION_NED Hz",
    "MAV2_RAW_SENS": "ArduPilot 4.7 stream group 2 raw IMU/pressure Hz",
    "MAV2_RC_CHAN": "ArduPilot 4.7 stream group 2 RC_CHANNELS Hz",
    "MAV2_OPTIONS": "ArduPilot 4.7 MAV2 options bitmask",
    "MAV3_EXT_STAT": "ArduPilot 4.7 TELEM2 (when MAV3) extended status Hz (SYS_STATUS / GPS)",
    "MAV3_EXTRA1": "ArduPilot 4.7 TELEM2 (when MAV3) ATTITUDE Hz",
    "MAV3_EXTRA2": "ArduPilot 4.7 TELEM2 (when MAV3) VFR_HUD Hz",
    "MAV3_EXTRA3": "ArduPilot 4.7 TELEM2 (when MAV3) BATTERY_STATUS / EKF Hz",
    "MAV3_POSITION": "ArduPilot 4.7 TELEM2 (when MAV3) GLOBAL_POSITION_INT / LOCAL_POSITION_NED Hz",
    "MAV3_RAW_SENS": "ArduPilot 4.7 TELEM2 (when MAV3) raw IMU/pressure Hz",
    "MAV3_RC_CHAN": "ArduPilot 4.7 TELEM2 (when MAV3) RC_CHANNELS Hz",
    "MAV3_OPTIONS": "ArduPilot 4.7 MAV3 options bitmask",
    "SR2_EXT_STAT": "Legacy pre-4.7 TELEM2 extended status Hz (replaced by MAVn_EXT_STAT in 4.7)",
    "SR2_EXTRA1": "Legacy pre-4.7 TELEM2 ATTITUDE Hz",
    "SR2_EXTRA2": "Legacy pre-4.7 TELEM2 VFR_HUD Hz",
    "SR2_EXTRA3": "Legacy pre-4.7 TELEM2 EKF Hz",
    "SR2_POSITION": "Legacy pre-4.7 TELEM2 position Hz",
    "SR2_RAW_SENS": "Legacy pre-4.7 TELEM2 raw sensors Hz",
    "SR2_RC_CHAN": "Legacy pre-4.7 TELEM2 RC channels Hz",
}


def identify_telem2_mav_prefix(records: Mapping[str, RecordedParam] | dict[str, RecordedParam]) -> tuple[str, list[str]]:
    """Determine which ArduPilot 4.7 MAVn_* (or legacy SR2_*) parameter prefix governs TELEM2/SERIAL2."""
    notes: list[str] = []
    has_mav3 = any(k.startswith("MAV3_") and records[k].found for k in records)
    has_mav2 = any(k.startswith("MAV2_") and records[k].found for k in records)
    has_sr2 = any(k.startswith("SR2_") and records[k].found for k in records)

    s0 = records.get("SERIAL0_PROTOCOL")
    s1 = records.get("SERIAL1_PROTOCOL")
    s2 = records.get("SERIAL2_PROTOCOL")
    if s2 and s2.found and s2.value is not None and int(round(s2.value)) not in (1, 2):
        notes.append(f"WARNING: SERIAL2_PROTOCOL={s2.formatted_value()} (expected 2 for MAVLink 2 on TELEM2).")

    if has_mav3 or has_mav2:
        # In ArduPilot 4.7+, MAVLink instances map sequentially across ports configured as MAVLink (1 or 2).
        mav_idx = 0
        for p_rec in (s0, s1):
            if p_rec is None or not p_rec.found or p_rec.value is None or int(round(p_rec.value)) in (1, 2):
                mav_idx += 1
        mav_idx += 1  # SERIAL2 slot
        prefix = f"MAV{min(3, max(1, mav_idx))}_"
        notes.append(
            f"ArduPilot 4.7+ detected: TELEM2 (SERIAL2) uses {prefix}* parameters "
            "(ArduPilot 4.7 renamed SRx_* -> 1-based MAVn_*)."
        )
        return prefix, notes

    if has_sr2:
        notes.append("Pre-4.7 firmware detected: TELEM2 uses legacy SR2_* stream parameters.")
        return "SR2_", notes

    notes.append("Could not detect MAVn_* or SR2_* stream parameters on Pixhawk.")
    return "MAV3_", notes


@dataclass(frozen=True)
class RecordedParam:
    """Single read-only MAVLink parameter value read from Pixhawk."""

    name: str
    found: bool
    value: float | None
    param_type: int | None
    description: str

    def formatted_value(self) -> str:
        """Render integer-like values without trailing .0, or MISSING if absent."""
        if not self.found or self.value is None:
            return "MISSING"
        if abs(self.value - round(self.value)) < 1e-6:
            return str(int(round(self.value)))
        return f"{self.value:.3f}".rstrip("0").rstrip(".")


def _decode_param_id(raw_id: Any) -> str:
    if isinstance(raw_id, bytes):
        text = raw_id.decode("ascii", errors="replace")
    else:
        text = str(raw_id)
    return text.split("\x00", 1)[0].strip().upper()


def read_parameters(
    conn: PixhawkConnection,
    store: TelemetryStore,
    param_names: Sequence[str] = BENCH_FAILSAFE_PARAMS,
    retries: int = 3,
    per_param_timeout_s: float = 0.6,
) -> dict[str, RecordedParam]:
    """Read `param_names` via MAVLink PARAM_REQUEST_READ without changing any parameter."""
    targets = [p.strip().upper() for p in param_names]
    pending = set(targets)
    received: dict[str, tuple[float, int]] = {}

    for attempt in range(1, max(1, retries) + 1):
        if not pending:
            break
        LOGGER.debug("Requesting %d parameter(s) (attempt %d/%d)...", len(pending), attempt, retries)
        for name in targets:
            if name not in pending:
                continue
            conn.request_param_read(name)
            deadline = time.monotonic() + per_param_timeout_s
            while time.monotonic() < deadline and name in pending:
                msg = conn.receive_message(timeout_s=min(0.1, max(0.02, deadline - time.monotonic())))
                if msg is None:
                    continue
                mtype = msg.get_type()
                if mtype == "PARAM_VALUE":
                    pid = _decode_param_id(getattr(msg, "param_id", ""))
                    val = float(msg.param_value)
                    ptype = int(getattr(msg, "param_type", 9))
                    if pid:
                        received[pid] = (val, ptype)
                        pending.discard(pid)
                elif mtype != "BAD_DATA":
                    store.handle_message(msg)

    records: dict[str, RecordedParam] = {}
    for name in targets:
        if name in received:
            val, ptype = received[name]
            records[name] = RecordedParam(
                name=name,
                found=True,
                value=val,
                param_type=ptype,
                description=PARAM_DESCRIPTIONS.get(name, ""),
            )
        else:
            records[name] = RecordedParam(
                name=name,
                found=False,
                value=None,
                param_type=None,
                description=PARAM_DESCRIPTIONS.get(name, ""),
            )
    return records


def assess_bench_params(
    records: dict[str, RecordedParam],
    expected_gcs_sysid: int,
    pi_max_altitude_m: float | None = None,
) -> list[str]:
    """Return read-only advisory notes about recorded failsafe parameter values."""
    notes: list[str] = []
    for name, rec in records.items():
        if not rec.found:
            notes.append(f"NOTE: {name} was not returned by autopilot (check firmware version or retry).")

    for key, label in (
        ("FS_THR_ENABLE", "RC throttle failsafe"),
        ("FS_GCS_ENABLE", "GCS heartbeat failsafe"),
        ("BATT_FS_LOW_ACT", "Low-battery failsafe action"),
        ("FENCE_ENABLE", "ArduPilot onboard geofence"),
    ):
        rec = records.get(key)
        if rec is not None and rec.found and rec.value is not None and rec.value == 0:
            notes.append(f"WARNING: {key}=0 ({label} is currently DISABLED on Pixhawk).")

    fence_en = records.get("FENCE_ENABLE")
    if fence_en is not None and fence_en.found and fence_en.value is not None and int(round(fence_en.value)) == 1:
        f_type = records.get("FENCE_TYPE")
        if f_type is not None and f_type.found and f_type.value is not None:
            ftype_i = int(round(f_type.value))
            if (ftype_i & 3) != 3:
                notes.append(
                    f"WARNING: FENCE_TYPE={ftype_i} does not enable both MaxAlt (1) and Circle (2) (recommended: 3)."
                )

        f_act = records.get("FENCE_ACTION")
        if f_act is not None and f_act.found and f_act.value is not None and int(round(f_act.value)) == 0:
            notes.append("WARNING: FENCE_ACTION=0 (Report Only). Verify the required breach response.")

        f_rad = records.get("FENCE_RADIUS")
        f_mar = records.get("FENCE_MARGIN")
        if f_rad is not None and f_rad.found and f_rad.value is not None:
            if f_rad.value <= 30.0:
                notes.append(
                    f"WARNING: FENCE_RADIUS={f_rad.formatted_value()}m is <= 30m (recommend >= 50m so Pi geofence stops first)."
                )
            elif f_rad.value < 50.0:
                notes.append(
                    f"NOTE: FENCE_RADIUS={f_rad.formatted_value()}m is < 50m (50m+ recommended for ArduCopter circle fence)."
                )
            if f_mar is not None and f_mar.found and f_mar.value is not None and f_mar.value >= f_rad.value:
                notes.append(
                    f"WARNING: FENCE_MARGIN={f_mar.formatted_value()}m must be smaller than FENCE_RADIUS={f_rad.formatted_value()}m."
                )

        f_alt = records.get("FENCE_ALT_MAX")
        if f_alt is not None and f_alt.found and f_alt.value is not None and pi_max_altitude_m is not None:
            if f_alt.value <= pi_max_altitude_m:
                notes.append(
                    f"WARNING: FENCE_ALT_MAX={f_alt.formatted_value()}m <= Pi safety.max_altitude_m={pi_max_altitude_m:.1f}m "
                    "(Pixhawk hard fence would trigger before Pi altitude clamp; keep FENCE_ALT_MAX >= Pi max + 5m)."
                )

        f_opt = records.get("FENCE_OPTIONS")
        if f_opt is not None and f_opt.found and f_opt.value is not None:
            if int(round(f_opt.value)) & 1:
                notes.append(
                    f"WARNING: FENCE_OPTIONS={f_opt.formatted_value()} has bit 0 set (disables mode change on breach; leave bit 0 OFF)."
                )

        f_alt_tp = records.get("FENCE_ALT_MAX_TP")
        if f_alt_tp is not None and f_alt_tp.found and f_alt_tp.value is not None:
            if int(round(f_alt_tp.value)) != 1:
                notes.append(
                    f"NOTE: FENCE_ALT_MAX_TP={f_alt_tp.formatted_value()} (default 1 = above home)."
                )

    sysid_rec = records.get("SYSID_MYGCS")
    if sysid_rec and sysid_rec.found and sysid_rec.value is not None:
        if int(round(sysid_rec.value)) != expected_gcs_sysid:
            notes.append(
                f"WARNING: SYSID_MYGCS={sysid_rec.formatted_value()} != Pi settings.mavlink.source_system={expected_gcs_sysid}."
            )
    return notes


def format_param_report(
    records: dict[str, RecordedParam],
    notes: Sequence[str],
    timestamp_str: str,
    port: str,
    baud: int,
) -> str:
    """Format recorded failsafe parameters into a readable Markdown/text table."""
    lines = [
        f"# Pixhawk Bench Failsafe Parameter Snapshot",
        f"- Recorded: `{timestamp_str}`",
        f"- Link: `{port}` @ `{baud}` baud (READ-ONLY)",
        "",
        "| Parameter | Value | Meaning / Safe Notes |",
        "|---|---:|---|",
    ]
    for rec in records.values():
        lines.append(f"| `{rec.name}` | `{rec.formatted_value()}` | {rec.description} |")
    if notes:
        lines.append("")
        lines.append("## Advisory Warnings (No Parameters Were Modified)")
        for note in notes:
            lines.append(f"- {note}")
    lines.append("")
    return "\n".join(lines)


def write_param_files(
    records: dict[str, RecordedParam],
    notes: Sequence[str],
    output_path: Path,
    timestamp_str: str,
    port: str,
    baud: int,
) -> tuple[Path, Path]:
    """Write Markdown/text report to `output_path` and companion JSON next to it."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_text = format_param_report(records, notes, timestamp_str, port, baud)
    output_path.write_text(report_text, encoding="utf-8")

    json_path = output_path.with_suffix(".json")
    payload = {
        "recorded_at": timestamp_str,
        "port": port,
        "baud": baud,
        "read_only": True,
        "parameters": {
            name: {
                "found": rec.found,
                "value": rec.value,
                "formatted": rec.formatted_value(),
                "param_type": rec.param_type,
                "description": rec.description,
            }
            for name, rec in records.items()
        },
        "advisory_notes": list(notes),
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path, json_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for read-only Pixhawk parameter recording."""
    parser = argparse.ArgumentParser(
        description="Read-only Pixhawk failsafe parameter recorder (never modifies parameters)."
    )
    parser.add_argument("--config", default="config/settings.json", help="Path to settings.json")
    parser.add_argument("--port", default=None, help="Override MAVLink port/URI")
    parser.add_argument("--baud", type=int, default=None, help="Override baud rate")
    parser.add_argument(
        "--output",
        default="logs/pixhawk_failsafe_params.md",
        help="Output Markdown/text path (companion .json saved alongside)",
    )
    parser.add_argument(
        "--telem-streams",
        action="store_true",
        help="Also read ArduPilot 4.7 MAV2_*/MAV3_* (and legacy SR2_*) TELEM2 stream parameters",
    )
    parser.add_argument("--retries", type=int, default=3, help="Read retries per parameter (default: 3)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Connect read-only to Pixhawk, read failsafe params, print, and write report."""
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
    run_log = setup_logging(settings.logging, run_tag="read_params")
    print(f"READ-ONLY Pixhawk parameter reader starting on {mav_cfg.port} @ {mav_cfg.baud} (log: {run_log.name})")

    conn = PixhawkConnection(mav_cfg)
    store = TelemetryStore(clock=get_drone_clock())
    try:
        conn.connect()
        endpoint = conn.wait_for_heartbeat(on_other_message=store.handle_message)
        store.set_target_system(endpoint.system_id)
        param_list = list(BENCH_FAILSAFE_PARAMS)
        if args.telem_streams:
            for pname in TELEM2_SERIAL_AND_MAV_PARAMS:
                if pname not in param_list:
                    param_list.append(pname)
        records = read_parameters(conn, store, param_list, retries=args.retries)
        notes = assess_bench_params(
            {k: records[k] for k in BENCH_FAILSAFE_PARAMS if k in records},
            expected_gcs_sysid=mav_cfg.source_system,
            pi_max_altitude_m=settings.safety.max_altitude_m,
        )
        if args.telem_streams:
            prefix, mav_notes = identify_telem2_mav_prefix(records)
            notes.extend(mav_notes)
            notes.append(f"Active TELEM2 stream prefix resolved as: {prefix}*")
        ts_str = get_drone_clock().format_timestamp()

        out_path = Path(args.output)
        if not out_path.is_absolute():
            out_path = settings.project_root / out_path
        md_file, json_file = write_param_files(records, notes, out_path, ts_str, mav_cfg.port, mav_cfg.baud)

        print("\n" + format_param_report(records, notes, ts_str, mav_cfg.port, mav_cfg.baud))
        print(f"Saved parameter report to:\n  - {md_file}\n  - {json_file}")
        return 0
    except PixhawkConnectionError as exc:
        print(f"CONNECTION ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        conn.close()
        close_logging()


if __name__ == "__main__":
    raise SystemExit(main())
