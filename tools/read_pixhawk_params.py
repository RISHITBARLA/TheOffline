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
from typing import Any, Sequence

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
    "FENCE_ENABLE",
    "FENCE_TYPE",
    "FENCE_ACTION",
    "GUID_TIMEOUT",
    "SYSID_MYGCS",
)

PARAM_DESCRIPTIONS: dict[str, str] = {
    "FS_THR_ENABLE": "RC throttle loss failsafe (0=Disabled, 1=RTL, 3=Land, 4=SmartRTL/RTL)",
    "FS_GCS_ENABLE": "GCS heartbeat failsafe (0=Disabled, 1=RTL, 5=Land)",
    "FS_GCS_TIMEOUT": "Seconds without GCS heartbeat before FS_GCS triggers",
    "FS_EKF_ACTION": "EKF failsafe action (1=Land, 2=AltHold, 3=Land even in Stabilize)",
    "BATT_FS_LOW_ACT": "Low battery failsafe action (0=None, 1=Land, 2=RTL)",
    "BATT_FS_CRT_ACT": "Critical battery failsafe action (0=None, 1=Land, 2=RTL)",
    "FENCE_ENABLE": "ArduPilot onboard geofence enabled (0=Disabled, 1=Enabled)",
    "FENCE_TYPE": "Onboard fence bitmask (1=MaxAlt, 2=Circle, 4=Polygon)",
    "FENCE_ACTION": "Onboard fence breach action (1=RTL/Land, 4=Brake/Land)",
    "GUID_TIMEOUT": "Guided-mode velocity target timeout (seconds)",
    "SYSID_MYGCS": "Expected GCS MAVLink system ID (Pi uses settings.mavlink.source_system)",
}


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


def assess_bench_params(records: dict[str, RecordedParam], expected_gcs_sysid: int) -> list[str]:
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
        records = read_parameters(conn, store, BENCH_FAILSAFE_PARAMS, retries=args.retries)
        notes = assess_bench_params(records, expected_gcs_sysid=mav_cfg.source_system)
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
