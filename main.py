"""Entrypoint skeleton for the autonomous search-and-detect drone software.

Stage 1-2 status:
- Loads and validates configuration files (marking competition unknowns as TODO).
- Initializes offline-safe logging (monotonic + Pixhawk timestamps, no Pi RTC assumed).
- Does NOT arm, take off, or send any flight movement commands.

Autonomous mission orchestration will be wired here in Stage 8 after each
subsystem is verified in isolation and in ArduPilot SITL.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from core.config_loader import ConfigError, load_secondary_configs, load_settings
from core.logging_setup import close_logging, setup_logging

LOGGER = logging.getLogger("main")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the main drone application."""
    parser = argparse.ArgumentParser(
        description="Offline autonomous search-and-detect drone (Stage 1-2 skeleton)."
    )
    parser.add_argument(
        "--config",
        default="config/settings.json",
        help="Path to settings.json (default: config/settings.json)",
    )
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="Validate config files, report remaining TODO fields, and exit.",
    )
    return parser.parse_args(argv)


def _find_pending_todos(settings_dict: dict) -> list[str]:
    """Identify secondary config fields still set to null/empty TODO placeholders."""
    pending: list[str] = []
    boundary = settings_dict["boundary"]
    if boundary.get("shape") is None:
        pending.append("config/boundary.json -> shape ('polygon' or 'circle')")
    qr_rule = settings_dict["qr_rule"]
    if qr_rule.get("regex") is None:
        pending.append("config/qr_rule.json -> regex (two-digit extraction pattern)")
    calib = settings_dict["camera_calib"]
    if calib.get("camera_matrix") is None:
        pending.append("config/camera_calib.json -> camera_matrix (run Stage 3/calib)")
    return pending


def main(argv: list[str] | None = None) -> int:
    """Validate configuration and offline logging without initiating flight."""
    args = parse_args(argv)

    try:
        settings = load_settings(args.config)
        secondary = load_secondary_configs(settings)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    run_log = setup_logging(settings.logging, run_tag="startup")
    try:
        LOGGER.info("Loaded settings from %s", settings.settings_path)
        LOGGER.info(
            "MAVLink configured: port=%s, baud=%d, offline_only=%s, require_guided_mode=%s",
            settings.mavlink.port,
            settings.mavlink.baud,
            settings.project.offline_only,
            settings.safety.require_guided_mode,
        )

        pending = _find_pending_todos(secondary)
        if settings.safety.max_horizontal_speed_mps is None:
            pending.append("config/settings.json -> safety.max_horizontal_speed_mps")
        if settings.safety.max_altitude_m is None:
            pending.append("config/settings.json -> safety.max_altitude_m")
        if settings.navigation.search_altitude_m is None:
            pending.append("config/settings.json -> navigation.search_altitude_m")

        for item in pending:
            LOGGER.warning("Pending TODO config: %s", item)

        print(f"Config and offline logging OK (log file: {Path(run_log).name}).")
        if pending:
            print("Pending TODO items before later flight stages:")
            for item in pending:
                print(f"  - {item}")

        if not args.check_config:
            print(
                "Stage 1-2 skeleton active. For Pixhawk link verification run:\n"
                "  python -m tools.link_check"
            )
        return 0
    finally:
        close_logging()


if __name__ == "__main__":
    raise SystemExit(main())
