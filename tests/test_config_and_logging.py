"""Unit tests for Stage 1 configuration loading and offline-safe logging."""

from __future__ import annotations

import json
import logging
import tempfile
import unittest
from pathlib import Path

from core.config_loader import ConfigError, load_secondary_configs, load_settings
from core.logging_setup import DroneClock, close_logging, setup_logging


class ConfigAndLoggingTest(unittest.TestCase):
    """Verify settings validation, TODO preservation, and RTC-less logging."""

    def test_load_default_repo_settings(self) -> None:
        settings = load_settings("config/settings.json")
        self.assertEqual(settings.mavlink.port, "/dev/serial0")
        self.assertEqual(settings.mavlink.baud, 57600)
        self.assertTrue(settings.project.offline_only)
        self.assertTrue(settings.safety.require_guided_mode)
        self.assertIn("GLOBAL_POSITION_INT", settings.mavlink.telemetry_rates_hz)
        self.assertIn("EKF_STATUS_REPORT", settings.mavlink.telemetry_rates_hz)
        self.assertEqual(settings.safety.battery_cells, 3)
        self.assertEqual(settings.safety.battery_capacity_mah, 5200)
        self.assertAlmostEqual(settings.safety.min_battery_voltage_v or 0.0, 10.5, places=2)
        self.assertAlmostEqual(settings.safety.battery_full_voltage_v or 0.0, 12.6, places=2)
        self.assertEqual(settings.safety.max_horizontal_speed_mps, 3.0)
        self.assertEqual(settings.safety.max_vertical_speed_mps, 1.5)
        self.assertEqual(settings.safety.min_altitude_m, 1.5)
        self.assertEqual(settings.safety.max_altitude_m, 20.0)
        self.assertEqual(settings.navigation.boundary_margin_m, 2.0)
        self.assertEqual(settings.navigation.search_altitude_m, 5.5)
        self.assertEqual(settings.navigation.search_speed_mps, 2.0)

        secondary = load_secondary_configs(settings)
        self.assertIsNone(secondary["boundary"]["shape"])
        self.assertEqual(secondary["qr_rule"]["regex"], r"^(\d{2})$")
        self.assertIsNone(secondary["camera_calib"]["camera_matrix"])

    def test_rejects_non_offline_or_disabled_guided_guard(self) -> None:
        repo_settings = json.loads(Path("config/settings.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / "settings.json"

            bad_offline = json.loads(json.dumps(repo_settings))
            bad_offline["project"]["offline_only"] = False
            cfg_path.write_text(json.dumps(bad_offline), encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_settings(cfg_path, project_root=root)

            bad_guided = json.loads(json.dumps(repo_settings))
            bad_guided["safety"]["require_guided_mode"] = False
            cfg_path.write_text(json.dumps(bad_guided), encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_settings(cfg_path, project_root=root)

            bad_baud = json.loads(json.dumps(repo_settings))
            bad_baud["mavlink"]["baud"] = -115200
            cfg_path.write_text(json.dumps(bad_baud), encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_settings(cfg_path, project_root=root)

    def test_drone_clock_and_sequential_run_logs(self) -> None:
        clock = DroneClock()
        ts_initial = clock.format_timestamp()
        self.assertIn("mono=+", ts_initial)
        self.assertIn("px_boot=NONE", ts_initial)
        self.assertIn("gps=UNSYNCED", ts_initial)

        clock.update_pixhawk_boot_ms(4200)
        # 2026-06-01T12:00:00Z in microseconds
        clock.update_gps_unix_usec(1_780_315_200_000_000)
        ts_synced = clock.format_timestamp()
        self.assertIn("px_boot=4", ts_synced)
        self.assertIn("gps=2026-06-01T12:00:00.", ts_synced)

        settings = load_settings("config/settings.json")
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "logs"
            log_cfg = type(settings.logging)(
                log_dir=log_dir,
                level="INFO",
                console_level="CRITICAL",
                max_bytes=1024 * 1024,
                backup_count=2,
            )

            run1 = setup_logging(log_cfg, run_tag="test", clock=clock)
            logging.getLogger("test").info("first run entry")
            close_logging()

            run2 = setup_logging(log_cfg, run_tag="test", clock=clock)
            logging.getLogger("test").info("second run entry")
            close_logging()

            self.assertNotEqual(run1, run2)
            self.assertTrue(run1.name.endswith("_run_0001.log"))
            self.assertTrue(run2.name.endswith("_run_0002.log"))
            self.assertIn("first run entry", run1.read_text(encoding="utf-8"))
            self.assertIn("second run entry", run2.read_text(encoding="utf-8"))
            self.assertIn("gps=2026-06-01T12:00:00.", run2.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
