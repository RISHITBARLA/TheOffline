"""Unit and integration tests for Task 9 (Stage 10): main.py, strict READY guard, systemd, and offline script."""

from __future__ import annotations

import dataclasses
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import main as app_main
from core.config_loader import (
    ConfigError,
    find_pending_competition_configs,
    load_secondary_configs,
    load_settings,
    validate_competition_ready_config,
)
from flight.movement_controller import MovementController
from flight.pixhawk_connection import PixhawkConnection
from flight.telemetry import TelemetryStore
from mission.mission_manager import MissionManager
from mission.mission_states import MissionState
from mission.qr_payload_parser import QrRuleConfig
from mission.result_logger import ResultLogger
from mission.start_button import StartButtonListener
from navigation.boundary_manager import BoundaryDefinition, BoundaryManager
from navigation.geo import GeoOrigin
from navigation.search_planner import SearchPlanner
from tests.test_movement_controller import RecordingSenderMaster
from tests.test_pixhawk_and_telemetry import FakeMavMsg
from vision.box_detection import BoxConfirmationTracker


class _ReadyTelemetryMaster(RecordingSenderMaster):
    """Fake MAVLink master that feeds continuous healthy telemetry for run_mission_app."""

    def __init__(self) -> None:
        super().__init__()
        self._base = [
            FakeMavMsg("HEARTBEAT", src_sys=1, src_comp=1, type=2, autopilot=3, base_mode=0, custom_mode=0, system_status=3),
            FakeMavMsg("GPS_RAW_INT", fix_type=3, lat=129716000, lon=775946000, alt=900000, eph=100, epv=150, satellites_visible=10),
            FakeMavMsg("LOCAL_POSITION_NED", time_boot_ms=1000, x=0.0, y=0.0, z=0.0, vx=0, vy=0, vz=0),
            FakeMavMsg("GLOBAL_POSITION_INT", time_boot_ms=1000, lat=129716000, lon=775946000, alt=900000, relative_alt=0, vx=0, vy=0, vz=0, hdg=0),
            FakeMavMsg("ATTITUDE", time_boot_ms=1000, roll=0.0, pitch=0.0, yaw=0.0, rollspeed=0.0, pitchspeed=0.0, yawspeed=0.0),
            FakeMavMsg("EKF_STATUS_REPORT", flags=1 | 2 | 4 | 8 | 16 | 32, velocity_variance=0.01, pos_horiz_variance=0.01, pos_vert_variance=0.01, compass_variance=0.01, terrain_alt_variance=0.0),
            FakeMavMsg("SYS_STATUS", voltage_battery=12100, current_battery=100, battery_remaining=90, load=200, drop_rate_comm=0, errors_comm=0),
        ]
        self._idx = 0
        for msg in self._base:
            self.enqueue(msg)

    def recv_match(self, blocking: bool = False, timeout: float | None = None) -> FakeMavMsg | None:
        del blocking, timeout
        with self._lock:
            if self._queue:
                return self._queue.popleft()
        msg = self._base[self._idx % len(self._base)]
        self._idx += 1
        time.sleep(0.01)
        return msg


def _write_ready_temp_configs(root: Path) -> Path:
    """Create a complete competition-ready config set inside a temp folder."""
    cfg_dir = root / "config"
    cfg_dir.mkdir(parents=True, exist_ok=True)

    repo_settings = json.loads(Path("config/settings.json").read_text(encoding="utf-8"))
    repo_settings["project"]["boundary_config"] = str(cfg_dir / "boundary.json")
    repo_settings["project"]["qr_rule_config"] = str(cfg_dir / "qr_rule.json")
    repo_settings["project"]["camera_calib_config"] = str(cfg_dir / "camera_calib.json")
    repo_settings["mavlink"]["port"] = "udp:127.0.0.1:14550"
    repo_settings["logging"]["log_dir"] = str(root / "logs")
    repo_settings["safety"]["max_horizontal_speed_mps"] = 4.0
    repo_settings["safety"]["max_vertical_speed_mps"] = 1.5
    repo_settings["safety"]["min_altitude_m"] = 2.0
    repo_settings["safety"]["max_altitude_m"] = 20.0
    repo_settings["navigation"]["boundary_margin_m"] = 3.0
    repo_settings["navigation"]["search_altitude_m"] = 5.0
    repo_settings["navigation"]["search_speed_mps"] = 2.5
    repo_settings["vision"]["box_detector_backend"] = "classical"
    repo_settings["mission"]["results_dir"] = str(root / "results")
    repo_settings["mission"]["recorder_enabled"] = False
    (cfg_dir / "settings.json").write_text(json.dumps(repo_settings), encoding="utf-8")

    (cfg_dir / "boundary.json").write_text(
        json.dumps(
            {
                "shape": "circle",
                "circle": {"center_lat": 12.9716, "center_lon": 77.5946, "radius_m": 30.0},
            }
        ),
        encoding="utf-8",
    )
    (cfg_dir / "qr_rule.json").write_text(
        json.dumps({"regex": r"^COMP:(\d{2})$", "capture_group": 1, "case_sensitive": True, "example_payload": "COMP:42"}),
        encoding="utf-8",
    )
    (cfg_dir / "camera_calib.json").write_text(
        json.dumps({"image_width": 640, "image_height": 480, "camera_matrix": None, "dist_coeffs": None}),
        encoding="utf-8",
    )
    return cfg_dir / "settings.json"


class Stage10ConfigAndMainTest(unittest.TestCase):
    """Verify strict READY config guard, main.py full loop, systemd file, and offline_mode.sh."""

    def test_repo_defaults_refuse_ready_and_cli_exits_2(self) -> None:
        settings = load_settings("config/settings.json")
        secondary = load_secondary_configs(settings)
        missing = find_pending_competition_configs(settings, secondary)
        self.assertGreaterEqual(len(missing), 1)
        with self.assertRaises(ConfigError):
            validate_competition_ready_config(settings, secondary)

        unset_safety = dataclasses.replace(settings.safety, max_horizontal_speed_mps=None, min_altitude_m=None, max_altitude_m=None)
        unset_nav = dataclasses.replace(settings.navigation, boundary_margin_m=None, search_altitude_m=None, search_speed_mps=None)
        unset_settings = dataclasses.replace(settings, safety=unset_safety, navigation=unset_nav)
        self.assertGreaterEqual(len(find_pending_competition_configs(unset_settings, secondary)), 6)

        self.assertEqual(app_main.main(["--check-config"]), 0)
        self.assertEqual(app_main.main(["--validate-ready"]), 2)
        self.assertEqual(app_main.main([]), 2)  # must refuse headless launch before geofence is set

    def test_self_check_refuses_ready_when_speed_or_alt_limit_null(self) -> None:
        settings = load_settings("config/settings.json")
        mav_cfg = dataclasses.replace(settings.mavlink, port="udp:127.0.0.1:14550")
        valid_safety = dataclasses.replace(
            settings.safety,
            max_horizontal_speed_mps=3.0,
            max_vertical_speed_mps=1.0,
            min_altitude_m=2.0,
            max_altitude_m=15.0,
        )
        valid_nav = dataclasses.replace(
            settings.navigation,
            boundary_margin_m=2.0,
            search_altitude_m=5.0,
            search_speed_mps=2.0,
        )
        origin = GeoOrigin(12.9716, 77.5946)
        bdef = BoundaryDefinition(shape="circle", circle_center_gps=(12.9716, 77.5946), circle_radius_m=30.0)
        bm = BoundaryManager(bdef, margin_m=2.0, origin=origin)
        planner = SearchPlanner(bm, settings.camera, valid_nav, valid_safety)

        # Strip max_altitude_m -> None in manager settings even though boundary & planner exist
        bad_safety = dataclasses.replace(valid_safety, max_altitude_m=None)
        bad_settings = dataclasses.replace(settings, mavlink=mav_cfg, safety=bad_safety, navigation=valid_nav)

        master = _ReadyTelemetryMaster()
        conn = PixhawkConnection(mav_cfg, connection_factory=lambda *_: master)
        conn.connect()
        conn.wait_for_heartbeat(timeout_s=0.5)
        store = TelemetryStore(target_system=1)
        try:
            movement = MovementController(conn, store, valid_safety, settings.control, mav_cfg, bm)
            fake_cam = mock.MagicMock()
            fake_cam.is_open = True
            btn = StartButtonListener(settings.mission, simulate_only=True)
            with tempfile.TemporaryDirectory() as tmp:
                mgr = MissionManager(
                    settings=bad_settings,
                    telemetry=store,
                    movement=movement,
                    boundary=bm,
                    search_planner=planner,
                    camera=fake_cam,
                    box_detector=mock.MagicMock(),
                    box_tracker=BoxConfirmationTracker(3, 5, 90.0),
                    qr_scanner=mock.MagicMock(),
                    qr_rule=QrRuleConfig(r"^(\d{2})$", 1, True, "42"),
                    start_button=btn,
                    result_logger=ResultLogger(Path(tmp) / "results", image_encoder=lambda *_: b"JPG"),
                    lock_path=Path(tmp) / "mission.lock",
                )
                self.assertEqual(mgr.step(), MissionState.SELF_CHECK)
                self.assertEqual(mgr.step(), MissionState.FAILSAFE)
                self.assertNotEqual(mgr.state, MissionState.READY)
        finally:
            conn.close()

    def test_run_mission_app_enters_ready_cleanly_and_never_arms(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = _write_ready_temp_configs(root)
            self.assertEqual(app_main.main(["--config", str(cfg_path), "--validate-ready"]), 0)

            settings = load_settings(cfg_path, project_root=root)
            master = _ReadyTelemetryMaster()
            fake_cam = mock.MagicMock()
            fake_cam.is_open = True
            fake_cam.is_streaming = True
            fake_cam.get_latest_frame.return_value = None
            stop_ev = threading.Event()

            final_state = app_main.run_mission_app(
                settings=settings,
                simulate_gpio=True,
                max_steps=4,
                stop_event=stop_ev,
                connection_factory=lambda *_: master,
                camera_factory=lambda _cfg: fake_cam,
                gcs_port=0,
            )
            self.assertEqual(final_state, MissionState.READY)
            # Lockfile must be cleaned up on graceful shutdown
            self.assertFalse((settings.logging.log_dir / "mission_active.lock").exists())

    def test_web_launch_startup_requests_landed_state_without_commanding_flight(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = dataclasses.replace(load_settings(_write_ready_temp_configs(root), project_root=root), inspection=None)
            master = _ReadyTelemetryMaster()
            cam = mock.MagicMock(is_open=True, is_streaming=True)
            cam.get_latest_frame.return_value = None
            with mock.patch("builtins.print") as console:
                state = app_main.run_mission_app(
                    settings, simulate_gpio=True, max_steps=4, connection_factory=lambda *_: master,
                    camera_factory=lambda _: cam, gcs_port=0, allow_ui_setup=True, web_launch=True,
                )
            self.assertEqual(state, MissionState.READY)
            self.assertIn("Web launch session code", str(console.call_args_list))
            self.assertIn((511, 245), master.all_commands_long)
            self.assertTrue(all(cmd in {511, 512} for cmd, _ in master.all_commands_long))
            self.assertFalse(master.velocity_targets)

    def test_systemd_service_and_offline_script_safety_requirements(self) -> None:
        svc_text = Path("systemd/drone-mission.service").read_text(encoding="utf-8")
        self.assertIn("DISABLED BY DEFAULT", svc_text)
        self.assertIn("systemctl enable", svc_text)
        self.assertIn("systemctl disable", svc_text)
        self.assertIn("DRONE_SYSTEMD_SERVICE=1", svc_text)
        self.assertIn("Restart=no", svc_text)
        active_lines = [ln for ln in svc_text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        self.assertTrue(any("ExecStart=" in ln and "main.py" in ln for ln in active_lines))
        self.assertFalse(any("live_preview" in ln for ln in active_lines))

        sh_bytes = Path("scripts/offline_mode.sh").read_bytes()
        self.assertNotIn(b"\r\n", sh_bytes, "scripts/offline_mode.sh must use LF endings for Linux bash")
        sh_text = sh_bytes.decode("utf-8")
        self.assertIn("rfkill", sh_text)
        self.assertIn("wifi", sh_text)
        self.assertIn("bluetooth", sh_text)
        self.assertIn("rfkill list", sh_text)


if __name__ == "__main__":
    unittest.main()
