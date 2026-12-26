"""Main entrypoint for the offline autonomous search-and-detect drone (Stage 10).

Safety guarantees:
- Validates config BEFORE starting; refuses to enter READY if boundary, qr_rule,
  altitude limits, or speed limits are still null/TODO.
- RC launch by default. Optional Web GCS launch requires an operator for
  each command. Start Mission is a separate airborne handoff.
- Handles SIGINT/SIGTERM gracefully: holds zero velocity, stops camera, recorder,
  GPIO indicator, telemetry service, and releases logs/mission_active.lock.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import math
import re
import secrets
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any

from core.config_loader import (
    AppSettings,
    ConfigError,
    find_pending_competition_configs,
    load_secondary_configs,
    load_settings,
    validate_competition_ready_config,
)
from core.logging_setup import close_logging, get_drone_clock, setup_logging
from flight.failsafe import FailsafeWatchdog
from flight.movement_controller import MovementController
from flight.pixhawk_connection import PixhawkConnection, PixhawkConnectionError
from flight.telemetry import TelemetryService, TelemetryStore
from mission.mission_manager import MissionManager
from mission.mission_states import MissionState
from mission.qr_payload_parser import extract_two_digit_code, load_qr_rule
from mission.qr_trial import trial_settings
from mission.result_logger import ResultLogger
from mission.start_button import StartButtonListener
from mission.status_indicator import StatusIndicator
from mission.web_gcs import WebGcsServer, inspect_offline_tiles
from navigation.boundary_manager import BoundaryError, BoundaryManager, load_boundary_definition
from navigation.geo import GeoOrigin, estimate_ekf_origin
from navigation.search_planner import SearchPlanner
from vision.box_detection import BoxConfirmationTracker, BoxDetectionError, create_box_detector, load_camera_calibration
from vision.camera import CameraError, DownwardCamera
from vision.fast_camera import create_camera
from vision.qr_scanner import QRScanner
from vision.recorder import RunRecorder

LOGGER = logging.getLogger("main")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the main drone application."""
    parser = argparse.ArgumentParser(
        description="Offline autonomous search-and-detect drone (pilot-controlled launch)."
    )
    parser.add_argument("--qr-trial", action="store_true",
                        help="Select the 7 m circle trial with heading alignment and staged QR scans.")
    parser.add_argument(
        "--config",
        default="config/settings.json",
        help="Path to settings.json (default: config/settings.json)",
    )
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="Validate JSON schemas, list any pending competition TODO values, and exit 0.",
    )
    parser.add_argument(
        "--validate-ready",
        action="store_true",
        help="Strict competition preflight check: exit non-zero if any competition value is null.",
    )
    parser.add_argument("--port", default=None, help="Override MAVLink serial port or URI")
    parser.add_argument("--baud", type=int, default=None, help="Override MAVLink baud rate")
    parser.add_argument(
        "--simulate-gpio",
        action="store_true",
        help="Run start button & LED/buzzer in simulated GPIO mode (for dry bench checks)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional control-loop iteration limit (mainly for automated verification)",
    )
    parser.add_argument(
        "--no-web-gcs",
        action="store_true",
        help="Disable the offline Web GCS HTTP/MJPEG interface on port 8080",
    )
    parser.add_argument(
        "--web-launch",
        action="store_true",
        help="Enable ground-only GUIDED, Arm, Disarm and Takeoff 5 m buttons with a per-run console code.",
    )
    parser.add_argument(
        "--gcs-port",
        type=int,
        default=None,
        help="Override Web GCS HTTP port (default from settings.json, 8080)",
    )
    parser.add_argument(
        "--standby-geofence",
        action="store_true",
        help="Alias for --gcs-setup: open Web GCS immediately so geofence, limits, and QR rule can be set while disarmed.",
    )
    parser.add_argument(
        "--gcs-setup",
        action="store_true",
        help="Boot Web GCS immediately in disarmed SELF_CHECK standby so limits, QR rule, and geofence can be configured in the browser.",
    )
    return parser.parse_args(argv)


def _wait_for_gps_and_ekf_origin(
    store: TelemetryStore,
    settings: AppSettings,
    stop_event: threading.Event,
    timeout_s: float = 120.0,
) -> GeoOrigin:
    """Wait until Pixhawk provides 3D GPS + LOCAL_POSITION_NED so boundary aligns to EKF origin."""
    deadline = time.monotonic() + timeout_s
    logged_wait = False
    while not stop_event.is_set() and time.monotonic() < deadline:
        snap = store.get_snapshot()
        pos = snap.position
        gps = snap.gps
        ekf_ok = True if snap.ekf is None else (snap.ekf.attitude_ok and snap.ekf.pos_horiz_abs_ok)
        if (
            pos is not None
            and pos.lat_deg is not None
            and pos.lon_deg is not None
            and pos.north_m is not None
            and pos.east_m is not None
            and snap.position_pair_fresh(settings.safety.telemetry_stale_timeout_s)
            and snap.attitude is not None
            and gps is not None
            and gps.fix_type >= settings.safety.min_gps_fix_type
            and (gps.satellites_visible or 0) >= settings.safety.min_satellites
            and (gps.hdop or 99.0) <= settings.safety.max_hdop
            and ekf_ok
        ):
            origin = estimate_ekf_origin(pos.lat_deg, pos.lon_deg, pos.north_m, pos.east_m)
            LOGGER.info(
                "Aligned BoundaryManager to ArduPilot EKF origin (%.7f, %.7f).",
                origin.lat_deg,
                origin.lon_deg,
            )
            return origin

        if not logged_wait:
            LOGGER.info("Waiting for GPS 3D fix, EKF alignment, and LOCAL_POSITION_NED before building search plan...")
            logged_wait = True
        stop_event.wait(0.25)

    if stop_event.is_set():
        raise InterruptedError("Shutdown requested while waiting for GPS/EKF alignment.")
    raise TimeoutError("Timed out waiting for GPS 3D fix and EKF origin alignment.")


def run_mission_app(
    settings: AppSettings,
    simulate_gpio: bool = False,
    max_steps: int | None = None,
    stop_event: threading.Event | None = None,
    connection_factory: Any = None,
    camera_factory: Any = None,
    enable_web_gcs: bool | None = None,
    allow_pending_boundary: bool = False,
    allow_ui_setup: bool = False,
    gcs_port: int | None = None,
    web_launch: bool = False,
) -> MissionState:
    """Run the mission, with optional supervised Web GCS launch."""
    web_gcs_on = settings.mission.web_gcs_enabled if enable_web_gcs is None else bool(enable_web_gcs)
    if web_launch:
        if settings.inspection:
            raise ConfigError("Inspection requires RC arming and takeoff.")
        if not web_gcs_on or settings.mission.qr_trial:
            raise ConfigError("--web-launch requires Web GCS and is separate from the 7 m QR trial.")
    # Ground verification also applies to RC launches.
    rates = dict(settings.mavlink.telemetry_rates_hz, EXTENDED_SYS_STATE=2.0)
    settings = dataclasses.replace(settings, mavlink=dataclasses.replace(settings.mavlink, telemetry_rates_hz=rates))
    secondary = load_secondary_configs(settings)
    standby_setup = bool(allow_ui_setup or allow_pending_boundary)
    if standby_setup:
        try:
            boundary_def = load_boundary_definition(settings.project.boundary_config)
        except ConfigError:
            boundary_def = None
    else:
        validate_competition_ready_config(settings, secondary=secondary, check_secondary=True)
        boundary_def = load_boundary_definition(settings.project.boundary_config)

    qr_rule = load_qr_rule(settings.project.qr_rule_config)

    calib = load_camera_calibration(settings.project.camera_calib_config)
    if calib is None:
        LOGGER.warning("config/camera_calib.json has no calibration yet; using nominal HFOV/VFOV projection.")
    else:
        LOGGER.info("Loaded camera calibration (%dx%d, rms=%.3f px).", calib.image_width, calib.image_height, calib.rms_reprojection_error_px or 0.0)

    ext_stop = stop_event if stop_event is not None else threading.Event()
    indicator = StatusIndicator(settings.mission, simulate_only=simulate_gpio)
    indicator.start()
    indicator.set_state(MissionState.BOOT)

    conn = PixhawkConnection(settings.mavlink, connection_factory=connection_factory)
    store = TelemetryStore(clock=get_drone_clock(), target_system=settings.mavlink.expected_target_system)
    service = TelemetryService(conn, settings.mavlink, store=store)
    manager: MissionManager | None = None
    movement: MovementController | None = None
    web_gcs: WebGcsServer | None = None

    def _on_signal(signum: int, _frame: Any) -> None:
        LOGGER.warning("Received shutdown signal (%s); stopping mission cleanly...", signum)
        ext_stop.set()
        if manager is not None:
            manager.request_stop()

    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM) if hasattr(signal, "SIGTERM") else None
    try:
        signal.signal(signal.SIGINT, _on_signal)
        if hasattr(signal, "SIGTERM"):
            signal.signal(signal.SIGTERM, _on_signal)
    except ValueError:
        # Running inside non-main test thread
        pass

    try:
        conn.connect()
        if standby_setup:
            try:
                endpoint = conn.wait_for_heartbeat(timeout_s=1.5, on_other_message=store.handle_message)
                store.set_target_system(endpoint.system_id)
                conn.send_gcs_heartbeat()
                conn.request_configured_telemetry_intervals(on_message=store.handle_message)
                conn.request_autopilot_version()
                hb_initialized = True
            except PixhawkConnectionError as exc:
                LOGGER.warning(
                    "Pixhawk heartbeat not yet seen (%s); Web GCS starting in standby until Pixhawk is powered.",
                    exc,
                )
                hb_initialized = False
        else:
            endpoint = conn.wait_for_heartbeat(on_other_message=store.handle_message)
            store.set_target_system(endpoint.system_id)
            conn.send_gcs_heartbeat()
            conn.request_configured_telemetry_intervals(on_message=store.handle_message)
            conn.request_autopilot_version()
            hb_initialized = True
        service.start()

        margin_m = settings.navigation.boundary_margin_m
        limits_ready = len(find_pending_competition_configs(settings, check_secondary=False)) == 0
        if boundary_def is not None and not standby_setup:
            assert margin_m is not None
            ekf_origin = _wait_for_gps_and_ekf_origin(store, settings, ext_stop)
            boundary: BoundaryManager | None = BoundaryManager(
                boundary_def,
                margin_m=margin_m,
                origin=ekf_origin,
            )
            planner: SearchPlanner | None = SearchPlanner(
                boundary,
                settings.camera,
                settings.navigation,
                settings.safety,
            )
        elif boundary_def is not None and margin_m is not None and limits_ready:
            boundary = BoundaryManager(boundary_def, margin_m=margin_m, origin=None)
            planner = SearchPlanner(boundary, settings.camera, settings.navigation, settings.safety)
        else:
            boundary = None
            planner = None

        movement = MovementController(
            conn,
            store,
            settings.safety,
            settings.control,
            settings.mavlink,
            boundary,
            allow_pending_boundary=standby_setup,
            allow_pending_limits=allow_ui_setup or standby_setup,
        )
        watchdog = FailsafeWatchdog(settings.safety, settings.mavlink)

        camera = camera_factory(settings.camera) if camera_factory is not None else create_camera(settings.camera)
        detector = create_box_detector(settings.vision, calibration=calib)
        tracker = BoxConfirmationTracker(
            required_hits=settings.vision.confirmation_frames,
            window_size=settings.vision.confirmation_window,
            max_center_jump_px=settings.vision.box_track_max_jump_px,
        )
        scanner = QRScanner(settings.vision)
        LOGGER.info(
            "Startup runtime summary: cam_backend=%s main=%dx%d@%dfps lores=%dx%d still=%dx%d pitch_from_nadir=%.1fdeg (depression=%.1fdeg) | box_detector=%s info=%s | qr_runtime=%s",
            settings.camera.backend,
            settings.camera.fast_main_width,
            settings.camera.fast_main_height,
            settings.camera.fast_fps if settings.camera.backend == "fast" else settings.camera.fps,
            settings.camera.low_res_width,
            settings.camera.low_res_height,
            settings.camera.still_width,
            settings.camera.still_height,
            settings.vision.camera_pitch_deg,
            90.0 - settings.vision.camera_pitch_deg,
            getattr(detector, "name", type(detector).__name__),
            getattr(detector, "model_info", None),
            getattr(scanner, "runtime_info", None),
        )
        button = StartButtonListener(settings.mission, simulate_only=simulate_gpio)
        result_logger = ResultLogger(settings.mission.results_dir)
        recorder = (
            RunRecorder(
                settings.logging,
                settings.mission,
                reserve_voltage_v=settings.safety.min_battery_voltage_v,
            )
            if settings.mission.recorder_enabled
            else None
        )

        def _on_hb_ready(_snap: Any) -> None:
            if not hb_initialized:
                try:
                    conn.send_gcs_heartbeat()
                    conn.send_configured_telemetry_intervals_nonblocking()
                    conn.request_autopilot_version()
                except Exception:
                    pass
                else:
                    service._initial_streams_requested = True

        launch_code = secrets.token_hex(6) if web_launch else None
        manager = MissionManager(
            settings=settings,
            telemetry=store,
            movement=movement,
            boundary=boundary,
            search_planner=planner,
            camera=camera,
            box_detector=detector,
            box_tracker=tracker,
            qr_scanner=scanner,
            qr_rule=qr_rule,
            start_button=button,
            result_logger=result_logger,
            failsafe_check=watchdog,
            status_indicator=indicator,
            recorder=recorder,
            camera_calibration=calib,
            allow_pending_boundary=standby_setup,
            allow_pending_setup=standby_setup,
            on_heartbeat_ready=_on_hb_ready,
            web_launch_code=launch_code,
        )
        if web_gcs_on:
            web_gcs = WebGcsServer(
                mission_manager=manager,
                config=settings.mission,
                reserve_voltage_v=settings.safety.min_battery_voltage_v,
                port=gcs_port,
                tiles_dir=settings.project_root / "data" / "map_tiles",
            )
            web_gcs.start()
            if launch_code:
                print(f"Web launch session code: {launch_code}  (trusted offline network only)", flush=True)
        if ext_stop.is_set():
            manager.request_stop()
        return manager.run(max_steps=max_steps, stay_alive_on_terminal=web_gcs_on)
    finally:
        if web_gcs is not None:
            web_gcs.stop()
        if movement is not None and (not settings.mission.qr_trial or movement.guided_session_active):
            try:
                movement.hold_position()
            except Exception:
                pass
        if manager is not None:
            manager.stop()
        else:
            indicator.close()
        service.stop()
        conn.close()
        try:
            signal.signal(signal.SIGINT, prev_sigint)
            if hasattr(signal, "SIGTERM") and prev_sigterm is not None:
                signal.signal(signal.SIGTERM, prev_sigterm)
        except ValueError:
            pass


def main(argv: list[str] | None = None) -> int:
    """Validate configuration, enforce READY guards, and run mission loop cleanly."""
    args = parse_args(argv)

    try:
        settings = load_settings(args.config)
        if args.web_launch and settings.inspection:
            raise ConfigError("Inspection requires RC arming and takeoff.")
        if args.qr_trial:
            if args.gcs_setup or args.standby_geofence:
                raise ConfigError("Save the trial circle separately before selecting --qr-trial.")
            settings = trial_settings(settings)
        secondary = load_secondary_configs(settings)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    if args.port is not None or args.baud is not None:
        settings = dataclasses.replace(
            settings,
            mavlink=dataclasses.replace(
                settings.mavlink,
                port=args.port if args.port is not None else settings.mavlink.port,
                baud=args.baud if args.baud is not None else settings.mavlink.baud,
            ),
        )

    pending = find_pending_competition_configs(settings, secondary=secondary, check_secondary=True)
    calib_missing = secondary.get("camera_calib", {}).get("camera_matrix") is None
    if args.qr_trial:
        if secondary["boundary"].get("shape") != "circle":
            pending.append("QR trial needs a saved circle with a surveyed center and radius.")
        elif settings.navigation.boundary_margin_m is not None:
            try:
                definition = load_boundary_definition(settings.project.boundary_config)
                if not math.isfinite(definition.circle_radius_m or 0):
                    raise ConfigError("Trial circle radius must be finite.")
                BoundaryManager(definition, margin_m=settings.navigation.boundary_margin_m, origin=None)
            except (BoundaryError, ConfigError, ValueError) as exc:
                pending.append(str(exc))
        try:
            rule = load_qr_rule(settings.project.qr_rule_config)
            if rule.regex and re.compile(rule.regex).groups < rule.capture_group:
                pending.append("QR capture group is missing from the extraction rule.")
            elif rule.regex and rule.example_payload is not None:
                extract_two_digit_code(rule.example_payload, rule)
        except (ConfigError, ValueError) as exc:
            pending.append(str(exc))
        try:
            calib = load_camera_calibration(settings.project.camera_calib_config)
            if calib is None or (calib.image_width, calib.image_height) != (
                    settings.camera.low_res_width, settings.camera.low_res_height):
                pending.append("QR trial needs camera calibration for the detection stream resolution.")
        except BoxDetectionError as exc:
            pending.append(str(exc))

    if args.check_config:
        run_log = setup_logging(settings.logging, run_tag="startup")
        try:
            LOGGER.info("Loaded settings from %s", settings.settings_path)
            print(f"Config schema and offline logging OK (log file: {Path(run_log).name}).")
            if pending:
                print("Competition values still null/incomplete (READY blocked until set):")
                for item in pending:
                    print(f"  - {item}")
            else:
                print("All competition config values are populated and valid for READY.")
            if calib_missing and not args.qr_trial:
                print("  - [optional] config/camera_calib.json -> run tools/calibrate_camera.py")
            tile_info = inspect_offline_tiles(settings.project_root / "data" / "map_tiles")
            if tile_info["tiles_count"] > 0:
                print(
                    f"Offline map tiles OK: {tile_info['tiles_count']} files "
                    f"(zooms={tile_info['tiles_zooms']}) in {tile_info['tiles_dir']}."
                )
            else:
                print(
                    f"Offline map tiles WARNING: 0 tiles in {tile_info['tiles_dir']} "
                    "(gitignored; run cache_offline_tiles.py on laptop and scp to Pi)."
                )
            return 0
        finally:
            close_logging()

    ui_setup_mode = bool((args.gcs_setup or args.standby_geofence) and not args.validate_ready)
    blocking_pending = [] if ui_setup_mode else pending

    if blocking_pending:
        print(
            "REFUSED TO ENTER READY: competition configuration values are still null or invalid:\n  - "
            + "\n  - ".join(blocking_pending)
            + "\nTip: run 'python main.py --gcs-setup' to set speeds, altitudes, QR rule, and geofence via Web GCS.",
            file=sys.stderr,
        )
        return 2

    if args.validate_ready:
        print("Competition configuration VALIDATED: ready for SELF_CHECK -> READY.")
        return 0

    run_log = setup_logging(settings.logging, run_tag="mission")
    print(
        f"Autonomous search-and-detect mission starting on {settings.mavlink.port} @ {settings.mavlink.baud} "
        f"(log: {Path(run_log).name})"
    )
    if not args.no_web_gcs and settings.mission.web_gcs_enabled:
        gcs_p = args.gcs_port if args.gcs_port is not None else settings.mission.web_gcs_port
        print(f"Offline Web GCS enabled on port {gcs_p} (http://<pi-ip>:{gcs_p}, e.g. http://10.42.0.1:{gcs_p})")
    print("Web launch enabled. Keep the RC pilot ready to take over." if args.web_launch
          else "Web launch disabled. Pilot arms and climbs via RC transmitter.")
    try:
        final_state = run_mission_app(
            settings=settings,
            simulate_gpio=args.simulate_gpio,
            max_steps=args.max_steps,
            enable_web_gcs=False if args.no_web_gcs else None,
            allow_pending_boundary=ui_setup_mode,
            allow_ui_setup=ui_setup_mode,
            gcs_port=args.gcs_port,
            web_launch=args.web_launch,
        )
        print(f"Mission finished cleanly in state: {final_state.value}")
        return 0
    except (ConfigError, PixhawkConnectionError, CameraError, TimeoutError, InterruptedError) as exc:
        LOGGER.error("Mission exited cleanly with stop/error: %s", exc)
        print(f"MISSION STOPPED: {exc}", file=sys.stderr)
        return 1
    finally:
        close_logging()


if __name__ == "__main__":
    raise SystemExit(main())
