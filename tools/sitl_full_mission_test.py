"""Task 6 localhost ArduPilot SITL end-to-end autonomous flow & failure-mode verifier.

Usage (with ArduPilot SITL listening on localhost tcp:127.0.0.1:5762 or udp:127.0.0.1:14550):
  python -m tools.sitl_full_mission_test --port udp:127.0.0.1:14550 --scenario all
  python -m tools.sitl_full_mission_test --port tcp:127.0.0.1:5762 --scenario happy_path

SAFETY:
- Strictly refuses non-localhost connections via ``tools.sim_only.sitl_helper.validate_sitl_port``.
- Never ships inside runtime modules; passes ``tests/test_safety_no_arming.py`` AST audit.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.config_loader import AppSettings, load_settings  # noqa: E402
from flight.failsafe import FailsafeWatchdog  # noqa: E402
from flight.movement_controller import MovementController  # noqa: E402
from flight.pixhawk_connection import PixhawkConnection  # noqa: E402
from flight.telemetry import TelemetryService, TelemetryStore  # noqa: E402
from mission.mission_manager import MissionManager  # noqa: E402
from mission.mission_states import MissionState, VisionDetectionEvent  # noqa: E402
from mission.qr_payload_parser import QrRuleConfig  # noqa: E402
from mission.result_logger import ResultLogger  # noqa: E402
from mission.start_button import StartButtonListener  # noqa: E402
from navigation.boundary_manager import BoundaryDefinition, BoundaryManager  # noqa: E402
from navigation.geo import estimate_ekf_origin  # noqa: E402
from navigation.search_planner import SearchPlanner  # noqa: E402
from tools.sim_only.sitl_helper import (  # noqa: E402
    prepare_sitl_hover,
    set_sitl_mode,
    set_sitl_param,
    validate_sitl_port,
)
from vision.box_detection import (  # noqa: E402
    BoxCandidate,
    BoxConfirmationTracker,
    ConfirmedBoxResult,
    GroundOffsetEstimate,
)
from vision.camera import CapturedFrame  # noqa: E402
from vision.qr_scanner import QRDecodeResult  # noqa: E402

ALL_SCENARIOS = (
    "happy_path",
    "pilot_override",
    "gps_loss",
    "low_battery",
    "fence_edge",
    "decoy_qr",
    "unread_alt_heading",
)


def _build_sitl_manager(
    conn: PixhawkConnection,
    store: TelemetryStore,
    settings: AppSettings,
    qr_payloads: list[str | None],
    tmp_dir: Path,
) -> tuple[MissionManager, StartButtonListener]:
    snap = store.get_snapshot()
    pos = snap.position
    assert pos is not None and pos.lat_deg is not None and pos.lon_deg is not None
    assert pos.north_m is not None and pos.east_m is not None
    origin = estimate_ekf_origin(pos.lat_deg, pos.lon_deg, pos.north_m, pos.east_m)
    bdef = BoundaryDefinition(shape="circle", circle_center_gps=(pos.lat_deg, pos.lon_deg), circle_radius_m=30.0)
    boundary = BoundaryManager(bdef, margin_m=2.0, origin=origin)
    nav_cfg = dataclasses.replace(settings.navigation, search_altitude_m=4.5, search_speed_mps=2.0)
    vis_cfg = dataclasses.replace(settings.vision, qr_burst_frames=5, qr_burst_min_votes=2)
    mis_cfg = dataclasses.replace(settings.mission, box_settle_s=0.1, results_dir=tmp_dir / "results", recorder_enabled=False)
    eff_settings = dataclasses.replace(settings, navigation=nav_cfg, vision=vis_cfg, mission=mis_cfg)

    planner = SearchPlanner(boundary, eff_settings.camera, nav_cfg, eff_settings.safety)
    mv = MovementController(conn, store, eff_settings.safety, eff_settings.control, eff_settings.mavlink, boundary)
    watchdog = FailsafeWatchdog(eff_settings.safety, eff_settings.mavlink)
    btn = StartButtonListener(mis_cfg, simulate_only=True)
    fake_cam = mock.MagicMock()
    fake_cam.is_open = True
    def capture():
        time.sleep(0.02)
        return CapturedFrame("sitl_still", time.monotonic(), 4056, 3040, "full_still",
                             {"SensorTimestamp": time.monotonic_ns()})

    fake_cam.capture_full_res_still.side_effect = capture
    fake_qr = mock.MagicMock()
    idx = {"i": 0}

    def _next_qr(*_a: Any, **_k: Any) -> QRDecodeResult | None:
        val = qr_payloads[min(idx["i"], len(qr_payloads) - 1)]
        idx["i"] += 1
        return QRDecodeResult(val, "zxingcpp", "gray", (10, 10, 50, 50), decode_time_ms=5.0) if val else None

    fake_qr.scan_roi.side_effect = _next_qr
    fake_qr.scan_frame.side_effect = _next_qr

    mgr = MissionManager(
        settings=eff_settings,
        telemetry=store,
        movement=mv,
        boundary=boundary,
        search_planner=planner,
        camera=fake_cam,
        box_detector=mock.MagicMock(),
        box_tracker=BoxConfirmationTracker(3, 5, 90.0),
        qr_scanner=fake_qr,
        qr_rule=QrRuleConfig(r"^(\d{2})$", 1, True, "42"),
        start_button=btn,
        result_logger=ResultLogger(tmp_dir / "results", image_encoder=lambda *_: b"SITLJPG"),
        failsafe_check=watchdog,
        lock_path=tmp_dir / "mission.lock",
    )
    return mgr, btn


def run_sitl_scenarios(port: str, scenario: str = "all") -> dict[str, Any]:
    """Connect to localhost SITL and run requested end-to-end mission & failsafe scenarios."""
    validate_sitl_port(port)
    base = load_settings("config/settings.json")
    mav_cfg = dataclasses.replace(base.mavlink, port=port, heartbeat_timeout_s=3.0)
    settings = dataclasses.replace(base, mavlink=mav_cfg)

    selected = list(ALL_SCENARIOS) if scenario == "all" else [scenario]
    outcomes: list[dict[str, Any]] = []

    conn = PixhawkConnection(mav_cfg)
    conn.connect()
    conn.wait_for_heartbeat(timeout_s=15.0)
    store = TelemetryStore(target_system=1)
    svc = TelemetryService(conn, mav_cfg, store=store)
    svc.start()

    try:
        for sc in selected:
            prepare_sitl_hover(conn, store, target_alt_m=4.5, gps_timeout_s=60)
            # Local simulator only. Never change parameters on the aircraft.
            for key, value in {"RTL_ALT": 500, "RTL_ALT_M": 5, "RTL_SPEED": 200, "RTL_SPEED_MS": 2,
                               "WPNAV_SPEED_UP": 125, "WPNAV_SPEED_DN": 125,
                               "WP_SPD_UP": 1.25, "WP_SPD_DN": 1.25}.items():
                set_sitl_param(conn, key, value)
            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                payloads = ["42"] if sc == "happy_path" else (["BAD"] * 5 + ["42"] if sc == "decoy_qr" else [None])
                mgr, btn = _build_sitl_manager(conn, store, settings, payloads, tmp_dir)
                for _ in range(60):
                    if mgr.state == MissionState.AWAIT_START and not mgr._start_blocker(store.get_snapshot()):
                        break
                    mgr.step()
                    time.sleep(0.05)
                btn.trigger_simulated_hold()
                mgr.step()

                if mgr.state != MissionState.SEARCHING:
                    raise RuntimeError(f"SITL start blocked: {mgr.status_reason}")
                if sc == "pilot_override":
                    set_sitl_mode(conn, store, "LOITER")
                    for _ in range(10):
                        if mgr.step() == MissionState.EMERGENCY:
                            break
                        time.sleep(0.1)
                    set_sitl_mode(conn, store, "GUIDED")
                    mgr.step()
                    outcomes.append({"scenario": sc, "passed": mgr.state == MissionState.EMERGENCY and mgr._movement.emergency_latched, "state": mgr.state.value, "reason": mgr.status_reason})
                elif sc == "gps_loss":
                    set_sitl_param(conn, "SIM_GPS1_ENABLE", 0)
                    set_sitl_param(conn, "SIM_GPS_DISABLE", 1)
                    deadline = time.monotonic() + 8.0
                    while time.monotonic() < deadline and mgr.state != MissionState.FAILSAFE:
                        mgr.step()
                        time.sleep(0.1)
                    set_sitl_param(conn, "SIM_GPS1_ENABLE", 1)
                    set_sitl_param(conn, "SIM_GPS_DISABLE", 0)
                    outcomes.append({"scenario": sc, "passed": mgr.state == MissionState.FAILSAFE, "state": mgr.state.value, "reason": mgr.status_reason})
                elif sc == "low_battery":
                    set_sitl_param(conn, "SIM_BATT_VOLTAGE", 9.0)
                    deadline = time.monotonic() + 8.0
                    while time.monotonic() < deadline and mgr.state != MissionState.FAILSAFE:
                        mgr.step()
                        time.sleep(0.1)
                    set_sitl_param(conn, "SIM_BATT_VOLTAGE", 12.4)
                    outcomes.append({"scenario": sc, "passed": mgr.state == MissionState.FAILSAFE, "state": mgr.state.value, "reason": mgr.status_reason})
                elif sc == "fence_edge":
                    # Probe a synthetic position near the inset without moving the simulated aircraft.
                    bm = mgr._boundary
                    snap = store.get_snapshot()
                    edge = dataclasses.replace(snap.position, north_m=bm.local_center.north_m + bm.safe_radius_m - .5,
                                               east_m=bm.local_center.east_m)
                    probe = dataclasses.replace(snap, position=edge, attitude=dataclasses.replace(snap.attitude, yaw_rad=0))
                    safe, why = mgr._movement._passes_boundary_check(3.0, 0.0, probe)
                    outcomes.append({"scenario": sc, "passed": not safe, "reason": why, "state": mgr.state.value})
                else:
                    # Hold the synthetic box fixed in the local frame. Feed fresh observations at 10 Hz.
                    origin = store.get_snapshot().position
                    target_n, target_e = origin.north_m + 4.25, origin.east_m
                    cand = BoxCandidate((290, 210, 60, 60), (320.0, 240.0), 0.95, "sitl_synth")
                    deadline = time.monotonic() + 165
                    step_ms = []
                    while time.monotonic() < deadline:
                        if mgr.state in {MissionState.SEARCHING, MissionState.ORBIT_1, MissionState.ORBIT_2}:
                            pos = store.get_snapshot().position
                            dn, de = target_n - pos.north_m, target_e - pos.east_m
                            mgr._vision_queue.put_nowait(VisionDetectionEvent(
                                time.monotonic(), ConfirmedBoxResult(True, 3, 5, True, cand),
                                GroundOffsetEstimate(dn, de, math.hypot(dn, de), pos.relative_alt_m,
                                                     north_m=dn, east_m=de), 640, 480, box_ne=(target_n, target_e),
                            ))
                        start = time.perf_counter()
                        st = mgr.step()
                        step_ms.append((time.perf_counter() - start)*1000)
                        if mgr._rtl_landed or mgr._land_requested or st in (MissionState.FAILSAFE, MissionState.EMERGENCY):
                            break
                        time.sleep(max(0, .1 - step_ms[-1]/1000))
                    saved = mgr.wait_for_evidence()
                    recovery = mgr._rtl_landed or (mgr.state == MissionState.RETURN_OR_LAND and mgr._land_requested)
                    if recovery:
                        end = time.monotonic() + 25
                        while time.monotonic() < end and store.get_snapshot().heartbeat.armed:
                            time.sleep(.2)
                    final = store.get_snapshot()
                    error = math.hypot(final.position.north_m-origin.north_m, final.position.east_m-origin.east_m)
                    landed = recovery and not final.heartbeat.armed and error <= settings.navigation.waypoint_acceptance_radius_m
                    if sc == "unread_alt_heading":
                        passed = landed and not saved and "unreadable" in mgr.status_reason.lower()
                    else:
                        passed = (landed and mgr._rtl_confirmed and saved is not None and saved.two_digit_code == "42"
                                  and mgr._orbit.complete(2, settings.inspection))
                        if sc == "decoy_qr":
                            passed = passed and mgr._mission_bursts == 2
                    outcomes.append(dict(scenario=sc, passed=passed, state=mgr.state.value, reason=mgr.status_reason,
                                         rtl_parameters=final.rtl_parameters,
                                         orbit_deg=round(math.degrees(mgr._orbit.radians), 2) if mgr._orbit else 0,
                                         landed=landed, landing_error_m=round(error, 3), bursts=mgr._mission_bursts,
                                         p95_step_ms=round(sorted(step_ms)[math.ceil(.95*len(step_ms))-1], 3),
                                         over_100ms=sum(ms > 100 for ms in step_ms),
                                         transitions=[t.to_state.value for t in mgr.transitions]))
    finally:
        svc.stop()
        conn.close()

    return {
        "port": port,
        "all_passed": all(item["passed"] for item in outcomes),
        "outcomes": outcomes,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run end-to-end mission & failsafe verification against localhost SITL.")
    parser.add_argument("--port", type=str, default="udp:127.0.0.1:14550")
    parser.add_argument("--scenario", type=str, default="all", choices=("all",) + ALL_SCENARIOS)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)

    report = run_sitl_scenarios(args.port, scenario=args.scenario)
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(rendered + "\n", encoding="utf-8")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
