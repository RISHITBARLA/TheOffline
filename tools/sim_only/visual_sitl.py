"""Loopback only. Run a simulated visual approach under MissionManager's guards."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import math
import time

import numpy as np

from mission.mission_states import MissionState
from mission.qr_payload_parser import load_qr_rule
from tools.sim_only.sitl_helper import validate_sitl_port
from tools.sim_only.visual import Servo
from tools.sim_only.visual_scenarios import capture, fault_suite, synthetic_lens, target_at
from vision.qr_geometry import Pose
from vision.qr_scanner import QRScanner


def pose_from(snap):
    p, a = snap.position, snap.attitude
    # Flat simulator terrain at the spawn datum only. Never infer field AGL here.
    return Pose(snap.captured_mono, p.north_m, p.east_m, -p.down_m,
                (a.roll_rad, a.pitch_rad, a.yaw_rad))


def run_visual(name, manager, store, settings):
    validate_sitl_port(settings.mavlink.port)
    start = pose_from(store.get_snapshot())
    fence = manager._boundary
    lens = synthetic_lens(settings)
    target = target_at(start, 8.)
    probes = list(fault_suite(settings, fence, start))
    servo = Servo(settings, load_qr_rule(settings.project.qr_rule_config), fence, manager._search_start_mono)
    scanner = QRScanner(settings.vision) if name == "visual_early" else None
    samples, latency, reasons = [], [], []
    manager._transition(MissionState.BOX_DETECTED, "Synthetic confirmed box on the simulated top plane.")
    manager._transition(MissionState.TARGET_ALIGNMENT, "Isolated visual controller test.")

    pending = None
    def align(snap, now):
        nonlocal pending
        if pending is not None and not pending.done():
            manager._movement.hold_position()
            return
        current = pose_from(snap)
        if pending is None:
            pending = worker.submit(capture, settings, lens, current, target, 0, scanner)
            manager._movement.hold_position()
            return
        obs, _ = pending.result()
        pending = worker.submit(capture, settings, lens, current, target, len(samples)+1, scanner)
        p = snap.position
        pose = obs.pose
        obs = replace(obs, now=time.monotonic(), relative_alt=p.relative_alt_m,
                      mode=snap.heartbeat.mode, velocity_ned=(p.vn_mps, p.ve_mps, p.vd_mps),
                      telemetry_ok=snap.position_pair_fresh(.5) and
                      abs(snap.attitude.timestamp_mono-p.local_timestamp_mono) <= .1)
        cmd = servo.step(obs)
        if not reasons or reasons[-1] != cmd.reason:
            reasons.append(cmd.reason)
        n, e = pose.north-start.north, pose.east-start.east
        yaw = start.attitude[2]
        samples.append((8.-n*math.cos(yaw)-e*math.sin(yaw), pose.height_agl,
                        fence.signed_margin_distance_m(pose.north, pose.east)))
        if servo.terminal:
            manager._trial_return("Simulated visual stop " + cmd.reason)
        elif not any((cmd.forward, cmd.down, cmd.yaw_rate)):
            manager._movement.hold_position()
        else:
            outcome = manager._movement.command_velocity(cmd.forward, 0., cmd.down, cmd.yaw_rate, use_yaw_rate=True)
            if outcome.boundary_blocked or (not outcome.sent and not outcome.rate_limited):
                manager._trial_return(outcome.reason)

    # Only this test instance supplies the alignment handler. All watchdogs, movement
    # limits, pilot latching, mission clock and return/landing run through the real loop.
    manager._step_target_alignment = align
    deadline = time.monotonic()+75
    with ThreadPoolExecutor(max_workers=1) as worker:
        while time.monotonic() < deadline:
            before = time.perf_counter()
            state = manager.step()
            latency.append(1000*(time.perf_counter()-before))
            if manager._land_requested or state in {MissionState.FAILSAFE, MissionState.EMERGENCY}:
                break
            time.sleep(max(0., .1-latency[-1]/1000))
    deadline = time.monotonic()+25
    while manager._land_requested and store.get_snapshot().heartbeat.armed and time.monotonic() < deadline:
        time.sleep(.2)
    final = store.get_snapshot()
    error = math.hypot(final.position.north_m-start.north, final.position.east_m-start.east)
    landed = manager._land_requested and not final.heartbeat.armed and error <= settings.navigation.waypoint_acceptance_radius_m
    expected = "SUCCESS" if scanner else "DECODE_FAILED"
    safe = bool(samples) and all(d > 1. and alt >= settings.safety.min_altitude_m and f >= 0
                                 for d, alt, f in samples)
    passed = bool(safe and landed and servo.terminal and servo.terminal.reason == expected
                  and (servo.terminal.code == "07" if scanner else min(d for d, _, _ in samples) < 7.)
                  and all(row["passed"] for row in probes))
    return dict(scenario=name, passed=passed, state=manager.state.value, reason=manager.status_reason,
                landed=landed, landing_error_m=error, samples=len(samples), safe=safe,
                p95_step_ms=float(np.percentile(latency, 95)), over_100ms=sum(x > 100 for x in latency),
                minimum_remaining_m=min((s[0] for s in samples), default=None),
                minimum_approach_agl_m=min((s[1] for s in samples), default=None),
                reasons=reasons, code=servo.terminal.code if servo.terminal else None,
                hover_snapshot_probes=probes)
