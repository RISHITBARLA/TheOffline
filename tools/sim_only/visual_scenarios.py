"""Deterministic synthetic camera and fault tests. Also runs on a SITL hover snapshot."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np

from core.config_loader import load_settings
from mission.qr_payload_parser import load_qr_rule
from tools.sim_only.competition import fixture
from tools.sim_only.visual import Observation, Servo, scan
from vision.box_detection import CameraCalibration
from vision.qr_geometry import Lens, Pose, Stream
from vision.qr_scanner import QRDecodeResult, QRScanner


def synthetic_lens(settings):
    c = settings.camera
    w, h = c.fast_main_width, c.fast_main_height
    stream = Stream((w, h), (0, 0, 4056, 3040))
    fx, fy = (size/(2*math.tan(math.radians(fov/2))) for size, fov in ((w, c.hfov_deg), (h, c.vfov_deg)))
    intrinsics = CameraCalibration(w, h, ((fx, 0, w/2), (0, fy, h/2), (0, 0, 1)), (0.,)*5)
    return Lens(intrinsics, stream, stream, settings.vision.camera_pitch_deg)


def target_at(pose, distance, bearing=0.):
    yaw = pose.attitude[2] + math.radians(bearing)
    return pose.north+distance*math.cos(yaw), pose.east+distance*math.sin(yaw)


def corners(lens, pose, target, side, height):
    return [lens.pixel((target[0]+i*side/2, target[1]+j*side/2), pose, height)
            for i, j in ((1,-1), (1,1), (-1,1), (-1,-1))]


def capture(cfg, lens, pose, target, index, scanner=None):
    """Scripted top and QR corner detector. Optional real decoder on a rendered Y plane."""
    v = cfg.vision
    top = corners(lens, pose, target, v.box_length_m, v.box_height_m)
    qr = corners(lens, pose, target, v.qr_size_m, v.box_height_m)
    box = cv2.boundingRect(np.float32(top))
    image = None
    if scanner is None:
        # Unit fixtures isolate controller response from decoder variability.
        q = np.float32(qr)
        size = lens.stream.size
        edges = np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1)
        metrics = dict(size=size, box=box, top=top, qr=qr, ppm=float(edges.min()/21),
                       perspective_ratio=float(edges.max()/edges.min()), margins_px=[
                           float(q[:,0].min()), float(q[:,1].min()),
                           float(size[0]-1-q[:,0].max()), float(size[1]-1-q[:,1].max())],
                       quiet_zone_complete=True, quiet_white_fraction=1., crop_complete=True,
                       motion_blur_px=0., qr_sharpness=100., white_fraction=.4, black_fraction=.2,
                       contrast=90.)
        data = dict(metrics=metrics)
    else:
        # Encode a version 1 (21 module) symbol, removing OpenCV's two-module border.
        tile = cv2.QRCodeEncoder_create().encode("07")[2:-2, 2:-2]
        if tile.shape != (21, 21):
            raise ValueError("Unexpected synthetic symbol size")
        tile = cv2.resize(tile, (420, 420), interpolation=cv2.INTER_NEAREST)
        matrix = cv2.getPerspectiveTransform(np.float32([(0,0), (420,0), (420,420), (0,420)]),
                                             np.float32(qr))
        image = cv2.warpPerspective(tile, matrix, lens.stream.size, borderValue=255)
        image = cv2.GaussianBlur(image, (3, 3), .65)
        data = scan(image, scanner, box=box, top=top, qr=qr, modules=21)
    obs = Observation(pose.time_s, pose.time_s, str(index), pose, pose.height_agl, (0., 0., 0.),
                      lens, "box-A", range_check_m=math.dist(target, (pose.north, pose.east)),
                      confirmed=True, **data)
    return obs, image


def fault_suite(cfg, fence, initial):
    """Inject isolated faults before the decision. No actuation from this matrix."""
    lens = synthetic_lens(cfg)
    target = target_at(initial, 8.)
    rule = load_qr_rule(cfg.project.qr_rule_config)
    first, _ = capture(cfg, lens, initial, target, 0)
    second, _ = capture(cfg, lens, replace(initial, time_s=initial.time_s+.1), target, 1)
    def quality(**values):
        return replace(second, metrics=second.metrics | values)

    edge = replace(initial, north=fence.local_center.north_m+fence.safe_radius_m-.3,
                   east=fence.local_center.east_m, attitude=(0., 0., math.pi))
    near_fence = capture(cfg, lens, edge, target_at(edge, 8.), 0)[0]
    read = QRDecodeResult("07", "scripted", "synthetic", None)
    cases = {
        "correct_mount": ("QR_TOO_SMALL", [first]),
        "legacy_mount_mismatch": ("INVALID_GEOMETRY", [replace(first, lens=replace(lens, tilt_deg=45.))]),
        "angle_uncertainty": ("INVALID_GEOMETRY", [replace(first, angle_error_deg=4.)]),
        "offset_box": ("BEARING", [capture(cfg, lens, initial, target_at(initial, 7., 8.), 0)[0]]),
        "near_fence": ("GEOFENCE", [near_fence]),
        "image_edge": ("LINE_OF_SIGHT", [capture(cfg, lens, initial, target_at(initial, 8., 27.), 0)[0]]),
        "early_decode": ("SUCCESS", [replace(first, reading=read, digest="a"),
                                    replace(second, reading=read, digest="b")]),
        "unreadable": ("DECODE_FAILED", [first, quality(ppm=5.)]),
        "poor_focus": ("LOW_SHARPNESS", [first, quality(qr_sharpness=12.)]),
        "motion": ("MOTION_BLUR", [first, quality(motion_blur_px=3.)]),
        "crop": ("QR_CROP_CLIPPED", [first, quality(crop_complete=False)]),
        "false_detection": ("NO_BOX", [replace(first, confirmed=False)]),
        "target_switch": ("TARGET_LOST", [first, replace(second, target_id="B")]),
        "interruption": ("STALE_FRAME", [first, first]),
        "camera_failure": ("CAMERA_FAILURE", [first, replace(second, camera_ok=False)]),
        "gps_drift": ("INVALID_GEOMETRY", [first, replace(second, nav_error=1.)]),
        "wrong_range": ("INVALID_GEOMETRY", [replace(first, range_check_m=1.)]),
        "overshoot": ("INSUFFICIENT_CLEARANCE", [replace(first, velocity_ned=(3., 0., 0.))]),
        "floor": ("INSUFFICIENT_CLEARANCE", [replace(first, relative_alt=2.)]),
        "telemetry_loss": ("TELEMETRY_LOSS", [first, replace(second, telemetry_ok=False)]),
        "battery": ("BATTERY_RESERVE", [first, replace(second, battery_ok=False)]),
        "pilot": ("PILOT_OVERRIDE", [first, replace(second, pilot_override=True)]),
        "rtl": ("RTL", [first, replace(second, mode="RTL")]),
        "loiter": ("LOITER", [first, replace(second, mode="LOITER")]),
        "timeout": ("MISSION_TIMEOUT", [replace(first, now=initial.time_s+300)]),
        "emergency": ("EMERGENCY", [first, replace(second, emergency=True)]),
    }
    def later(dt, visible):
        return replace(first, pose=replace(initial, time_s=initial.time_s+dt), now=initial.time_s+dt,
                       capture=initial.time_s+dt, confirmed=visible, sensor_id=str(dt))
    cases["temporary_loss"] = ("QR_TOO_SMALL", [first, later(.2, False), later(.4, True)])
    cases["permanent_loss"] = ("TARGET_LOST", [first, later(.2, False), later(3.5, False)])
    for name, (expected, frames) in cases.items():
        servo = Servo(cfg, rule, fence, initial.time_s-10.)
        actions = [servo.step(frame) for frame in frames]
        decision = actions[-1]
        passed = decision.reason == expected
        if expected not in ("BEARING", "QR_TOO_SMALL"):
            passed &= not any((decision.forward, decision.down, decision.yaw_rate))
        if name in ("temporary_loss", "permanent_loss"):
            passed &= actions[1].state == "TARGET_REACQUISITION" and actions[1].forward == actions[1].down == 0
            passed &= decision.state == ("RETURN_OR_LAND" if name == "permanent_loss" else "VISUAL_APPROACH")
        if name == "early_decode":
            passed &= decision.code == "07" and decision.state == "RETURN_OR_LAND" and not actions[0].forward
        yield dict(scenario=name, state=decision.state, reason=decision.reason, passed=passed)


def trajectory(cfg, output, rendered):
    lens = synthetic_lens(cfg)
    scanner = QRScanner(cfg.vision) if rendered else None
    servo = Servo(cfg, load_qr_rule(cfg.project.qr_rule_config), fixture().boundary, 0.)
    pose = Pose(20., 0., 0., 4.5, (0., 0., 0.))
    target = (8., 0.)
    steps, timing, errors = [], [], []
    dt, speed, down = 1/cfg.mission.control_loop_hz, 0., 0.
    for index in range(350):
        start = time.perf_counter()
        # Separate exposures at slightly different attitudes. A frozen render must never vote twice.
        exposure_pose = replace(pose, attitude=(0., .001*math.sin(index), 0.)) if rendered else pose
        obs, image = capture(cfg, lens, exposure_pose, target, index, scanner)
        if rendered and obs.reading and index < 5:
            # Saved, labelled exposures for end-to-end tests of the review utility.
            path = output/f"synthetic-{index}.png"
            if not cv2.imwrite(str(path), image):
                raise IOError("Failed to save synthetic camera frame")
            label = dict(expected="07", valid=True, source="synthetic", modules=21, sensor_id=obs.sensor_id,
                         capture_s=obs.capture, pose_s=exposure_pose.time_s, age_s=0.,
                         attitude_rad=exposure_pose.attitude, height_agl=exposure_pose.height_agl,
                         north_m=pose.north, east_m=pose.east, offset_frd=lens.offset_frd,
                         calibration_crop=lens.calibrated_stream.crop, sensor_crop=lens.stream.crop,
                         box=obs.metrics["box"], top=obs.metrics["top"], target_ne=target,
                         label=corners(lens, exposure_pose, target, cfg.vision.qr_size_m, cfg.vision.box_height_m))
            Path(str(path)+".json").write_text(json.dumps(label, indent=2))
        obs = replace(obs, velocity_ned=(speed, 0., down))
        t = time.perf_counter()
        cmd = servo.step(obs)
        timing.append(((time.perf_counter()-t)*1000, (time.perf_counter()-start)*1000))
        point = lens.pixel(target, pose, cfg.vision.box_height_m)
        actual = target[0]-pose.north
        estimates = [replace(lens, tilt_deg=tilt).intersect(point, pose, cfg.vision.box_height_m,
                     pose.time_s)["north_m"]-pose.north for tilt in (45., lens.tilt_deg)]
        errors.append([abs(x-actual) for x in estimates])
        steps.append(dict(time_s=pose.time_s, remaining_m=actual, height_m=pose.height_agl,
                          state=cmd.state, reason=cmd.reason, projected_m=estimates, forward=cmd.forward,
                          down=cmd.down, margin_m=cmd.stop_margin, ppm=obs.metrics["ppm"]))
        if servo.terminal:
            if cmd.code and image is not None:
                if not cv2.imwrite(str(output/"proof.png"), image):
                    raise IOError("Proof write failed")
                (output/"proof.json").write_text(json.dumps(dict(capture_s=obs.capture, sensor_id=obs.sensor_id,
                    digest=obs.digest, decoder=obs.reading.decoder, code=cmd.code, metrics=obs.metrics,
                    votes=servo.burst.outcome.votes, source="synthetic"), indent=2))
            break
        def slew(old, new, accel):
            return old + max(-dt*accel, min(dt*accel, new-old))
        speed = slew(speed, cmd.forward, cfg.control.max_horizontal_accel_mps2)
        down = slew(down, cmd.down, cfg.control.max_vertical_accel_mps2)
        pose = replace(pose, time_s=pose.time_s+dt, north=pose.north+dt*speed, height_agl=pose.height_agl-dt*down)
    name = "rendered" if rendered else "kinematic"
    (output/f"{name}.json").write_text(json.dumps(steps, indent=2))
    return dict(source=name, terminal=asdict(cmd), steps=len(steps),
                p95_control_ms=float(np.percentile(timing, 95, axis=0)[0]),
                p95_with_render_ms=float(np.percentile(timing, 95, axis=0)[1]),
                horizontal_mae_45_corrected_m=np.mean(errors, axis=0).tolist(),
                first_success_s=pose.time_s-20 if cmd.code else None,
                overshoot_samples=sum(s["remaining_m"] <= 0 for s in steps),
                clearance_violations=sum(s["remaining_m"] < 1. or s["height_m"] < 2. for s in steps),
                lost_samples=sum(s["state"] == "TARGET_REACQUISITION" for s in steps),
                safety_stops=int(cmd.reason in {"INSUFFICIENT_CLEARANCE", "GEOFENCE", "LINE_OF_SIGHT"}))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True)
    cfg = load_settings()
    (args.out/"synthetic-calibration.json").write_text(json.dumps(
        dict(asdict(synthetic_lens(cfg).calibration), source="synthetic FOV only"), indent=2))
    faults = list(fault_suite(cfg, fixture().boundary, Pose(20., 0., 0., 4.5, (0., 0., 0.))))
    paths = [trajectory(cfg, args.out, use_decoder) for use_decoder in (False, True)]
    report = dict(faults=faults, trajectories=paths)
    (args.out/"report.json").write_text(json.dumps(report, indent=2))
    print([row for row in faults if not row["passed"]], paths)
    return int(not all(row["passed"] for row in faults) or any(
        row["overshoot_samples"] or row["clearance_violations"] for row in paths)
        or paths[1]["terminal"]["code"] != "07" or paths[0]["terminal"]["code"] is not None)


if __name__ == "__main__":
    raise SystemExit(main())
