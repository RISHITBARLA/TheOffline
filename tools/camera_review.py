"""Local-only IMX477 replay. Paths must be files, never devices or network streams."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import re
import time

import cv2
import numpy as np

from core.config_loader import load_settings
from mission.qr_payload_parser import load_qr_rule
from tools.qr_replay import evaluate, recorded, summary
from vision.box_detection import load_camera_calibration, YoloNcnnBoxDetector
from vision.qr_geometry import Lens, Pose, Stream, synchronized_pose
from vision.qr_readability import compare_reference, diagnose, find_qr, measure, quad_center
from vision.qr_scanner import QRScanner


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def log_report(path):
    """Summarize start checks, timestamped mission text or recorder JSONL without inferring pose."""
    if path.suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        return dict(file=path.name, rows=len(rows), modes=sorted({r.get("Mode", "") for r in rows}),
                    rejected=sum(r.get("Start result") == "Rejected" for r in rows),
                    sources=sorted({r.get("Source", "") for r in rows}), projection_samples=None)
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    if path.suffix == ".jsonl":
        data = [json.loads(line) for line in lines if line.strip()]
        return dict(file=path.name, rows=len(data),
                    confirmed=sum(bool(r.get("box_confirmed")) for r in data),
                    mission_digits=[r["two_digit_code"] for r in data if r.get("two_digit_code")])
    return dict(file=path.name, rows=len(lines), transitions=[line for line in lines if "MISSION STATE:" in line],
                qr_attempts=[line for line in lines if "QR attempt [" in line],
                timestamps=sum(bool(re.search(r"mono=\+\d+\.\d+s", line)) for line in lines))


def sources(path):
    """A sibling image.png.json or video.mp4.json provides original-pixel annotations."""
    if path.is_dir():
        for row, image in recorded(path):
            yield row, image
        return
    if not path.is_file():
        raise ValueError(f"Expected a saved file: {path}")
    sidecar = Path(str(path)+".json")
    info = read_json(sidecar) if sidecar.is_file() else {}
    if path.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}:
        video = cv2.VideoCapture(str(path.resolve()))
        try:
            if not video.isOpened():
                raise ValueError("Unreadable recording")
            index = 0
            while True:
                ok, frame = video.read()
                if not ok:
                    break
                row = info.get("frames", {}).get(str(index), {})
                yield dict(frame_id=f"{path.name}-{index}", video_ms=video.get(cv2.CAP_PROP_POS_MSEC)) | row, frame
                index += 1
        finally:
            video.release()
    else:
        yield dict(frame_id=path.name) | info, cv2.imread(str(path), cv2.IMREAD_UNCHANGED)


def geometry(row, metrics, cfg, calibration, poses):
    """Truth is independent of model inputs. Never substitute relative altitude for AGL."""
    points = metrics.get("qr") or metrics.get("top")
    if not points or calibration is None:
        return dict(status="MISSING_CORNERS" if not points else "MISSING_CALIBRATION")
    try:
        capture_s = row["capture_s"]
        pose = synchronized_pose(poses, capture_s) if poses else Pose(
            row["pose_s"], row["north_m"], row["east_m"], row["height_agl"], tuple(row["attitude_rad"]))
        base = Stream((calibration.image_width, calibration.image_height), tuple(row["calibration_crop"]))
        source = Stream(tuple(metrics["size"]), tuple(row["sensor_crop"]), row.get("content"))
        center = quad_center(points)
        estimates = {}
        for name, tilt in (("legacy", 45.), ("configured", cfg.vision.camera_pitch_deg)):
            lens = Lens(calibration, base, source, tilt, cfg.vision.camera_yaw_offset_deg,
                        row.get("mount_roll_deg", 0.), tuple(row["offset_frd"]))
            top_height = row.get("box_height_m", cfg.vision.box_height_m)
            hit = lens.intersect(center, pose, top_height, capture_s)
            world = hit["north_m"], hit["east_m"]
            distance = math.dist(world, (pose.north, pose.east))
            truth = row.get("target_ne")
            error = pixel_error = range_error = None
            if truth is not None:
                error = math.dist(world, truth)
                pixel_error = math.dist(lens.pixel(truth, pose, top_height), center)
                range_error = distance - math.dist(truth, (pose.north, pose.east))
            estimates[name] = dict(**hit, horizontal_m=distance, tilt_deg=tilt, position_error_m=error,
                                   projection_error_px=pixel_error, range_error_m=range_error)
        return dict(status="OK", **estimates)
    except (KeyError, TypeError, ValueError, cv2.error) as exc:
        return dict(status="INVALID_GEOMETRY", detail=str(exc))


def review(row, image, cfg, scanner, rule, calibration, poses, references, detector=None):
    if image is None:
        return dict(frame_id=row["frame_id"], reasons=["NO_FRAME"], views=[])
    start = time.perf_counter()
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    row = dict(row)
    box = row.get("box")
    if detector and not box:
        candidates = detector.detect(image if image.ndim == 3 else cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
        if candidates:
            chosen = max(candidates, key=lambda c: c.confidence)
            box = chosen.bbox
            row["box_confidence"] = chosen.confidence
    if row.get("lores_box") and row.get("lores_crop") and row.get("sensor_crop"):
        # Calibration and crop offsets are in a common full-sensor coordinate system.
        lores = Stream(tuple(row["lores_size"]), tuple(row["lores_crop"]), row.get("lores_content"))
        target = Stream(gray.shape[1::-1], tuple(row["sensor_crop"]), row.get("content"))
        box = lores.map_box(target, row["lores_box"])
    if row.get("top") and not box:
        box = cv2.boundingRect(np.float32(row["top"]))
    row["box"] = box
    row.setdefault("source", "offline")
    if row.get("expected") is not None and not isinstance(row["expected"], str):
        raise ValueError("Expected payload must be text, including leading zeros")
    views, debug, _ = evaluate(scanner, rule, row, gray, 350, cfg.vision.qr_min_sharpness)
    qr = row.get("qr")  # curated symbol corners only, never crop-local trace coordinates
    if qr is None:
        for view in views:
            # Only translate coordinates in the original sampling grid.
            # Rectification has no inverse homography in the legacy decode trace.
            info = debug[view["view"]]
            if view["view"] == "rectified" or not view["raw"] or len(info["corners"]) != 4:
                continue
            x, y = info["bounds"][:2] if info["bounds"] else (0, 0)
            qr = [(u+x, v+y) for u, v in info["corners"]]
            break
    if qr is None:
        qr = find_qr(gray)
    info = measure(gray, box=box, top=row.get("top"), qr=qr, crop=row.get("crop"),
                   modules=row.get("modules"), exposure_us=row.get("exposure_us"), gain=row.get("gain"),
                   motion_px_s=row.get("motion_px_s"), candidate_confidence=row.get("candidate_confidence"))
    projection = geometry(row, info, cfg, calibration, poses)
    code = next((v["code"] for v in views if v["code"]), None)
    read = "NO_CONSENSUS" if code else ("INVALID_PAYLOAD" if any(
        v["reason"] == "INVALID_PAYLOAD" for v in views) else "DECODE_FAILED")
    # Untimed stills are useful for optical inspection only. Freshness stays unknown.
    age = row.get("age_s")
    causes = diagnose(info, age_s=age if age is not None else 0., stable=row.get("confirmed", True),
                      locked=row.get("locked", False), min_ppm=cfg.vision.qr_min_pixels_per_module,
                      min_sharpness=cfg.vision.qr_min_sharpness, decode_status=read)
    if age is None:
        causes.append("UNKNOWN_AGE")
    if projection["status"] == "INVALID_GEOMETRY":
        causes.append("INVALID_GEOMETRY")
    verified = (bool(code) and row.get("valid") is True and code == row.get("expected")
                and all(v["code"] in (None, code) for v in views) and not row.get("preview")
                and bool(info["qr"]) and info["qr_sharpness"] is not None)
    return dict(frame_id=row["frame_id"], capture_s=row.get("capture_s"), video_ms=row.get("video_ms"),
                box_confidence=row.get("box_confidence"), age_s=row.get("age_s"),
                measurements=info, geometry=projection, reasons=causes, single_frame_code=code,
                eligible_reference=verified, reference_ratios=compare_reference(info, references),
                views=views, processing_ms=(time.perf_counter()-start)*1000)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", type=Path, nargs="*")
    ap.add_argument("--log", type=Path, action="append", default=[])
    ap.add_argument("--poses", type=Path, help="Synchronized JSONL vehicle reference samples")
    ap.add_argument("--calibration", type=Path, default=Path("config/camera_calib.json"))
    ap.add_argument("--profile", type=Path, default=Path("config/qr_reference.json"))
    ap.add_argument("--detect-box", action="store_true", help="Use local NCNN weights for missing box labels")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if not args.inputs and not args.log:
        ap.error("Supply saved frames, recordings, trace directories or logs")
    cfg = load_settings()
    profile = read_json(args.profile)
    calibration = load_camera_calibration(args.calibration)
    poses = []
    if args.poses:
        for line in args.poses.read_text().splitlines():
            r = json.loads(line)
            poses.append(Pose(r["pose_s"], r["north_m"], r["east_m"], r["height_agl"], tuple(r["attitude_rad"])))
    detector = YoloNcnnBoxDetector(cfg.vision) if args.detect_box else None
    scanner, rule = QRScanner(cfg.vision), load_qr_rule(cfg.project.qr_rule_config)
    args.out.mkdir(parents=True)
    additions, views = [], []
    with (args.out/"review.jsonl").open("w", encoding="utf8") as output:
        for path in args.inputs:
            for row, image in sources(path):
                result = review(row, image, cfg, scanner, rule, calibration, poses, profile["references"], detector)
                if result.get("eligible_reference"):
                    additions.append(dict(result["measurements"], frame_id=row["frame_id"], source=row.get("source"),
                                          code=result["single_frame_code"]))
                output.write(json.dumps(result, allow_nan=False)+"\n")
                views.extend(result["views"])
    profile["references"].extend(additions)
    report = dict(logs=[log_report(path) for path in args.log], new_references=len(additions),
                  views=list(summary(views)))
    (args.out/"profile.json").write_text(json.dumps(profile, indent=2))
    (args.out/"report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
