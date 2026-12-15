"""Stage 8/Task 8 outdoor field data collector for grass & concrete detector testing.

Saves low-resolution detection frames (``lores/*.jpg``) plus occasional
full-resolution stills (``stills/*.jpg``) along with JSONL metadata (time,
altitude, detections, exposure, surface tag) and a pre-built ``labels_template.csv``
ready for evaluation with ``tools/detector_eval.py``.

Can run WITH Pixhawk connected (live altitude/GPS/attitude) OR standalone with a
Pi battery bank (falls back gracefully to ``--alt``). Strictly read-only & offline.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import logging
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core.config_loader import AppSettings, ConfigError, load_settings
from core.logging_setup import DroneClock, close_logging, get_drone_clock, setup_logging
from flight.pixhawk_connection import PixhawkConnection, PixhawkConnectionError
from flight.telemetry import TelemetryService, TelemetrySnapshot, TelemetryStore
from tools.camera_test import apply_cli_camera_overrides
from vision.box_detection import (
    BoxConfirmationTracker,
    BoxDetector,
    create_box_detector,
    estimate_ground_offset_m,
    load_camera_calibration,
)
from vision.camera import CameraError, DownwardCamera, save_frame
from vision.qr_scanner import QRScanner

LOGGER = logging.getLogger("tools.field_capture")
_SESSION_RE = re.compile(r"^session_(\d+)$")


@dataclass(frozen=True)
class FieldCaptureSummary:
    """Summary metrics from one outdoor field capture session."""

    session_dir: Path
    lores_count: int
    still_count: int
    detected_frames: int
    confirmed_frames: int
    labels_csv: Path
    metadata_jsonl: Path


def allocate_session_dir(root: Path, session_id: str | None = None) -> Path:
    """Create and return next ``logs/field_captures/session_XXXX`` directory."""
    root.mkdir(parents=True, exist_ok=True)
    if session_id:
        out = root / session_id.strip()
        out.mkdir(parents=True, exist_ok=True)
        return out
    highest = 0
    for child in root.iterdir():
        if child.is_dir():
            m = _SESSION_RE.match(child.name)
            if m:
                highest = max(highest, int(m.group(1)))
    out = root / f"session_{highest + 1:04d}"
    out.mkdir(parents=True, exist_ok=True)
    return out


def _read_altitude_from_snapshot(snap: TelemetrySnapshot | None, fallback_alt_m: float | None) -> tuple[float | None, str]:
    if snap is not None and snap.position is not None:
        if snap.position.relative_alt_m is not None:
            return (float(snap.position.relative_alt_m), "pixhawk_rel_alt")
        if snap.position.down_m is not None:
            return (float(-snap.position.down_m), "pixhawk_local_ned")
    if fallback_alt_m is not None:
        return (float(fallback_alt_m), "cli_fallback")
    return (None, "unavailable")


def capture_field_session(
    camera: DownwardCamera,
    settings: AppSettings,
    session_dir: Path,
    duration_s: float = 30.0,
    save_hz: float = 2.0,
    still_every: int = 10,
    surface: str = "",
    fallback_alt_m: float | None = None,
    default_label: str = "",
    scan_still_qr: bool = False,
    telemetry: TelemetryStore | None = None,
    detector: BoxDetector | None = None,
    clock: DroneClock | None = None,
    file_prefix: str = "",
) -> FieldCaptureSummary:
    """Stream low-res frames + occasional full-res stills with detection metadata."""
    lores_dir = session_dir / "lores"
    stills_dir = session_dir / "stills"
    lores_dir.mkdir(parents=True, exist_ok=True)
    stills_dir.mkdir(parents=True, exist_ok=True)

    clk = clock if clock is not None else get_drone_clock()
    calib = load_camera_calibration(settings.project.camera_calib_config)
    det = detector if detector is not None else create_box_detector(settings.vision, calibration=calib)
    tracker = BoxConfirmationTracker(
        required_hits=settings.vision.confirmation_frames,
        window_size=settings.vision.confirmation_window,
        max_center_jump_px=settings.vision.box_track_max_jump_px,
    )
    scanner = QRScanner(settings.vision) if scan_still_qr else None

    meta_path = session_dir / "metadata.jsonl"
    labels_path = session_dir / "labels_template.csv"

    period_s = 1.0 / max(0.1, float(save_hz))
    lores_count = 0
    still_count = 0
    detected_frames = 0
    confirmed_frames = 0
    last_save_mono = 0.0

    camera.open()
    camera.start_stream()
    start_mono = time.monotonic()

    try:
        with (
            meta_path.open("a", encoding="utf-8") as meta_fp,
            labels_path.open("w", encoding="utf-8", newline="") as csv_fp,
        ):
            csv_writer = csv.writer(csv_fp)
            csv_writer.writerow(["filename", "has_box", "x", "y", "w", "h", "surface", "notes"])

            while duration_s <= 0.0 or (time.monotonic() - start_mono) < duration_s:
                frame = camera.get_latest_frame(timeout_s=0.5)
                if frame is None:
                    continue
                now = time.monotonic()
                if (now - last_save_mono) < period_s:
                    continue
                last_save_mono = now

                cands = det.detect(frame.image)
                box_state = tracker.update(cands)
                snap = telemetry.get_snapshot() if telemetry is not None else None
                alt_m, alt_src = _read_altitude_from_snapshot(snap, fallback_alt_m)

                if cands:
                    detected_frames += 1
                if box_state.confirmed:
                    confirmed_frames += 1

                lores_count += 1
                clean_prefix = re.sub(r"[^A-Za-z0-9_-]+", "_", file_prefix.strip()).strip("_") if file_prefix else ""
                fname = f"{clean_prefix}_f{lores_count:05d}.jpg" if clean_prefix else f"frame_{lores_count:06d}.jpg"
                fpath = lores_dir / fname
                save_frame(frame, fpath, jpeg_quality=settings.camera.jpeg_quality)

                offset_dict = None
                if box_state.candidate is not None and alt_m is not None and alt_m > 0.0:
                    att = snap.attitude if snap is not None else None
                    est = estimate_ground_offset_m(
                        pixel_x=box_state.candidate.center_px[0],
                        pixel_y=box_state.candidate.center_px[1],
                        altitude_m=alt_m,
                        camera_cfg=settings.camera,
                        image_width_px=frame.width,
                        image_height_px=frame.height,
                        roll_rad=att.roll_rad if att else 0.0,
                        pitch_rad=att.pitch_rad if att else 0.0,
                        yaw_rad=att.yaw_rad if att else None,
                        camera_yaw_offset_deg=settings.vision.camera_yaw_offset_deg,
                        calibration=calib,
                        pixel_already_undistorted=bool(getattr(det, "is_calibrated", False)),
                    )
                    offset_dict = {
                        "forward_m": round(est.forward_m, 3),
                        "right_m": round(est.right_m, 3),
                    }

                row_meta = {
                    "type": "lores",
                    "index": lores_count,
                    "file": f"lores/{fname}",
                    "timestamp_mono": round(frame.timestamp_mono, 4),
                    "clock": clk.format_timestamp(),
                    "surface": surface,
                    "altitude_m": None if alt_m is None else round(alt_m, 3),
                    "altitude_source": alt_src,
                    "exposure_us": frame.metadata.get("ExposureTime"),
                    "analogue_gain": frame.metadata.get("AnalogueGain"),
                    "confirmed": box_state.confirmed,
                    "hits": box_state.hits,
                    "ground_offset_m": offset_dict,
                    "detections": [
                        {
                            "bbox": list(c.bbox),
                            "a3_sheet_bbox": list(c.a3_sheet_bbox) if c.a3_sheet_bbox else None,
                            "confidence": round(c.confidence, 4),
                            "source": c.source,
                        }
                        for c in cands
                    ],
                }
                meta_fp.write(json.dumps(row_meta) + "\n")
                csv_writer.writerow([fname, default_label, "", "", "", "", surface, ""])

                if still_every > 0 and (lores_count % still_every) == 0:
                    still = camera.capture_full_res_still()
                    still_count += 1
                    sname = f"still_{still_count:06d}.jpg"
                    spath = stills_dir / sname
                    save_frame(still, spath, jpeg_quality=settings.camera.jpeg_quality)

                    qr_info = None
                    if scanner is not None:
                        qr_res = scanner.scan_frame(still.image)
                        if qr_res is not None:
                            qr_info = {
                                "payload": qr_res.payload,
                                "decoder": qr_res.decoder,
                                "variant": qr_res.variant,
                            }

                    still_meta = {
                        "type": "still",
                        "index": still_count,
                        "file": f"stills/{sname}",
                        "timestamp_mono": round(still.timestamp_mono, 4),
                        "clock": clk.format_timestamp(),
                        "surface": surface,
                        "altitude_m": None if alt_m is None else round(alt_m, 3),
                        "altitude_source": alt_src,
                        "width": still.width,
                        "height": still.height,
                        "qr_decode": qr_info,
                    }
                    meta_fp.write(json.dumps(still_meta) + "\n")
                    meta_fp.flush()
                    LOGGER.info(
                        "Field still %s saved (%dx%d, lores=%d, detected=%d)",
                        sname,
                        still.width,
                        still.height,
                        lores_count,
                        len(cands),
                    )
    except KeyboardInterrupt:
        print("\nField capture stopped by user (Ctrl+C).")
    finally:
        camera.close()

    return FieldCaptureSummary(
        session_dir=session_dir,
        lores_count=lores_count,
        still_count=still_count,
        detected_frames=detected_frames,
        confirmed_frames=confirmed_frames,
        labels_csv=labels_path,
        metadata_jsonl=meta_path,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI options for outdoor vision capture."""
    parser = argparse.ArgumentParser(
        description="Capture outdoor low-res frames + occasional full-res stills with metadata."
    )
    parser.add_argument("--config", default="config/settings.json", help="Path to settings.json")
    parser.add_argument("--out-dir", default=None, help="Optional session output directory override")
    parser.add_argument(
        "--prefix",
        default="",
        help="Optional filename prefix (e.g. sand_brown_s01 -> sand_brown_s01_f00001.jpg)",
    )
    parser.add_argument("--surface", default="", help="Surface label tag (e.g. grass or concrete)")
    parser.add_argument("--duration", type=float, default=30.0, help="Capture duration in s (0 = until Ctrl+C)")
    parser.add_argument("--save-hz", type=float, default=2.0, help="Low-res save rate in Hz (default: 2.0)")
    parser.add_argument("--still-every", type=int, default=10, help="Capture full-res still every N frames (0=off)")
    parser.add_argument("--alt", type=float, default=None, help="Fallback altitude (m) when Pixhawk is absent")
    parser.add_argument(
        "--default-label",
        default="",
        choices=["", "0", "1"],
        help="Prefill has_box in labels_template.csv (1=box in all shots, 0=negative/empty, ''=blank)",
    )
    parser.add_argument("--scan-qr", action="store_true", help="Also run QRScanner on saved full-res stills")
    parser.add_argument("--no-pixhawk", action="store_true", help="Skip MAVLink altitude connection")
    parser.add_argument("--port", default=None, help="Override MAVLink port/URI")
    parser.add_argument("--baud", type=int, default=None, help="Override baud rate")
    parser.add_argument("--manual-exposure", action="store_true", help="Enable manual exposure")
    parser.add_argument("--exposure-us", type=int, default=None, help="Manual exposure in microseconds")
    parser.add_argument("--gain", type=float, default=None, help="Manual analogue gain")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run outdoor field capture session."""
    args = parse_args(argv)
    try:
        settings = load_settings(args.config)
        cam_cfg = apply_cli_camera_overrides(settings.camera, args)
        settings = dataclasses.replace(settings, camera=cam_cfg)
    except (ConfigError, CameraError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    run_log = setup_logging(settings.logging, run_tag="field_capture")
    session_dir = (
        Path(args.out_dir)
        if args.out_dir
        else allocate_session_dir(settings.logging.log_dir / "field_captures")
    )
    session_dir.mkdir(parents=True, exist_ok=True)

    conn: PixhawkConnection | None = None
    service: TelemetryService | None = None
    store: TelemetryStore | None = None

    if not args.no_pixhawk:
        mav_cfg = dataclasses.replace(
            settings.mavlink,
            port=args.port if args.port is not None else settings.mavlink.port,
            baud=args.baud if args.baud is not None else settings.mavlink.baud,
            connect_timeout_s=min(settings.mavlink.connect_timeout_s, 4.0),
        )
        conn = PixhawkConnection(mav_cfg)
        store = TelemetryStore(clock=get_drone_clock())
        try:
            conn.connect()
            endpoint = conn.wait_for_heartbeat(timeout_s=4.0, on_other_message=store.handle_message)
            store.set_target_system(endpoint.system_id)
            service = TelemetryService(conn, mav_cfg, store=store, enable_gcs_heartbeat=False)
            service.start()
            print(f"Pixhawk connected ({mav_cfg.port}); logging live telemetry altitude.")
        except PixhawkConnectionError as exc:
            LOGGER.warning("Pixhawk not available (%s); continuing camera-only capture.", exc)
            print(f"NOTE: Pixhawk unavailable ({exc}); using --alt={args.alt}.")
            conn.close()
            conn = None
            store = None
            service = None

    camera = DownwardCamera(settings.camera)
    print(f"Field capture starting -> {session_dir} (surface={args.surface or 'unspecified'}, log={run_log.name})")
    try:
        summary = capture_field_session(
            camera=camera,
            settings=settings,
            session_dir=session_dir,
            duration_s=args.duration,
            save_hz=args.save_hz,
            still_every=args.still_every,
            surface=args.surface,
            fallback_alt_m=args.alt,
            default_label=args.default_label,
            scan_still_qr=args.scan_qr,
            telemetry=store,
            file_prefix=args.prefix,
        )
        print("\n=== FIELD CAPTURE COMPLETE ===")
        print(f"  Session folder   : {summary.session_dir}")
        print(f"  Low-res frames   : {summary.lores_count}")
        print(f"  Full-res stills  : {summary.still_count}")
        print(f"  Frames w/ hits   : {summary.detected_frames} (confirmed={summary.confirmed_frames})")
        print(f"  Metadata JSONL   : {summary.metadata_jsonl}")
        print(f"  Labels template  : {summary.labels_csv}")
        return 0
    except (CameraError, RuntimeError) as exc:
        print(f"CAPTURE ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        if service is not None:
            service.stop()
        if conn is not None:
            conn.close()
        close_logging()


if __name__ == "__main__":
    raise SystemExit(main())
