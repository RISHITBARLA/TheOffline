"""Stage 3 camera diagnostic tool for Sony IMX477 + Picamera2.

Tests:
1. Low-resolution detection stream (default 640x480) and measured FPS
2. Optional manual exposure & analogue gain settings
3. Saving sample detection frames to disk
4. Full-resolution still capture (default 4056x3040) and seamless return to streaming

Run on the Raspberry Pi:
    python3 -m tools.camera_test --duration 5
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core.config_loader import CameraConfig, ConfigError, load_settings, resolve_project_path
from core.logging_setup import close_logging, setup_logging
from vision.camera import CameraError, CapturedFrame, DownwardCamera, save_frame

LOGGER = logging.getLogger("tools.camera_test")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI options for camera diagnostics."""
    parser = argparse.ArgumentParser(
        description="Test Sony IMX477 low-res stream, manual exposure, still capture, and FPS (Stage 3)."
    )
    parser.add_argument(
        "--config",
        default="config/settings.json",
        help="Path to settings.json (default: config/settings.json)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=5.0,
        help="Seconds to benchmark the 640x480 detection stream (default: 5.0)",
    )
    parser.add_argument(
        "--out-dir",
        default="results/camera_test",
        help="Directory to save test frames (default: results/camera_test)",
    )
    parser.add_argument(
        "--save-count",
        type=int,
        default=3,
        help="Number of low-res detection frames to save (default: 3)",
    )
    parser.add_argument(
        "--no-still",
        action="store_true",
        help="Skip the 4056x3040 full-resolution still capture.",
    )
    parser.add_argument(
        "--manual-exposure",
        action="store_true",
        help="Force manual exposure mode (requires --exposure-us and --gain, or config values).",
    )
    parser.add_argument(
        "--exposure-us",
        type=int,
        default=None,
        help="Manual exposure time in microseconds (e.g. 2000 for bright sunlight).",
    )
    parser.add_argument(
        "--gain",
        type=float,
        default=None,
        help="Manual analogue gain (e.g. 1.5).",
    )
    parser.add_argument(
        "--threaded",
        action="store_true",
        help="Benchmark frames pulled from the non-blocking background capture queue.",
    )
    return parser.parse_args(argv)


def apply_cli_camera_overrides(cam_cfg: CameraConfig, args: argparse.Namespace) -> CameraConfig:
    """Apply optional CLI manual-exposure overrides onto ``CameraConfig``."""
    manual_exp = cam_cfg.manual_exposure or bool(args.manual_exposure)
    exp_us = args.exposure_us if args.exposure_us is not None else cam_cfg.exposure_time_us
    gain = args.gain if args.gain is not None else cam_cfg.analogue_gain

    if args.exposure_us is not None or args.gain is not None:
        manual_exp = True

    if manual_exp and (exp_us is None or exp_us <= 0 or gain is None or gain <= 0):
        raise CameraError(
            "Manual exposure enabled, so both --exposure-us (>0) and --gain (>0) must be provided "
            "(either via CLI flags or in config/settings.json)."
        )

    return dataclasses.replace(
        cam_cfg,
        manual_exposure=manual_exp,
        exposure_time_us=exp_us,
        analogue_gain=gain,
    )


def _format_exposure_meta(frame: CapturedFrame) -> str:
    exp = frame.metadata.get("ExposureTime")
    gain = frame.metadata.get("AnalogueGain")
    exp_str = f"{exp}us" if exp is not None else "N/A"
    gain_str = f"{float(gain):.2f}x" if gain is not None else "N/A"
    return f"ExposureTime={exp_str}, AnalogueGain={gain_str}"


def run_camera_test(
    camera: DownwardCamera,
    cam_cfg: CameraConfig,
    out_dir: Path,
    duration_s: float,
    save_count: int,
    capture_still: bool,
    threaded: bool,
) -> int:
    """Run the full camera benchmark, frame saving, and still capture test."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    frame_latencies_ms: list[float] = []
    last_frame: CapturedFrame | None = None

    camera.open()
    print(f"Camera opened (selected sensor mode: {camera.selected_sensor_size})")
    print(
        f"Streaming {cam_cfg.low_res_width}x{cam_cfg.low_res_height} "
        f"({'threaded queue' if threaded else 'direct capture'}, target={cam_cfg.fps} fps, "
        f"manual_exposure={cam_cfg.manual_exposure}) for {duration_s:.1f}s..."
    )

    if threaded:
        camera.start_stream()

    # Warm up 3 frames so AE/pipeline stabilizes before timing FPS.
    for _ in range(3):
        if threaded:
            camera.get_latest_frame(timeout_s=1.0)
        else:
            camera.capture_detection_frame()

    save_interval = max(1, int(cam_cfg.fps))
    saved_lores = 0
    start_t = time.monotonic()
    deadline = start_t + max(0.5, duration_s)

    while time.monotonic() < deadline:
        t0 = time.monotonic()
        frame = (
            camera.get_latest_frame(timeout_s=0.5)
            if threaded
            else camera.capture_detection_frame()
        )
        t1 = time.monotonic()
        if frame is None:
            continue

        frame_latencies_ms.append((t1 - t0) * 1000.0)
        last_frame = frame
        idx = len(frame_latencies_ms)

        if saved_lores < save_count and (idx == 1 or idx % save_interval == 0):
            saved_lores += 1
            dest = out_dir / f"detection_{saved_lores:03d}.jpg"
            save_frame(frame, dest, jpeg_quality=cam_cfg.jpeg_quality)
            saved_paths.append(dest)
            LOGGER.info(
                "Saved low-res frame %s (%dx%d, %s)",
                dest,
                frame.width,
                frame.height,
                _format_exposure_meta(frame),
            )

    elapsed_s = max(0.001, time.monotonic() - start_t)
    if threaded:
        camera.stop_stream()

    frame_count = len(frame_latencies_ms)
    measured_fps = frame_count / elapsed_s
    avg_ms = sum(frame_latencies_ms) / max(1, frame_count)
    min_ms = min(frame_latencies_ms) if frame_latencies_ms else 0.0
    max_ms = max(frame_latencies_ms) if frame_latencies_ms else 0.0

    still_frame: CapturedFrame | None = None
    still_elapsed_ms: float | None = None
    post_still_ok = False

    if capture_still:
        print(f"Capturing full-resolution still ({cam_cfg.still_width}x{cam_cfg.still_height})...")
        st0 = time.monotonic()
        still_frame = camera.capture_full_res_still()
        still_elapsed_ms = (time.monotonic() - st0) * 1000.0
        still_path = out_dir / "still_fullres.jpg"
        save_frame(still_frame, still_path, jpeg_quality=cam_cfg.jpeg_quality)
        saved_paths.append(still_path)
        LOGGER.info(
            "Saved full-res still %s (%dx%d in %.1f ms, %s)",
            still_path,
            still_frame.width,
            still_frame.height,
            still_elapsed_ms,
            _format_exposure_meta(still_frame),
        )

        # Verify detection stream resumes smoothly after still mode switch.
        recovery = camera.capture_detection_frame()
        post_still_ok = recovery.width == cam_cfg.low_res_width and recovery.height == cam_cfg.low_res_height

    print("\n" + "=" * 68)
    print("CAMERA TEST SUMMARY (STAGE 3)")
    print("=" * 68)
    print(f"  Detection stream : {cam_cfg.low_res_width}x{cam_cfg.low_res_height} ({cam_cfg.pixel_format})")
    print(f"  Sensor mode      : {camera.selected_sensor_size}")
    print(f"  Frames captured  : {frame_count} in {elapsed_s:.2f}s")
    print(f"  Measured FPS     : {measured_fps:.2f} fps (target: {cam_cfg.fps} fps)")
    print(f"  Frame latency    : avg={avg_ms:.1f}ms, min={min_ms:.1f}ms, max={max_ms:.1f}ms")
    if last_frame is not None:
        print(f"  Last stream meta : {_format_exposure_meta(last_frame)}")
    if still_frame is not None and still_elapsed_ms is not None:
        print(
            f"  Full-res still   : {still_frame.width}x{still_frame.height} in {still_elapsed_ms:.1f}ms "
            f"({_format_exposure_meta(still_frame)})"
        )
        print(f"  Stream recovery  : {'PASS' if post_still_ok else 'FAIL'}")
    print(f"  Saved files ({len(saved_paths)}):")
    for p in saved_paths:
        print(f"    - {p}")
    print("=" * 68)
    return 0 if frame_count > 0 else 1


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Stage 3 camera diagnostics."""
    args = parse_args(argv)

    try:
        settings = load_settings(args.config)
        cam_cfg = apply_cli_camera_overrides(settings.camera, args)
    except (ConfigError, CameraError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    out_dir = resolve_project_path(args.out_dir, project_root=settings.project_root)
    run_log = setup_logging(settings.logging, run_tag="camera_test")
    print(f"Stage 3 camera test starting (log: {run_log})")

    camera = DownwardCamera(cam_cfg)
    try:
        return run_camera_test(
            camera=camera,
            cam_cfg=cam_cfg,
            out_dir=out_dir,
            duration_s=args.duration,
            save_count=max(0, args.save_count),
            capture_still=not args.no_still,
            threaded=args.threaded,
        )
    except KeyboardInterrupt:
        print("\nInterrupted by user (Ctrl+C). Closing camera...")
        return 0
    except CameraError as exc:
        LOGGER.error("Camera error: %s", exc)
        print(f"\nCAMERA ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        LOGGER.exception("Unexpected error during camera_test: %s", exc)
        print(f"\nUNEXPECTED ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        camera.close()
        close_logging()


if __name__ == "__main__":
    raise SystemExit(main())
