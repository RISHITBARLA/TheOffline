"""Stage 5 vision benchmark tool for measuring Raspberry Pi FPS and latency.

Measures:
- Box detector compute FPS & per-frame latency (mean, median, P95, max ms)
- Optional end-to-end camera + box detection (+ QR ROI scan) throughput on Pi

Usage on the Pi:
  # 1. Pure CPU benchmark on synthetic 640x480 box+A3 scene (no camera needed)
  python3 -m tools.benchmark --synthetic --frames 100

  # 2. Live camera + ClassicalBoxDetector benchmark on Pi
  python3 -m tools.benchmark --camera --frames 100

  # 3. Live camera + box detection + QR ROI scan benchmark
  python3 -m tools.benchmark --camera --with-qr --frames 60
"""

from __future__ import annotations

import argparse
import logging
import statistics
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    import cv2
    import numpy as np
except ImportError:  # pragma: no cover - installed on Raspberry Pi
    cv2 = None
    np = None

from core.config_loader import ConfigError, load_settings
from core.logging_setup import close_logging, setup_logging
from vision.box_detection import (
    BoxConfirmationTracker,
    BoxDetectionError,
    create_box_detector,
)
from vision.camera import CameraError, DownwardCamera
from vision.qr_scanner import QRScanner

LOGGER = logging.getLogger("tools.benchmark")


def make_synthetic_box_frame(width: int = 640, height: int = 480) -> Any:
    """Create a realistic synthetic 640x480 BGR test image containing a box + white A3 cue."""
    if cv2 is None or np is None:
        raise BoxDetectionError("OpenCV (cv2) and NumPy are required to generate synthetic frames.")

    img = np.full((height, width, 3), (75, 110, 65), dtype=np.uint8)  # grass-like background
    # Outer cardboard/TV box
    bx0, by0, bx1, by1 = width // 2 - 90, height // 2 - 70, width // 2 + 90, height // 2 + 70
    cv2.rectangle(img, (bx0, by0), (bx1, by1), (60, 90, 130), -1)
    cv2.rectangle(img, (bx0, by0), (bx1, by1), (30, 45, 70), 2)

    # White A3 sheet (1.414 aspect ratio) on box top
    ax0, ay0, ax1, ay1 = width // 2 - 42, height // 2 - 30, width // 2 + 42, height // 2 + 30
    cv2.rectangle(img, (ax0, ay0), (ax1, ay1), (245, 245, 245), -1)

    # Dark simulated QR texture inside A3 sheet
    for r in range(ay0 + 8, ay1 - 8, 8):
        for c in range(ax0 + 14, ax1 - 14, 8):
            if ((r + c) // 8) % 2 == 0:
                cv2.rectangle(img, (c, r), (c + 5, r + 5), (20, 20, 20), -1)
    return img


def compute_latency_stats(latencies_ms: list[float]) -> dict[str, float]:
    """Compute summary latency and FPS metrics from per-frame durations in milliseconds."""
    if not latencies_ms:
        return {"count": 0.0, "fps": 0.0, "mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
    ordered = sorted(latencies_ms)
    total_s = sum(latencies_ms) / 1000.0
    p95_idx = min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))
    return {
        "count": float(len(latencies_ms)),
        "fps": float(len(latencies_ms)) / max(1e-6, total_s),
        "mean_ms": statistics.fmean(latencies_ms),
        "median_ms": statistics.median(latencies_ms),
        "p95_ms": ordered[p95_idx],
        "max_ms": ordered[-1],
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the Stage 5 benchmark tool."""
    parser = argparse.ArgumentParser(description="Benchmark Stage 5 box detection FPS on Raspberry Pi.")
    parser.add_argument("--config", default="config/settings.json", help="Path to settings.json")
    parser.add_argument("--frames", type=int, default=100, help="Number of frames to benchmark (default: 100)")
    parser.add_argument("--camera", action="store_true", help="Benchmark using live IMX477 camera stream.")
    parser.add_argument("--synthetic", action="store_true", help="Benchmark pure detector CPU speed on synthetic frame.")
    parser.add_argument("--with-qr", action="store_true", help="Also run QRScanner.scan_roi when a box is detected.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run Stage 5 box detection FPS benchmark."""
    args = parse_args(argv)
    use_camera = bool(args.camera) and not bool(args.synthetic)

    try:
        settings = load_settings(args.config)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    if cv2 is None or np is None:
        print("ERROR: OpenCV (cv2) and NumPy are required. Run inside Pi .venv.", file=sys.stderr)
        return 1

    run_log = setup_logging(settings.logging, run_tag="benchmark")
    detector = create_box_detector(settings.vision, calib_path=settings.project.camera_calib_config)
    tracker = BoxConfirmationTracker(
        required_hits=settings.vision.confirmation_frames,
        window_size=settings.vision.confirmation_window,
        max_center_jump_px=settings.vision.box_track_max_jump_px,
    )
    scanner = QRScanner(settings.vision) if args.with_qr else None

    detect_ms: list[float] = []
    e2e_ms: list[float] = []
    detections_count = 0
    confirmed_count = 0

    try:
        n_frames = max(1, int(args.frames))
        print(
            f"Benchmark starting (mode={'LIVE_CAMERA' if use_camera else 'SYNTHETIC'}, "
            f"backend={detector.name}, frames={n_frames}, with_qr={args.with_qr}, log={run_log.name})"
        )

        if use_camera:
            with DownwardCamera(settings.camera) as cam:
                cam.start_stream()
                for _ in range(3):
                    cam.get_latest_frame(timeout_s=1.0)

                wall_start = time.monotonic()
                for _ in range(n_frames):
                    t_loop0 = time.monotonic()
                    frame = cam.get_latest_frame(timeout_s=0.5)
                    if frame is None:
                        continue
                    t_det0 = time.monotonic()
                    cands = detector.detect(frame.image)
                    state = tracker.update(cands)
                    if cands:
                        detections_count += 1
                    if state.confirmed:
                        confirmed_count += 1
                    if scanner is not None and cands:
                        scanner.scan_roi(frame.image, cands[0].a3_sheet_bbox or cands[0].bbox)
                    t_det1 = time.monotonic()
                    detect_ms.append((t_det1 - t_det0) * 1000.0)
                    e2e_ms.append((t_det1 - t_loop0) * 1000.0)
                wall_elapsed = max(1e-4, time.monotonic() - wall_start)
        else:
            synthetic_frame = make_synthetic_box_frame(
                settings.camera.low_res_width,
                settings.camera.low_res_height,
            )
            wall_start = time.monotonic()
            for _ in range(n_frames):
                t0 = time.monotonic()
                cands = detector.detect(synthetic_frame)
                state = tracker.update(cands)
                if cands:
                    detections_count += 1
                if state.confirmed:
                    confirmed_count += 1
                if scanner is not None and cands:
                    scanner.scan_roi(synthetic_frame, cands[0].a3_sheet_bbox or cands[0].bbox)
                t1 = time.monotonic()
                dt_ms = (t1 - t0) * 1000.0
                detect_ms.append(dt_ms)
                e2e_ms.append(dt_ms)
            wall_elapsed = max(1e-4, time.monotonic() - wall_start)

        det_stats = compute_latency_stats(detect_ms)
        e2e_stats = compute_latency_stats(e2e_ms)
        target_budget_ms = 1000.0 / max(1, settings.camera.fps)

        print("\n" + "=" * 70)
        print("STAGE 5 BENCHMARK SUMMARY")
        print("=" * 70)
        print(f"  Detector backend : {detector.name}")
        print(f"  Frames measured  : {int(det_stats['count'])} in {wall_elapsed:.2f}s")
        print(f"  Raw detections   : {detections_count}/{int(det_stats['count'])} frames")
        print(f"  Confirmed (3/5)  : {confirmed_count}/{int(det_stats['count'])} frames")
        print(
            f"  Detector CPU     : {det_stats['fps']:.1f} FPS | "
            f"mean={det_stats['mean_ms']:.2f}ms | p95={det_stats['p95_ms']:.2f}ms | max={det_stats['max_ms']:.2f}ms"
        )
        if use_camera:
            print(f"  End-to-End Pipe  : {e2e_stats['fps']:.1f} FPS | mean={e2e_stats['mean_ms']:.2f}ms")
        budget_ok = det_stats["p95_ms"] <= target_budget_ms
        print(
            f"  Camera Budget    : {target_budget_ms:.1f}ms (@ {settings.camera.fps} fps) -> "
            f"{'WITHIN BUDGET' if budget_ok else 'EXCEEDS FRAME BUDGET'}"
        )
        print("=" * 70)
        return 0

    except (CameraError, BoxDetectionError) as exc:
        LOGGER.error("Benchmark failed: %s", exc)
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        close_logging()


if __name__ == "__main__":
    raise SystemExit(main())
