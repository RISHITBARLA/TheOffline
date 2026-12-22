"""Hover/bench benchmark comparing 2028x1520 main_y box-crop QR decode vs 4056x3040 full still.

Usage on Raspberry Pi (props OFF, holding QR box at test distance/altitude):
  python -m tools.bench_qr_crop_vs_still --frames 10 --stills 5 --alt 5.0 --json logs/bench_qr_crop_vs_still.json

Offline synthetic smoke test (no Pi camera hardware required):
  python -m tools.bench_qr_crop_vs_still --synthetic --frames 5 --stills 3 --alt 5.0
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.camera_geometry import top_scale  # noqa: E402
from core.config_loader import load_settings  # noqa: E402
from vision.box_detection import create_box_detector, load_camera_calibration  # noqa: E402
from vision.camera import CapturedFrame  # noqa: E402
from vision.fast_camera import FastCamera, crop_main_y  # noqa: E402
from vision.qr_scanner import (  # noqa: E402
    QRScanner,
    compute_blur_score,
    compute_effective_ppm,
    deskew_box_top_qr,
    estimate_slant_range_m,
)


def _summarize_timings(vals_ms: list[float]) -> dict[str, float | int]:
    if not vals_ms:
        return {"count": 0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
    ordered = sorted(vals_ms)
    n = len(ordered)
    return {
        "count": n,
        "mean_ms": round(sum(ordered) / n, 2),
        "p50_ms": round(ordered[n // 2], 2),
        "p95_ms": round(ordered[(95*n - 1)//100], 2),
        "max_ms": round(ordered[-1], 2),
    }


def _make_synthetic_qr_frames(main_w: int, main_h: int, still_w: int, still_h: int) -> tuple[Any, Any, tuple[int, int, int, int]]:
    if np is None or cv2 is None:
        return ("synthetic_main_y", "synthetic_still", (220, 140, 200, 200))
    main_y = np.full((main_h, main_w), 170, dtype=np.uint8)
    still = np.full((still_h, still_w, 3), 170, dtype=np.uint8)
    # Draw crisp white label + high-contrast checker finder squares inside center box ROI
    x0, y0, x1, y1 = main_w // 2 - 220, main_h // 2 - 220, main_w // 2 + 220, main_h // 2 + 220
    cv2.rectangle(main_y, (x0, y0), (x1, y1), 245, -1)
    cv2.rectangle(main_y, (x0 + 30, y0 + 30), (x0 + 130, y0 + 130), 10, -1)
    cv2.rectangle(main_y, (x0 + 48, y0 + 48), (x0 + 112, y0 + 112), 245, -1)
    cv2.rectangle(main_y, (x0 + 62, y0 + 62), (x0 + 98, y0 + 98), 10, -1)

    sx0, sy0, sx1, sy1 = still_w // 2 - 440, still_h // 2 - 440, still_w // 2 + 440, still_h // 2 + 440
    cv2.rectangle(still, (sx0, sy0), (sx1, sy1), (245, 245, 245), -1)
    cv2.rectangle(still, (sx0 + 60, sy0 + 60), (sx0 + 260, sy0 + 260), (10, 10, 10), -1)
    if hasattr(cv2, "QRCodeEncoder_create"):
        symbol = cv2.QRCodeEncoder_create().encode("07")
        main_y[y0:y1, x0:x1] = cv2.resize(symbol, (440, 440), interpolation=cv2.INTER_NEAREST)
        still[sy0:sy1, sx0:sx1] = cv2.resize(symbol, (880, 880), interpolation=cv2.INTER_NEAREST)[:, :, None]
    return (main_y, still, (220, 140, 200, 200))


def run_qr_crop_vs_still_benchmark(
    settings_path: Path = REPO_ROOT / "config" / "settings.json",
    *,
    frames: int = 10,
    stills: int = 5,
    altitude_m: float = 5.0,
    synthetic: bool = False,
) -> dict[str, Any]:
    """Compare 2028x1520 ``main_y`` crop decode vs 4056x3040 still mode-switch + decode."""
    settings = load_settings(settings_path)
    scanner = QRScanner(settings.vision)
    calib = load_camera_calibration(settings.project.camera_calib_config)
    slant_m = estimate_slant_range_m(altitude_m - settings.vision.box_height_m, camera_pitch_deg=settings.vision.camera_pitch_deg)

    crop_decode_ms: list[float] = []
    crop_blur: list[float] = []
    crop_hits = 0
    crop_decoders: list[str] = []

    still_capture_ms: list[float] = []
    still_decode_ms: list[float] = []
    still_blur: list[float] = []
    still_hits = 0
    still_decoders: list[str] = []

    main_w = settings.camera.fast_main_width
    main_h = settings.camera.fast_main_height
    still_w = settings.camera.still_width
    still_h = settings.camera.still_height

    stale_main = stale_still = 0
    previous = 0.0
    if synthetic:
        syn_main_y, syn_still, bbox_lores = _make_synthetic_qr_frames(main_w, main_h, still_w, still_h)
        for idx in range(max(1, frames)):
            c_frame = CapturedFrame(
                image=syn_still if hasattr(syn_still, "dtype") else "lores",
                timestamp_mono=float(idx),
                width=settings.camera.low_res_width,
                height=settings.camera.low_res_height,
                stream_mode="synthetic_fast",
                main_y=syn_main_y,
                main_size=(main_w, main_h),
            )
            crop, _ = crop_main_y(c_frame, bbox_lores, pad_ratio=0.25)
            src = crop if crop is not None else syn_main_y
            crop_blur.append(round(compute_blur_score(src), 1))
            t0 = time.perf_counter()
            res = scanner.scan_frame(src) if hasattr(src, "dtype") else None
            if res is None and hasattr(src, "dtype"):
                warped = deskew_box_top_qr(src)
                if warped is not None:
                    res = scanner.scan_frame(warped)
            crop_decode_ms.append((time.perf_counter() - t0) * 1000.0)
            if res is not None:
                crop_hits += 1
                crop_decoders.append(res.decoder)

        for _ in range(max(1, stills)):
            tc0 = time.monotonic()
            img = syn_still
            still_capture_ms.append((time.monotonic() - tc0) * 1000.0)
            still_blur.append(round(compute_blur_score(img), 1))
            td0 = time.perf_counter()
            res = scanner.scan_frame(img) if hasattr(img, "dtype") else None
            still_decode_ms.append((time.perf_counter() - td0) * 1000.0)
            if res is not None:
                still_hits += 1
                still_decoders.append(res.decoder)
    else:
        detector = create_box_detector(settings.vision, calibration=calib)
        cam = FastCamera(settings.camera)
        cam.open()
        cam.start_stream()
        cam.set_high_res_qr_mode(True)
        last_bbox: tuple[int, int, int, int] = (
            settings.camera.low_res_width // 4,
            settings.camera.low_res_height // 4,
            settings.camera.low_res_width // 2,
            settings.camera.low_res_height // 2,
        )
        try:
            time.sleep(0.3)
            for _ in range(max(1, frames)):
                frame = cam.get_sharpest(window_s=0.15) or cam.get_latest(timeout_s=0.2)
                if frame is None:
                    continue
                stamp = frame.main_y_timestamp_mono
                if stamp is None or stamp <= previous or not 0 <= time.monotonic() - stamp <= .5:
                    stale_main += 1
                    continue
                previous = stamp
                cands = detector.detect(frame.image)
                if cands:
                    last_bbox = cands[0].a3_sheet_bbox or cands[0].bbox
                    cam.set_metering_roi(last_bbox, highlight_clip_pct=settings.vision.qr_box_highlight_clip_pct)
                main_w, main_h = frame.main_size or (main_w, main_h)
                crop, _ = crop_main_y(frame, last_bbox, pad_ratio=0.25)
                src = crop if crop is not None else frame.main_y
                if src is None:
                    continue
                crop_blur.append(round(compute_blur_score(src), 1))
                t0 = time.perf_counter()
                res = scanner.scan_frame(src)
                if res is None:
                    warped = deskew_box_top_qr(src)
                    if warped is not None:
                        res = scanner.scan_frame(warped)
                crop_decode_ms.append((time.perf_counter() - t0) * 1000.0)
                if res is not None:
                    crop_hits += 1
                    crop_decoders.append(res.decoder)

            for _ in range(max(1, stills)):
                tc0 = time.monotonic()
                still_frame = cam.capture_full_res_still()
                still_capture_ms.append((time.monotonic() - tc0) * 1000.0)
                if (still_frame.timestamp_mono <= previous or
                        not 0 <= time.monotonic() - still_frame.timestamp_mono <= .5):
                    stale_still += 1
                    continue
                previous = still_frame.timestamp_mono
                still_w, still_h = still_frame.width, still_frame.height
                still_blur.append(round(compute_blur_score(still_frame.image), 1))
                sx = float(still_frame.width) / float(settings.camera.low_res_width)
                sy = float(still_frame.height) / float(settings.camera.low_res_height)
                x, y, w, h = last_bbox
                still_roi = (int(x * sx), int(y * sy), max(1, int(w * sx)), max(1, int(h * sy)))
                td0 = time.perf_counter()
                res = scanner.scan_roi(still_frame.image, still_roi)
                if res is None:
                    res = scanner.scan_frame(still_frame.image)
                still_decode_ms.append((time.perf_counter() - td0) * 1000.0)
                if res is not None:
                    still_hits += 1
                    still_decoders.append(res.decoder)
        finally:
            cam.set_high_res_qr_mode(False)
            cam.set_metering_roi(None)
            cam.close()
            close_fn = getattr(detector, "close", None)
            if callable(close_fn):
                close_fn()

    crop_ppm = compute_effective_ppm(
        slant_m, settings.vision.qr_size_m, settings.vision.qr_default_modules, main_w, settings.camera.hfov_deg
    )
    still_ppm = compute_effective_ppm(
        slant_m, settings.vision.qr_size_m, settings.vision.qr_default_modules, still_w, settings.camera.hfov_deg
    )

    def short_ppm(w, h):
        cam, vision = settings.camera, settings.vision
        height = altitude_m - vision.box_height_m
        if height <= 0:
            return None
        scale = top_scale(w, h, cam.hfov_deg, cam.vfov_deg, vision.camera_pitch_deg)
        return round(scale*vision.qr_size_m/(height*vision.qr_default_modules), 2)

    return {
        "synthetic": synthetic,
        "depression_deg": settings.vision.camera_depression_deg,
        "altitude_m": altitude_m,
        "slant_range_m": None if slant_m is None else round(slant_m, 2),
        "main_y_crop": {
            "resolution": [main_w, main_h],
            "estimated_ppm": None if crop_ppm is None else round(crop_ppm, 2),
            "nominal_short_axis_ppm": short_ppm(main_w, main_h),
            "frames_tested": len(crop_decode_ms),
            "stale_frames": None if synthetic else stale_main,
            "decoded_count": crop_hits,
            "decode_rate": round(crop_hits / max(1, len(crop_decode_ms)), 3),
            "blur_mean": round(sum(crop_blur) / max(1, len(crop_blur)), 1),
            "decode_latency": _summarize_timings(crop_decode_ms),
            "decoders": sorted(set(crop_decoders)),
        },
        "full_still_4056": {
            "resolution": [still_w, still_h],
            "estimated_ppm": None if still_ppm is None else round(still_ppm, 2),
            "nominal_short_axis_ppm": short_ppm(still_w, still_h),
            "stills_tested": len(still_decode_ms),
            "stale_frames": None if synthetic else stale_still,
            "decoded_count": still_hits,
            "decode_rate": round(still_hits / max(1, len(still_decode_ms)), 3),
            "blur_mean": round(sum(still_blur) / max(1, len(still_blur)), 1),
            "capture_switch_latency": None if synthetic else _summarize_timings(still_capture_ms),
            "decode_latency": _summarize_timings(still_decode_ms),
            "decoders": sorted(set(still_decoders)),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark 2028x1520 main_y QR crop vs 4056x3040 full still.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "config" / "settings.json")
    parser.add_argument("--frames", type=int, default=10)
    parser.add_argument("--stills", type=int, default=5)
    parser.add_argument("--alt", type=float, default=5.0)
    parser.add_argument("--synthetic", action="store_true", help="Run synthetic CPU benchmark without Pi camera hardware.")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)

    res = run_qr_crop_vs_still_benchmark(
        args.config,
        frames=args.frames,
        stills=args.stills,
        altitude_m=args.alt,
        synthetic=args.synthetic,
    )
    rendered = json.dumps(res, indent=2)
    print(rendered)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
