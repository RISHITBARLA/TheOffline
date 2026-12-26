"""Safe manual QR_BENCH_TEST tool for Raspberry Pi 4 (props off, disarmed, zero MAVLink).

Reuses the existing camera factory, QRScanner (zxingcpp/pyzbar/opencv),
BurstCaptureWriter, CircularQrPhotoBuffer, and BackgroundQrBatchWorker.

SAFETY GUARANTEES:
- ZERO MAVLink imports, ZERO serial port access, ZERO arming, ZERO flight commands.
- Works completely offline while disarmed with no GPS fix.
- Never overwrites original photographs.
- Expected payload (--expected) is ONLY compared post-decode in the test report;
  it is NEVER passed to or hardcoded inside the decoder.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

from core.config_loader import load_settings
from vision.fast_camera import create_camera
from vision.qr_burst_pipeline import (
    BackgroundQrBatchWorker,
    BurstCaptureWriter,
    BurstFrameItem,
    CircularQrPhotoBuffer,
    QR_BUFFER_CAPACITY,
)
from vision.qr_scanner import QRScanner

LOGGER = logging.getLogger("tools.qr_bench_test")


def _next_session_dir(output_root: Path) -> tuple[str, Path]:
    output_root.mkdir(parents=True, exist_ok=True)
    idx = 1
    while (output_root / f"session_{idx:03d}").exists():
        idx += 1
    sid = f"session_{idx:03d}"
    return sid, output_root / sid


def _read_pi_health() -> dict[str, Any]:
    """Read Raspberry Pi temperature, throttling flags, CPU load, and RAM (best effort)."""
    health: dict[str, Any] = {
        "temp_c": None,
        "throttled": None,
        "load_1m": None,
        "ram_used_mb": None,
        "ram_total_mb": None,
    }
    try:
        out = subprocess.check_output(["vcgencmd", "measure_temp"], stderr=subprocess.DEVNULL, text=True, timeout=2.0)
        if "=" in out:
            health["temp_c"] = float(out.strip().split("=")[1].replace("'C", ""))
    except Exception:
        pass
    try:
        out = subprocess.check_output(["vcgencmd", "get_throttled"], stderr=subprocess.DEVNULL, text=True, timeout=2.0)
        if "=" in out:
            health["throttled"] = out.strip().split("=")[1]
    except Exception:
        pass
    try:
        loadavg = Path("/proc/loadavg").read_text(encoding="utf-8").split()
        health["load_1m"] = float(loadavg[0])
    except Exception:
        pass
    try:
        meminfo = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2:
                meminfo[parts[0].rstrip(":")] = int(parts[1])
        total_kb = meminfo.get("MemTotal", 0)
        avail_kb = meminfo.get("MemAvailable", 0)
        if total_kb > 0:
            health["ram_total_mb"] = round(total_kb / 1024.0, 1)
            health["ram_used_mb"] = round((total_kb - avail_kb) / 1024.0, 1)
    except Exception:
        pass
    return health


def _extract_frame_image(frame: Any) -> tuple[Any, dict[str, Any]]:
    """Prefer high-resolution main_y crop/frame if available, else BGR image."""
    meta: dict[str, Any] = {}
    for key in ("width", "height", "stream_mode", "exposure_time_us", "analogue_gain", "sharpness"):
        val = getattr(frame, key, None)
        if val is not None:
            meta[key] = val
    # Prefer full-res 2028x1520 main_y Y plane for QR clarity when FastCamera provides it
    main_y = getattr(frame, "main_y", None)
    img = main_y if (main_y is not None and getattr(main_y, "size", 0) > 0) else getattr(frame, "image", None)
    if cv2 is not None and img is not None and getattr(img, "ndim", 0) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img, meta


def _safe_camera_status(cam: Any) -> dict[str, Any]:
    if cam is None:
        return {}
    fn = getattr(cam, "get_status", None)
    if callable(fn):
        try:
            st = fn()
            if isinstance(st, dict):
                return st
        except Exception:
            pass
    return {
        "is_open": bool(getattr(cam, "is_open", False)),
        "is_streaming": bool(getattr(cam, "is_streaming", False)),
    }


def _disk_free_mb(path: Path) -> float | None:
    try:
        return round(shutil.disk_usage(path).free / (1024.0 * 1024.0), 1)
    except Exception:
        return None


def run_qr_bench_test(
    *,
    output_root: str | Path = "results/qr_bench_test",
    count: int = 6,
    interval_ms: int = 350,
    expected_payload: str | None = None,
    camera: Any | None = None,
    scanner: Any | None = None,
    frames_override: Sequence[Any] | None = None,
    config_path: str | Path = "config/settings.json",
    min_verified_images: int = 2,
    timeout_s: float = 20.0,
) -> dict[str, Any]:
    """Execute one isolated QR_BENCH_TEST session and return its complete JSON report."""
    count = max(1, min(12, int(count)))
    interval_s = max(0.05, int(interval_ms) / 1000.0)
    out_root = Path(output_root)
    session_id, session_dir = _next_session_dir(out_root)
    ring_dir = session_dir / "ring_buffer"

    print(f"QR BENCH TEST: READY ({session_id}) | MODE={'REPLAY' if frames_override is not None else 'LIVE'}")
    health_before = _read_pi_health()

    settings = load_settings(config_path) if scanner is None or (camera is None and frames_override is None) else None
    owns_camera = False
    cam = camera
    bench_status = "SUCCESS"
    timeout_count = 0
    save_fail_count = 0
    if cam is None and frames_override is None:
        assert settings is not None
        try:
            cam = create_camera(settings.camera)
            cam.open()
            owns_camera = True
        except Exception as exc:
            report_err = {
                "mode": "QR_BENCH_TEST",
                "bench_status": "CAMERA_INITIALIZATION_FAILED",
                "session_id": session_id,
                "session_dir": str(session_dir),
                "mavlink_commands_issued": 0,
                "armed": False,
                "error": f"{type(exc).__name__}: {exc}",
                "captured_count": 0,
                "decoded_payload": None,
                "pi_health_before": health_before,
            }
            rp = session_dir / "results" / "report.json"
            rp.parent.mkdir(parents=True, exist_ok=True)
            rp.write_text(json.dumps(report_err, indent=2), encoding="utf-8")
            print(f"STATUS: CAMERA_INITIALIZATION_FAILED ({exc})")
            return report_err

    if cam is not None and frames_override is None:
        # CRITICAL: FastCamera requires start_stream() after open() so _capture_loop
        # advances _frame_seq and notifies _ring_cond.
        if hasattr(cam, "start_stream") and not getattr(cam, "is_streaming", False):
            try:
                cam.start_stream()
            except Exception as exc:
                if owns_camera:
                    try:
                        cam.close()
                    except Exception:
                        pass
                report_err = {
                    "mode": "QR_BENCH_TEST",
                    "bench_status": "STREAM_NOT_RUNNING",
                    "session_id": session_id,
                    "session_dir": str(session_dir),
                    "mavlink_commands_issued": 0,
                    "armed": False,
                    "error": f"start_stream failed: {type(exc).__name__}: {exc}",
                    "captured_count": 0,
                    "decoded_payload": None,
                    "pi_health_before": health_before,
                }
                rp = session_dir / "results" / "report.json"
                rp.parent.mkdir(parents=True, exist_ok=True)
                rp.write_text(json.dumps(report_err, indent=2), encoding="utf-8")
                print(f"STATUS: STREAM_NOT_RUNNING ({exc})")
                return report_err

        # Confirm first frame arrives and let AE settle briefly before taking burst photos
        warmup_frame = None
        if hasattr(cam, "get_latest"):
            warmup_frame = cam.get_latest(timeout_s=3.0)
        if warmup_frame is None and hasattr(cam, "get_latest_frame"):
            warmup_frame = cam.get_latest_frame(timeout_s=3.0)
        if warmup_frame is None:
            cam_st = _safe_camera_status(cam)
            if owns_camera:
                try:
                    if hasattr(cam, "stop_stream"):
                        cam.stop_stream()
                    cam.close()
                except Exception:
                    pass
            report_err = {
                "mode": "QR_BENCH_TEST",
                "bench_status": "FRAME_TIMEOUT",
                "session_id": session_id,
                "session_dir": str(session_dir),
                "mavlink_commands_issued": 0,
                "armed": False,
                "error": "No camera frames arrived within 3.0s warmup after start_stream().",
                "camera_status": cam_st,
                "captured_count": 0,
                "decoded_payload": None,
                "pi_health_before": health_before,
            }
            rp = session_dir / "results" / "report.json"
            rp.parent.mkdir(parents=True, exist_ok=True)
            rp.write_text(json.dumps(report_err, indent=2), encoding="utf-8")
            print(f"STATUS: FRAME_TIMEOUT (camera_status={cam_st})")
            return report_err
        # Allow IMX477 auto-exposure a brief warmup so photo 1 is not underexposed
        if hasattr(cam, "measured_fps") or getattr(cam, "_picam2", None) is not None:
            time.sleep(0.8)

    cam_status_start = _safe_camera_status(cam)
    sc = scanner if scanner is not None else QRScanner(settings.vision)  # type: ignore[union-attr]
    locator_fn = None
    if settings is not None:
        try:
            import dataclasses
            from vision.box_detection import YoloNcnnBoxDetector

            qr_model_dir = Path("models/qr_detector")
            if qr_model_dir.is_dir():
                qcfg = dataclasses.replace(settings.vision, box_model_path=str(qr_model_dir), conf_threshold=0.25) if hasattr(settings.vision, "conf_threshold") else dataclasses.replace(settings.vision, box_model_path=str(qr_model_dir))
                qdet = YoloNcnnBoxDetector(qcfg)
                locator_fn = lambda im: [(d.bbox, float(d.confidence)) for d in qdet.detect(im)]  # noqa: E731
                LOGGER.info("Loaded outdoor10k QR locator from %s", qr_model_dir)
        except Exception as exc:
            LOGGER.warning("outdoor10k locator unavailable (%s); continuing without ROI locator.", exc)
    writer = BurstCaptureWriter(out_root)
    ring = CircularQrPhotoBuffer(ring_dir, capacity=QR_BUFFER_CAPACITY)
    ring.start_session(session_id, session_id)

    items: list[BurstFrameItem] = []
    capture_records: list[dict[str, Any]] = []
    t_capture0 = time.perf_counter()

    try:
        for idx in range(1, count + 1):
            t_f = time.perf_counter()
            if frames_override is not None:
                if idx - 1 >= len(frames_override):
                    break
                raw_img = frames_override[idx - 1]
                f_meta: dict[str, Any] = {"source": "override"}
                if hasattr(raw_img, "image"):
                    raw_img, f_meta = _extract_frame_image(raw_img)
            else:
                frame = cam.get_latest_frame(timeout_s=1.5)
                if frame is None and hasattr(cam, "get_latest"):
                    frame = cam.get_latest(timeout_s=0.5)
                if frame is None:
                    timeout_count += 1
                    LOGGER.warning("QR_BENCH_TEST capture %d/%d timed out waiting for frame.", idx, count)
                    capture_records.append({"sequence": idx, "status": "FRAME_TIMEOUT"})
                    continue
                raw_img, f_meta = _extract_frame_image(frame)

            if raw_img is None or not hasattr(raw_img, "shape") or raw_img.size == 0:
                capture_records.append({"sequence": idx, "status": "CAPTURE_FAILED"})
                continue

            now_mono = time.monotonic()
            img_id = f"qr_{idx:03d}"
            slot_meta = ring.write_photo(raw_img, mission_id=session_id, timestamp_mono=now_mono, metadata=f_meta)
            # Reopen saved JPEG on disk to prove the file is genuinely readable
            reopen_ok = False
            if slot_meta is not None and cv2 is not None:
                chk = cv2.imread(slot_meta.file_path, cv2.IMREAD_COLOR)
                reopen_ok = chk is not None and chk.shape[0] == raw_img.shape[0] and chk.shape[1] == raw_img.shape[1]
            if slot_meta is None or not reopen_ok:
                save_fail_count += 1
                LOGGER.warning("QR_BENCH_TEST image %s failed disk save/reopen verification.", img_id)
                capture_records.append({"sequence": idx, "image_id": img_id, "status": "IMAGE_SAVE_FAILED"})
                continue
            item = BurstFrameItem(
                image_id=img_id,
                mission_id=session_id,
                timestamp_mono=now_mono,
                image=raw_img.copy() if hasattr(raw_img, "copy") else raw_img,
                metadata={
                    "sequence": idx,
                    "slot_number": slot_meta.slot_number if slot_meta else None,
                    "wall_time": time.time(),
                    **f_meta,
                },
            )
            items.append(item)
            capture_records.append(
                {
                    "sequence": idx,
                    "image_id": img_id,
                    "slot_number": slot_meta.slot_number if slot_meta else None,
                    "dimensions": [int(raw_img.shape[1]), int(raw_img.shape[0])],
                    "status": "SAVED",
                    "saved_path": slot_meta.file_path,
                    "file_bytes": slot_meta.file_bytes,
                    "reopen_verified": True,
                    **f_meta,
                }
            )
            print(f"CAPTURE: {len(items)}/{count} -> {slot_meta.filename} ({int(raw_img.shape[1])}x{int(raw_img.shape[0])}, {slot_meta.file_bytes} B)")
            if idx < count:
                elapsed = time.perf_counter() - t_f
                if frames_override is None and elapsed < interval_s:
                    time.sleep(interval_s - elapsed)
    finally:
        if owns_camera and cam is not None:
            try:
                if hasattr(cam, "stop_stream"):
                    cam.stop_stream()
            except Exception:
                pass
            try:
                cam.close()
            except Exception:
                pass

    cam_status_end = _safe_camera_status(cam)

    capture_ms = round((time.perf_counter() - t_capture0) * 1000.0, 1)

    worker = BackgroundQrBatchWorker(
        scanner=sc,
        writer=writer,
        locator_fn=locator_fn,
        min_verified_images=min_verified_images,
        batch_timeout_s=timeout_s,
    )
    worker.start()
    t_proc0 = time.perf_counter()
    try:
        if not items:
            summary_dict: dict[str, Any] = {
                "verification_status": "PROCESSING_FAILED",
                "decoded_payload": None,
                "failure_reason": "no_photographs_captured",
                "processing_time_ms": 0.0,
                "records": [],
            }
        else:
            accepted = worker.submit_burst(session_id, "qr_bench", items)
            if not accepted:
                raise RuntimeError("BackgroundQrBatchWorker rejected bench burst (queue full).")
            deadline = time.monotonic() + timeout_s + 5.0
            while time.monotonic() < deadline:
                st = worker.get_status()
                if st.get("verification_status") not in ("IDLE", "QUEUED", "PROCESSING"):
                    break
                time.sleep(0.05)
            last_sum = worker.last_summary
            summary_dict = last_sum.to_dict() if last_sum is not None else worker.get_status()
    finally:
        worker.stop(timeout_s=2.0)

    proc_ms = round((time.perf_counter() - t_proc0) * 1000.0, 1)
    health_after = _read_pi_health()

    records = summary_dict.get("records") or []
    best_image = None
    best_score = -1.0
    for rec in records:
        q = rec.get("quality") or {}
        score = float(q.get("quality_score", 0.0))
        if score > best_score:
            best_score = score
            best_image = rec.get("image_id")

    actual_payload = summary_dict.get("decoded_payload")
    vstat = summary_dict.get("verification_status", "PROCESSING_FAILED")
    expected_match = (actual_payload == expected_payload) if (expected_payload is not None and actual_payload is not None) else None

    if actual_payload is not None:
        bench_status = "SUCCESS"
    elif not items:
        bench_status = "IMAGE_SAVE_FAILED" if save_fail_count > 0 else ("FRAME_TIMEOUT" if timeout_count > 0 else "CAPTURE_FAILED")
    elif vstat in ("PROCESSING_FAILED", "PROCESSING_TIMEOUT"):
        bench_status = "PREPROCESSING_FAILED"
    else:
        bench_status = "DECODING_FAILED"

    print(f"CAMERA CAPTURE: {'REPLAY (skipped)' if frames_override is not None else ('SUCCESS' if items else 'FAILED')}")
    qr_det_cnt = int(summary_dict.get("qr_detected_count", 0))
    print(f"QR LOCALISATION: {'SUCCESS' if qr_det_cnt > 0 else 'NONE'} ({qr_det_cnt}/{len(items)})")
    print("IMAGE QUALITY: COMPLETE" if items else "IMAGE QUALITY: SKIPPED (no captured images)")
    if best_image:
        print(f"BEST IMAGE: {best_image}.jpg (score={best_score:.1f})")
    print("IMAGE PREPROCESSING: COMPLETE" if items else "IMAGE PREPROCESSING: SKIPPED")
    if actual_payload is not None:
        print(f"QR DECODER: SUCCESS ({vstat})")
        print(f"PAYLOAD: {actual_payload}")
        if expected_payload is not None:
            print(f"PAYLOAD VERIFICATION: {'MATCH' if expected_match else 'MISMATCH'} (expected={expected_payload})")
    else:
        print(f"QR DECODER: FAILED ({vstat}) reason={summary_dict.get('failure_reason')}")
    print(f"BENCH STATUS: {bench_status}")

    report: dict[str, Any] = {
        "mode": "QR_BENCH_TEST",
        "bench_status": bench_status,
        "session_id": session_id,
        "session_dir": str(session_dir),
        "original_dir": str(session_dir / "qr_capture" / "original"),
        "processed_dir": str(session_dir / "qr_capture" / "processed"),
        "mavlink_commands_issued": 0,
        "armed": False,
        "captured_count": len(items),
        "frame_timeout_count": timeout_count,
        "save_failure_count": save_fail_count,
        "camera_status_start": cam_status_start,
        "camera_status_end": cam_status_end,
        "disk_free_mb": _disk_free_mb(session_dir),
        "capture_elapsed_ms": capture_ms,
        "processing_wall_ms": proc_ms,
        "best_image": f"{best_image}.jpg" if best_image else None,
        "best_quality_score": round(best_score, 2) if best_image else None,
        "verification_status": vstat,
        "decoded_payload": actual_payload,
        "expected_payload_checked": expected_payload,
        "expected_match": expected_match,
        "capture_records": capture_records,
        "ring_buffer": ring.get_status(),
        "summary": summary_dict,
        "pi_health_before": health_before,
        "pi_health_after": health_after,
    }

    report_path = session_dir / "results" / "report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _load_images_from_dir(path: Path, limit: int) -> list[Any]:
    if cv2 is None:
        raise RuntimeError("OpenCV is required for --from-dir.")
    files = sorted([p for p in path.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")])
    imgs = []
    for p in files[:limit]:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is not None:
            imgs.append(img)
    return imgs


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Safe manual QR_BENCH_TEST (props off, disarmed, zero MAVLink).")
    parser.add_argument("--count", type=int, default=6, help="Number of photographs to capture (default: 6)")
    parser.add_argument("--interval-ms", type=int, default=350, help="Interval between captures in ms (default: 350)")
    parser.add_argument("--expected", default=None, help="Optional expected payload for post-decode report check only")
    parser.add_argument("--output-root", default="results/qr_bench_test", help="Output directory root")
    parser.add_argument("--from-dir", default=None, help="Replay saved images from a directory instead of live camera")
    parser.add_argument("--config", default="config/settings.json", help="Settings JSON path")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    if args.from_dir:
        src_dir = Path(args.from_dir)
        if not src_dir.is_dir():
            print(f"ERROR: --from-dir directory does not exist: {src_dir}", file=sys.stderr)
            return 2
        frames = _load_images_from_dir(src_dir, args.count)
        if not frames:
            print(f"ERROR: no readable images found in {src_dir}", file=sys.stderr)
            return 2
        src_names = sorted([p.name for p in src_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")])[:args.count]
        print(f"MODE: REPLAY (camera disabled) | source={src_dir} | files={src_names}")
    else:
        frames = None
        print("MODE: LIVE (camera enabled)")
    report = run_qr_bench_test(
        output_root=args.output_root,
        count=args.count,
        interval_ms=args.interval_ms,
        expected_payload=args.expected,
        frames_override=frames,
        config_path=args.config,
    )
    print(f"REPORT: {Path(report['session_dir']) / 'results' / 'report.json'}")
    return 0 if report.get("decoded_payload") is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
