"""Bench-only local MJPEG live camera viewer with real-time QR overlay.

Lets you view the Raspberry Pi downward IMX477 camera stream from your Windows
laptop browser (``http://<pi-ip>:8080``) while adjusting lens focus or testing
QR detection. Runs 100% locally on your LAN with zero internet/cloud calls.

Architecture:
- ``DownwardCamera.start_stream()`` captures 640x480 frames smoothly.
- A background QR worker thread inspects the latest frame without blocking video.
- A local HTTP server streams ``/stream.mjpg`` with bounding box & payload overlay,
  plus ``/scan_still`` to test one 4056x3040 still decode on demand.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import socket
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    import cv2
except ImportError:  # pragma: no cover - installed via apt python3-opencv on Pi
    cv2 = None

from core.config_loader import CameraConfig, ConfigError, load_settings
from core.logging_setup import close_logging, setup_logging
from core.runtime_lock import read_active_mission_lock
from vision.box_detection import (
    BoxConfirmationTracker,
    CameraCalibration,
    ConfirmedBoxResult,
    create_box_detector,
    estimate_ground_offset_m,
    load_camera_calibration,
)
from vision.camera import CameraError, CapturedFrame, DownwardCamera
from vision.qr_scanner import QRDecodeResult, QRScanner
from tools.camera_test import apply_cli_camera_overrides

LOGGER = logging.getLogger("tools.live_preview")

_INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Drone Camera Live Preview</title>
  <style>
    body { font-family: sans-serif; background: #111; color: #eee; margin: 20px; text-align: center; }
    img { max-width: 95vw; max-height: 78vh; border: 2px solid #444; border-radius: 6px; }
    .controls { margin: 14px auto; }
    button { padding: 10px 18px; font-size: 15px; cursor: pointer; border-radius: 5px; border: none; background: #2b7de9; color: #fff; }
    button:disabled { background: #555; cursor: wait; }
    #stillResult { margin-top: 10px; font-family: monospace; color: #9ee; }
  </style>
</head>
<body>
  <h2>IMX477 Live Detection Feed (640x480 + QR Overlay)</h2>
  <img src="/stream.mjpg" alt="Live Camera Stream">
  <div class="controls">
    <button id="stillBtn" onclick="scanStill()">Capture &amp; Scan 4056x3040 Still</button>
    <div id="stillResult">Ready.</div>
  </div>
  <script>
    async function scanStill() {
      const btn = document.getElementById('stillBtn');
      const out = document.getElementById('stillResult');
      btn.disabled = true;
      out.textContent = 'Capturing 4056x3040 still and scanning...';
      try {
        const res = await fetch('/scan_still');
        const data = await res.json();
        out.textContent = JSON.stringify(data);
      } catch (e) {
        out.textContent = 'Error: ' + e;
      } finally {
        btn.disabled = false;
      }
    }
  </script>
</body>
</html>
"""


def annotate_preview_frame(
    image: Any,
    qr_result: QRDecodeResult | None,
    stream_fps: float,
    qr_scan_ms: float | None = None,
    exposure_us: int | None = None,
    analogue_gain: float | None = None,
    box_state: ConfirmedBoxResult | None = None,
    offset_label: str | None = None,
) -> Any:
    """Draw center crosshair, FPS/exposure banner, box/A3 detections, and QR overlay."""
    if cv2 is None:
        raise CameraError("OpenCV (cv2) is required for live_preview frame annotation.")

    canvas = image.copy()
    h, w = int(canvas.shape[0]), int(canvas.shape[1])
    cx, cy = w // 2, h // 2

    # Center aiming crosshair
    cv2.line(canvas, (cx - 16, cy), (cx + 16, cy), (200, 200, 200), 1)
    cv2.line(canvas, (cx, cy - 16), (cx, cy + 16), (200, 200, 200), 1)

    if box_state is not None and box_state.candidate is not None:
        cand = box_state.candidate
        bx, by, bw, bh = cand.bbox
        box_color = (0, 215, 255) if box_state.confirmed else (255, 165, 0)
        cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), box_color, 2)
        if cand.a3_sheet_bbox is not None:
            ax, ay, aw, ah = cand.a3_sheet_bbox
            cv2.rectangle(canvas, (ax, ay), (ax + aw, ay + ah), (255, 255, 0), 2)
        status_tag = "CONFIRMED" if box_state.confirmed else "tracking"
        box_lbl = f"BOX {status_tag} ({box_state.hits}/{box_state.window_size}) {cand.confidence:.2f}"
        if offset_label:
            box_lbl = f"{box_lbl} | {offset_label}"
        cv2.putText(
            canvas,
            box_lbl,
            (max(8, bx), max(46, by - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            box_color,
            2,
        )

    if qr_result is not None:
        if len(qr_result.polygon) >= 4:
            for idx in range(len(qr_result.polygon)):
                p1 = qr_result.polygon[idx]
                p2 = qr_result.polygon[(idx + 1) % len(qr_result.polygon)]
                cv2.line(canvas, p1, p2, (0, 255, 0), 3)
        elif qr_result.bbox is not None:
            x, y, bw, bh = qr_result.bbox
            cv2.rectangle(canvas, (x, y), (x + bw, y + bh), (0, 255, 0), 3)

        label = f"QR: {qr_result.payload} [{qr_result.decoder}/{qr_result.variant}]"
        text_y = max(54, (qr_result.bbox[1] - 10) if qr_result.bbox is not None else 60)
        text_x = max(10, qr_result.bbox[0] if qr_result.bbox is not None else 10)
        cv2.putText(canvas, label, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

    # Top status bar
    cv2.rectangle(canvas, (0, 0), (w, 30), (20, 20, 20), -1)
    qr_status = f"QR DETECTED ({qr_scan_ms:.0f}ms)" if qr_result is not None and qr_scan_ms is not None else "searching..."
    exp_part = f" | exp={exposure_us}us" if exposure_us is not None else ""
    gain_part = f" gain={analogue_gain:.1f}x" if analogue_gain is not None else ""
    banner = f"FPS:{stream_fps:4.1f} | {qr_status}{exp_part}{gain_part}"
    banner_color = (0, 255, 0) if qr_result is not None else (220, 220, 220)
    cv2.putText(canvas, banner, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.52, banner_color, 1)
    return canvas


class PreviewPipeline:
    """Connects camera frames, non-blocking background QR detection, and latest JPEG bytes."""

    def __init__(
        self,
        camera: DownwardCamera,
        scanner: QRScanner,
        jpeg_quality: int = 85,
        qr_hold_s: float = 0.8,
        box_detector: Any = None,
        box_tracker: BoxConfirmationTracker | None = None,
        camera_cfg: CameraConfig | None = None,
        assumed_altitude_m: float = 3.0,
        camera_yaw_offset_deg: float = 0.0,
        camera_calibration: CameraCalibration | None = None,
    ) -> None:
        self._camera = camera
        self._scanner = scanner
        self._jpeg_quality = int(jpeg_quality)
        self._qr_hold_s = float(qr_hold_s)
        self._box_detector = box_detector
        self._box_tracker = box_tracker
        self._camera_cfg = camera_cfg
        self._assumed_altitude_m = float(assumed_altitude_m)
        self._camera_yaw_offset_deg = float(camera_yaw_offset_deg)
        self._camera_calibration = camera_calibration

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._latest_frame: CapturedFrame | None = None
        self._latest_box_roi: tuple[int, int, int, int] | None = None
        self._latest_qr: QRDecodeResult | None = None
        self._latest_qr_mono: float = 0.0
        self._latest_scan_ms: float | None = None
        self._latest_jpeg: bytes | None = None
        self._stream_fps: float = 0.0

        self._render_thread: threading.Thread | None = None
        self._qr_thread: threading.Thread | None = None

    def start(self) -> None:
        """Start camera capture, QR worker thread, and annotation thread."""
        self._camera.open()
        self._camera.start_stream()
        self._stop_event.clear()

        self._render_thread = threading.Thread(target=self._render_loop, name="preview-render", daemon=True)
        self._qr_thread = threading.Thread(target=self._qr_loop, name="preview-qr", daemon=True)
        self._render_thread.start()
        self._qr_thread.start()

    def stop(self) -> None:
        """Stop preview threads and close the camera cleanly."""
        self._stop_event.set()
        for t in (self._qr_thread, self._render_thread):
            if t is not None and t.is_alive():
                t.join(timeout=2.0)
        self._camera.close()

    def get_latest_jpeg(self) -> bytes | None:
        """Return the most recently encoded annotated JPEG frame."""
        with self._lock:
            return self._latest_jpeg

    def scan_full_res_still(self) -> dict[str, Any]:
        """Capture one 4056x3040 still and run QR decode on it."""
        t0 = time.monotonic()
        still = self._camera.capture_full_res_still()
        cap_ms = (time.monotonic() - t0) * 1000.0
        res = self._scanner.scan_frame(still.image)
        if res is not None:
            with self._lock:
                self._latest_qr = res
                self._latest_qr_mono = time.monotonic()
                self._latest_scan_ms = res.decode_time_ms
        return {
            "width": still.width,
            "height": still.height,
            "capture_ms": round(cap_ms, 1),
            "decoded": res is not None,
            "payload": res.payload if res else None,
            "decoder": res.decoder if res else None,
            "variant": res.variant if res else None,
            "decode_ms": round(res.decode_time_ms, 1) if res else None,
        }

    def _render_loop(self) -> None:
        if cv2 is None:
            return
        last_tick = time.monotonic()
        ema_fps = 0.0
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), self._jpeg_quality]

        while not self._stop_event.is_set():
            frame = self._camera.get_latest_frame(timeout_s=0.2)
            if frame is None:
                continue

            now = time.monotonic()
            dt = max(1e-4, now - last_tick)
            last_tick = now
            inst_fps = 1.0 / dt
            ema_fps = inst_fps if ema_fps == 0.0 else (0.85 * ema_fps + 0.15 * inst_fps)

            with self._lock:
                self._latest_frame = frame
                self._stream_fps = ema_fps
                active_qr = (
                    self._latest_qr
                    if (self._latest_qr is not None and (now - self._latest_qr_mono) <= self._qr_hold_s)
                    else None
                )
                scan_ms = self._latest_scan_ms

            box_state: ConfirmedBoxResult | None = None
            offset_label: str | None = None
            detected_roi: tuple[int, int, int, int] | None = None
            if self._box_detector is not None and self._box_tracker is not None:
                cands = self._box_detector.detect(frame.image)
                box_state = self._box_tracker.update(cands)
                if box_state.candidate is not None:
                    detected_roi = box_state.candidate.a3_sheet_bbox or box_state.candidate.bbox
                if box_state.candidate is not None and self._camera_cfg is not None:
                    est = estimate_ground_offset_m(
                        pixel_x=box_state.candidate.center_px[0],
                        pixel_y=box_state.candidate.center_px[1],
                        altitude_m=self._assumed_altitude_m,
                        camera_cfg=self._camera_cfg,
                        image_width_px=frame.width,
                        image_height_px=frame.height,
                        camera_yaw_offset_deg=self._camera_yaw_offset_deg,
                        calibration=self._camera_calibration,
                        pixel_already_undistorted=bool(getattr(self._box_detector, "is_calibrated", False)),
                    )
                    offset_label = f"fwd={est.forward_m:+.2f}m right={est.right_m:+.2f}m @{self._assumed_altitude_m:.1f}m"
            with self._lock:
                self._latest_box_roi = detected_roi

            exp_us = frame.metadata.get("ExposureTime")
            gain = frame.metadata.get("AnalogueGain")
            annotated = annotate_preview_frame(
                frame.image,
                qr_result=active_qr,
                stream_fps=ema_fps,
                qr_scan_ms=scan_ms,
                exposure_us=int(exp_us) if exp_us is not None else None,
                analogue_gain=float(gain) if gain is not None else None,
                box_state=box_state,
                offset_label=offset_label,
            )
            ok, buf = cv2.imencode(".jpg", annotated, encode_params)
            if ok:
                with self._lock:
                    self._latest_jpeg = buf.tobytes()

    def _qr_loop(self) -> None:
        last_processed_mono = 0.0
        while not self._stop_event.is_set():
            with self._lock:
                frame = self._latest_frame
                box_roi = self._latest_box_roi
            if frame is None or frame.timestamp_mono <= last_processed_mono:
                self._stop_event.wait(0.02)
                continue

            last_processed_mono = frame.timestamp_mono
            res = None
            if box_roi is not None:
                pad_px = max(24, int(max(box_roi[2], box_roi[3]) * 0.25))
                try:
                    res = self._scanner.scan_roi(frame.image, box_roi, padding_px=pad_px)
                except Exception:
                    res = None
            if res is None:
                res = self._scanner.scan_frame(frame.image)
            if res is not None:
                with self._lock:
                    self._latest_qr = res
                    self._latest_qr_mono = time.monotonic()
                    self._latest_scan_ms = res.decode_time_ms
                LOGGER.info(
                    "Live QR decoded: payload=%r (%s/%s in %.1fms)",
                    res.payload,
                    res.decoder,
                    res.variant,
                    res.decode_time_ms,
                )


def _make_handler(pipeline: PreviewPipeline) -> type[BaseHTTPRequestHandler]:
    class PreviewRequestHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            LOGGER.debug("HTTP %s", format % args)

        def do_GET(self) -> None:
            if self.path == "/" or self.path == "/index.html":
                body = _INDEX_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/scan_still":
                try:
                    result = pipeline.scan_full_res_still()
                    body = json.dumps(result).encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                except Exception as exc:
                    body = json.dumps({"error": str(exc)}).encode("utf-8")
                    self.send_response(HTTPStatus.INTERNAL_SERVER_ERROR)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/stream.mjpg":
                self.send_response(HTTPStatus.OK)
                self.send_header("Age", "0")
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
                self.end_headers()
                last_sent: bytes | None = None
                try:
                    while True:
                        jpeg = pipeline.get_latest_jpeg()
                        if jpeg is None or jpeg is last_sent:
                            time.sleep(0.02)
                            continue
                        last_sent = jpeg
                        header = (
                            b"--FRAME\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                        )
                        self.wfile.write(header)
                        self.wfile.write(jpeg)
                        self.wfile.write(b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    return
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

    return PreviewRequestHandler


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI options for live camera preview."""
    parser = argparse.ArgumentParser(
        description="Local LAN MJPEG live preview of the IMX477 camera with real-time QR overlay."
    )
    parser.add_argument("--config", default="config/settings.json", help="Path to settings.json")
    parser.add_argument("--host", default="0.0.0.0", help="Bind address (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8080, help="HTTP port (default: 8080)")
    parser.add_argument("--quality", type=int, default=80, help="MJPEG stream JPEG quality (default: 80)")
    parser.add_argument("--manual-exposure", action="store_true", help="Enable manual exposure")
    parser.add_argument("--exposure-us", type=int, default=None, help="Manual exposure in microseconds")
    parser.add_argument("--gain", type=float, default=None, help="Manual analogue gain")
    parser.add_argument("--no-boxes", action="store_true", help="Disable Stage 5 box detection overlay")
    parser.add_argument("--alt", type=float, default=3.0, help="Assumed test height (m) for ground offset overlay")
    return parser.parse_args(argv)


def _detect_lan_ip() -> str:
    """Return local LAN IP via kernel route lookup (sends no network packets)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("192.0.2.1", 80))
            return str(sock.getsockname()[0])
    except OSError:
        return "<pi-ip>"


def check_bench_preview_allowed(
    lock_path: Path,
    env: Mapping[str, str] | None = None,
    is_tty: bool | None = None,
) -> tuple[bool, str]:
    """Ensure live_preview only starts on bench (never from systemd or during active MissionManager)."""
    env_map = os.environ if env is None else env
    tty = sys.stdin.isatty() if is_tty is None else is_tty

    if (
        env_map.get("DRONE_SYSTEMD_SERVICE") == "1"
        or env_map.get("SYSTEMD_EXEC_PID") is not None
        or (bool(env_map.get("INVOCATION_ID")) and not tty)
    ):
        return (
            False,
            "REFUSED: tools/live_preview.py is BENCH-ONLY and must NEVER be started by systemd.",
        )

    active, pid = read_active_mission_lock(lock_path)
    if active:
        pid_note = f"pid={pid}" if pid is not None else "active lockfile"
        return (
            False,
            f"REFUSED: MissionManager is currently running ({pid_note}, lock={lock_path}). "
            "Stop the mission before launching live_preview.",
        )

    return (True, "OK")


def main(argv: list[str] | None = None) -> int:
    """Start local MJPEG live preview server until Ctrl+C."""
    args = parse_args(argv)

    try:
        settings = load_settings(args.config)
        cam_cfg = apply_cli_camera_overrides(settings.camera, args)
    except (ConfigError, CameraError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    allowed, reason = check_bench_preview_allowed(settings.logging.log_dir / "mission_active.lock")
    if not allowed:
        print(reason, file=sys.stderr)
        return 3

    if cv2 is None:
        print("ERROR: OpenCV (cv2) is required. Run inside the Pi .venv.", file=sys.stderr)
        return 1

    lan_ip = _detect_lan_ip()
    print("=" * 80)
    print(f"WARNING [BENCH-ONLY]: Opening an unauthenticated LAN HTTP port on {args.host}:{args.port}!")
    print(f"Anyone on the local network can view http://{lan_ip}:{args.port}/.")
    print("Keep disabled before flight and never run on the competition field.")
    print("=" * 80)

    run_log = setup_logging(settings.logging, run_tag="live_preview")
    LOGGER.warning("BENCH-ONLY live_preview opening LAN port %s:%d", args.host, args.port)
    camera = DownwardCamera(cam_cfg)
    scanner = QRScanner(settings.vision)
    calib = load_camera_calibration(settings.project.camera_calib_config)
    box_detector = None if args.no_boxes else create_box_detector(settings.vision, calibration=calib)
    box_tracker = (
        None
        if args.no_boxes
        else BoxConfirmationTracker(
            required_hits=settings.vision.confirmation_frames,
            window_size=settings.vision.confirmation_window,
            max_center_jump_px=settings.vision.box_track_max_jump_px,
        )
    )
    pipeline = PreviewPipeline(
        camera,
        scanner,
        jpeg_quality=args.quality,
        box_detector=box_detector,
        box_tracker=box_tracker,
        camera_cfg=cam_cfg,
        assumed_altitude_m=args.alt,
        camera_yaw_offset_deg=settings.vision.camera_yaw_offset_deg,
        camera_calibration=calib,
    )
    server: ThreadingHTTPServer | None = None

    try:
        pipeline.start()
        handler_cls = _make_handler(pipeline)
        ThreadingHTTPServer.allow_reuse_address = True
        server = ThreadingHTTPServer((args.host, args.port), handler_cls)
        server.daemon_threads = True

        print(f"Live camera preview started (log: {run_log.name})")
        print(f"Open in your laptop browser:  http://{lan_ip}:{args.port}/")
        print(f"(or http://{socket.gethostname()}.local:{args.port}/ — press Ctrl+C to stop)")
        server.serve_forever()
        return 0
    except KeyboardInterrupt:
        print("\nStopping live preview...")
        return 0
    except Exception as exc:
        LOGGER.exception("Live preview failed: %s", exc)
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        if server is not None:
            server.server_close()
        pipeline.stop()
        close_logging()


if __name__ == "__main__":
    raise SystemExit(main())
