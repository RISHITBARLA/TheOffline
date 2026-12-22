"""Offline annotated run recorder writing frames + telemetry overlays to SD card.

Features:
- Records low-resolution detection frames as a crash-safe JPEG sequence
  (default) or MJPG `.avi` video under ``logs/runs/<run_id>/``.
- Draws overlays: mission state, box detection & confidence, mini coverage grid,
  altitude, battery voltage/% (highlighted if low), and decoded QR text.
- Runs in a dedicated daemon thread with a bounded queue that drops frames if
  SD card I/O stalls — NEVER blocks the vision or 10 Hz flight-control loop.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

try:
    import cv2
except ImportError:  # pragma: no cover - installed via apt python3-opencv on Pi
    cv2 = None

from core.config_loader import LoggingConfig, MissionConfig
from navigation.coverage_map import CoverageGridSnapshot
from vision.box_detection import ConfirmedBoxResult
from vision.qr_scanner import QRDecodeResult

LOGGER = logging.getLogger(__name__)
_RUN_DIR_RE = re.compile(r"^run_(\d+)$")


@dataclass(frozen=True)
class RecordedFrameData:
    """Immutable snapshot queued to RunRecorder without holding shared mutable state."""

    image: Any
    timestamp_mono: float
    mission_state: str
    altitude_m: float | None = None
    battery_v: float | None = None
    battery_pct: int | None = None
    box_state: ConfirmedBoxResult | None = None
    qr_result: QRDecodeResult | None = None
    decoded_qr_text: str | None = None
    two_digit_code: str | None = None
    coverage: CoverageGridSnapshot | None = None
    ground_offset_label: str | None = None
    optical_center: tuple[float, float] | None = None
    usable_ratio: float | None = None


def allocate_run_dir(runs_root: Path, run_id: str | None = None) -> tuple[str, Path]:
    """Create and return the next sequential ``(run_id, run_dir)`` under ``logs/runs/``."""
    runs_root.mkdir(parents=True, exist_ok=True)
    if run_id is not None:
        cleaned = run_id.strip()
        if not cleaned:
            raise ValueError("run_id cannot be empty.")
        out_dir = runs_root / cleaned
        out_dir.mkdir(parents=True, exist_ok=True)
        return cleaned, out_dir

    highest = 0
    for child in runs_root.iterdir():
        if not child.is_dir():
            continue
        match = _RUN_DIR_RE.match(child.name)
        if match:
            highest = max(highest, int(match.group(1)))
    next_id = f"run_{highest + 1:04d}"
    out_dir = runs_root / next_id
    out_dir.mkdir(parents=True, exist_ok=True)
    return next_id, out_dir


def _draw_coverage_inset(
    canvas: Any,
    coverage: CoverageGridSnapshot,
    cv2_mod: Any,
    img_w: int,
    img_h: int,
) -> None:
    """Draw a compact coverage grid mini-map in the top-right corner below the HUD banner."""
    inset_size = min(96, max(48, min(img_w, img_h) // 4))
    x0 = max(4, img_w - inset_size - 8)
    y0 = 52
    if y0 + inset_size >= img_h - 4:
        return

    cv2_mod.rectangle(canvas, (x0, y0), (x0 + inset_size, y0 + inset_size), (18, 18, 18), -1)
    cv2_mod.rectangle(canvas, (x0, y0), (x0 + inset_size, y0 + inset_size), (160, 160, 160), 1)

    rows = max(1, coverage.rows)
    cols = max(1, coverage.cols)
    pad = 4
    inner = max(8, inset_size - 2 * pad)
    cell_w = max(1.0, float(inner) / float(cols))
    cell_h = max(1.0, float(inner) / float(rows))

    for r, c, visited in coverage.cells:
        # Row 0 is southern-most local coordinate -> draw south at bottom of inset
        draw_r = (rows - 1) - r
        px1 = int(x0 + pad + c * cell_w)
        py1 = int(y0 + pad + draw_r * cell_h)
        px2 = max(px1 + 1, int(x0 + pad + (c + 1) * cell_w) - 1)
        py2 = max(py1 + 1, int(y0 + pad + (draw_r + 1) * cell_h) - 1)
        color = (45, 200, 70) if visited else (75, 75, 75)
        cv2_mod.rectangle(canvas, (px1, py1), (px2, py2), color, -1)

    if coverage.drone_cell is not None:
        dr, dc = coverage.drone_cell
        draw_r = (rows - 1) - dr
        cx = int(x0 + pad + (dc + 0.5) * cell_w)
        cy = int(y0 + pad + (draw_r + 0.5) * cell_h)
        cv2_mod.circle(canvas, (cx, cy), 3, (0, 255, 255), -1)

    cv2_mod.putText(
        canvas,
        f"COV {coverage.coverage_ratio * 100.0:.0f}%",
        (x0 + 4, y0 + inset_size - 4),
        cv2_mod.FONT_HERSHEY_SIMPLEX,
        0.38,
        (240, 240, 240),
        1,
    )


def annotate_mission_frame(
    packet: RecordedFrameData,
    reserve_voltage_v: float | None = None,
    cv2_mod: Any = None,
) -> Any:
    """Overlay mission state, box confidence, coverage grid, alt, battery, and QR text."""
    mod = cv2 if cv2_mod is None else cv2_mod
    if mod is None:
        raise RuntimeError("OpenCV (cv2) is required to annotate recorded frames.")

    canvas = packet.image.copy()
    h, w = int(canvas.shape[0]), int(canvas.shape[1])
    cx, cy = map(round, packet.optical_center or (w/2, h/2))
    if packet.usable_ratio:
        dx, dy = round(w*(1-packet.usable_ratio)/2), round(h*(1-packet.usable_ratio)/2)
        mod.rectangle(canvas, (dx, dy), (w-dx-1, h-dy-1), (155, 140, 82), 1)

    # Center crosshair
    mod.line(canvas, (cx - 14, cy), (cx + 14, cy), (200, 200, 200), 1)
    mod.line(canvas, (cx, cy - 14), (cx, cy + 14), (200, 200, 200), 1)

    # Box & A3 cues
    box_summary = "BOX: none"
    if packet.box_state is not None and packet.box_state.candidate is not None:
        cand = packet.box_state.candidate
        bx, by, bw, bh = cand.bbox
        box_color = (0, 215, 255) if packet.box_state.confirmed else (255, 165, 0)
        mod.rectangle(canvas, (bx, by), (bx + bw, by + bh), box_color, 2)
        if cand.a3_sheet_bbox is not None:
            ax, ay, aw, ah = cand.a3_sheet_bbox
            mod.rectangle(canvas, (ax, ay), (ax + aw, ay + ah), (255, 255, 0), 2)
            mod.putText(canvas, "TOP / A3", (ax, ay+12), mod.FONT_HERSHEY_SIMPLEX, .36, (255, 255, 0), 1)
        tag = "CONFIRMED" if packet.box_state.confirmed else "CAND"
        box_summary = f"BOX: {tag} {packet.box_state.hits}/{packet.box_state.window_size} conf={cand.confidence:.2f}"
        lbl = box_summary if not packet.ground_offset_label else f"{box_summary} {packet.ground_offset_label}"
        mod.putText(
            canvas,
            lbl,
            (max(6, bx), max(60, by - 6)),
            mod.FONT_HERSHEY_SIMPLEX,
            0.46,
            box_color,
            2,
        )

    # QR bounding polygon + decoded label
    if packet.qr_result is not None:
        qr = packet.qr_result
        if any(px < 1 or py < 1 or px >= w-1 or py >= h-1 for px, py in qr.polygon):
            mod.putText(canvas, "QR AT EDGE", (10, h-14), mod.FONT_HERSHEY_SIMPLEX, .55, (0, 80, 255), 2)
        if len(qr.polygon) >= 4:
            for idx in range(len(qr.polygon)):
                mod.line(canvas, qr.polygon[idx], qr.polygon[(idx + 1) % len(qr.polygon)], (0, 255, 0), 3)
        elif qr.bbox is not None:
            qx, qy, qw, qh = qr.bbox
            mod.rectangle(canvas, (qx, qy), (qx + qw, qy + qh), (0, 255, 0), 3)
        tx = max(8, qr.bbox[0] if qr.bbox else 8)
        ty = max(62, (qr.bbox[1] - 8) if qr.bbox else 62)
        mod.putText(canvas, f"QR: {qr.payload}", (tx, ty), mod.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 0), 2)

    # Top two-row telemetry + state banner
    mod.rectangle(canvas, (0, 0), (w, 46), (20, 20, 20), -1)
    alt_str = f"{packet.altitude_m:.1f}m" if packet.altitude_m is not None else "--"
    if packet.battery_v is not None:
        pct_str = f"({packet.battery_pct}%)" if packet.battery_pct is not None else ""
        batt_str = f"{packet.battery_v:.2f}V{pct_str}"
    else:
        batt_str = "--"
    cov_str = f"{packet.coverage.coverage_ratio * 100.0:.0f}%" if packet.coverage is not None else "--"

    is_alarm = packet.mission_state in {"FAILSAFE", "EMERGENCY"}
    is_batt_low = (
        packet.battery_v is not None
        and reserve_voltage_v is not None
        and packet.battery_v <= reserve_voltage_v
    )
    row1_color = (60, 60, 255) if (is_alarm or is_batt_low) else (235, 235, 235)
    row1 = f"STATE:{packet.mission_state} | ALT:{alt_str} | BATT:{batt_str} | COV:{cov_str}"
    mod.putText(canvas, row1, (8, 17), mod.FONT_HERSHEY_SIMPLEX, 0.46, row1_color, 1)

    qr_text = packet.decoded_qr_text or (packet.qr_result.payload if packet.qr_result else None)
    if qr_text:
        code_note = f" -> CODE:{packet.two_digit_code}" if packet.two_digit_code else ""
        qr_str = f"QR:{qr_text}{code_note}"
        row2_color = (0, 255, 0)
    else:
        qr_str = "QR: none"
        row2_color = (180, 220, 255)
    row2 = f"{box_summary} | {qr_str}"
    mod.putText(canvas, row2, (8, 38), mod.FONT_HERSHEY_SIMPLEX, 0.44, row2_color, 1)

    # Coverage grid mini-map inset
    if packet.coverage is not None:
        _draw_coverage_inset(canvas, packet.coverage, mod, w, h)

    return canvas


class RunRecorder:
    """Non-blocking background recorder saving annotated runs to logs/runs/<run_id>/."""

    def __init__(
        self,
        logging_cfg: LoggingConfig,
        mission_cfg: MissionConfig,
        reserve_voltage_v: float | None = None,
        run_id: str | None = None,
        cv2_mod: Any = None,
        frame_writer: Callable[[Path, Any, int], bool] | None = None,
    ) -> None:
        self._logging_cfg = logging_cfg
        self._mission_cfg = mission_cfg
        self._reserve_voltage_v = reserve_voltage_v
        self._requested_run_id = run_id
        self._cv2 = cv2 if cv2_mod is None else cv2_mod
        self._frame_writer = frame_writer

        self._queue: queue.Queue[RecordedFrameData] = queue.Queue(maxsize=mission_cfg.recorder_queue_size)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._run_id: str | None = None
        self._run_dir: Path | None = None
        self._frames_dir: Path | None = None
        self._meta_fp: Any = None
        self._video_writer: Any = None

        self._min_period_s = 1.0 / max(0.1, mission_cfg.recorder_fps)
        self._last_enqueue_mono: float = 0.0
        self._written_frames = 0
        self._dropped_frames = 0
        self._started = False

    @property
    def run_id(self) -> str | None:
        """Allocated run directory name (e.g. 'run_0001')."""
        return self._run_id

    @property
    def run_dir(self) -> Path | None:
        """Full path to ``logs/runs/<run_id>/`` once started."""
        return self._run_dir

    @property
    def written_frames(self) -> int:
        """Count of annotated frames persisted to disk."""
        return self._written_frames

    @property
    def dropped_frames(self) -> int:
        """Count of frames dropped because the bounded recorder queue was full."""
        return self._dropped_frames

    def start(self) -> Path | None:
        """Create run folder and launch non-blocking recorder thread."""
        if self._started or not self._mission_cfg.recorder_enabled:
            return self._run_dir

        runs_root = self._logging_cfg.log_dir / "runs"
        self._run_id, self._run_dir = allocate_run_dir(runs_root, self._requested_run_id)
        if self._mission_cfg.recorder_format == "jpeg":
            self._frames_dir = self._run_dir / "frames"
            self._frames_dir.mkdir(parents=True, exist_ok=True)

        self._meta_fp = (self._run_dir / "metadata.jsonl").open("a", encoding="utf-8")
        info = {
            "run_id": self._run_id,
            "format": self._mission_cfg.recorder_format,
            "target_fps": self._mission_cfg.recorder_fps,
            "jpeg_quality": self._mission_cfg.recorder_jpeg_quality,
            "queue_size": self._mission_cfg.recorder_queue_size,
            "started_mono": round(time.monotonic(), 3),
        }
        (self._run_dir / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

        self._stop_event.clear()
        self._started = True
        self._thread = threading.Thread(target=self._writer_loop, name="run-recorder", daemon=True)
        self._thread.start()
        LOGGER.info("Offline RunRecorder started: %s (format=%s)", self._run_dir, self._mission_cfg.recorder_format)
        return self._run_dir

    def enqueue(self, packet: RecordedFrameData) -> bool:
        """Queue frame non-blockingly; returns False if skipped or dropped."""
        if not self._started or self._stop_event.is_set():
            return False
        if (packet.timestamp_mono - self._last_enqueue_mono) < self._min_period_s:
            return False
        self._last_enqueue_mono = packet.timestamp_mono
        try:
            self._queue.put_nowait(packet)
            return True
        except queue.Full:
            self._dropped_frames += 1
            if self._dropped_frames == 1 or self._dropped_frames % 25 == 0:
                LOGGER.warning("RunRecorder queue full; dropped %d frame(s) to avoid blocking.", self._dropped_frames)
            return False

    def close(self) -> None:
        """Stop recorder thread gracefully and flush SD card metadata/files."""
        if not self._started:
            return
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._thread = None

        if self._video_writer is not None:
            try:
                self._video_writer.release()
            except Exception:
                pass
            self._video_writer = None

        if self._meta_fp is not None:
            try:
                self._meta_fp.flush()
                os.fsync(self._meta_fp.fileno())
                self._meta_fp.close()
            except Exception:
                pass
            self._meta_fp = None

        if self._run_dir is not None:
            try:
                summary = {
                    "run_id": self._run_id,
                    "format": self._mission_cfg.recorder_format,
                    "target_fps": self._mission_cfg.recorder_fps,
                    "written_frames": self._written_frames,
                    "dropped_frames": self._dropped_frames,
                    "stopped_mono": round(time.monotonic(), 3),
                }
                (self._run_dir / "run_info.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            except OSError:
                pass

        self._started = False
        LOGGER.info(
            "Offline RunRecorder stopped (%d written, %d dropped) -> %s",
            self._written_frames,
            self._dropped_frames,
            self._run_dir,
        )

    def _write_single_packet(self, packet: RecordedFrameData) -> None:
        assert self._run_dir is not None
        annotated = annotate_mission_frame(
            packet,
            reserve_voltage_v=self._reserve_voltage_v,
            cv2_mod=self._cv2,
        )
        idx = self._written_frames + 1
        rel_file = ""

        if self._mission_cfg.recorder_format == "avi":
            if self._video_writer is None:
                if self._cv2 is None:
                    raise RuntimeError("OpenCV is required for AVI recorder_format.")
                h, w = int(annotated.shape[0]), int(annotated.shape[1])
                fourcc = self._cv2.VideoWriter_fourcc(*"MJPG")
                video_path = self._run_dir / "video.avi"
                self._video_writer = self._cv2.VideoWriter(
                    str(video_path),
                    fourcc,
                    self._mission_cfg.recorder_fps,
                    (w, h),
                )
            self._video_writer.write(annotated)
            rel_file = "video.avi"
        else:
            assert self._frames_dir is not None
            frame_name = f"frame_{idx:06d}.jpg"
            frame_path = self._frames_dir / frame_name
            if self._frame_writer is not None:
                ok = self._frame_writer(frame_path, annotated, self._mission_cfg.recorder_jpeg_quality)
            else:
                if self._cv2 is None:
                    raise RuntimeError("OpenCV is required to write JPEG frames.")
                ok = bool(
                    self._cv2.imwrite(
                        str(frame_path),
                        annotated,
                        [int(self._cv2.IMWRITE_JPEG_QUALITY), self._mission_cfg.recorder_jpeg_quality],
                    )
                )
            if not ok:
                raise RuntimeError(f"Failed writing recorded frame {frame_path}")
            rel_file = f"frames/{frame_name}"

        self._written_frames = idx
        cand = packet.box_state.candidate if packet.box_state else None
        meta = {
            "frame_index": idx,
            "timestamp_mono": round(packet.timestamp_mono, 4),
            "mission_state": packet.mission_state,
            "altitude_m": None if packet.altitude_m is None else round(packet.altitude_m, 3),
            "battery_v": None if packet.battery_v is None else round(packet.battery_v, 3),
            "battery_pct": packet.battery_pct,
            "box_confirmed": bool(packet.box_state and packet.box_state.confirmed),
            "box_hits": packet.box_state.hits if packet.box_state else 0,
            "box_confidence": round(cand.confidence, 3) if cand else None,
            "coverage_ratio": round(packet.coverage.coverage_ratio, 4) if packet.coverage else None,
            "decoded_qr_text": packet.decoded_qr_text or (packet.qr_result.payload if packet.qr_result else None),
            "two_digit_code": packet.two_digit_code,
            "file": rel_file,
        }
        if self._meta_fp is not None:
            self._meta_fp.write(json.dumps(meta) + "\n")
            if idx % 5 == 0:
                self._meta_fp.flush()

    def _writer_loop(self) -> None:
        while not self._stop_event.is_set() or not self._queue.empty():
            try:
                packet = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                self._write_single_packet(packet)
            except Exception:
                LOGGER.exception("Error writing annotated frame to RunRecorder.")
