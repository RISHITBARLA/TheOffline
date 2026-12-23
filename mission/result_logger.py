"""Atomic, crash-safe local result logger writing QR detections and evidence to results/.

Guarantees SD-card durability in offline field flights:
1. Assigns a sequential run ID via atomic ``.result_counter`` (safe without Pi RTC).
2. Writes image bytes and JSON metadata to ``.tmp`` files.
3. Calls ``flush()`` and ``os.fsync()`` on file descriptors before ``os.replace()``.
4. Fsyncs the ``results/`` directory entry on POSIX systems.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

try:
    import cv2
except ImportError:  # pragma: no cover - installed via apt python3-opencv on Pi
    cv2 = None

from core.logging_setup import DroneClock, get_drone_clock
from flight.telemetry import TelemetrySnapshot

LOGGER = logging.getLogger(__name__)


class ResultLoggerError(Exception):
    """Raised when mission results cannot be safely written and fsynced to disk."""


@dataclass(frozen=True)
class SavedMissionResult:
    """Paths and metadata of a durably persisted target detection result."""

    result_id: int
    json_path: Path
    image_path: Path | None
    raw_payload: str
    two_digit_code: str


def _fsync_directory(directory: Path) -> None:
    """Flush directory metadata on POSIX (no-op on Windows)."""
    if os.name != "posix":
        return
    try:
        fd = os.open(str(directory), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError as exc:  # pragma: no cover - filesystem-specific
        LOGGER.debug("Directory fsync skipped for %s: %s", directory, exc)


def atomic_write_bytes(dest_path: Path, data: bytes) -> Path:
    """Write ``data`` to a temp file, flush + fsync, then atomically replace ``dest_path``."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_name(f".{dest_path.name}.tmp")
    try:
        with open(tmp_path, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, dest_path)
        _fsync_directory(dest_path.parent)
        return dest_path
    except OSError as exc:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise ResultLoggerError(f"Failed atomic write to {dest_path}: {exc}") from exc


def _next_result_id(results_dir: Path) -> int:
    counter_path = results_dir / ".result_counter"
    current = 0
    if counter_path.exists():
        try:
            current = int(counter_path.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            current = 0
    next_id = current + 1
    atomic_write_bytes(counter_path, f"{next_id}\n".encode("utf-8"))
    return next_id


def _encode_jpeg_bytes(image: Any, jpeg_quality: int) -> bytes:
    if isinstance(image, (bytes, bytearray)):
        return bytes(image)
    if cv2 is None:
        raise ResultLoggerError(
            "OpenCV (cv2) is required to encode image frames for result logging."
        )
    ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    if not ok:
        raise ResultLoggerError("cv2.imencode failed while encoding mission evidence image.")
    return buf.tobytes()


class ResultLogger:
    """Persists validated competition QR detections atomically to ``results/``."""

    def __init__(
        self,
        results_dir: str | Path = "results",
        clock: DroneClock | None = None,
        jpeg_quality: int = 95,
        image_encoder: Callable[[Any, int], bytes] | None = None,
    ) -> None:
        self._results_dir = Path(results_dir)
        self._clock = clock if clock is not None else get_drone_clock()
        self._jpeg_quality = int(jpeg_quality)
        self._encoder = image_encoder or _encode_jpeg_bytes

    @property
    def results_dir(self) -> Path:
        """Directory where atomic JSON and image outputs are saved."""
        return self._results_dir

    def save_result(
        self,
        raw_payload: str,
        two_digit_code: str,
        telemetry_snapshot: TelemetrySnapshot | None = None,
        image: Any | None = None,
        decoder: str | None = None,
        variant: str | None = None,
        votes: int | None = None,
        total_frames: int | None = None,
        target_offset_m: tuple[float, float] | None = None,
        inspection: dict | None = None,
    ) -> SavedMissionResult:
        """Atomically save raw payload, two-digit code, timestamp, position, and evidence image."""
        self._results_dir.mkdir(parents=True, exist_ok=True)
        result_id = _next_result_id(self._results_dir)

        image_path: Path | None = None
        if image is not None:
            image_path = self._results_dir / f"result_{result_id:04d}.jpg"
            jpg_bytes = self._encoder(image, self._jpeg_quality)
            atomic_write_bytes(image_path, jpg_bytes)

        gps_unix_s = self._clock.current_unix_timestamp_s()
        gps_iso = (
            dt.datetime.fromtimestamp(gps_unix_s, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
            if gps_unix_s is not None
            else None
        )

        pos = telemetry_snapshot.position if telemetry_snapshot is not None else None
        gps = telemetry_snapshot.gps if telemetry_snapshot is not None else None
        position_record = {
            "lat_deg": pos.lat_deg if pos and pos.lat_deg is not None else (gps.lat_deg if gps else None),
            "lon_deg": pos.lon_deg if pos and pos.lon_deg is not None else (gps.lon_deg if gps else None),
            "alt_amsl_m": pos.alt_amsl_m if pos else None,
            "relative_alt_m": pos.relative_alt_m if pos else None,
            "north_m": pos.north_m if pos else None,
            "east_m": pos.east_m if pos else None,
            "down_m": pos.down_m if pos else None,
            "target_offset_fwd_m": target_offset_m[0] if target_offset_m is not None else None,
            "target_offset_right_m": target_offset_m[1] if target_offset_m is not None else None,
        }

        payload_dict = {
            "result_id": result_id,
            "raw_payload": raw_payload,
            "two_digit_code": two_digit_code,
            "timestamp": {
                "clock_summary": self._clock.format_timestamp(),
                "mono_elapsed_s": round(self._clock.elapsed_monotonic_s(), 3),
                "gps_utc_iso": gps_iso,
            },
            "position": position_record,
            "vision": {
                "decoder": decoder,
                "variant": variant,
                "votes": votes,
                "total_frames": total_frames,
                "image_file": image_path.name if image_path is not None else None,
            },
        }

        if inspection is not None:
            payload_dict["inspection"] = inspection

        json_path = self._results_dir / f"result_{result_id:04d}.json"
        json_bytes = (json.dumps(payload_dict, indent=2) + "\n").encode("utf-8")
        atomic_write_bytes(json_path, json_bytes)

        LOGGER.info(
            "Saved mission result #%04d atomically: code=%s, payload=%r, json=%s, image=%s",
            result_id,
            two_digit_code,
            raw_payload,
            json_path.name,
            image_path.name if image_path else "NONE",
        )
        return SavedMissionResult(
            result_id=result_id,
            json_path=json_path,
            image_path=image_path,
            raw_payload=raw_payload,
            two_digit_code=two_digit_code,
        )
