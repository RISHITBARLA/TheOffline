"""Offline-safe logging using monotonic uptime and Pixhawk time.

The Raspberry Pi 4 has no battery-backed real-time clock (RTC), so its OS wall
clock can start in the past or jump when offline. Every log entry therefore
includes:
  1. ``mono=+<s>s`` from ``time.monotonic()`` (strictly increasing since startup)
  2. ``px_boot=<ms>ms`` from Pixhawk ``time_boot_ms`` when connected
  3. ``gps=<ISO-UTC>`` from Pixhawk ``SYSTEM_TIME`` once GPS time is available

Each launch also receives a sequential run ID stored in ``logs/.run_counter`` so
run logs never collide or overwrite earlier runs when the Pi reboots offline.
"""

from __future__ import annotations

import datetime as dt
import logging
import sys
import threading
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

from core.config_loader import LoggingConfig


class DroneClock:
    """Thread-safe clock source combining monotonic time and Pixhawk timestamps."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._start_monotonic = time.monotonic()
        self._px_boot_ms: int | None = None
        self._px_boot_mono: float | None = None
        self._gps_unix_us: int | None = None
        self._gps_unix_mono: float | None = None

    def elapsed_monotonic_s(self) -> float:
        """Return seconds elapsed since this clock was created."""
        return time.monotonic() - self._start_monotonic

    def update_pixhawk_boot_ms(self, time_boot_ms: int) -> None:
        """Record latest Pixhawk boot milliseconds alongside current monotonic time."""
        if time_boot_ms < 0:
            return
        now = time.monotonic()
        with self._lock:
            self._px_boot_ms = int(time_boot_ms)
            self._px_boot_mono = now

    def update_gps_unix_usec(self, time_unix_usec: int) -> None:
        """Record valid Pixhawk GPS Unix epoch microseconds (ignoring zero/unset)."""
        # 2020-01-01T00:00:00Z in microseconds = 1_577_836_800_000_000
        if time_unix_usec < 1_577_836_800_000_000:
            return
        now = time.monotonic()
        with self._lock:
            self._gps_unix_us = int(time_unix_usec)
            self._gps_unix_mono = now

    def format_timestamp(self) -> str:
        """Return a deterministic log timestamp string safe without a Pi RTC."""
        now = time.monotonic()
        with self._lock:
            mono_elapsed = now - self._start_monotonic
            px_boot_ms = self._px_boot_ms
            px_boot_mono = self._px_boot_mono
            gps_unix_us = self._gps_unix_us
            gps_unix_mono = self._gps_unix_mono

        if px_boot_ms is not None and px_boot_mono is not None:
            est_boot_ms = px_boot_ms + int((now - px_boot_mono) * 1000.0)
            px_str = f"{est_boot_ms}ms"
        else:
            px_str = "NONE"

        if gps_unix_us is not None and gps_unix_mono is not None:
            est_us = gps_unix_us + int((now - gps_unix_mono) * 1_000_000.0)
            gps_dt = dt.datetime.fromtimestamp(est_us / 1_000_000.0, tz=dt.timezone.utc)
            gps_str = gps_dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        else:
            gps_str = "UNSYNCED"

        return f"mono=+{mono_elapsed:08.3f}s | px_boot={px_str} | gps={gps_str}"

    def current_unix_timestamp_s(self) -> float | None:
        """Return estimated GPS Unix time in seconds if Pixhawk has supplied it."""
        now = time.monotonic()
        with self._lock:
            if self._gps_unix_us is None or self._gps_unix_mono is None:
                return None
            return (self._gps_unix_us / 1_000_000.0) + (now - self._gps_unix_mono)


class OfflineDroneFormatter(logging.Formatter):
    """Formats log records using ``DroneClock`` instead of unreliable Pi wall time."""

    def __init__(self, clock: DroneClock) -> None:
        super().__init__()
        self._clock = clock

    def format(self, record: logging.LogRecord) -> str:
        ts = self._clock.format_timestamp()
        message = record.getMessage()
        base = f"[{ts}] [{record.levelname:<7}] [{record.name}] {message}"
        if record.exc_info:
            exc_text = self.formatException(record.exc_info)
            base = f"{base}\n{exc_text}"
        return base


_GLOBAL_CLOCK = DroneClock()
_LOCK = threading.Lock()


def get_drone_clock() -> DroneClock:
    """Return the process-wide ``DroneClock`` instance updated by telemetry."""
    return _GLOBAL_CLOCK


def _next_run_number(log_dir: Path) -> int:
    """Atomically increment and persist a monotonic run counter in ``logs/.run_counter``."""
    counter_path = log_dir / ".run_counter"
    current = 0
    if counter_path.exists():
        try:
            current = int(counter_path.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            current = 0
    next_num = current + 1
    tmp_path = log_dir / ".run_counter.tmp"
    tmp_path.write_text(f"{next_num}\n", encoding="utf-8")
    tmp_path.replace(counter_path)
    return next_num


def _parse_level(level_name: str, default: int = logging.INFO) -> int:
    level = getattr(logging, level_name.upper(), None)
    return level if isinstance(level, int) else default


def setup_logging(
    config: LoggingConfig,
    run_tag: str = "drone",
    clock: DroneClock | None = None,
) -> Path:
    """Configure root logger with console output, rolling file, and per-run log file.

    Args:
        config: ``LoggingConfig`` section from ``AppSettings``.
        run_tag: Short prefix for the per-run log file (e.g. ``'drone'`` or ``'link_check'``).
        clock: Optional ``DroneClock`` instance (defaults to global clock).

    Returns:
        Path to the per-run log file created for this session.
    """
    active_clock = clock if clock is not None else _GLOBAL_CLOCK
    config.log_dir.mkdir(parents=True, exist_ok=True)

    with _LOCK:
        close_logging()
        run_num = _next_run_number(config.log_dir)
        safe_tag = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in run_tag)
        run_log_path = config.log_dir / f"{safe_tag}_run_{run_num:04d}.log"
        latest_log_path = config.log_dir / "drone.log"

        formatter = OfflineDroneFormatter(active_clock)
        root_logger = logging.getLogger()
        root_logger.setLevel(logging.DEBUG)

        console_handler = logging.StreamHandler(stream=sys.stdout)
        console_handler.setLevel(_parse_level(config.console_level, logging.INFO))
        console_handler.setFormatter(formatter)

        run_file_handler = logging.FileHandler(run_log_path, mode="a", encoding="utf-8")
        run_file_handler.setLevel(_parse_level(config.level, logging.INFO))
        run_file_handler.setFormatter(formatter)

        rolling_handler = RotatingFileHandler(
            latest_log_path,
            maxBytes=config.max_bytes,
            backupCount=config.backup_count,
            encoding="utf-8",
        )
        rolling_handler.setLevel(_parse_level(config.level, logging.INFO))
        rolling_handler.setFormatter(formatter)

        root_logger.addHandler(console_handler)
        root_logger.addHandler(run_file_handler)
        root_logger.addHandler(rolling_handler)

        root_logger.info(
            "Logging initialized (run=%04d, tag=%s, run_file=%s)",
            run_num,
            safe_tag,
            run_log_path,
        )
        return run_log_path


def close_logging() -> None:
    """Flush and detach all handlers from the root logger cleanly."""
    root_logger = logging.getLogger()
    for handler in list(root_logger.handlers):
        try:
            handler.flush()
            handler.close()
        except OSError:
            pass
        finally:
            root_logger.removeHandler(handler)
