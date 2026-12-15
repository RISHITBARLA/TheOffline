"""Cross-platform active-mission PID lock helpers.

Used by MissionManager so bench-only utilities (such as ``tools/live_preview.py``)
can reliably detect whether an autonomous mission is running and refuse to start.
"""

from __future__ import annotations

import ctypes
import json
import os
import time
from pathlib import Path
from typing import Any


def is_pid_running(pid: int) -> bool:
    """Return True if process ``pid`` is currently alive on Linux/Pi or Windows."""
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    if os.name == "nt":
        # PROCESS_QUERY_LIMITED_INFORMATION (0x1000) + WaitForSingleObject check
        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return exit_code.value == 259  # STILL_ACTIVE
            return True
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def acquire_mission_lock(lock_path: Path) -> None:
    """Write an active-mission PID lockfile cleanly."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "pid": os.getpid(),
        "started_mono": round(time.monotonic(), 3),
    }
    tmp_path = lock_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp_path, lock_path)


def release_mission_lock(lock_path: Path) -> None:
    """Remove the mission lockfile if present (ignoring missing files)."""
    try:
        if lock_path.exists():
            data = json.loads(lock_path.read_text(encoding="utf-8"))
            owner_pid = int(data.get("pid", -1))
            if owner_pid in (-1, os.getpid()):
                lock_path.unlink(missing_ok=True)
    except Exception:
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            pass


def read_active_mission_lock(lock_path: Path) -> tuple[bool, int | None]:
    """Return ``(True, pid)`` if lockfile exists and owner process is alive."""
    if not lock_path.exists():
        return (False, None)
    try:
        data = json.loads(lock_path.read_text(encoding="utf-8"))
        pid = int(data.get("pid", -1))
    except Exception:
        # Unreadable/corrupt lockfile created moments ago: treat conservatively as active
        return (True, None)
    if is_pid_running(pid):
        return (True, pid)
    return (False, None)
