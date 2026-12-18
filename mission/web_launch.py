"""One-shot, operator-confirmed ground commands for the offline Web GCS."""

from __future__ import annotations

import logging
import secrets
import threading
import time
from typing import Callable

from flight.movement_controller import MovementController
from flight.pixhawk_connection import MAV_RESULT_NAMES
from flight.telemetry import MAV_LANDED_STATE_IN_AIR, TelemetrySnapshot, TelemetryStore
from mission.mission_states import RemoteCommandEvent

LOGGER = logging.getLogger(__name__)
LAUNCH_COMMANDS = {"mode_guided": "Set GUIDED", "arm": "Arm", "takeoff_5m": "Take off 5 m", "disarm": "Disarm"}


class WebLaunch:
    """Only the mission loop sends commands. Never chain or retry a request."""

    def __init__(self, code: str | None, telemetry: TelemetryStore, movement: MovementController,
                 blocker: Callable[[str, TelemetrySnapshot], str | None]) -> None:
        self._code = code
        self._telemetry = telemetry
        self._movement = movement
        self._blocker = blocker
        self._lock = threading.Lock()
        self._request: RemoteCommandEvent | None = None
        self._sent_at = 0.0
        self._command_id: int | None = None
        self._result = ""
        self._result_until = 0.0
        self._last_status_time = -1.0
        self.takeoff_sent = False

    @property
    def enabled(self) -> bool:
        return bool(self._code)

    @property
    def busy(self) -> bool:
        return self._request is not None

    def _reason(self, cmd: str, snap: TelemetrySnapshot) -> str | None:
        if not self.enabled:
            return "Web launch is off. Start the Pi with --web-launch to enable it."
        if self.takeoff_sent and cmd == "takeoff_5m":
            return "Takeoff already requested for this arming."
        return self._blocker(cmd, snap)

    def status(self, snap: TelemetrySnapshot) -> dict:
        with self._lock:
            reasons = {cmd: "Waiting for Pixhawk." if self.busy else self._reason(cmd, snap)
                       for cmd in LAUNCH_COMMANDS}
            result = self._result if self.busy or snap.captured_mono < self._result_until else ""
            return {"enabled": self.enabled, "pending": self.busy, "result": result, "blockers": reasons}

    def submit(self, cmd: str, code: str, confirmed: bool, status_time: float) -> tuple[bool, str]:
        if not self._code or not isinstance(code, str) or not secrets.compare_digest(code.encode(), self._code.encode()):
            return False, "Web launch disabled or incorrect session code."
        if confirmed is not True or cmd not in LAUNCH_COMMANDS:
            return False, "Confirm this command in the flight panel."
        with self._lock:
            now = time.monotonic()
            if (not isinstance(status_time, (float, int)) or not 0 <= now - status_time <= 5
                    or status_time <= self._last_status_time):
                return False, "Dashboard status expired. Check telemetry and confirm again."
            if self.busy:
                return False, "A flight command is already pending."
            reason = self._reason(cmd, self._telemetry.get_snapshot())
            if reason:
                return False, reason
            self._last_status_time = status_time
            self._request = RemoteCommandEvent(now, cmd)
            self._result = f"Queued {LAUNCH_COMMANDS[cmd]}. Waiting for flight loop."
            return True, self._result

    def _finish(self, message: str) -> None:
        self._result = message
        self._result_until = time.monotonic() + 8
        self._request = None
        self._command_id = None
        LOGGER.info("Web launch: %s", message)

    def cancel(self) -> None:
        with self._lock:
            if self.busy:
                self._finish("Launch interrupted. Check flight mode and armed state.")
            else:
                self._result = ""

    def tick(self) -> None:
        if not self.enabled:
            return
        with self._lock:
            snap = self._telemetry.get_snapshot()
            hb = snap.heartbeat
            if hb and not hb.armed:
                self.takeoff_sent = False
            if self._request is None:
                return
            cmd = self._request.command
            label = LAUNCH_COMMANDS[cmd]
            if self._command_id is None:
                if snap.captured_mono - self._request.timestamp_mono > 1.0:
                    self._finish(f"{label} expired before transmission.")
                    return
                reason = self._reason(cmd, snap)
                if reason:
                    self._finish(f"{label} blocked. {reason}")
                    return
                self._sent_at = time.monotonic()
                try:
                    self._command_id = self._movement.request_web_launch(cmd)
                except ValueError as exc:
                    self._finish(f"{label} blocked. {exc}")
                    return
                except Exception:
                    LOGGER.exception("Web launch transmission failed")
                    self._finish(f"{label} transmission error. Check Pixhawk before retrying.")
                    return
                if cmd == "takeoff_5m":
                    self.takeoff_sent = True
                self._result = f"Sent {label}. Waiting for Pixhawk confirmation."
                LOGGER.info("%s", self._result)
                return

            ack = snap.command_acks.get(self._command_id)
            if ack and ack[0] >= self._sent_at and ack[1] not in (0, 5):
                if cmd == "takeoff_5m":
                    self.takeoff_sent = False
                self._finish(f"Pixhawk rejected {label} ({MAV_RESULT_NAMES.get(ack[1], ack[1])}). Check Events.")
                return
            # An accepted COMMAND_ACK does not prove a mode, motor or altitude change.
            if hb and hb.timestamp_mono >= self._sent_at:
                if cmd == "mode_guided" and hb.mode == "GUIDED":
                    self._finish("Pixhawk confirmed GUIDED.")
                elif cmd == "arm" and hb.armed:
                    self._finish("Pixhawk confirmed ARMED. Keep clear of propellers.")
                elif cmd == "disarm" and not hb.armed:
                    self._finish("Pixhawk confirmed DISARMED.")
                elif cmd == "takeoff_5m" and (not hb.armed or hb.mode != "GUIDED"):
                    self._finish("Takeoff interrupted. Check mode and armed state.")
                elif (cmd == "takeoff_5m" and snap.landed_state == MAV_LANDED_STATE_IN_AIR
                      and snap.stream_last_rx_mono.get("EXTENDED_SYS_STATE", 0) >= self._sent_at):
                    self._finish("Pixhawk reports airborne. Check altitude against the 5 m target.")
            if self.busy and snap.captured_mono - self._sent_at > (15 if cmd == "takeoff_5m" else 5):
                self._finish(f"{label} unconfirmed. Check Pixhawk and aircraft. No automatic retry.")
