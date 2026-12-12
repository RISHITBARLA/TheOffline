"""Non-blocking 14-state autonomous mission state machine.

States:
  BOOT -> SELF_CHECK -> READY -> ARMED -> AWAIT_START -> SEARCHING ->
  BOX_DETECTED -> TARGET_ALIGNMENT -> QR_SCANNING -> RESULT_VALIDATION ->
  MISSION_COMPLETE -> RETURN_OR_LAND  (+ FAILSAFE and EMERGENCY)

Safety design:
- Vision runs in a separate background thread and passes detections via queue.
- QR high-res still capture/decode runs in an async one-shot worker thread so the
  10 Hz Guided-mode guard and hold loop never freeze.
- Start button (GPIO17 hold 1 s) only posts to a queue; the state machine accepts
  it only when ARMED + GUIDED + at safe start altitude (AWAIT_START).
- Leaving GUIDED mode during active autonomous flight immediately latches
  EMERGENCY and stops all commanding forever.
- Stopping means zero-velocity hold or MAV_CMD_NAV_LAND (never mid-air disarm).
"""

from __future__ import annotations

import logging
import math
import queue
import threading
import time
from typing import Any, Callable

from core.config_loader import AppSettings
from flight.failsafe import FailsafeAction, FailsafeDecision, FailsafeWatchdog
from flight.movement_controller import MovementController
from flight.telemetry import TelemetrySnapshot, TelemetryStore
from mission.mission_states import (
    ACTIVE_GUIDED_STATES,
    MissionState,
    MissionTransition,
    QrScanCompletedEvent,
    VisionDetectionEvent,
    is_transition_allowed,
)
from mission.qr_payload_parser import (
    QRPayloadParseError,
    QrRuleConfig,
    extract_two_digit_code,
)
from mission.result_logger import ResultLogger, SavedMissionResult
from mission.start_button import StartButtonListener
from navigation.boundary_manager import BoundaryManager
from navigation.geo import LocalPointNE, distance_ne_m
from navigation.search_planner import SearchOutcome, SearchPlanner
from vision.box_detection import (
    BoxConfirmationTracker,
    BoxDetector,
    GroundOffsetEstimate,
    estimate_ground_offset_m,
)
from vision.camera import DownwardCamera
from vision.qr_scanner import QRBurstVoter, QRScanner

LOGGER = logging.getLogger(__name__)


def _latest_from_queue(q: queue.Queue[Any]) -> Any | None:
    """Drain a queue non-blockingly and return only the newest item."""
    latest: Any | None = None
    while True:
        try:
            latest = q.get_nowait()
        except queue.Empty:
            return latest


def _push_drop_oldest(q: queue.Queue[Any], item: Any) -> None:
    while True:
        try:
            q.put_nowait(item)
            return
        except queue.Full:
            try:
                q.get_nowait()
            except queue.Empty:
                pass


class MissionManager:
    """Coordinates telemetry, non-blocking vision, start button, navigation, and safety."""

    def __init__(
        self,
        settings: AppSettings,
        telemetry: TelemetryStore,
        movement: MovementController,
        boundary: BoundaryManager | None,
        search_planner: SearchPlanner | None,
        camera: DownwardCamera,
        box_detector: BoxDetector,
        box_tracker: BoxConfirmationTracker,
        qr_scanner: QRScanner,
        qr_rule: QrRuleConfig,
        start_button: StartButtonListener,
        result_logger: ResultLogger,
        failsafe_check: Callable[[TelemetrySnapshot, MissionState], FailsafeDecision | str | None] | FailsafeWatchdog | None = None,
    ) -> None:
        self._settings = settings
        self._telemetry = telemetry
        self._movement = movement
        self._boundary = boundary
        self._planner = search_planner
        self._camera = camera
        self._box_detector = box_detector
        self._box_tracker = box_tracker
        self._qr_scanner = qr_scanner
        self._qr_rule = qr_rule
        self._start_button = start_button
        self._result_logger = result_logger
        self._failsafe_check = failsafe_check

        self._state = MissionState.BOOT
        self._transitions: list[MissionTransition] = []

        self._vision_queue: queue.Queue[VisionDetectionEvent] = queue.Queue(maxsize=2)
        self._qr_queue: queue.Queue[QrScanCompletedEvent] = queue.Queue(maxsize=2)

        self._stop_event = threading.Event()
        self._vision_thread: threading.Thread | None = None
        self._qr_thread: threading.Thread | None = None

        self._home_pos: LocalPointNE | None = None
        self._search_start_mono: float | None = None
        self._box_detected_mono: float | None = None
        self._last_box_seen_mono: float = 0.0
        self._last_ground_offset: GroundOffsetEstimate | None = None
        self._last_box_bbox: tuple[int, int, int, int] | None = None

        self._qr_scan_in_progress = False
        self._qr_attempts = 0
        self._pending_qr_event: QrScanCompletedEvent | None = None
        self._saved_result: SavedMissionResult | None = None
        self._land_requested = False
        self._status_reason = "Booting"

    @property
    def state(self) -> MissionState:
        """Current mission state."""
        return self._state

    @property
    def transitions(self) -> tuple[MissionTransition, ...]:
        """Ordered audit log of all state transitions."""
        return tuple(self._transitions)

    @property
    def saved_result(self) -> SavedMissionResult | None:
        """Saved competition QR result once RESULT_VALIDATION succeeds."""
        return self._saved_result

    @property
    def status_reason(self) -> str:
        """Human-readable reason for the latest state or action."""
        return self._status_reason

    def _transition(self, target: MissionState, reason: str) -> None:
        if self._state == target:
            return
        if not is_transition_allowed(self._state, target):
            raise RuntimeError(f"Illegal mission transition {self._state.value} -> {target.value} ({reason})")
        rec = MissionTransition(
            from_state=self._state,
            to_state=target,
            reason=reason,
            timestamp_mono=time.monotonic(),
        )
        self._transitions.append(rec)
        LOGGER.info("MISSION STATE: %s -> %s (%s)", self._state.value, target.value, reason)
        self._state = target
        self._status_reason = reason

    def start_background_workers(self) -> None:
        """Start button listener, camera capture stream, and non-blocking vision worker."""
        self._stop_event.clear()
        self._start_button.start()
        if not self._camera.is_open:
            self._camera.open()
        if not self._camera.is_streaming:
            self._camera.start_stream()

        if self._vision_thread is None or not self._vision_thread.is_alive():
            self._vision_thread = threading.Thread(
                target=self._vision_worker_loop,
                name="mission-vision",
                daemon=True,
            )
            self._vision_thread.start()

        if self._state == MissionState.BOOT:
            self._transition(MissionState.SELF_CHECK, "Background workers started; running self-check.")

    def stop(self) -> None:
        """Shut down background vision/QR threads, camera, and start button cleanly."""
        self._stop_event.set()
        for t in (self._vision_thread, self._qr_thread):
            if t is not None and t.is_alive():
                t.join(timeout=2.0)
        self._vision_thread = None
        self._qr_thread = None
        self._camera.close()
        self._start_button.close()

    def run(self, max_steps: int | None = None) -> MissionState:
        """Run the 10 Hz mission control loop until stop() or terminal state/max_steps."""
        self.start_background_workers()
        period_s = 1.0 / self._settings.mission.control_loop_hz
        steps = 0
        try:
            while not self._stop_event.is_set():
                t0 = time.monotonic()
                self.step()
                steps += 1
                if max_steps is not None and steps >= max_steps:
                    break
                if self._state == MissionState.EMERGENCY:
                    break
                if self._state in {MissionState.RETURN_OR_LAND, MissionState.FAILSAFE} and self._land_requested:
                    break
                elapsed = time.monotonic() - t0
                time.sleep(max(0.0, period_s - elapsed))
        finally:
            self.stop()
        return self._state

    def step(self) -> MissionState:
        """Execute one non-blocking mission control tick."""
        now_mono = time.monotonic()
        snap = self._telemetry.get_snapshot()

        if self._state == MissionState.BOOT:
            self._transition(MissionState.SELF_CHECK, "Entering SELF_CHECK.")
            return self._state

        if self._check_guided_emergency(snap):
            return self._state

        if self._failsafe_check is not None and self._state not in {
            MissionState.BOOT,
            MissionState.SELF_CHECK,
            MissionState.FAILSAFE,
            MissionState.EMERGENCY,
        }:
            fs_res = (
                self._failsafe_check.evaluate(snap, self._state, now_mono)
                if isinstance(self._failsafe_check, FailsafeWatchdog)
                else self._failsafe_check(snap, self._state)
            )
            if isinstance(fs_res, FailsafeDecision):
                if fs_res.triggered:
                    if fs_res.action == FailsafeAction.EMERGENCY_STOP:
                        self._transition(MissionState.EMERGENCY, fs_res.detail)
                    else:
                        self._enter_failsafe(fs_res.detail)
                    return self._state
            elif isinstance(fs_res, str) and fs_res:
                self._enter_failsafe(fs_res)
                return self._state

        handlers: dict[MissionState, Callable[[TelemetrySnapshot, float], None]] = {
            MissionState.SELF_CHECK: self._step_self_check,
            MissionState.READY: self._step_ready,
            MissionState.ARMED: self._step_armed,
            MissionState.AWAIT_START: self._step_await_start,
            MissionState.SEARCHING: self._step_searching,
            MissionState.BOX_DETECTED: self._step_box_detected,
            MissionState.TARGET_ALIGNMENT: self._step_target_alignment,
            MissionState.QR_SCANNING: self._step_qr_scanning,
            MissionState.RESULT_VALIDATION: self._step_result_validation,
            MissionState.MISSION_COMPLETE: self._step_mission_complete,
            MissionState.RETURN_OR_LAND: self._step_return_or_land,
            MissionState.FAILSAFE: self._step_failsafe,
            MissionState.EMERGENCY: lambda _s, _t: None,
        }
        handlers[self._state](snap, now_mono)
        return self._state

    def _check_guided_emergency(self, snap: TelemetrySnapshot) -> bool:
        if self._state not in ACTIVE_GUIDED_STATES:
            return False
        if self._movement.emergency_latched:
            self._transition(MissionState.EMERGENCY, "MovementController latched EMERGENCY stop.")
            return True

        hb = snap.heartbeat
        if hb is None or snap.heartbeat_age_s is None or snap.heartbeat_age_s > self._settings.mavlink.heartbeat_timeout_s:
            self._enter_failsafe("Lost Pixhawk heartbeat during active flight.")
            return True

        if hb.mode != self._settings.safety.guided_mode_name:
            self._transition(
                MissionState.EMERGENCY,
                f"Pilot/Pixhawk switched mode to {hb.mode} (left {self._settings.safety.guided_mode_name}).",
            )
            return True
        return False

    def _enter_failsafe(self, reason: str) -> None:
        if self._state in {MissionState.FAILSAFE, MissionState.EMERGENCY}:
            return
        LOGGER.error("MISSION FAILSAFE triggered: %s", reason)
        self._transition(MissionState.FAILSAFE, reason)
        self._movement.hold_position()

    def _step_self_check(self, snap: TelemetrySnapshot, _now_mono: float) -> None:
        # Fatal missing competition configs must fail loudly without waiting
        if self._boundary is None or self._planner is None:
            self._enter_failsafe("SELF_CHECK failed: boundary or search planner not configured (check TODOs).")
            return
        if self._qr_rule.regex is None or not self._qr_rule.regex.strip():
            self._enter_failsafe("SELF_CHECK failed: config/qr_rule.json regex is unset (TODO).")
            return
        if not self._camera.is_open:
            self._status_reason = "Waiting for camera to open."
            return

        hb = snap.heartbeat
        if hb is None or snap.heartbeat_age_s is None or snap.heartbeat_age_s > self._settings.mavlink.heartbeat_timeout_s:
            self._status_reason = "Waiting for fresh Pixhawk heartbeat."
            return

        gps = snap.gps
        if gps is None or gps.fix_type < self._settings.safety.min_gps_fix_type:
            self._status_reason = f"Waiting for GPS fix >= {self._settings.safety.min_gps_fix_type}."
            return
        if gps.satellites_visible is None or gps.satellites_visible < self._settings.safety.min_satellites:
            self._status_reason = f"Waiting for >= {self._settings.safety.min_satellites} GPS satellites."
            return
        if gps.hdop is None or gps.hdop > self._settings.safety.max_hdop:
            self._status_reason = f"Waiting for GPS HDOP <= {self._settings.safety.max_hdop:.1f}."
            return

        pos = snap.position
        if pos is None or pos.north_m is None or pos.east_m is None or snap.attitude is None:
            self._status_reason = "Waiting for LOCAL_POSITION_NED and ATTITUDE."
            return

        if snap.ekf is not None and not (snap.ekf.attitude_ok and snap.ekf.pos_horiz_abs_ok):
            self._status_reason = "Waiting for EKF attitude and absolute horizontal position."
            return

        bat = snap.battery
        if self._settings.safety.min_battery_voltage_v is not None and bat and bat.voltage_v is not None:
            if bat.voltage_v > 0 and bat.voltage_v <= self._settings.safety.min_battery_voltage_v:
                self._enter_failsafe(f"Battery voltage {bat.voltage_v:.2f}V too low in SELF_CHECK.")
                return

        self._transition(MissionState.READY, "All pre-arm self-checks passed.")

    def _step_ready(self, snap: TelemetrySnapshot, _now_mono: float) -> None:
        while self._start_button.pop_event() is not None:
            LOGGER.warning("Ignoring start button press in READY state (pilot must arm & take off first).")
        if snap.heartbeat is not None and snap.heartbeat.armed:
            self._transition(MissionState.ARMED, "Pilot armed aircraft via RC.")

    def _step_armed(self, snap: TelemetrySnapshot, _now_mono: float) -> None:
        while self._start_button.pop_event() is not None:
            LOGGER.warning("Ignoring start button press in ARMED state until GUIDED hover above min altitude.")

        hb = snap.heartbeat
        if hb is None or not hb.armed:
            self._transition(MissionState.READY, "Aircraft disarmed before mission start.")
            return

        alt_m = self._current_alt_m(snap)
        min_alt = self._settings.safety.min_altitude_m or 0.0
        if hb.mode == self._settings.safety.guided_mode_name and alt_m is not None and alt_m >= min_alt:
            self._transition(
                MissionState.AWAIT_START,
                f"Airborne in GUIDED at {alt_m:.2f}m; waiting for GPIO17 1s start button.",
            )

    def _step_await_start(self, snap: TelemetrySnapshot, now_mono: float) -> None:
        hb = snap.heartbeat
        if hb is None or not hb.armed:
            self._transition(MissionState.READY, "Aircraft disarmed while awaiting start.")
            return

        if hb.mode == self._settings.safety.guided_mode_name:
            self._movement.hold_position()

        btn_event = self._start_button.pop_event()
        if btn_event is None:
            return

        alt_m = self._current_alt_m(snap)
        min_alt = self._settings.safety.min_altitude_m or 0.0
        pos = snap.position
        if (
            hb.mode != self._settings.safety.guided_mode_name
            or alt_m is None
            or alt_m < min_alt
            or pos is None
            or pos.north_m is None
            or pos.east_m is None
        ):
            LOGGER.warning(
                "Rejected start button event: requires GUIDED mode, altitude >= %.1fm, and valid local position.",
                min_alt,
            )
            return

        self._home_pos = LocalPointNE(pos.north_m, pos.east_m)
        self._search_start_mono = now_mono
        self._box_tracker.reset()
        _latest_from_queue(self._vision_queue)
        self._transition(MissionState.SEARCHING, "Start button accepted; beginning autonomous search.")

    def _step_searching(self, snap: TelemetrySnapshot, now_mono: float) -> None:
        assert self._planner is not None
        pos = snap.position
        alt_m = self._current_alt_m(snap)
        yaw_rad = snap.attitude.yaw_rad if snap.attitude is not None else 0.0
        if pos is None or pos.north_m is None or pos.east_m is None or alt_m is None:
            self._movement.hold_position()
            return

        cur_pt = LocalPointNE(pos.north_m, pos.east_m)
        self._planner.update_position(cur_pt, altitude_m=alt_m, yaw_rad=yaw_rad, timestamp_mono=now_mono)

        vision_evt: VisionDetectionEvent | None = _latest_from_queue(self._vision_queue)
        if vision_evt is not None and vision_evt.box_state.confirmed:
            self._box_detected_mono = now_mono
            self._last_box_seen_mono = vision_evt.timestamp_mono
            self._last_ground_offset = vision_evt.ground_offset
            cand = vision_evt.box_state.candidate
            self._last_box_bbox = (cand.a3_sheet_bbox or cand.bbox) if cand else None
            self._movement.hold_position()
            self._transition(MissionState.BOX_DETECTED, "Confirmed box detection (multi-frame cluster).")
            return

        elapsed_s = now_mono - (self._search_start_mono or now_mono)
        bat = snap.battery
        status = self._planner.evaluate_status(
            current_pos=cur_pt,
            elapsed_search_s=elapsed_s,
            battery_voltage_v=bat.voltage_v if bat else None,
            battery_remaining_pct=bat.remaining_pct if bat else None,
            target_found=False,
            home_pos=self._home_pos,
        )

        if status.outcome in {SearchOutcome.BUDGET_BATTERY_LOW, SearchOutcome.BUDGET_TIME_EXHAUSTED}:
            self._enter_failsafe(status.reason)
            return
        if status.outcome == SearchOutcome.COMPLETE_COVERAGE_REACHED or status.next_waypoint is None:
            self._transition(MissionState.RETURN_OR_LAND, status.reason)
            return

        wp = status.next_waypoint
        self._movement.fly_toward_ne(
            target_north_m=wp.north_m,
            target_east_m=wp.east_m,
            target_alt_m=wp.altitude_m,
            cruise_speed_mps=self._settings.navigation.search_speed_mps,
        )

    def _step_box_detected(self, _snap: TelemetrySnapshot, now_mono: float) -> None:
        self._movement.hold_position()
        vision_evt: VisionDetectionEvent | None = _latest_from_queue(self._vision_queue)
        if vision_evt is not None and vision_evt.box_state.seen_in_current_frame:
            self._last_box_seen_mono = vision_evt.timestamp_mono
            self._last_ground_offset = vision_evt.ground_offset
            cand = vision_evt.box_state.candidate
            self._last_box_bbox = (cand.a3_sheet_bbox or cand.bbox) if cand else self._last_box_bbox

        if (now_mono - self._last_box_seen_mono) > self._settings.mission.box_lost_timeout_s:
            self._box_tracker.reset()
            self._transition(MissionState.SEARCHING, "Lost box during settle; resuming search.")
            return

        if (now_mono - (self._box_detected_mono or now_mono)) >= self._settings.mission.box_settle_s:
            self._transition(MissionState.TARGET_ALIGNMENT, "Settled after detection; aligning over box.")

    def _step_target_alignment(self, snap: TelemetrySnapshot, now_mono: float) -> None:
        vision_evt: VisionDetectionEvent | None = _latest_from_queue(self._vision_queue)
        if vision_evt is not None and vision_evt.box_state.seen_in_current_frame:
            self._last_box_seen_mono = vision_evt.timestamp_mono
            self._last_ground_offset = vision_evt.ground_offset
            cand = vision_evt.box_state.candidate
            self._last_box_bbox = (cand.a3_sheet_bbox or cand.bbox) if cand else self._last_box_bbox

        if (now_mono - self._last_box_seen_mono) > self._settings.mission.box_lost_timeout_s:
            self._box_tracker.reset()
            self._movement.hold_position()
            self._transition(MissionState.SEARCHING, "Box lost during alignment; resuming search.")
            return

        offset = self._last_ground_offset
        if offset is None:
            self._movement.hold_position()
            return

        alt_m = self._current_alt_m(snap)
        target_alt = self._settings.mission.qr_scan_altitude_m
        vz_down = 0.0
        alt_aligned = True
        if target_alt is not None and alt_m is not None:
            alt_err = target_alt - alt_m
            alt_aligned = abs(alt_err) <= self._settings.mission.align_tolerance_m
            vz_down = -self._settings.control.alt_kp * alt_err

        if offset.horizontal_distance_m <= self._settings.mission.align_tolerance_m and alt_aligned:
            self._movement.hold_position()
            self._qr_scan_in_progress = False
            self._pending_qr_event = None
            _latest_from_queue(self._qr_queue)
            self._transition(
                MissionState.QR_SCANNING,
                f"Aligned within {offset.horizontal_distance_m:.2f}m; starting non-blocking QR scan.",
            )
            return

        max_align = self._settings.mission.align_max_speed_mps
        kp = self._settings.mission.align_kp
        vx = kp * offset.forward_m
        vy = kp * offset.right_m
        norm = math.hypot(vx, vy)
        if norm > max_align and norm > 1e-9:
            scale = max_align / norm
            vx *= scale
            vy *= scale

        self._movement.command_velocity(vx_fwd_mps=vx, vy_right_mps=vy, vz_down_mps=vz_down)

    def _step_qr_scanning(self, _snap: TelemetrySnapshot, _now_mono: float) -> None:
        # Keep sending 10 Hz zero-velocity hold while async QR worker executes.
        self._movement.hold_position()

        if not self._qr_scan_in_progress:
            self._qr_scan_in_progress = True
            self._qr_thread = threading.Thread(
                target=self._qr_scan_worker,
                args=(self._last_box_bbox,),
                name="mission-qr-scan",
                daemon=True,
            )
            self._qr_thread.start()
            return

        qr_evt: QrScanCompletedEvent | None = _latest_from_queue(self._qr_queue)
        if qr_evt is None:
            return

        self._qr_scan_in_progress = False
        if qr_evt.decode_result is not None:
            self._pending_qr_event = qr_evt
            self._transition(
                MissionState.RESULT_VALIDATION,
                f"QR decoded ({qr_evt.decode_result.payload!r}); validating payload.",
            )
            return

        self._qr_attempts += 1
        if self._qr_attempts >= self._settings.mission.qr_max_scan_attempts:
            self._qr_attempts = 0
            self._box_tracker.reset()
            self._transition(MissionState.SEARCHING, "QR scan attempts exhausted on target; resuming search.")
        else:
            self._transition(MissionState.TARGET_ALIGNMENT, "QR scan missed; re-aligning over box.")

    def _step_result_validation(self, snap: TelemetrySnapshot, _now_mono: float) -> None:
        self._movement.hold_position()
        evt = self._pending_qr_event
        if evt is None or evt.decode_result is None:
            self._transition(MissionState.SEARCHING, "No QR decode event present; resuming search.")
            return

        try:
            parsed = extract_two_digit_code(evt.decode_result.payload, self._qr_rule)
        except NotImplementedError as exc:
            self._enter_failsafe(f"QR rule not implemented: {exc}")
            return
        except QRPayloadParseError as exc:
            LOGGER.warning("Decoded QR failed validation (%s); resuming search.", exc)
            self._box_tracker.reset()
            self._transition(MissionState.SEARCHING, f"QR payload rejected: {exc}")
            return

        offset_tuple = (
            (self._last_ground_offset.forward_m, self._last_ground_offset.right_m)
            if self._last_ground_offset is not None
            else None
        )
        self._saved_result = self._result_logger.save_result(
            raw_payload=parsed.raw_payload,
            two_digit_code=parsed.two_digit_code,
            telemetry_snapshot=snap,
            image=evt.image,
            decoder=evt.decode_result.decoder,
            variant=evt.decode_result.variant,
            votes=evt.votes,
            total_frames=evt.total_frames,
            target_offset_m=offset_tuple,
        )
        self._transition(
            MissionState.MISSION_COMPLETE,
            f"Validated and saved 2-digit code '{parsed.two_digit_code}' (result #{self._saved_result.result_id:04d}).",
        )

    def _step_mission_complete(self, _snap: TelemetrySnapshot, _now_mono: float) -> None:
        self._movement.hold_position()
        self._transition(MissionState.RETURN_OR_LAND, "Mission complete; proceeding to safe return/land.")

    def _step_return_or_land(self, snap: TelemetrySnapshot, _now_mono: float) -> None:
        if self._land_requested:
            return

        pos = snap.position
        alt_m = self._current_alt_m(snap)
        if (
            self._settings.mission.return_home_before_land
            and self._home_pos is not None
            and pos is not None
            and pos.north_m is not None
            and pos.east_m is not None
            and alt_m is not None
        ):
            cur = LocalPointNE(pos.north_m, pos.east_m)
            if distance_ne_m(cur, self._home_pos) > self._settings.navigation.waypoint_acceptance_radius_m:
                target_alt = self._settings.navigation.search_altitude_m or alt_m
                self._movement.fly_toward_ne(
                    target_north_m=self._home_pos.north_m,
                    target_east_m=self._home_pos.east_m,
                    target_alt_m=target_alt,
                    cruise_speed_mps=self._settings.navigation.search_speed_mps,
                )
                return

        self._movement.hold_position()
        self._land_requested = self._movement.request_land()

    def _step_failsafe(self, _snap: TelemetrySnapshot, _now_mono: float) -> None:
        self._movement.hold_position()
        if not self._land_requested:
            self._land_requested = self._movement.request_land()

    def _current_alt_m(self, snap: TelemetrySnapshot) -> float | None:
        pos = snap.position
        if pos is None:
            return None
        if pos.relative_alt_m is not None:
            return pos.relative_alt_m
        if pos.down_m is not None:
            return -pos.down_m
        return None

    def _vision_worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                if self._state == MissionState.QR_SCANNING:
                    self._stop_event.wait(0.05)
                    continue

                frame = self._camera.get_latest_frame(timeout_s=0.1)
                if frame is None:
                    continue

                cands = self._box_detector.detect(frame.image)
                box_state = self._box_tracker.update(cands)
                snap = self._telemetry.get_snapshot()
                alt_m = self._current_alt_m(snap)
                offset: GroundOffsetEstimate | None = None
                if box_state.candidate is not None and alt_m is not None and alt_m > 0.0:
                    att = snap.attitude
                    offset = estimate_ground_offset_m(
                        pixel_x=box_state.candidate.center_px[0],
                        pixel_y=box_state.candidate.center_px[1],
                        altitude_m=alt_m,
                        camera_cfg=self._settings.camera,
                        image_width_px=frame.width,
                        image_height_px=frame.height,
                        roll_rad=att.roll_rad if att else 0.0,
                        pitch_rad=att.pitch_rad if att else 0.0,
                        yaw_rad=att.yaw_rad if att else None,
                        camera_yaw_offset_deg=self._settings.vision.camera_yaw_offset_deg,
                    )
                evt = VisionDetectionEvent(
                    timestamp_mono=frame.timestamp_mono,
                    box_state=box_state,
                    ground_offset=offset,
                    frame_width=frame.width,
                    frame_height=frame.height,
                )
                _push_drop_oldest(self._vision_queue, evt)
            except Exception:
                LOGGER.exception("Error in non-blocking mission vision worker.")
                self._stop_event.wait(0.1)

    def _qr_scan_worker(self, box_bbox_lores: tuple[int, int, int, int] | None) -> None:
        """Capture burst of stills with ROI cropping + burst voting without blocking 10 Hz control."""
        try:
            max_frames = self._settings.vision.qr_burst_frames
            min_votes = self._settings.vision.qr_burst_min_votes
            voter = QRBurstVoter(window_size=max_frames, min_votes=min_votes)
            last_image: Any = None
            vote_outcome = None

            for _ in range(max_frames):
                if self._stop_event.is_set() or self._state != MissionState.QR_SCANNING:
                    return
                still = self._camera.capture_full_res_still()
                last_image = still.image
                res = None
                if box_bbox_lores is not None:
                    sx = float(still.width) / float(self._settings.camera.low_res_width)
                    sy = float(still.height) / float(self._settings.camera.low_res_height)
                    x, y, w, h = box_bbox_lores
                    still_roi = (int(x * sx), int(y * sy), max(1, int(w * sx)), max(1, int(h * sy)))
                    res = self._qr_scanner.scan_roi(still.image, still_roi)

                if res is None:
                    res = self._qr_scanner.scan_frame(still.image)

                vote_outcome = voter.add(res)
                if vote_outcome.consensus_reached:
                    break

            winning = vote_outcome.winning_result if vote_outcome and vote_outcome.consensus_reached else None
            _push_drop_oldest(
                self._qr_queue,
                QrScanCompletedEvent(
                    timestamp_mono=time.monotonic(),
                    decode_result=winning,
                    image=last_image,
                    votes=vote_outcome.votes if vote_outcome else 0,
                    total_frames=vote_outcome.total_frames if vote_outcome else 0,
                ),
            )
        except Exception as exc:
            LOGGER.exception("Error in async QR scan worker: %s", exc)
            _push_drop_oldest(
                self._qr_queue,
                QrScanCompletedEvent(
                    timestamp_mono=time.monotonic(),
                    decode_result=None,
                    image=None,
                    error=str(exc),
                ),
            )
