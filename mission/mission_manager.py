"""Non-blocking search, two-orbit inspection, QR evidence and Pixhawk handoff.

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

import dataclasses
import hashlib
import json
import logging
import math
import os
import queue
import re
import shutil
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Mapping

from core.config_loader import (
    VALID_SEARCH_ALGORITHMS,
    AppSettings,
    ConfigError,
    find_pending_competition_configs,
)
from core.runtime_lock import acquire_mission_lock, release_mission_lock
from flight.failsafe import FailsafeAction, FailsafeDecision, FailsafeWatchdog
from flight.movement_controller import MovementController, validate_movement_safety_limits
from flight.pixhawk_connection import WEB_TAKEOFF_M
from flight.telemetry import MAV_LANDED_STATE_IN_AIR, MAV_LANDED_STATE_ON_GROUND, TelemetrySnapshot, TelemetryStore
from mission.web_launch import LAUNCH_COMMANDS, WebLaunch
from mission.mission_states import (
    ACTIVE_GUIDED_STATES,
    INSPECTION_STAGES,
    MissionState,
    MissionTransition,
    QrScanCompletedEvent,
    RemoteCommandEvent,
    VisionDetectionEvent,
    is_transition_allowed,
)
from mission.object_registry import (
    EvidenceArchive,
    MultiObjectRegistry,
    RevisitPlanner,
)
from mission.qr_payload_parser import (
    QRPayloadParseError,
    QrRuleConfig,
    extract_two_digit_code,
)
from mission import inspection, qr_trial
from mission.qr_evidence import Burst, MAX_BURST_S, TraceWriter
from vision.qr_geometry import Stream, short_edge
from mission.result_logger import ResultLogger, SavedMissionResult, atomic_write_bytes
from mission.start_button import StartButtonListener
from mission.status_indicator import StatusIndicator
from navigation.boundary_manager import BoundaryDefinition, BoundaryError, BoundaryManager
from navigation.coverage_map import CameraFootprint
from navigation.geo import (
    GeoOrigin,
    LocalPointNE,
    distance_ne_m,
    estimate_ekf_origin,
    gps_to_local_ne,
)
from navigation.grid_geofence import grid_cells_to_boundary_definition
from navigation.search_planner import SearchOutcome, SearchPlanStatus, SearchPlanner, validate_navigation_ready
from vision.box_detection import (
    BoxConfirmationTracker,
    BoxDetectionError,
    BoxDetector,
    CameraCalibration,
    ConfirmedBoxResult,
    GroundOffsetEstimate,
    estimate_ground_offset_m,
    load_camera_calibration,
)
from vision.box_verifier import BoxVerifier
from vision.camera import CapturedFrame, DownwardCamera
from vision.fast_camera import FastCamera, crop_main_y
from vision.frame_quality import FrameQualityAssessor, FrameQualityReport
from vision.qr_scanner import (
    cv2,
    trace_decode,
    QRDecodeResult,
    QRScanner,
    QrAttemptRecord,
    compute_blur_score,
    compute_effective_ppm,
    estimate_slant_range_m,
)
from vision.qr_burst_pipeline import (
    BackgroundQrBatchWorker,
    BurstCaptureWriter,
    CircularQrPhotoBuffer,
    QR_BUFFER_CAPACITY,
)
from vision.recorder import RecordedFrameData, RunRecorder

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


def build_qr_step_down_schedule(
    configured_steps: tuple[float, ...] | list[float],
    current_alt_m: float | None,
    min_alt_m: float | None,
    max_alt_m: float | None,
    qr_scan_alt_m: float | None = None,
) -> list[float]:
    """Build strictly descending clamped QR step-down altitudes (never above current/max or below min)."""
    lo = 0.5 if min_alt_m is None else max(0.5, float(min_alt_m))
    hi = 50.0 if max_alt_m is None else max(lo, float(max_alt_m))

    clamped = sorted({round(float(a), 2) for a in configured_steps if lo - 1e-6 <= float(a) <= hi + 1e-6}, reverse=True)
    if qr_scan_alt_m is not None and (lo - 1e-6 <= float(qr_scan_alt_m) <= hi + 1e-6):
        q_alt = round(float(qr_scan_alt_m), 2)
        if q_alt not in clamped:
            clamped.append(q_alt)
            clamped = sorted(set(clamped), reverse=True)

    if current_alt_m is not None and current_alt_m > 0.0:
        cap = float(current_alt_m) + 0.5
        below_or_near = [a for a in clamped if a <= cap]
        if below_or_near:
            clamped = below_or_near
        elif clamped:
            clamped = [clamped[-1]]

    if not clamped:
        fallback = qr_scan_alt_m if qr_scan_alt_m is not None else (current_alt_m if current_alt_m is not None else lo)
        clamped = [round(max(lo, min(hi, float(fallback))), 2)]
    return clamped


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
        status_indicator: StatusIndicator | None = None,
        recorder: RunRecorder | None = None,
        lock_path: Path | None = None,
        camera_calibration: CameraCalibration | None = None,
        allow_pending_boundary: bool = False,
        allow_pending_setup: bool = False,
        preview_callback: Callable[[RecordedFrameData], None] | None = None,
        on_heartbeat_ready: Callable[[TelemetrySnapshot], None] | None = None,
        web_launch_code: str | None = None,
    ) -> None:
        self._settings = settings
        self._trial = settings.mission.qr_trial
        self._inspect = settings.inspection
        self._drone_qr = None
        self._qr_vision = {}
        self._orbit: inspection.Orbit | None = None
        self._initial_center = None
        self._observations: dict[tuple[int, int], LocalPointNE] = {}
        self._scatter = None
        self._inliers = 0
        self._entry_leg = False
        self._views: list[inspection.View] = []
        self._view: inspection.View | None = None
        self._actual_view: inspection.View | None = None
        self._attempt_started = self._unframed_since = None
        self._start_home = None
        self._rtl_sent = None
        self._rtl_confirmed = False
        self._rtl_status = "Idle"
        self._rtl_landed = False
        self._rtl_events: deque[dict[str, Any]] = deque(maxlen=25)
        self._strong_box_confirmed = False
        self._early_box_locked = False
        self._hover_since: float | None = None
        self._aligned_since: float | None = None
        self._stationary_since: float | None = None
        self._trial_lock: LocalPointNE | None = None
        self._trial_visible = False
        self._vision_after = 0.0
        self._last_detection_mono = 0.0
        self._last_navigation_log = -math.inf
        self._last_processed_frame_mono: float | None = None
        self._pose_missing_since: float | None = None
        self._sweep_progress_rad = 0.0
        self._sweep_last_yaw: float | None = None
        self._trial_scan_started: float | None = None
        self._camera_calibration = (
            camera_calibration
            if camera_calibration is not None
            else load_camera_calibration(settings.project.camera_calib_config)
        )
        self._calibration_id = (hashlib.sha256(repr(self._camera_calibration).encode()).hexdigest()[:16]
                                if self._camera_calibration is not None else None)
        self._frame_quality_assessor = FrameQualityAssessor(
            settings.camera, settings.vision, calibration=self._camera_calibration
        )
        self._last_frame_quality: FrameQualityReport | None = None
        self._dropped_vision_frames: int = 0
        self._telemetry = telemetry
        self._movement = movement
        self._boundary = boundary
        self._planner = search_planner
        if search_planner is not None:
            search_planner.configure_camera(
                settings.vision, parallel_only=self._parallel_search, calibration=self._camera_calibration
            )
        self._camera = camera
        self._box_detector = box_detector
        self._box_tracker = box_tracker
        self._qr_scanner = qr_scanner
        self._qr_ring_buffer = CircularQrPhotoBuffer(
            settings.mission.results_dir / "qr_ring_buffer",
            capacity=QR_BUFFER_CAPACITY,
        )
        self._evidence_archive = EvidenceArchive(settings.mission.results_dir / "evidence_archive")
        self._object_registry = MultiObjectRegistry(
            settings.mission.results_dir / "object_registry.json",
            evidence_archive=self._evidence_archive,
        )
        self._revisit_planner = RevisitPlanner()
        self._qr_batch_worker: Any | None = (
            BackgroundQrBatchWorker(
                scanner=qr_scanner,
                writer=BurstCaptureWriter(settings.mission.results_dir / "qr_capture_sessions"),
            )
            if isinstance(qr_scanner, QRScanner)
            else None
        )
        self._qr_rule = qr_rule
        self._start_button = start_button
        self._result_logger = result_logger
        self._failsafe_check = failsafe_check
        self._status_indicator = status_indicator
        self._recorder = recorder
        self._lock_path = lock_path if lock_path is not None else (settings.logging.log_dir / "mission_active.lock")
        self._allow_pending_setup = bool(allow_pending_setup)
        self._allow_pending_boundary = bool(allow_pending_boundary or allow_pending_setup)
        self._preview_callback = preview_callback
        self._on_heartbeat_ready = on_heartbeat_ready
        self._heartbeat_ready_fired = False

        self._state = MissionState.BOOT
        self._transitions: list[MissionTransition] = []

        self._vision_queue: queue.Queue[VisionDetectionEvent] = queue.Queue(maxsize=2)
        self._qr_queue: queue.Queue[QrScanCompletedEvent] = queue.Queue(maxsize=2)
        self._start_lock = threading.Lock()
        self._pending_start: float | None = None
        self._start_result = ""
        self._last_start_blocker = ""
        self._first_start_blocker = None
        self._remote_cmd_queue: queue.Queue[RemoteCommandEvent] = queue.Queue(maxsize=16)
        self._launch = WebLaunch(None if self._inspect else web_launch_code, telemetry, movement, self._launch_blocker)

        self._stop_event = threading.Event()
        self._nav_lock = threading.Lock()
        self._frame_pump_thread: threading.Thread | None = None
        self._vision_thread: threading.Thread | None = None
        self._qr_preview_thread: threading.Thread | None = None
        self._qr_thread: threading.Thread | None = None

        self._frame_slot_lock = threading.Lock()
        self._yolo_pending_frame: Any = None
        self._yolo_frame_event = threading.Event()
        self._preview_diagnostics = {}
        self._qr_preview_pending_frame: Any = None
        self._qr_preview_event = threading.Event()
        self._camera_fps: float = 0.0
        self._yolo_fps: float = 0.0
        self._cached_cov_snap: Any = None
        self._cached_cov_mono: float = 0.0

        self._home_pos: LocalPointNE | None = None
        self._search_start_mono: float | None = None
        self._search_end_mono: float | None = None
        self._timer_expired = False
        self._box_detected_mono: float | None = None
        self._last_box_seen_mono: float = 0.0
        self._last_ground_offset: GroundOffsetEstimate | None = None
        self._last_box_bbox: tuple[int, int, int, int] | None = None
        self._last_box_state: Any = None
        self._last_plan_status: SearchPlanStatus | None = None
        self._target_box_ne: LocalPointNE | None = None
        self._target_approach_ne: LocalPointNE | None = None
        self._target_approach_yaw_rad: float | None = None
        self._target_lock_mono: float | None = None
        self._box_coord_locked: bool = False
        self._boundary_ekf_aligned = boundary is not None and not self._allow_pending_boundary

        self._last_track_pos: LocalPointNE | None = None
        self._total_distance_flown_m: float = 0.0
        self._max_distance_from_home_m: float = 0.0
        self._flight_trail: deque[tuple[float, float]] = deque(maxlen=400)

        self._qr_scan_in_progress = False
        self._qr_attempts = 0
        self._mission_bursts = self._preview_scans = self._stale_frames = 0
        self._qr_reason = None
        self._trace_writer = None
        self._scan_epoch = 0
        self._stop_source = None
        self._level_retries = 0
        self._qr_step_altitudes: list[float] = []
        self._qr_step_index: int = 0
        self._qr_alt_heading_tried: bool = False
        self._step_move_start_mono: float | None = None
        self._qr_attempt_log: deque[dict[str, Any]] = deque(maxlen=60)
        self._pending_qr_event: QrScanCompletedEvent | None = None
        self._saved_result: SavedMissionResult | None = None
        self._result_thread: threading.Thread | None = None
        self._result_save_failed = False
        self._decoded_qr_text: str | None = None
        self._decoded_two_digit: str | None = None
        self._live_preview_qr: QRDecodeResult | None = None
        self._live_preview_qr_image: Any = None
        self._live_preview_qr_mono: float = 0.0
        self._live_preview_qr_code: str | None = None
        self._live_preview_qr_note: str | None = None
        self._last_qr_preview_scan_mono: float = 0.0
        self._box_verifier = BoxVerifier(settings.vision, settings.camera, calibration=self._camera_calibration)
        self._tentative_hit_until_mono: float = 0.0
        self._grid_hint: LocalPointNE | None = None
        self._hint_started = -math.inf
        self._recover_search_height = False
        self._final_check_until: float | None = None
        self._last_fp_reject_reason: str | None = None
        self._land_requested = False
        self._remote_hold_active = False
        self._inspection_rejected_info: dict[str, Any] | None = None
        self._qr_capture_diag: dict[str, Any] = {
            "capture_ready": False,
            "unsatisfied_conditions": [],
            "last_worker_error": None,
        }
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
        """Evidence once the background save has finished."""
        return self._saved_result

    def wait_for_evidence(self, timeout_s: float = 2.0) -> SavedMissionResult | None:
        """Wait for storage from a test or offline consumer, outside the flight loop."""
        if self._result_thread is not None:
            self._result_thread.join(timeout=timeout_s)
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
        with self._start_lock:
            if self._pending_start is not None:
                self._pending_start = None
                if target == MissionState.SEARCHING:
                    self._start_result = reason
                else:
                    self._start_result = f"Start cancelled: {reason}"
            self._state = target
        if target == MissionState.QR_SCANNING:
            self._scan_epoch += 1
            self._pending_qr_event = None
            _latest_from_queue(self._qr_queue)
        if target == MissionState.EMERGENCY:
            self._movement.latch_emergency()
            if reason.startswith("Web GCS requested Pixhawk RTL"):
                self._stop_source = "GCS_RTL"
            elif reason.startswith("Pi requested LAND"):
                self._stop_source = "REQUESTED_LAND"
            elif reason.startswith("Left "):
                self._stop_source = "MODE_CHANGE_OR_PILOT_TAKEOVER"
            elif "heartbeat" in reason.lower():
                self._stop_source = "HEARTBEAT_LOSS"
            else:
                self._stop_source = "CONTROL_STOP"
        if target == MissionState.FAILSAFE:
            self._stop_source = "FAILSAFE"
        if target in {MissionState.FAILSAFE, MissionState.EMERGENCY}:
            self._launch.cancel()
        if target == MissionState.READY:
            self._land_requested = False
        self._status_reason = reason
        if (
            target in {MissionState.MISSION_COMPLETE, MissionState.RETURN_OR_LAND,
                       MissionState.EMERGENCY, MissionState.FAILSAFE}
            and self._search_start_mono is not None
            and self._search_end_mono is None
        ):
            self._remote_hold_active = False
            self._search_end_mono = rec.timestamp_mono
        if self._status_indicator is not None:
            self._status_indicator.set_state(target)

    def start_background_workers(self) -> None:
        """Start button listener, camera capture stream, recorder, and non-blocking vision worker."""
        self._stop_event.clear()
        acquire_mission_lock(self._lock_path)
        if self._recorder is not None:
            self._recorder.start()
        if self._status_indicator is not None:
            self._status_indicator.start()
            self._status_indicator.set_state(self._state)
        self._start_button.start()
        if not self._camera.is_open:
            self._camera.open()
        if not self._camera.is_streaming:
            self._camera.start_stream()

        if self._frame_pump_thread is None or not self._frame_pump_thread.is_alive():
            self._frame_pump_thread = threading.Thread(
                target=self._frame_pump_loop,
                name="mission-frame-pump",
                daemon=True,
            )
            self._frame_pump_thread.start()

        if self._vision_thread is None or not self._vision_thread.is_alive():
            self._vision_thread = threading.Thread(
                target=self._vision_worker_loop,
                name="mission-vision",
                daemon=True,
            )
            self._vision_thread.start()

        # Live QR preview decoding is intentionally disabled (Phase 2: burst capture only).
        # Live video is strictly for box detection, tracking, and operator preview.
        if self._qr_preview_thread is not None and not self._qr_preview_thread.is_alive():
            self._qr_preview_thread = None

        if self._qr_batch_worker is not None and hasattr(self._qr_batch_worker, "start"):
            try:
                self._qr_batch_worker.start()
            except Exception as exc:
                LOGGER.warning("BackgroundQrBatchWorker failed to start: %s", exc)

        if self._state == MissionState.BOOT:
            self._transition(MissionState.SELF_CHECK, "Background workers started; running self-check.")

    def request_stop(self) -> None:
        """Signal the main mission loop to exit cleanly (safe from SIGINT/SIGTERM)."""
        self._stop_event.set()

    def stop(self) -> None:
        """Shut down background vision/QR threads, camera, recorder, and start button cleanly."""
        self._stop_event.set()
        self._yolo_frame_event.set()
        self._qr_preview_event.set()
        if self._qr_batch_worker is not None and hasattr(self._qr_batch_worker, "stop"):
            try:
                self._qr_batch_worker.stop(timeout_s=1.5)
            except Exception:
                pass
        try:
            for t in (self._frame_pump_thread, self._vision_thread, self._qr_preview_thread,
                      self._qr_thread, self._result_thread):
                if t is not None and t.is_alive():
                    t.join(timeout=2.0)
            self._frame_pump_thread = None
            self._vision_thread = None
            self._qr_preview_thread = None
            self._qr_thread = None
            if self._trace_writer is not None:
                self._trace_writer.close()
                self._trace_writer = None
            self._camera.close()
            close_det = getattr(self._box_detector, "close", None)
            if callable(close_det):
                close_det()
            self._start_button.close()
            if self._recorder is not None:
                self._recorder.close()
            if self._status_indicator is not None:
                self._status_indicator.close()
        finally:
            release_mission_lock(self._lock_path)

    def set_preview_callback(self, callback: Callable[[RecordedFrameData], None] | None) -> None:
        """Attach or detach a non-blocking Web GCS preview sink."""
        self._preview_callback = callback

    def _launch_blocker(self, cmd: str, snap: TelemetrySnapshot) -> str | None:
        if self._trial or self._stop_event.is_set():
            return "Launch unavailable in this session."
        if cmd == "disarm":
            if self._state not in {MissionState.READY, MissionState.ARMED, MissionState.AWAIT_START}:
                return "Disarm is only available on the ground before mission start."
            return self._movement.web_launch_blocker(cmd, snap)
        if self._land_requested:
            return "Landing requested. Wait for disarm."
        required = MissionState.ARMED if cmd == "takeoff_5m" else MissionState.READY
        if self._state != required:
            return f"Waiting for {required.value}."
        reason = self._movement.web_launch_blocker(cmd, snap)
        if reason:
            return reason
        _, _, fresh, reasons = self._evaluate_telemetry_freshness(snap)
        if not fresh:
            return ", ".join(reasons)
        if not self._camera.is_open:
            return "Waiting for camera."
        return self._navigation_blocker(snap)

    def _can_land(self, snap: TelemetrySnapshot) -> bool:
        if self._state in (ACTIVE_GUIDED_STATES | {MissionState.FAILSAFE}):
            return True
        return bool(self._launch.enabled and self._state in {MissionState.ARMED, MissionState.AWAIT_START}
                    and snap.heartbeat and snap.heartbeat.armed and snap.heartbeat.mode == "GUIDED"
                    and snap.heartbeat_age_s is not None
                    and snap.heartbeat_age_s <= self._settings.mavlink.heartbeat_timeout_s)

    def enqueue_remote_command(self, command: str, detail: str | None = None, *,
                               launch_code: str = "", confirmed: bool = False,
                               status_time: float = 0.0) -> tuple[bool, str]:
        """Accept a validated ground-station command onto the non-blocking mission queue."""
        cmd = str(command).strip().lower()
        if self._state == MissionState.RTL:
            return False, "Pixhawk controls RTL. Use RC for pilot takeover."
        if cmd in LAUNCH_COMMANDS:
            return self._launch.submit(cmd, launch_code, confirmed, status_time)
        valid = {
            "start_mission",
            "hold",
            "resume",
            "return_guided",
            "rtl",
            "land_now",
            "mode_stabilize",
            "mode_alt_hold",
            "mode_loiter",
        }
        if cmd not in valid:
            return (False, f"Unknown command {command!r}. Allowed: {sorted(valid)}")

        snap = self._telemetry.get_snapshot()
        armed = bool(snap.heartbeat and snap.heartbeat.armed)
        if cmd in {"mode_stabilize", "mode_alt_hold", "mode_loiter"}:
            if self._launch.busy:
                return False, "Wait for the pending launch command."
            if armed or self._state not in {MissionState.BOOT, MissionState.SELF_CHECK, MissionState.READY}:
                return (False, f"Manual mode buttons only work while DISARMED (state={self._state.value}, armed={armed}).")
            if snap.heartbeat is None:
                return (False, "Cannot change mode: Pixhawk heartbeat not connected yet.")
        if cmd == "start_mission":
            # One outstanding request. Process safety commands before accepting a handoff.
            with self._start_lock:
                reason = self._start_blocker(snap)
                if reason:
                    LOGGER.warning("Web Start Mission blocked: %s", reason)
                    if self._state == MissionState.AWAIT_START:
                        self._start_result = f"Start Mission blocked: {reason}"
                    return False, f"Start Mission blocked: {reason}"
                if self._pending_start is not None:
                    return False, "Start already pending."
                self._pending_start = time.monotonic()
                self._start_result = ""
            return True, "Start received. Waiting for flight loop."
        if cmd in {"hold", "resume", "return_guided"} and self._state not in ACTIVE_GUIDED_STATES:
            return (False, f"Command '{cmd}' requires an active GUIDED mission state (currently {self._state.value}).")
        if cmd == "land_now" and not self._can_land(snap):
            return (False, f"Command 'land_now' is unavailable in state {self._state.value}.")
        if cmd == "rtl" and (self._state == MissionState.EMERGENCY or self._movement.emergency_latched):
            return False, "Pi guidance already stopped. Check Pixhawk mode."
        if cmd == "rtl" and not (
            armed or self._state in (ACTIVE_GUIDED_STATES | {MissionState.ARMED, MissionState.AWAIT_START, MissionState.FAILSAFE})
        ):
            return (False, f"Cannot command RTL while disarmed in state {self._state.value}.")

        try:
            self._remote_cmd_queue.put_nowait(
                RemoteCommandEvent(timestamp_mono=time.monotonic(), command=cmd, detail=detail)
            )
            return (True, f"Queued command '{cmd}'.")
        except queue.Full:
            return (False, "Command queue full; try again.")

    def _current_ekf_origin_from_snapshot(self, snap: TelemetrySnapshot) -> tuple[GeoOrigin, bool]:
        pos = snap.position
        gps = snap.gps
        ekf_ok = self._ekf_problem(snap) is None
        if (
            pos is not None
            and pos.lat_deg is not None
            and pos.lon_deg is not None
            and pos.north_m is not None
            and pos.east_m is not None
            and snap.position_pair_fresh(self._settings.safety.telemetry_stale_timeout_s)
            and gps is not None
            and snap.captured_mono - gps.timestamp_mono <= self._settings.safety.telemetry_stale_timeout_s
            and gps.fix_type >= self._settings.safety.min_gps_fix_type
            and ekf_ok
        ):
            return (estimate_ekf_origin(pos.lat_deg, pos.lon_deg, pos.north_m, pos.east_m), True)
        if self._boundary is not None:
            return (self._boundary.origin, False)
        if pos is not None and pos.lat_deg is not None and pos.lon_deg is not None:
            return (GeoOrigin(pos.lat_deg, pos.lon_deg), False)
        if gps is not None and gps.lat_deg is not None and gps.lon_deg is not None:
            return (GeoOrigin(gps.lat_deg, gps.lon_deg), False)
        return (GeoOrigin(0.0, 0.0), False)

    def update_boundary_disarmed(
        self,
        definition: BoundaryDefinition,
        origin: GeoOrigin | None = None,
        save_to_disk: bool = True,
    ) -> tuple[bool, str]:
        """Safely update search geofence & rebuild SearchPlanner ONLY while disarmed."""
        if self._trial:
            return False, "Exit the trial before editing the saved circle."
        if self._launch.busy:
            return False, "Wait for the pending launch command."
        snap = self._telemetry.get_snapshot()
        if self._state not in {MissionState.BOOT, MissionState.SELF_CHECK, MissionState.READY}:
            return (False, f"Geofence cannot be modified in mission state {self._state.value}.")
        if snap.heartbeat is not None and snap.heartbeat.armed:
            return (False, "Refused: geofence cannot be changed while aircraft is ARMED.")

        est_origin, ekf_aligned = self._current_ekf_origin_from_snapshot(snap)
        if ekf_aligned:
            chosen_origin = est_origin
        elif origin is not None:
            chosen_origin = origin
        else:
            if definition.shape == "circle" and definition.circle_center_gps is not None:
                chosen_origin = GeoOrigin(definition.circle_center_gps[0], definition.circle_center_gps[1])
            elif definition.polygon_vertices_gps:
                lats = [pt[0] for pt in definition.polygon_vertices_gps]
                lons = [pt[1] for pt in definition.polygon_vertices_gps]
                chosen_origin = GeoOrigin(sum(lats) / len(lats), sum(lons) / len(lons))
            else:
                chosen_origin = est_origin

        margin_m = self._settings.navigation.boundary_margin_m
        if self._state == MissionState.READY and not ekf_aligned:
            return False, "Waiting for fresh positions before replacing the active geofence."
        if margin_m is None:
            return (False, "navigation.boundary_margin_m is null in config/settings.json.")

        try:
            bm = BoundaryManager(definition, margin_m=margin_m, origin=chosen_origin)
            planner = SearchPlanner(bm, self._settings.camera, self._settings.navigation, self._settings.safety)
            planner.configure_camera(
                self._settings.vision, parallel_only=self._parallel_search, calibration=self._camera_calibration
            )
        except (BoundaryError, ConfigError, ValueError) as exc:
            return (False, str(exc))

        if save_to_disk:
            if definition.shape == "circle":
                assert definition.circle_center_gps is not None and definition.circle_radius_m is not None
                out_obj: dict[str, Any] = {
                    "_comment": "Updated safely via Offline Web GCS while disarmed.",
                    "shape": "circle",
                    "polygon": {"vertices": []},
                    "circle": {
                        "center_lat": round(definition.circle_center_gps[0], 7),
                        "center_lon": round(definition.circle_center_gps[1], 7),
                        "radius_m": round(float(definition.circle_radius_m), 3),
                    },
                }
            else:
                out_obj = {
                    "_comment": "Updated safely via Offline Web GCS while disarmed.",
                    "shape": "polygon",
                    "polygon": {
                        "vertices": [[round(lat, 7), round(lon, 7)] for lat, lon in definition.polygon_vertices_gps]
                    },
                    "circle": {"center_lat": None, "center_lon": None, "radius_m": None},
                }
                if definition.grid_meta is not None:
                    out_obj["grid_meta"] = definition.grid_meta
            atomic_write_bytes(
                self._settings.project.boundary_config,
                (json.dumps(out_obj, indent=2) + "\n").encode("utf-8"),
            )

        with self._nav_lock:
            self._boundary = bm
            self._planner = planner
            self._last_plan_status = None
            self._target_box_ne = None
            self._target_approach_ne = None
            self._target_approach_yaw_rad = None
            self._target_lock_mono = None
            self._box_coord_locked = False
            self._boundary_ekf_aligned = ekf_aligned
            self._movement.set_boundary(bm)

        LOGGER.info(
            "Updated geofence while disarmed (%s, %d waypoints, %.1fm spacing, ekf_aligned=%s).",
            bm.shape,
            len(planner.waypoints),
            planner.strip_spacing_m,
            ekf_aligned,
        )
        message = f"Geofence updated ({bm.shape}, {len(planner.waypoints)} waypoints)."
        if ekf_aligned and snap.position:
            clearance = bm.signed_margin_distance_m(snap.position.north_m, snap.position.east_m)
            if clearance < 0:
                message += f" NO-GO. Aircraft is {-clearance:.2f} m outside the safe inset. Check launch location."
        return True, message

    def update_flight_config_disarmed(
        self,
        payload: Mapping[str, Any],
        save_to_disk: bool = True,
    ) -> tuple[bool, str]:
        """Safely update flight speed/altitude limits and QR extraction rule while DISARMED."""
        if self._trial:
            return False, "Exit the trial before editing flight configuration."
        if self._launch.busy:
            return False, "Wait for the pending launch command."
        snap = self._telemetry.get_snapshot()
        if self._state not in {MissionState.BOOT, MissionState.SELF_CHECK, MissionState.READY}:
            return (False, f"Flight config cannot be edited in mission state {self._state.value}.")
        if snap.heartbeat is not None and snap.heartbeat.armed:
            return (False, "Refused: speed/altitude/QR settings cannot be changed while ARMED.")

        def _req_num(key: str) -> float:
            val = payload.get(key)
            if val is None or isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError(f"'{key}' must be a valid finite number.")
            return float(val)

        try:
            max_h = _req_num("max_horizontal_speed_mps")
            max_v = _req_num("max_vertical_speed_mps")
            min_alt = _req_num("min_altitude_m")
            max_alt = _req_num("max_altitude_m")
            margin_m = _req_num("boundary_margin_m")
            search_alt = _req_num("search_altitude_m")
            search_spd = _req_num("search_speed_mps")

            raw_qr_alt = payload.get("qr_scan_altitude_m")
            if raw_qr_alt in (None, ""):
                qr_alt: float | None = None
            else:
                if isinstance(raw_qr_alt, bool) or not isinstance(raw_qr_alt, (int, float)) or not math.isfinite(float(raw_qr_alt)):
                    raise ValueError("'qr_scan_altitude_m' must be numeric or empty/null.")
                qr_alt = float(raw_qr_alt)
                if not (min_alt <= qr_alt <= max_alt):
                    raise ValueError(f"qr_scan_altitude_m ({qr_alt}m) must lie within [{min_alt}, {max_alt}]m.")

            if "max_search_time_s" in payload:
                raw_max_time = payload.get("max_search_time_s")
                if raw_max_time in (None, ""):
                    max_search_time: float | None = None
                else:
                    if isinstance(raw_max_time, bool) or not isinstance(raw_max_time, (int, float)) or not math.isfinite(float(raw_max_time)):
                        raise ValueError("'max_search_time_s' must be numeric or empty/null.")
                    max_search_time = float(raw_max_time)
                    if max_search_time <= 0.0 or max_search_time > 7200.0:
                        raise ValueError("'max_search_time_s' must be between 1 and 7200 seconds.")
            else:
                max_search_time = self._settings.navigation.max_search_time_s

            if "camera_pitch_deg" in payload:
                raw_cam_pitch = payload.get("camera_pitch_deg")
                if isinstance(raw_cam_pitch, bool) or not isinstance(raw_cam_pitch, (int, float)) or not math.isfinite(float(raw_cam_pitch)):
                    raise ValueError("'camera_pitch_deg' must be numeric (0=nadir, 45=45 deg forward).")
                cam_pitch_deg = float(raw_cam_pitch)
                if not (-60.0 <= cam_pitch_deg <= 90.0):
                    raise ValueError("'camera_pitch_deg' must lie within [-60, 90] degrees.")
            else:
                cam_pitch_deg = self._settings.vision.camera_pitch_deg

            raw_regex = payload.get("qr_regex")
            if not isinstance(raw_regex, str) or not raw_regex.strip():
                raise ValueError("'qr_regex' must be a non-empty regular expression (e.g. ^(\\d{2})$).")
            regex_str = raw_regex.strip()
            cap_group_raw = payload.get("qr_capture_group", 1)
            if isinstance(cap_group_raw, bool) or not isinstance(cap_group_raw, int) or cap_group_raw < 0:
                raise ValueError("'qr_capture_group' must be a non-negative integer.")
            case_sens = payload.get("case_sensitive", True)
            if not isinstance(case_sens, bool):
                raise ValueError("'case_sensitive' must be a boolean.")
            try:
                compiled = re.compile(regex_str)
            except re.error as exc:
                raise ValueError(f"Invalid qr_regex: {exc}") from exc
            if cap_group_raw > compiled.groups:
                raise ValueError(
                    f"qr_regex has {compiled.groups} capture group(s), cannot read capture_group={cap_group_raw}."
                )
            example_val = payload.get("example_payload")
            example_str = str(example_val).strip() if example_val not in (None, "") else None

            if max_h > 15.0 or max_v > 6.0 or max_alt > 120.0:
                raise ValueError("Sanity guard: speed/altitude values exceed safe S500 bounds (h<=15, v<=6, alt<=120).")

            if "search_algorithm" in payload and payload.get("search_algorithm") not in (None, ""):
                search_algo = str(payload.get("search_algorithm")).strip().lower()
                if search_algo not in VALID_SEARCH_ALGORITHMS:
                    raise ValueError(
                        f"'search_algorithm' must be one of {list(VALID_SEARCH_ALGORITHMS)}, got {search_algo!r}."
                    )
            else:
                search_algo = self._settings.navigation.search_algorithm

            new_safety = dataclasses.replace(
                self._settings.safety,
                max_horizontal_speed_mps=max_h,
                max_vertical_speed_mps=max_v,
                min_altitude_m=min_alt,
                max_altitude_m=max_alt,
            )
            new_nav = dataclasses.replace(
                self._settings.navigation,
                boundary_margin_m=margin_m,
                search_altitude_m=search_alt,
                search_speed_mps=search_spd,
                max_search_time_s=max_search_time,
                search_algorithm=search_algo,
            )
            new_vision = dataclasses.replace(
                self._settings.vision,
                camera_pitch_deg=cam_pitch_deg,
            )
            new_mission = dataclasses.replace(self._settings.mission, qr_scan_altitude_m=qr_alt)
            validate_movement_safety_limits(new_safety)
            validate_navigation_ready(new_nav, new_safety)
            if self._inspect:
                self._inspect.validate(new_safety, new_vision, self._settings.camera, self._settings.control, new_mission)
            new_rule = QrRuleConfig(
                regex=regex_str,
                capture_group=cap_group_raw,
                case_sensitive=case_sens,
                example_payload=example_str,
            )

            with self._nav_lock:
                cur_bm = self._boundary
            rebuilt_bm: BoundaryManager | None = None
            rebuilt_planner: SearchPlanner | None = None
            if cur_bm is not None:
                rebuilt_bm = BoundaryManager(cur_bm.definition, margin_m=margin_m, origin=cur_bm.origin)
                rebuilt_planner = SearchPlanner(rebuilt_bm, self._settings.camera, new_nav, new_safety)
                rebuilt_planner.configure_camera(
                    new_vision, parallel_only=self._trial or bool(self._inspect and search_algo == "zigzag"),
                    calibration=self._camera_calibration
                )
        except (ValueError, ConfigError, BoundaryError, re.error) as exc:
            return (False, str(exc))

        if save_to_disk:
            if self._settings.settings_path.is_file():
                settings_raw = json.loads(self._settings.settings_path.read_text(encoding="utf-8"))
            else:
                settings_raw = {"safety": {}, "navigation": {}, "mission": {}}
            settings_raw.setdefault("safety", {}).update(
                {
                    "max_horizontal_speed_mps": round(max_h, 3),
                    "max_vertical_speed_mps": round(max_v, 3),
                    "min_altitude_m": round(min_alt, 3),
                    "max_altitude_m": round(max_alt, 3),
                }
            )
            settings_raw.setdefault("navigation", {}).update(
                {
                    "boundary_margin_m": round(margin_m, 3),
                    "search_altitude_m": round(search_alt, 3),
                    "search_speed_mps": round(search_spd, 3),
                    "max_search_time_s": None if max_search_time is None else round(max_search_time, 1),
                    "search_algorithm": search_algo,
                }
            )
            settings_raw.setdefault("vision", {})["camera_pitch_deg"] = round(cam_pitch_deg, 2)
            settings_raw.setdefault("mission", {})["qr_scan_altitude_m"] = (
                None if qr_alt is None else round(qr_alt, 3)
            )
            atomic_write_bytes(
                self._settings.settings_path,
                (json.dumps(settings_raw, indent=2) + "\n").encode("utf-8"),
            )

            qr_raw = (
                json.loads(self._settings.project.qr_rule_config.read_text(encoding="utf-8"))
                if self._settings.project.qr_rule_config.is_file()
                else {}
            )
            qr_raw.update(
                {
                    "regex": regex_str,
                    "capture_group": cap_group_raw,
                    "case_sensitive": case_sens,
                    "example_payload": example_str,
                }
            )
            atomic_write_bytes(
                self._settings.project.qr_rule_config,
                (json.dumps(qr_raw, indent=2) + "\n").encode("utf-8"),
            )

        with self._nav_lock:
            self._settings = dataclasses.replace(
                self._settings,
                safety=new_safety,
                vision=new_vision,
                navigation=new_nav,
                mission=new_mission,
            )
            self._qr_rule = new_rule
            self._box_verifier = BoxVerifier(new_vision, self._settings.camera, calibration=self._camera_calibration)
            self._frame_quality_assessor = FrameQualityAssessor(
                self._settings.camera, new_vision, calibration=self._camera_calibration
            )
            self._movement.update_safety_limits_disarmed(new_safety)
            if rebuilt_bm is not None and rebuilt_planner is not None:
                self._boundary = rebuilt_bm
                self._planner = rebuilt_planner
                self._last_plan_status = None
                self._movement.set_boundary(rebuilt_bm)

        LOGGER.info(
            "Updated flight limits & QR rule while disarmed (max_h=%.1fm/s, search=%.1fm/s @ %.1fm, alt=[%.1f, %.1f]m, qr=%r).",
            max_h,
            search_spd,
            search_alt,
            min_alt,
            max_alt,
            regex_str,
        )
        return (True, "Flight limits & QR rule saved.")

    def attach_qr_batch_worker(self, worker: Any | None) -> None:
        """Attach an optional background QR burst worker without altering flight control."""
        self._qr_batch_worker = worker

    def get_qr_batch_status(self) -> dict[str, Any]:
        """Return non-blocking Phase 2 QR burst + 30-slot ring-buffer status for Web GCS."""
        snap = self._telemetry.get_snapshot()
        armed = bool(snap.heartbeat and snap.heartbeat.armed)
        gps_ok = bool(snap.gps and snap.gps.fix_type >= self._settings.safety.min_gps_fix_type)
        pos_ok = bool(snap.position and snap.position.north_m is not None and snap.position.east_m is not None)
        if not armed:
            nav_ready, gate_reason = False, "disarmed_self_check"
        elif not gps_ok:
            nav_ready, gate_reason = False, "gps_no_fix"
        elif not pos_ok:
            nav_ready, gate_reason = False, "no_local_position"
        else:
            nav_ready, gate_reason = True, None

        box_st = self._last_box_state
        box_confirmed = bool(box_st and box_st.confirmed)
        buf_st = self._qr_ring_buffer.get_status() if self._qr_ring_buffer is not None else {}

        base: dict[str, Any] = {
            "qr_mode": "BURST_CAPTURE_ONLY",
            "live_qr_preview_enabled": False,
            "active": False,
            "worker_alive": False,
            "images_captured": 0,
            "images_processed": 0,
            "queue_len": 0,
            "verification_status": "IDLE",
            "decoded_payload": None,
            "processing_time_ms": 0.0,
            "failure_reason": None,
            "navigation_ready": nav_ready,
            "approach_gate_reason": gate_reason,
            **buf_st,
        }
        worker = self._qr_batch_worker
        if worker is not None and hasattr(worker, "get_status"):
            try:
                st = worker.get_status()
                if isinstance(st, dict):
                    base.update(st)
                    t = getattr(worker, "_thread", None)
                    base["worker_alive"] = bool(t is not None and t.is_alive())
            except Exception as exc:  # pragma: no cover - defensive isolation
                base["verification_status"] = "PROCESSING_FAILED"
                base["failure_reason"] = f"status_error: {exc}"

        vstat = base.get("verification_status")
        base["inspection_rejected"] = (
            dict(self._inspection_rejected_info) if self._inspection_rejected_info is not None else None
        )
        base["capture_diag"] = {
            "mission_state": self._state.value,
            **dict(self._qr_capture_diag),
            "scan_in_progress": bool(self._qr_scan_in_progress),
            "mission_bursts": int(self._mission_bursts),
            "qr_reason": self._qr_reason,
        }
        if vstat in ("SUCCESS_VERIFIED", "SUCCESS_SINGLE_IMAGE") and base.get("decoded_payload"):
            trigger = "DECODED"
        elif vstat in ("QUEUED", "PROCESSING"):
            trigger = "DECODING_SAVED_IMAGE"
        elif vstat in ("AMBIGUOUS_RESULT", "QR_DETECTED_NOT_DECODED", "QR_NOT_FOUND", "PROCESSING_TIMEOUT", "PROCESSING_FAILED"):
            trigger = "DECODING_FAILED"
        elif self._inspection_rejected_info is not None:
            trigger = "INSPECTION_REJECTED"
        elif self._state == MissionState.QR_SCANNING:
            trigger = "ROLLING_CAPTURE_ACTIVE" if base.get("buffer_count", 0) >= base.get("buffer_capacity", 30) else "CAPTURING"
        elif self._state in {MissionState.CENTER_REFINEMENT, MissionState.QR_VIEWPOINT_CALCULATION}:
            trigger = "STABILIZING"
        elif self._state in {MissionState.BOX_DETECTED, MissionState.TARGET_ALIGNMENT, *INSPECTION_STAGES}:
            trigger = "WAITING_FOR_INSPECTION_VIEWPOINT"
        elif box_confirmed:
            trigger = "BOX_CONFIRMED"
        else:
            trigger = "WAITING_FOR_BOX"
        base["capture_trigger_state"] = trigger
        return base

    def get_gcs_snapshot(self) -> dict[str, Any]:
        """Return a thread-safe, JSON-serializable state snapshot for the Web GCS."""
        snap = self._telemetry.get_snapshot()
        hb = snap.heartbeat
        gps = snap.gps
        pos = snap.position
        att = snap.attitude
        bat = snap.battery
        ekf = snap.ekf

        yaw_deg = (
            math.degrees(att.yaw_rad) % 360.0
            if att is not None
            else (
                pos.heading_deg
                if (pos and pos.heading_deg is not None)
                else (float(snap.vfr_hud.heading_deg) if snap.vfr_hud is not None else None)
            )
        )
        alt_m = self._current_alt_m(snap)
        climb_rate_mps: float | None = None
        if pos is not None:
            if pos.vd_mps is not None:
                climb_rate_mps = -pos.vd_mps
            elif pos.global_vz_mps is not None:
                climb_rate_mps = -pos.global_vz_mps
        if climb_rate_mps is None and snap.vfr_hud is not None:
            climb_rate_mps = snap.vfr_hud.climb_mps
        if self._launch.takeoff_sent and self._state in {MissionState.ARMED, MissionState.AWAIT_START}:
            target_alt_m = WEB_TAKEOFF_M
        elif self._inspect and self._state in (*INSPECTION_STAGES, MissionState.QR_SCANNING, MissionState.RESULT_VALIDATION):
            target_alt_m = self._view.altitude if self._view else self._inspect.orbit_altitude_m
        elif self._state in {MissionState.BOX_DETECTED, MissionState.TARGET_ALIGNMENT, MissionState.QR_SCANNING}:
            target_alt_m = self._current_qr_target_alt_m(snap)
        else:
            target_alt_m = self._settings.navigation.search_altitude_m
        ground_speed = (
            math.hypot(pos.vn_mps, pos.ve_mps)
            if (pos is not None and pos.vn_mps is not None and pos.ve_mps is not None)
            else (snap.vfr_hud.groundspeed_mps if snap.vfr_hud is not None else None)
        )
        ages_s, stale_map, required_fresh_ok, stale_reasons = self._evaluate_telemetry_freshness(snap)
        statustexts = (
            self._telemetry.recent_statustexts()[-5:]
            if hasattr(self._telemetry, "recent_statustexts")
            else ([snap.last_statustext] if snap.last_statustext else [])
        )
        armed_now = bool(hb and hb.armed)
        health_blocker = snap.launch_health_blocker
        rc_state = snap.rc
        rc_payload = (
            {
                "chancount": rc_state.chancount,
                "channels": list(rc_state.channels_raw),
                "ch3_thr_us": rc_state.chan3_throttle_us,
                "ch5_mode_us": rc_state.chan5_mode_us,
                "rssi": rc_state.rssi,
            }
            if rc_state is not None
            else None
        )

        with self._nav_lock:
            bm = self._boundary
            planner = self._planner
            plan_status = self._last_plan_status
            box_state = self._last_box_state
            box_coord_locked = self._box_coord_locked and self._state in {
                *INSPECTION_STAGES, MissionState.MISSION_COMPLETE, MissionState.RTL,
                MissionState.BOX_DETECTED, MissionState.TARGET_ALIGNMENT,
                MissionState.QR_SCANNING, MissionState.RESULT_VALIDATION,
            }
            target_box_ne = self._target_box_ne if box_coord_locked else None
            target_approach_ne = self._target_approach_ne if box_coord_locked else None
            flight_trail_payload = [[pt[0], pt[1]] for pt in self._flight_trail]
            cur_ne_pt = (
                LocalPointNE(pos.north_m, pos.east_m)
                if (pos is not None and pos.north_m is not None and pos.east_m is not None)
                else None
            )
            distance_to_box_m = (
                round(distance_ne_m(cur_ne_pt, target_box_ne), 2)
                if (cur_ne_pt is not None and target_box_ne is not None)
                else None
            )
            distance_to_fence_m = (
                round(bm.signed_margin_distance_m(cur_ne_pt.north_m, cur_ne_pt.east_m), 2)
                if (bm is not None and cur_ne_pt is not None)
                else None
            )
            drone_inside_safe: bool | None = (
                bm.is_inside_safe(cur_ne_pt.north_m, cur_ne_pt.east_m)
                if (bm is not None and cur_ne_pt is not None)
                else None
            )

            safe_preview_payload: dict[str, Any] | None = None
            if bm is not None:
                if bm.shape == "circle":
                    boundary_payload: dict[str, Any] | None = {
                        "shape": "circle",
                        "center_ne": [round(bm.local_center.north_m, 2), round(bm.local_center.east_m, 2)],
                        "radius_m": round(bm.outer_radius_m, 2),
                        "safe_radius_m": round(bm.safe_radius_m, 2),
                        "center_gps": list(bm.definition.circle_center_gps) if bm.definition.circle_center_gps else None,
                    }
                else:
                    boundary_payload = {
                        "shape": "polygon",
                        "vertices_ne": [[round(p.north_m, 2), round(p.east_m, 2)] for p in bm.local_vertices],
                        "vertices_gps": [list(v) for v in bm.definition.polygon_vertices_gps],
                        "grid_meta": bm.definition.grid_meta,
                    }
                    grid = bm.definition.grid_meta
                    origin = grid.get("origin_gps") if grid else None
                    if isinstance(origin, list) and len(origin) == 2 and any(origin):
                        try:
                            anchor = gps_to_local_ne(*origin, bm.origin)
                            boundary_payload["grid_offset_ne"] = [anchor.north_m, anchor.east_m]
                        except (ValueError, TypeError):
                            boundary_payload["grid_meta"] = None
                    step_prev, pts_prev = bm.safe_preview_grid()
                    safe_preview_payload = {
                        "step_m": step_prev,
                        "points_ne": [[n, e] for n, e in pts_prev],
                    }
                origin_payload: dict[str, float] | None = {
                    "lat_deg": bm.origin.lat_deg,
                    "lon_deg": bm.origin.lon_deg,
                }
                margin_m: float | None = bm.margin_m
            else:
                boundary_payload = None
                est_orig, _ = self._current_ekf_origin_from_snapshot(snap)
                origin_payload = (
                    {"lat_deg": est_orig.lat_deg, "lon_deg": est_orig.lon_deg}
                    if (est_orig.lat_deg != 0.0 or est_orig.lon_deg != 0.0)
                    else None
                )
                margin_m = self._settings.navigation.boundary_margin_m

            if planner is not None:
                waypoints_payload = [
                    [round(wp.north_m, 2), round(wp.east_m, 2), int(wp.strip_index), bool(wp.is_revisit)]
                    for wp in planner.waypoints
                ]
                wp_idx = planner.current_waypoint_index
                cur_pt = (
                    LocalPointNE(pos.north_m, pos.east_m)
                    if (pos is not None and pos.north_m is not None and pos.east_m is not None)
                    else None
                )
                cov_snap = planner.coverage_map.grid_snapshot(cur_pt)
                cov_cells = [
                    [
                        round(cov_snap.min_n_m + (r + 0.5) * cov_snap.cell_size_m, 2),
                        round(cov_snap.min_e_m + (c + 0.5) * cov_snap.cell_size_m, 2),
                        bool(vis),
                    ]
                    for r, c, vis in cov_snap.cells
                ]
                asgs_eng = planner.asgs_planner
                asgs_cells_payload = asgs_eng.grid.serialize_for_gcs() if asgs_eng is not None else None
                asgs_metrics_payload = asgs_eng.grid.get_metrics() if asgs_eng is not None else None
                asgs_cell_size_m = asgs_eng.grid.cell_size_m if asgs_eng is not None else None
                eff_cov_pct = (
                    asgs_metrics_payload["reliable_coverage_pct"]
                    if asgs_metrics_payload is not None
                    else math.floor(cov_snap.coverage_ratio * 1000) / 10
                )
                planner_payload: dict[str, Any] | None = {
                    "coverage_pct": eff_cov_pct,
                    "strategy": planner.strategy,
                    "search_algorithm": planner.search_algorithm,
                    "unobserved_cells": (
                        len(asgs_eng.grid.pending_cells(include_yellow=True))
                        if asgs_eng is not None
                        else sum(not v for _, _, v in cov_snap.cells)
                    ),
                    "total_cells": asgs_eng.grid.total_cells if asgs_eng is not None else len(cov_snap.cells),
                    "waypoints_completed": wp_idx,
                    "total_waypoints": len(planner.waypoints),
                    "revisit_passes_done": planner.revisit_passes_done,
                    "strip_spacing_m": round(planner.strip_spacing_m, 2),
                    "strip_angle_deg": round(planner.strip_angle_deg, 1),
                    "outcome": plan_status.outcome.value if plan_status else "PLANNED",
                    "reason": plan_status.reason if plan_status else self._status_reason,
                    "asgs_metrics": asgs_metrics_payload,
                }
                cell_size_m = cov_snap.cell_size_m
            else:
                waypoints_payload = []
                wp_idx = 0
                cov_cells = []
                asgs_cells_payload = None
                asgs_cell_size_m = None
                cell_size_m = self._settings.navigation.coverage_cell_size_m
                planner_payload = None

        armed = bool(hb and hb.armed)
        geofence_editable = (
            self._state in {MissionState.BOOT, MissionState.SELF_CHECK, MissionState.READY}
            and not armed
            and not self._trial
            and not self._launch.busy
        )
        pending_limits = find_pending_competition_configs(self._settings, check_secondary=False)
        pending_items = list(pending_limits)
        if not self._qr_rule.regex or not self._qr_rule.regex.strip():
            pending_items.append("qr_rule.regex is null")
        if bm is None or planner is None:
            pending_items.append("geofence boundary is not configured")

        # Distance & timer telemetry for outdoor range checks and 5-minute search tests
        dist_from_home_m: float | None = None
        if (
            self._home_pos is not None
            and pos is not None
            and pos.north_m is not None
            and pos.east_m is not None
        ):
            dist_from_home_m = round(distance_ne_m(LocalPointNE(pos.north_m, pos.east_m), self._home_pos), 2)
        # Read-only telemetry. The mission loop owns the clock even without a browser.
        mission_limit_s = self._settings.mission.max_uav_phase_time_s
        end_ref_mono = self._search_end_mono if self._search_end_mono is not None else time.monotonic()
        search_elapsed_s = (
            min(mission_limit_s, max(0.0, end_ref_mono - self._search_start_mono))
            if self._search_start_mono is not None
            else 0.0
        )
        timer_active = bool(self._search_start_mono is not None and self._search_end_mono is None)
        timer_completed = bool(self._search_start_mono is not None and self._search_end_mono is not None)
        batt_cells = self._settings.safety.battery_cells
        per_cell_v = (
            round(bat.voltage_v / batt_cells, 2)
            if (bat is not None and bat.voltage_v is not None and batt_cells is not None and batt_cells > 0)
            else None
        )

        # Indoor & outdoor pre-arm flight readiness checklist
        hb_ok = (
            hb is not None
            and snap.heartbeat_age_s is not None
            and snap.heartbeat_age_s <= self._settings.mavlink.heartbeat_timeout_s
        )
        rc_ch3 = rc_state.chan3_throttle_us if rc_state is not None else None
        rc_ok = rc_ch3 is not None and 975 <= rc_ch3 <= 2200 and not stale_map["rc"] and snap.rc_healthy is not False
        prearm_ok = health_blocker is None
        min_batt = self._settings.safety.min_battery_voltage_v
        batt_ok = bool(
            bat is not None
            and not stale_map["battery"]
            and bat.voltage_v is not None
            and bat.voltage_v > 0.0
            and (min_batt is None or bat.voltage_v > min_batt)
        )
        cam_ok = bool(self._camera.is_open)
        start_blocker = self._start_blocker(snap)
        with self._start_lock:
            start_pending = self._pending_start is not None
            start_result = self._start_result
        gps_ok = bool(
            gps is not None
            and gps.fix_type >= self._settings.safety.min_gps_fix_type
            and gps.satellites_visible is not None
            and gps.satellites_visible >= self._settings.safety.min_satellites
            and gps.hdop is not None
            and gps.hdop <= self._settings.safety.max_hdop
        )
        gps_ok = gps_ok and not stale_map["gps"]
        ekf_ok_bool = self._ekf_problem(snap) is None
        geofence_ok = bm is not None and planner is not None
        qr_rule_ok = bool(self._qr_rule.regex and self._qr_rule.regex.strip())
        mode_str = hb.mode if hb else "UNKNOWN"
        indoor_mode_ok = mode_str in {"STABILIZE", "ALT_HOLD"}
        indoor_ready = bool(hb_ok and rc_ok and prearm_ok and batt_ok and cam_ok)
        outdoor_ready = bool(indoor_ready and gps_ok and ekf_ok_bool and geofence_ok and qr_rule_ok
                             and drone_inside_safe and self._boundary_ekf_aligned)

        cam_status: dict[str, Any] | None = None
        if isinstance(self._camera, FastCamera):
            cam_status = self._camera.get_status()
        else:
            st_fn = getattr(self._camera, "get_status", None)
            if callable(st_fn):
                maybe_st = st_fn()
                if isinstance(maybe_st, dict):
                    cam_status = maybe_st
        measured_cam_fps = (
            float(cam_status["measured_fps"])
            if (cam_status is not None and isinstance(cam_status.get("measured_fps"), (int, float)))
            else round(self._camera_fps, 1)
        )

        launch = self._launch.status(snap)
        preview_allowed = not self._inspect or self._state in (
            MissionState.BOOT, MissionState.SELF_CHECK, MissionState.READY)
        return {
            "timestamp_mono": snap.captured_mono,
            "launch": launch,
            "mission_state": self._state.value,
            "status_reason": self._status_reason,
            "inspection": {
                "orbit_deg": round(math.degrees(self._orbit.radians), 1) if self._orbit else 0,
                "scatter_m": self._scatter,
                "depression_deg": self._view.depression_deg if self._view else None,
                "projected_px": self._view.pixels if self._view else None,
                "rtl": self._rtl_status,
                "home_gps": snap.home_gps,
                "rtl_check": (snap.rtl_blocker(self._settings.safety) if self._inspect and armed_now
                              and self._settings.safety.max_altitude_m is not None
                              and self._settings.safety.max_vertical_speed_mps is not None
                              and self._settings.safety.max_horizontal_speed_mps is not None
                              and self._settings.safety.min_altitude_m is not None else None),
            },
            "remote_hold_active": self._remote_hold_active,
            "inspection_rejected": dict(self._inspection_rejected_info) if self._inspection_rejected_info is not None else None,
            "internal_pause_reason": (
                self._inspection_rejected_info.get("reason") if self._inspection_rejected_info is not None else None
            ),
            "inspection_mode": (
                "direct_inspection" if (self._inspect is not None and self._inspect.orbit_count == 0)
                else ("two_orbit" if self._inspect is not None else "legacy")
            ),
            "qr_batch_status": self.get_qr_batch_status(),
            "object_survey": self._object_registry.get_summary(),
            "camera": cam_status
            if cam_status is not None
            else {
                "backend": getattr(self._settings.camera, "backend", "legacy"),
                "measured_fps": round(self._camera_fps, 1),
                "target_fps": self._settings.camera.fps,
            },
            "flight_metrics": {
                "distance_from_home_m": dist_from_home_m,
                "max_distance_from_home_m": round(self._max_distance_from_home_m, 2),
                "total_distance_flown_m": round(self._total_distance_flown_m, 2),
                "distance_to_box_m": distance_to_box_m,
                "distance_to_fence_m": distance_to_fence_m,
                "outer_distance_m": (round(distance_to_fence_m + bm.margin_m, 2)
                                     if distance_to_fence_m is not None else None),
                "boundary_inhibit": drone_inside_safe is False,
                "stop_source": self._stop_source,
                "search_elapsed_s": round(search_elapsed_s, 3),
                "max_search_time_s": self._settings.navigation.max_search_time_s,
                "mission_limit_s": mission_limit_s,
                "time_remaining_s": round(mission_limit_s - search_elapsed_s, 3),
                "timer_active": timer_active,
                "timer_completed": timer_completed,
                "timer_expired": self._timer_expired,
                "land_requested": self._land_requested,
                "uav_phase_target_s": mission_limit_s,
                "prep_window_s": 120.0,
            },
            "readiness": {
                "heartbeat_ok": hb_ok,
                "mode": mode_str,
                "indoor_mode_ok": indoor_mode_ok,
                "rc_ok": rc_ok,
                "prearm_ok": prearm_ok,
                "prearm_warning": health_blocker,
                "arming_parameters": snap.arming_parameters,
                "arming_checks_disabled": snap.arming_checks_disabled,
                "battery_ok": batt_ok,
                "camera_ok": cam_ok,
                "detector_backend": self._settings.vision.box_detector_backend,
                "camera_pitch_deg": self._settings.vision.camera_pitch_deg,
                "gps_ok": gps_ok,
                "ekf_ok": ekf_ok_bool,
                "geofence_ok": geofence_ok,
                "qr_rule_ok": qr_rule_ok,
                "indoor_ready": indoor_ready,
                "outdoor_ready": outdoor_ready,
            },
            "preflight_base": self._build_base_preflight(
                snap=snap,
                required_fresh_ok=required_fresh_ok,
                stale_reasons=stale_reasons,
                gps_ok=gps_ok,
                ekf_ok_bool=ekf_ok_bool,
                batt_ok=batt_ok,
                stale_batt=bool(stale_map.get("battery", True)),
                per_cell_v=per_cell_v,
                cam_ok=cam_ok,
                measured_cam_fps=measured_cam_fps,
                cam_status=cam_status,
                qr_rule_ok=qr_rule_ok,
                geofence_ok=geofence_ok,
                bm=bm,
                planner=planner,
                drone_inside_safe=drone_inside_safe,
                distance_to_fence_m=distance_to_fence_m,
            ),
            "flight_config": {
                "max_horizontal_speed_mps": self._settings.safety.max_horizontal_speed_mps,
                "max_vertical_speed_mps": self._settings.safety.max_vertical_speed_mps,
                "min_altitude_m": self._settings.safety.min_altitude_m,
                "max_altitude_m": self._settings.safety.max_altitude_m,
                "boundary_margin_m": self._settings.navigation.boundary_margin_m,
                "search_altitude_m": self._settings.navigation.search_altitude_m,
                "search_speed_mps": self._settings.navigation.search_speed_mps,
                "max_search_time_s": self._settings.navigation.max_search_time_s,
                "search_algorithm": self._settings.navigation.search_algorithm,
                "camera_pitch_deg": self._settings.vision.camera_pitch_deg,
                "qr_scan_altitude_m": self._settings.mission.qr_scan_altitude_m,
                "qr_regex": self._qr_rule.regex,
                "qr_capture_group": self._qr_rule.capture_group,
                "qr_case_sensitive": self._qr_rule.case_sensitive,
                "example_payload": self._qr_rule.example_payload,
                "pending_items": pending_items,
                "config_complete": len(pending_items) == 0,
            },
            "transitions": [
                {
                    "from": t.from_state.value,
                    "to": t.to_state.value,
                    "reason": t.reason,
                    "t_mono": round(t.timestamp_mono, 2),
                }
                for t in self._transitions[-12:]
            ],
            "telemetry": {
                "mode": hb.mode if hb else "UNKNOWN",
                "armed": armed,
                "landed_state": snap.landed_state if not stale_map.get("landed", True) else None,
                "heartbeat_age_s": None if snap.heartbeat_age_s is None else round(snap.heartbeat_age_s, 2),
                "required_fresh_ok": required_fresh_ok,
                "stale_reasons": stale_reasons,
                "stale_timeout_s": round(self._settings.safety.telemetry_stale_timeout_s, 1),
                "ages_s": ages_s,
                "stale": stale_map,
                "stream_counts": dict(snap.message_counts),
                "gps": {
                    "fix_type": gps.fix_type if gps else 0,
                    "fix_type_name": gps.fix_type_name if gps else "NO_GPS",
                    "satellites_visible": gps.satellites_visible if gps else None,
                    "hdop": round(gps.hdop, 2) if (gps and gps.hdop is not None) else None,
                    "lat_deg": gps.lat_deg if gps else None,
                    "lon_deg": gps.lon_deg if gps else None,
                },
                "position": {
                    "lat_deg": pos.lat_deg if pos else None,
                    "lon_deg": pos.lon_deg if pos else None,
                    "relative_alt_m": round(alt_m, 2) if alt_m is not None else None,
                    "climb_rate_mps": round(climb_rate_mps, 2) if climb_rate_mps is not None else None,
                    "target_alt_m": round(target_alt_m, 2) if target_alt_m is not None else None,
                    "north_m": round(pos.north_m, 2) if (pos and pos.north_m is not None) else None,
                    "east_m": round(pos.east_m, 2) if (pos and pos.east_m is not None) else None,
                    "yaw_deg": round(yaw_deg, 1) if yaw_deg is not None else None,
                    "ground_speed_mps": round(ground_speed, 2) if ground_speed is not None else None,
                },
                "vfr_hud": (
                    {
                        "airspeed_mps": round(snap.vfr_hud.airspeed_mps, 2),
                        "groundspeed_mps": round(snap.vfr_hud.groundspeed_mps, 2),
                        "heading_deg": int(snap.vfr_hud.heading_deg),
                        "throttle_pct": int(snap.vfr_hud.throttle_pct),
                        "alt_m": round(snap.vfr_hud.alt_m, 2),
                        "climb_mps": round(snap.vfr_hud.climb_mps, 2),
                    }
                    if snap.vfr_hud is not None
                    else None
                ),
                "battery": {
                    "voltage_v": round(bat.voltage_v, 2) if (bat and bat.voltage_v is not None) else None,
                    "source": bat.voltage_source if bat else None,
                    "sys_voltage_v": bat.sys_voltage_v if bat else None,
                    "pack_voltage_v": bat.pack_voltage_v if bat else None,
                    "sys_age_s": snap.stream_age_s("SYS_STATUS"),
                    "pack_age_s": snap.stream_age_s("BATTERY_STATUS"),
                    "current_a": round(bat.current_a, 2) if (bat and bat.current_a is not None) else None,
                    "per_cell_v": per_cell_v,
                    "cells": batt_cells,
                    "remaining_pct": bat.remaining_pct if bat else None,
                    "reserve_v": self._settings.safety.min_battery_voltage_v,
                    "reserve_cell_v": self._settings.safety.battery_reserve_cell_v,
                },
                "ekf_ok": ekf_ok_bool if ekf else None,
                "ekf_detail": self._ekf_problem(snap) or "OK",
                "ekf_flags": ekf.flags if ekf else None,
                "prearm_warning": None if armed_now else (health_blocker or snap.prearm_warning),
                "rc": rc_payload,
                "statustext_recent": list(statustexts),
            },
            "vision": {
                "box_confirmed": bool(box_state and box_state.confirmed),
                "box_coord_locked": box_coord_locked,
                "target_visible": bool(box_coord_locked and
                    (not self._staged_approach or self._trial_visible) and
                    0 <= snap.captured_mono - self._last_box_seen_mono <= qr_trial.MAX_IMAGE_AGE_S),
                "tentative_slowdown_active": time.monotonic() < self._tentative_hit_until_mono,
                "last_reject_reason": self._last_fp_reject_reason,
                "camera_pitch_deg": self._settings.vision.camera_pitch_deg,
                "camera_fps": round(measured_cam_fps, 1),
                "yolo_fps": round(self._yolo_fps, 1),
                "dropped_vision_frames": self._dropped_vision_frames,
                "frame_quality": self._last_frame_quality.to_dict() if self._last_frame_quality is not None else None,
                "box_hits": box_state.hits if box_state else 0,
                "box_window": box_state.window_size if box_state else self._settings.vision.confirmation_window,
                "box_confidence": (
                    round(box_state.candidate.confidence, 2)
                    if (box_state and box_state.candidate is not None)
                    else None
                ),
                "ground_offset_m": (
                    {
                        "forward_m": round(self._last_ground_offset.forward_m, 2),
                        "right_m": round(self._last_ground_offset.right_m, 2),
                        "distance_m": round(self._last_ground_offset.horizontal_distance_m, 2),
                    }
                    if self._last_ground_offset is not None
                    else None
                ),
            },
            "qr": {
                "vision": self._qr_vision,
                "decoded_text": self._decoded_qr_text if not self._inspect or self._saved_result else None,
                "two_digit_code": self._decoded_two_digit if not self._inspect or self._saved_result else None,
                "saved_result_id": self._saved_result.result_id if self._saved_result else None,
                "save_failed": self._result_save_failed,
                "qr_attempts": self._mission_bursts,
                "preview_scans": self._preview_scans,
                "preview_detail": self._preview_diagnostics if preview_allowed else {},
                "stale_frames": self._stale_frames,
                "last_gate": self._qr_reason,
                "trace": self._trace_writer.stats() if self._trace_writer else None,
                "step_altitudes_m": list(self._qr_step_altitudes),
                "step_index": self._qr_step_index,
                "attempt_log": [] if self._inspect else list(self._qr_attempt_log)[-15:],
                "live_qr_text": None if not preview_allowed else self._live_preview_qr.payload if self._live_preview_qr is not None else None,
                "live_qr_code": None if not preview_allowed else self._live_preview_qr_code,
                "live_qr_decoder": self._live_preview_qr.decoder if self._live_preview_qr is not None else None,
                "live_qr_note": None if not preview_allowed else self._live_preview_qr_note,
            },
            "map": {
                "origin": origin_payload,
                "margin_m": margin_m,
                "boundary": boundary_payload,
                "waypoints": waypoints_payload,
                "current_waypoint_index": wp_idx,
                "planner": planner_payload,
                "coverage_cells": cov_cells,
                "cell_size_m": cell_size_m,
                "asgs_cells": asgs_cells_payload,
                "asgs_cell_size_m": asgs_cell_size_m,
                "drone_ne": (
                    [round(pos.north_m, 2), round(pos.east_m, 2), round(yaw_deg, 1) if yaw_deg is not None else 0.0]
                    if (pos is not None and pos.north_m is not None and pos.east_m is not None)
                    else None
                ),
                "home_ne": [round(self._home_pos.north_m, 2), round(self._home_pos.east_m, 2)] if self._home_pos else None,
                "target_box_ne": (
                    [round(target_box_ne.north_m, 2), round(target_box_ne.east_m, 2)]
                    if target_box_ne is not None
                    else None
                ),
                "target_approach_ne": (
                    [round(target_approach_ne.north_m, 2), round(target_approach_ne.east_m, 2)]
                    if target_approach_ne is not None
                    else None
                ),
                "flight_trail": flight_trail_payload,
                "safe_preview": safe_preview_payload,
                "drone_inside_safe": drone_inside_safe,
                "geofence_editable": geofence_editable,
            },
            "qr_trial": self._trial,
            "start_blocker": start_blocker,
            "start_pending": start_pending,
            "start_result": start_result,
            "last_start_blocker": self._last_start_blocker,
            "first_start_blocker": self._first_start_blocker,
            "allowed_commands": {
                **{cmd: reason is None for cmd, reason in launch["blockers"].items()},
                "start_mission": not start_pending and start_blocker is None,
                "hold": self._state in (ACTIVE_GUIDED_STATES - {MissionState.RETURN_OR_LAND}) and not self._remote_hold_active,
                "resume": self._state in (ACTIVE_GUIDED_STATES - {MissionState.RETURN_OR_LAND}) and (
                    self._remote_hold_active or self._inspection_rejected_info is not None
                ),
                "return_guided": self._state in ACTIVE_GUIDED_STATES,
                "rtl": armed and self._state != MissionState.EMERGENCY and not self._movement.emergency_latched,
                "land_now": self._can_land(snap),
                "set_geofence": geofence_editable,
                "set_manual_mode": geofence_editable and hb is not None,
            },
        }

    def run(self, max_steps: int | None = None, stay_alive_on_terminal: bool = False) -> MissionState:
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
                if not stay_alive_on_terminal:
                    if self._state == MissionState.EMERGENCY or self._rtl_landed:
                        break
                    if self._state in {MissionState.RETURN_OR_LAND, MissionState.FAILSAFE} and self._land_requested:
                        break
                elapsed = time.monotonic() - t0
                time.sleep(max(0.0, period_s - elapsed))
        finally:
            self.stop()
        return self._state

    def _process_remote_commands(self) -> None:
        while True:
            try:
                evt = self._remote_cmd_queue.get_nowait()
            except queue.Empty:
                return
            cmd = evt.command
            if cmd == "hold":
                if self._state in ACTIVE_GUIDED_STATES and self._state != MissionState.RETURN_OR_LAND:
                    self._remote_hold_active = True
                    self._movement.hold_position()
                    self._status_reason = "Operator HOLD active via Web GCS (holding zero velocity)."
                    LOGGER.warning("Operator HOLD requested from Web GCS in state %s.", self._state.value)
            elif cmd == "resume":
                if self._remote_hold_active or self._inspection_rejected_info is not None:
                    self._remote_hold_active = False
                    self._inspection_rejected_info = None
                    if self._staged_approach:
                        self._vision_after = time.monotonic()
                        self._grid_hint = None
                        self._trial_visible = False
                        self._aligned_since = self._stationary_since = None
                    self._status_reason = f"Resumed {self._state.value} from Web GCS."
                    LOGGER.info("Operator RESUME requested from Web GCS.")
            elif cmd == "return_guided":
                if self._state in ACTIVE_GUIDED_STATES:
                    self._remote_hold_active = False
                    self._inspection_rejected_info = None
                    self._transition(
                        MissionState.RETURN_OR_LAND,
                        "Operator requested guided return to the Start position.",
                    )
            elif cmd == "land_now":
                self._launch.cancel()
                if self._state in (ACTIVE_GUIDED_STATES | {MissionState.FAILSAFE}):
                    self._remote_hold_active = False
                    self._inspection_rejected_info = None
                    self._movement.hold_position()
                    self._land_requested = self._movement.request_land()
                    self._transition(
                        MissionState.RETURN_OR_LAND,
                        "Operator requested immediate LAND via Web GCS.",
                    )
                elif self._can_land(self._telemetry.get_snapshot()) and self._movement.request_land():
                    self._land_requested = True
                    self._status_reason = "LAND requested before mission start. Verify mode and touchdown."
            elif cmd == "rtl":
                self._launch.cancel()
                self._remote_hold_active = False
                self._inspection_rejected_info = None
                if self._movement.request_rtl():
                    self._transition(
                        MissionState.EMERGENCY,
                        "Web GCS requested Pixhawk RTL. Pi control stopped. Check the reported flight mode.",
                    )
            elif cmd in {"mode_stabilize", "mode_alt_hold", "mode_loiter"}:
                self._launch.cancel()
                mode_map = {
                    "mode_stabilize": "STABILIZE",
                    "mode_alt_hold": "ALT_HOLD",
                    "mode_loiter": "LOITER",
                }
                req_mode = mode_map[cmd]
                if self._movement.request_disarmed_mode(req_mode):
                    self._status_reason = f"Requested Pixhawk mode {req_mode} while disarmed."

    def step(self) -> MissionState:
        """Execute one non-blocking mission control tick."""
        now_mono = time.monotonic()
        snap = self._telemetry.get_snapshot()

        self._update_flight_distance_metrics(snap)
        if self._check_guided_emergency(snap):
            return self._state
        if self._state == MissionState.RTL:
            self._monitor_rtl(snap, now_mono)
            return self._state
        if self._state == MissionState.EMERGENCY:
            return self._state
        self._process_remote_commands()

        if self._state == MissionState.BOOT:
            self._transition(MissionState.SELF_CHECK, "Entering SELF_CHECK.")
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

        # Safety commands and watchdogs take priority over any queued launch request.
        self._launch.tick()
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
        # Expiry wins over HOLD, new detections, and queued QR results. The
        # pilot and failsafe checks above always take precedence over return.
        if (
            self._state in ACTIVE_GUIDED_STATES
            and self._search_end_mono is None
            and self._search_start_mono is not None
            and (now_mono - self._search_start_mono) >= float(self._settings.mission.max_uav_phase_time_s)
        ):
            self._timer_expired = True
            self._remote_hold_active = False
            self._movement.hold_position()
            coverage_note = ""
            if self._state == MissionState.SEARCHING and self._planner:
                missing = self._planner.coverage_map.get_stats().unvisited_cells
                coverage_note = f" {missing} unobserved cells."
                if self._last_plan_status:
                    self._last_plan_status = dataclasses.replace(
                        self._last_plan_status, outcome=SearchOutcome.BUDGET_TIME_EXHAUSTED,
                        next_waypoint=None, reason=f"Mission limit reached.{coverage_note}",
                    )
            self._transition(
                MissionState.RETURN_OR_LAND,
                f"Mission limit reached ({self._settings.mission.max_uav_phase_time_s:g} s).{coverage_note} Returning to the Start position to land.",
            )
            return self._state

        if self._inspect and self._state in ACTIVE_GUIDED_STATES and self._state != MissionState.RETURN_OR_LAND:
            try:
                if not self._inspection_ready(snap, now_mono):
                    return self._state
                if now_mono - self._last_navigation_log >= 2.0:
                    self._last_navigation_log = now_mono
                    LOGGER.info("Navigation %s | %s | orbit %.1f deg", self._state.value, self._status_reason,
                                math.degrees(self._orbit.radians) if self._orbit else 0.)
                if self._state in INSPECTION_STAGES or self._state == MissionState.BOX_DETECTED:
                    self._step_inspection(snap, now_mono)
                elif self._state == MissionState.QR_SCANNING:
                    self._scan_view(snap, now_mono)
                else:
                    handlers[self._state](snap, now_mono)
            except Exception as exc:
                LOGGER.exception("Inspection stopped")
                if self._rtl_sent is not None:
                    self._transition(MissionState.EMERGENCY, "RTL transmission uncertain. Check Pixhawk mode.")
                else:
                    self._enter_failsafe(str(exc))
            return self._state

        if (self._staged_approach and self._state in ACTIVE_GUIDED_STATES
                and self._state != MissionState.MISSION_COMPLETE and not self._land_requested):
            if self._remote_hold_active:
                self._movement.hold_position()
                return self._state
            if not self._trial_pose_valid(snap):
                self._movement.hold_position()
                self._aligned_since = self._stationary_since = None
                self._trial_visible = False
                self._vision_after = now_mono
                self._status_reason = "Holding for fresh position and attitude inside the geofence."
                if self._pose_missing_since is None:
                    self._pose_missing_since = now_mono
                elif now_mono - self._pose_missing_since >= self._settings.safety.telemetry_stale_timeout_s:
                    self._enter_failsafe(self._status_reason)
                return self._state
            self._pose_missing_since = None
        handlers[self._state](snap, now_mono)
        if (self._state in {MissionState.SEARCHING, MissionState.TARGET_ALIGNMENT}
                and now_mono - self._last_navigation_log >= 2.0):
            self._last_navigation_log = now_mono
            LOGGER.info("Navigation %s | %s", self._state.value, self._status_reason)
        return self._state

    def _check_guided_emergency(self, snap: TelemetrySnapshot) -> bool:
        if (self._launch.takeoff_sent and self._state in {MissionState.ARMED, MissionState.AWAIT_START}
                and snap.heartbeat and snap.heartbeat.armed and snap.heartbeat.mode != "GUIDED"
                and not (self._land_requested and snap.heartbeat.mode == "LAND")):
            self._transition(MissionState.EMERGENCY, "Left GUIDED after web takeoff. Pi control stopped.")
            return True
        if self._state not in ACTIVE_GUIDED_STATES and not (
            self._state == MissionState.FAILSAFE and self._search_start_mono is not None
        ):
            return False
        if self._movement.emergency_latched:
            self._transition(MissionState.EMERGENCY, "MovementController latched EMERGENCY stop.")
            return True

        hb = snap.heartbeat
        if hb is None or snap.heartbeat_age_s is None or snap.heartbeat_age_s > self._settings.mavlink.heartbeat_timeout_s:
            self._transition(MissionState.EMERGENCY, "Lost Pixhawk heartbeat. Companion commands inhibited.")
            return True

        if not hb.armed:
            self._transition(MissionState.EMERGENCY, f"Aircraft disarmed in {hb.mode}. Pi control stopped.")
            return True
        if hb.mode != self._settings.safety.guided_mode_name:
            if hb.mode == "LAND" and self._land_requested:
                # Preserve what actually triggered LAND after GUIDED ends.
                trigger = self._transitions[-1]
                msg = f"Pi requested LAND from {trigger.to_state.value}. {trigger.reason} Pi control stopped."
                self._log_rtl_trigger(
                    trigger_fn="_check_guided_emergency",
                    reason=msg,
                    mav_cmd="MAV_CMD_NAV_LAND",
                    source="companion_land_mode_confirmed",
                    next_state=MissionState.EMERGENCY.value,
                )
                self._transition(MissionState.EMERGENCY, msg)
                return True
            msg = f"Left {self._settings.safety.guided_mode_name} for {hb.mode} while armed. Pi control stopped."
            self._log_rtl_trigger(
                trigger_fn="_check_guided_emergency",
                reason=msg,
                mav_cmd="EXTERNAL_MODE_CHANGE",
                source="autopilot_or_pilot_override",
                next_state=MissionState.EMERGENCY.value,
            )
            self._transition(MissionState.EMERGENCY, msg)
            return True
        return False

    def _enter_failsafe(self, reason: str) -> None:
        if self._state in {MissionState.FAILSAFE, MissionState.EMERGENCY}:
            return
        LOGGER.error("MISSION FAILSAFE triggered: %s", reason)
        self._log_rtl_trigger(
            trigger_fn="_enter_failsafe",
            reason=reason,
            mav_cmd="HOLD_POSITION",
            source="companion_failsafe",
            next_state=MissionState.FAILSAFE.value,
        )
        self._transition(MissionState.FAILSAFE, reason)
        if not self._trial or self._search_start_mono is not None:
            self._movement.hold_position()

    def _log_rtl_trigger(
        self,
        *,
        trigger_fn: str,
        reason: str,
        mav_cmd: str,
        source: str,
        next_state: str,
    ) -> None:
        """Record structured RTL/failsafe telemetry context for root-cause auditing."""
        snap = self._telemetry.get_snapshot()
        hb = snap.heartbeat
        pos = snap.position
        bat = snap.battery
        ekf = snap.ekf
        fence_margin = None
        if self._boundary is not None and pos is not None and pos.north_m is not None and pos.east_m is not None:
            try:
                fence_margin = round(float(self._boundary.signed_margin_distance_m(pos.north_m, pos.east_m)), 2)
            except Exception:
                fence_margin = None
        event = {
            "timestamp_mono": round(time.monotonic(), 3),
            "prev_state": self._state.value,
            "next_state": next_state,
            "trigger_fn": trigger_fn,
            "source": source,
            "mav_cmd": mav_cmd,
            "reason": reason,
            "flight_mode": hb.mode if hb else None,
            "armed": bool(hb.armed) if hb else None,
            "gps_lat_lon_alt": (
                [pos.lat_deg, pos.lon_deg, pos.relative_alt_m] if pos is not None else None
            ),
            "local_ne": (
                [round(pos.north_m, 2), round(pos.east_m, 2)]
                if (pos is not None and pos.north_m is not None and pos.east_m is not None)
                else None
            ),
            "battery_v_pct": (
                [bat.voltage_v, bat.remaining_pct] if bat is not None else None
            ),
            "ekf_ok": (
                bool(ekf.attitude_ok and ekf.pos_horiz_abs_ok and not ekf.uninitialized and not ekf.const_pos_mode)
                if ekf is not None
                else None
            ),
            "fence_margin_m": fence_margin,
        }
        self._rtl_events.append(event)
        LOGGER.warning("RTL_AUDIT %s", json.dumps(event))

    def _ekf_problem(self, snap: TelemetrySnapshot) -> str | None:
        ekf = snap.ekf
        if ekf is None:
            return "Missing EKF_STATUS_REPORT"
        if snap.captured_mono - ekf.timestamp_mono > self._settings.safety.telemetry_stale_timeout_s:
            return "Stale EKF_STATUS_REPORT"
        issues = []
        if ekf.uninitialized:
            issues.append("uninitialized")
        if not ekf.attitude_ok:
            issues.append("attitude invalid")
        if not ekf.pos_horiz_abs_ok:
            issues.append("no absolute horizontal position")
        if ekf.const_pos_mode:
            issues.append("constant position mode")
        return f"{', '.join(issues)} (flags 0x{ekf.flags:x})" if issues else None

    def _step_self_check(self, snap: TelemetrySnapshot, _now_mono: float) -> None:
        if (
            snap.heartbeat is not None
            and not self._heartbeat_ready_fired
            and self._on_heartbeat_ready is not None
        ):
            self._heartbeat_ready_fired = True
            self._on_heartbeat_ready(snap)

        # Fatal missing competition configs must fail loudly unless UI standby setup is enabled
        missing_setup: list[str] = []
        if self._qr_rule.regex is None or not self._qr_rule.regex.strip():
            if not self._allow_pending_setup:
                self._enter_failsafe("SELF_CHECK failed: config/qr_rule.json regex is unset (TODO).")
                return
            missing_setup.append("QR Rule")

        missing_limits = find_pending_competition_configs(self._settings, check_secondary=False)
        if missing_limits:
            if not self._allow_pending_setup:
                self._enter_failsafe("SELF_CHECK failed: " + "; ".join(missing_limits))
                return
            missing_setup.append("Flight Limits")

        if self._boundary is None or self._planner is None:
            if self._allow_pending_boundary:
                missing_setup.append("Geofence")
            else:
                self._enter_failsafe("SELF_CHECK failed: boundary or search planner not configured (check TODOs).")
                return

        if missing_setup:
            self._status_reason = "Waiting for Web GCS setup (disarmed): " + ", ".join(missing_setup) + "."
            return

        if self._trial and (self._boundary is None or self._boundary.shape != "circle"
                            or self._camera_calibration is None or self._allow_pending_boundary):
            self._status_reason = "Trial requires a saved circle, aligned origin and calibrated camera."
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

        problem = self._ekf_problem(snap)
        if problem:
            self._status_reason = f"EKF check failed. {problem}"
            return

        bat = snap.battery
        if self._settings.safety.min_battery_voltage_v is not None and bat and bat.voltage_v is not None:
            if bat.voltage_v > 0 and bat.voltage_v <= self._settings.safety.min_battery_voltage_v:
                self._enter_failsafe(f"Battery voltage {bat.voltage_v:.2f}V too low in SELF_CHECK.")
                return

        # If geofence was configured indoors before EKF GPS locked, realign once EKF origin stabilizes.
        if not self._boundary_ekf_aligned and self._boundary is not None:
            ekf_origin, aligned = self._current_ekf_origin_from_snapshot(snap)
            if not aligned:
                self._status_reason = "Waiting for fresh global and local positions to align the geofence."
                return
            bdef = self._boundary.definition
            gm = bdef.grid_meta
            pending_grid = bool(gm and gm.get("origin_gps") == [0.0, 0.0]
                                and isinstance(gm.get("cells"), list)
                                and isinstance(gm.get("cell_size_m"), (int, float)))
            if pending_grid and gm:
                bdef = grid_cells_to_boundary_definition(gm["cells"], float(gm["cell_size_m"]), ekf_origin)
            ok, reason = self.update_boundary_disarmed(bdef, origin=ekf_origin, save_to_disk=pending_grid)
            if not ok or not self._boundary_ekf_aligned:
                self._status_reason = reason
                return

        self._transition(MissionState.READY, "Companion self-checks passed.")

    def _step_ready(self, snap: TelemetrySnapshot, _now_mono: float) -> None:
        while self._start_button.pop_event() is not None:
            LOGGER.warning("Ignoring start button press in READY state (pilot must arm & take off first).")
        if snap.heartbeat is not None and snap.heartbeat.armed:
            self._hover_since = None
            self._transition(MissionState.ARMED, "Pixhawk reports aircraft armed.")

    @staticmethod
    def _stationary(snap: TelemetrySnapshot) -> bool:
        p = snap.position
        return bool(p and p.vn_mps is not None and p.ve_mps is not None and p.vd_mps is not None
                    and math.hypot(p.vn_mps, p.ve_mps) <= 0.20 and abs(p.vd_mps) <= 0.15)

    @property
    def _parallel_search(self) -> bool:
        return self._trial or bool(self._inspect and self._settings.navigation.search_algorithm == "zigzag")

    @property
    def _staged_approach(self) -> bool:
        """Use visual servoing for multi-level forward-camera missions and grid trials."""
        bm, vision = self._boundary, self._settings.vision
        return not self._inspect and (self._trial or bool(
            bm and (bm.definition.grid_meta is not None or (
                self._settings.mission.qr_scan_altitude_m is not None and len(vision.qr_step_down_altitudes_m) > 1))
            and 0 < vision.camera_pitch_deg < 90 - self._settings.camera.vfov_deg / 2
            and vision.camera_yaw_offset_deg == 0
        ))

    @property
    def _forward_grid(self) -> bool:
        return bool(not self._trial and self._staged_approach and self._boundary.definition.grid_meta)

    def _trial_pose_valid(self, snap: TelemetrySnapshot) -> bool:
        p, att = snap.position, snap.attitude
        return bool(
            p and att and p.north_m is not None and p.east_m is not None and p.relative_alt_m is not None
            and all(map(math.isfinite, (p.north_m, p.east_m, p.relative_alt_m, att.yaw_rad, att.roll_rad, att.pitch_rad)))
            and 0 <= snap.captured_mono - att.timestamp_mono <= qr_trial.MAX_POSE_AGE_S
            and snap.position_pair_fresh(qr_trial.MAX_POSE_AGE_S)
            and self._boundary and self._boundary_ekf_aligned
            and self._boundary.is_inside_safe(p.north_m, p.east_m)
        )

    def _hover_ok(self, snap: TelemetrySnapshot) -> bool:
        alt = self._current_alt_m(snap)
        return bool(snap.heartbeat and snap.heartbeat.armed
                    and snap.heartbeat.mode == self._settings.safety.guided_mode_name
                    and self._trial_pose_valid(snap) and self._stationary(snap)
                    and self._trial_vision_ready(snap.captured_mono)
                    and self._evaluate_telemetry_freshness(snap)[2]
                    and alt is not None and abs(alt - qr_trial.HANDOFF_M) <= 0.30)

    def _trial_vision_ready(self, now: float) -> bool:
        last = self._last_processed_frame_mono
        alive = getattr(self._box_detector, "is_alive", None)
        return bool(self._camera.is_open and last is not None and 0 <= now - last <= qr_trial.MAX_IMAGE_AGE_S
                    and (not callable(alive) or alive()))

    def _hover_ready(self, snap: TelemetrySnapshot) -> bool:
        return (self._hover_since is not None and snap.captured_mono - self._hover_since >= 1.0
                and self._hover_ok(snap))

    def _update_hover(self, snap: TelemetrySnapshot) -> None:
        if not self._hover_ok(snap):
            self._hover_since = None
        elif self._hover_since is None:
            self._hover_since = snap.captured_mono

    def _step_armed(self, snap: TelemetrySnapshot, _now_mono: float) -> None:
        while self._start_button.pop_event() is not None:
            LOGGER.warning("Ignoring start button press in ARMED state until GUIDED hover above min altitude.")

        hb = snap.heartbeat
        if hb is None or not hb.armed:
            self._transition(MissionState.READY, "Aircraft disarmed before mission start.")
            return
        if self._land_requested:
            return
        if self._launch.takeoff_sent and not self._launch_hover(snap):
            self._status_reason = "Waiting for a 5 m GUIDED hover. Verify flight mode and altitude."
            return

        if self._trial:
            self._update_hover(snap)
            if not self._hover_ready(snap):
                self._status_reason = "Waiting for fresh detection frames and a stable 7 m GUIDED hover inside the geofence."
                return
        alt_m = self._current_alt_m(snap)
        min_alt = self._settings.safety.min_altitude_m or 0.0
        if hb.mode == self._settings.safety.guided_mode_name and alt_m is not None and alt_m >= min_alt:
            self._transition(
                MissionState.AWAIT_START,
                f"Airborne in GUIDED at {alt_m:.2f}m; waiting for Start Mission or GPIO17.",
            )

    def _launch_hover(self, snap: TelemetrySnapshot) -> bool:
        alt = self._current_alt_m(snap)
        age = snap.stream_age_s("EXTENDED_SYS_STATE")
        return bool(not self._launch.busy and snap.landed_state == MAV_LANDED_STATE_IN_AIR
                    and age is not None and age <= 1.5 and self._stationary(snap)
                    and alt is not None and abs(alt - WEB_TAKEOFF_M) <= 0.5)

    def _start_blocker(self, snap: TelemetrySnapshot) -> str | None:
        """Same readiness decision for the dashboard, HTTP request and flight loop."""
        if self._state == MissionState.EMERGENCY or self._movement.emergency_latched:
            return "Pi control stopped. Review the emergency before restarting on the ground."
        if self._state != MissionState.AWAIT_START:
            return f"State {self._state.value}. Waiting for AWAIT_START."
        if self._land_requested or self._launch.busy:
            return "Landing or launch command pending."
        if self._launch.takeoff_sent and not self._launch_hover(snap):
            return "Waiting for a 5 m GUIDED hover."
        safety, hb = self._settings.safety, snap.heartbeat
        _, _, fresh, reasons = self._evaluate_telemetry_freshness(snap)
        if not fresh:
            return ", ".join(reasons) or "Telemetry stale or missing."
        if safety.min_battery_voltage_v is not None:
            if snap.battery is None or snap.battery.voltage_v is None:
                return "Waiting for primary battery voltage."
            if snap.battery.voltage_v <= safety.min_battery_voltage_v:
                return "Battery voltage at or below reserve."
        if not hb or not hb.armed or hb.mode != safety.guided_mode_name:
            return f"Requires armed {safety.guided_mode_name} hover."
        if snap.arming_checks_disabled:
            return snap.launch_health_blocker
        problem = self._navigation_blocker(snap)
        if problem:
            return problem
        alt = self._current_alt_m(snap)
        if (alt is None or not math.isfinite(alt) or alt < (safety.min_altitude_m or 0)
                or (safety.max_altitude_m is not None and alt > safety.max_altitude_m)):
            return "Altitude missing or outside flight limits."
        if self._staged_approach and not self._trial_pose_valid(snap):
            return "Waiting for current local/global position and attitude."
        if self._forward_grid and not qr_trial.grid_scan_levels(self._settings, self._settings.navigation.search_altitude_m):
            return "Check the search height, QR floor and box height before Start."
        if self._trial and not self._hover_ready(snap):
            return "Waiting for stable 7 m GUIDED hover and fresh detector frames."
        return None

    def _navigation_blocker(self, snap: TelemetrySnapshot) -> str | None:
        """Common navigation checks for ground launch and airborne handoff."""
        safety, gps, pos = self._settings.safety, snap.gps, snap.position
        problem = self._ekf_problem(snap)
        if problem:
            return problem
        if (not gps or gps.fix_type < safety.min_gps_fix_type
                or (gps.satellites_visible or 0) < safety.min_satellites
                or gps.hdop is None or not gps.hdop <= safety.max_hdop):
            return "Check GPS fix, satellite count and HDOP."
        if (not pos or pos.north_m is None or pos.east_m is None
                or not math.isfinite(pos.north_m) or not math.isfinite(pos.east_m)):
            return "Missing local position."
        if self._boundary is None or not self._boundary_ekf_aligned or self._planner is None:
            return "Waiting for an aligned geofence and search plan."
        if not self._boundary.is_inside_safe(pos.north_m, pos.east_m):
            gap = -self._boundary.signed_margin_distance_m(pos.north_m, pos.east_m)
            return (f"Drone is outside safe geofence by {gap:.2f} m "
                    f"({self._boundary.margin_m:g} m inset). Check the launch point and saved grid.")
        return None

    def _step_await_start(self, snap: TelemetrySnapshot, now_mono: float) -> None:
        if self._trial:
            self._update_hover(snap)
        event = self._start_button.pop_event()
        while event is not None and (newer := self._start_button.pop_event()) is not None:
            event = newer
        reason = self._start_blocker(snap)
        if reason and reason != self._last_start_blocker:
            self._last_start_blocker = reason
            LOGGER.warning("Start unavailable: %s", reason)
        with self._start_lock:
            requested = self._pending_start if event is None else event.timestamp_mono
            if requested is not None:
                # A web request received after this tick's snapshot needs the next tick.
                if requested > now_mono and event is None:
                    return
                if now_mono - requested > 2.0:
                    reason = "Request expired. Check the aircraft before retrying."
                if reason:
                    self._pending_start = None
                    if self._first_start_blocker is None:
                        self._first_start_blocker = dict(reason=reason, t_mono=round(now_mono, 3))
                    self._start_result = self._status_reason = f"Start Mission blocked: {reason}"
                    LOGGER.warning("%s", self._start_result)
                else:
                    self._pending_start = requested
        if not snap.heartbeat or not snap.heartbeat.armed:
            self._transition(MissionState.READY, "Aircraft disarmed while awaiting start.")
            return
        if requested is None:
            self._status_reason = f"Start Mission blocked: {reason}" if reason else "Waiting for pilot Start."
            return
        if reason:
            return

        pos = snap.position
        assert pos and pos.north_m is not None and pos.east_m is not None
        self._home_pos = LocalPointNE(pos.north_m, pos.east_m)
        self._start_home = snap.home_gps if snap.home_gps == snap.armed_home_gps else None
        self._last_track_pos = self._home_pos
        self._total_distance_flown_m = 0.0
        self._max_distance_from_home_m = 0.0
        with self._nav_lock:
            if self._planner and not self._trial:
                self._planner.select_grid_entry(self._home_pos)
            self._flight_trail.clear()
            self._flight_trail.append((round(pos.north_m, 2), round(pos.east_m, 2)))
        self._search_start_mono = now_mono
        self._vision_after = now_mono
        self._search_end_mono = None
        self._timer_expired = False
        self._clear_box_target_lock()
        self._box_tracker.reset()
        self._box_verifier.reset()
        self._tentative_hit_until_mono = 0.0
        self._grid_hint = None
        self._hint_started = -math.inf
        self._recover_search_height = False
        self._final_check_until = None
        _latest_from_queue(self._vision_queue)
        self._transition(MissionState.SEARCHING, "Start Mission accepted. Search started.")

    def _update_flight_distance_metrics(self, snap: TelemetrySnapshot) -> None:
        """Track live cumulative distance flown and max range from home for outdoor flight checks."""
        pos = snap.position
        if pos is None or pos.north_m is None or pos.east_m is None:
            return
        cur = LocalPointNE(pos.north_m, pos.east_m)
        armed = bool(snap.heartbeat and snap.heartbeat.armed)
        if not armed and self._state in {MissionState.BOOT, MissionState.SELF_CHECK, MissionState.READY}:
            self._last_track_pos = cur
            return
        if self._home_pos is None and armed:
            self._home_pos = cur
        if self._last_track_pos is not None:
            step_d = distance_ne_m(self._last_track_pos, cur)
            # Ignore single-tick EKF reset jumps (>25 m in 0.1 s)
            if 0.02 <= step_d <= 25.0:
                self._total_distance_flown_m += step_d
        self._last_track_pos = cur
        if self._home_pos is not None:
            home_d = distance_ne_m(self._home_pos, cur)
            if home_d > self._max_distance_from_home_m:
                self._max_distance_from_home_m = home_d
        with self._nav_lock:
            if not self._flight_trail:
                self._flight_trail.append((round(cur.north_m, 2), round(cur.east_m, 2)))
            else:
                last_n, last_e = self._flight_trail[-1]
                trail_step = math.hypot(cur.north_m - last_n, cur.east_m - last_e)
                if 0.5 <= trail_step <= 25.0:
                    self._flight_trail.append((round(cur.north_m, 2), round(cur.east_m, 2)))

    def _clear_box_target_lock(self) -> None:
        self._trial_lock = None
        self._level_retries = 0
        self._trial_visible = False
        self._aligned_since = self._stationary_since = None
        with self._nav_lock:
            self._target_box_ne = None
            self._target_approach_ne = None
            self._target_approach_yaw_rad = None
            self._target_lock_mono = None
            self._step_move_start_mono = None
            self._box_coord_locked = False
            self._qr_step_altitudes = []
            self._qr_step_index = 0
            self._qr_alt_heading_tried = False
        if isinstance(self._camera, FastCamera):
            self._camera.set_metering_roi(None)

    def _current_qr_target_alt_m(self, snap: TelemetrySnapshot) -> float | None:
        if self._qr_step_altitudes and 0 <= self._qr_step_index < len(self._qr_step_altitudes):
            return self._qr_step_altitudes[self._qr_step_index]
        if self._settings.mission.qr_scan_altitude_m is not None:
            return self._settings.mission.qr_scan_altitude_m
        return self._current_alt_m(snap)

    def _compute_approach_point_ne(
        self,
        box_ne: LocalPointNE,
        approach_yaw_rad: float,
        target_alt_m: float,
    ) -> LocalPointNE:
        """Compute close QR viewing coordinate accounting for fixed forward camera pitch (e.g. 45 deg)."""
        pitch_deg = self._settings.vision.camera_pitch_deg
        if abs(pitch_deg) <= 1.0:
            return box_ne
        if self._staged_approach:
            target_alt_m -= self._settings.vision.box_height_m
        standoff_m = max(0.0, min(12.0, target_alt_m * math.tan(math.radians(abs(pitch_deg)))))
        sign = -1.0 if pitch_deg > 0.0 else 1.0
        cos_y = math.cos(approach_yaw_rad)
        sin_y = math.sin(approach_yaw_rad)
        with self._nav_lock:
            bm = self._boundary
        for frac in (1.0, 0.75, 0.5, 0.25, 0.0):
            cand = LocalPointNE(
                box_ne.north_m + sign * standoff_m * frac * cos_y,
                box_ne.east_m + sign * standoff_m * frac * sin_y,
            )
            if bm is None or bm.is_inside_safe(cand.north_m, cand.east_m):
                return cand
        return box_ne

    def _lock_or_refine_box_target(
        self,
        snap: TelemetrySnapshot,
        offset: GroundOffsetEstimate | None,
        now_mono: float,
        *,
        initial_lock: bool = False,
    ) -> bool:
        """Lock box world (N, E) coordinates on detection so close approach never depends on re-detecting the box."""
        pos = snap.position
        if offset is None or pos is None or pos.north_m is None or pos.east_m is None:
            return False
        yaw_r = snap.attitude.yaw_rad if snap.attitude is not None else 0.0
        dn = offset.north_m if offset.north_m is not None else (
            offset.forward_m * math.cos(yaw_r) - offset.right_m * math.sin(yaw_r)
        )
        de = offset.east_m if offset.east_m is not None else (
            offset.forward_m * math.sin(yaw_r) + offset.right_m * math.cos(yaw_r)
        )
        est_box = LocalPointNE(pos.north_m + dn, pos.east_m + de)
        if self._boundary is None or not self._boundary.is_inside_outer(est_box.north_m, est_box.east_m):
            return False
        cur_pt = LocalPointNE(pos.north_m, pos.east_m)

        with self._nav_lock:
            if initial_lock or not self._box_coord_locked or self._target_box_ne is None:
                locked_box = est_box
                approach_yaw = math.atan2(de, dn) if math.hypot(dn, de) > 0.25 else yaw_r
                self._target_lock_mono = now_mono
                self._step_move_start_mono = now_mono
                cur_alt = self._current_alt_m(snap)
                self._qr_step_altitudes = build_qr_step_down_schedule(
                    self._settings.vision.qr_step_down_altitudes_m,
                    current_alt_m=cur_alt,
                    min_alt_m=self._settings.safety.min_altitude_m,
                    max_alt_m=self._settings.safety.max_altitude_m,
                    qr_scan_alt_m=self._settings.mission.qr_scan_altitude_m,
                )
                self._qr_step_index = 0
            else:
                # Only gently refine while still comfortably far away; strictly freeze close-in so cropped boxes never drift target
                dist_to_locked = distance_ne_m(cur_pt, self._target_box_ne)
                if dist_to_locked > 2.2 and offset.horizontal_distance_m > 1.5 and distance_ne_m(self._target_box_ne, est_box) <= 2.5:
                    alpha = 0.25
                    locked_box = LocalPointNE(
                        (1.0 - alpha) * self._target_box_ne.north_m + alpha * est_box.north_m,
                        (1.0 - alpha) * self._target_box_ne.east_m + alpha * est_box.east_m,
                    )
                else:
                    locked_box = self._target_box_ne
                approach_yaw = self._target_approach_yaw_rad if self._target_approach_yaw_rad is not None else yaw_r

            self._target_box_ne = locked_box
            self._target_approach_yaw_rad = approach_yaw
            self._box_coord_locked = True

        alt_m = self._current_alt_m(snap)
        ref_alt = self._current_qr_target_alt_m(snap) or (alt_m if alt_m is not None and alt_m > 0.0 else 2.0)
        approach_pt = self._compute_approach_point_ne(locked_box, approach_yaw, ref_alt)
        with self._nav_lock:
            self._target_approach_ne = approach_pt
        return True

    def _start_early_burst(self, now_mono: float) -> bool:
        """A preview hint may request a fresh, target-scoped burst. It never supplies a vote."""
        if (self._live_preview_qr_code is None or self._last_box_bbox is None or not self._box_coord_locked
                or not 0 <= now_mono - self._last_box_seen_mono <= qr_trial.MAX_IMAGE_AGE_S
                or not 0 <= now_mono - self._live_preview_qr_mono <= qr_trial.MAX_IMAGE_AGE_S):
            return False
        self._movement.hold_position()
        self._live_preview_qr_mono = -math.inf
        self._qr_scan_in_progress = False
        self._transition(MissionState.QR_SCANNING, "QR preview hint. Checking independent box captures.")
        return True

    def _trial_observe(self, event: VisionDetectionEvent | None, now: float) -> bool:
        """Accept only a new, current, verified image of the original box."""
        if event is None or event.timestamp_mono <= max(self._vision_after, self._last_detection_mono):
            return False
        max_age = qr_trial.MAX_IMAGE_AGE_S
        if not 0 <= now - event.timestamp_mono <= max_age:
            return False
        self._last_detection_mono = event.timestamp_mono
        self._trial_visible = False
        if self._recover_search_height:
            return False
        state = event.box_state
        if (not state.confirmed or not state.seen_in_current_frame or state.candidate is None
                or event.ground_offset is None or event.box_ne is None or self._boundary is None
                or not all(map(math.isfinite, event.box_ne)) or not self._boundary.is_inside_outer(*event.box_ne)
                or (self._trial and not self._boundary.is_inside_safe(*event.box_ne))):
            return False
        box = LocalPointNE(*event.box_ne)
        if self._trial_lock is not None and distance_ne_m(box, self._trial_lock) > qr_trial.MAX_LOCK_SHIFT_M:
            return False
        self._trial_lock = self._trial_lock or box
        self._trial_visible = True
        self._last_box_seen_mono = event.timestamp_mono
        self._last_ground_offset = event.ground_offset
        self._last_box_bbox = state.candidate.a3_sheet_bbox or state.candidate.bbox
        with self._nav_lock:
            if not self._trial and self._target_box_ne is not None:
                # Smooth only fresh observations of the original stationary box.
                # Keep the association gate anchored to the first lock so it
                # cannot walk from one candidate to another across frames.
                prev = self._target_box_ne
                filtered = LocalPointNE(
                    prev.north_m + 0.25 * (box.north_m - prev.north_m),
                    prev.east_m + 0.25 * (box.east_m - prev.east_m),
                )
                if self._boundary.is_inside_outer(filtered.north_m, filtered.east_m):
                    box = filtered
            self._target_box_ne = box
        return True

    def _trial_return(self, reason: str) -> None:
        self._movement.hold_position()
        self._transition(MissionState.RETURN_OR_LAND, reason)

    def _resume_grid(self, now: float, reason: str) -> None:
        """Keep the existing coverage and route after losing a visual lock."""
        self._movement.hold_position()
        self._clear_box_target_lock()
        self._vision_after = now
        self._box_tracker.reset()
        self._box_verifier.reset()
        self._recover_search_height = True
        self._grid_hint = None
        self._tentative_hit_until_mono = 0.0
        self._final_check_until = None
        self._transition(MissionState.SEARCHING, reason)

    def _check_grid_hint(
        self, event: VisionDetectionEvent | None, now: float, current: LocalPointNE, yaw: float,
    ) -> bool:
        """Immediately yaw toward a tentative neighbouring-cluster hit, then creep closer to confirm."""
        duration = max(3.5, self._settings.mission.box_lost_timeout_s)
        if now - self._hint_started >= duration:
            self._grid_hint = None
        if (self._grid_hint is None and now - self._hint_started >= 1.5 * duration
                and event is not None and event.tentative and event.box_state.seen_in_current_frame
                and event.box_ne is not None and all(map(math.isfinite, event.box_ne))
                and self._boundary.is_inside_outer(*event.box_ne)):
            self._grid_hint = LocalPointNE(*event.box_ne)
            self._hint_started = now
        if self._grid_hint is None:
            return False
        dn = self._grid_hint.north_m - current.north_m
        de = self._grid_hint.east_m - current.east_m
        dist = math.hypot(dn, de)
        error = math.remainder(math.atan2(de, dn) - yaw, math.tau)
        limit = math.radians(max(qr_trial.TRIAL_YAW_LIMIT_DEG_S, self._settings.control.max_yaw_rate_deg_s * 0.6))
        rate = max(-limit, min(limit, self._settings.control.yaw_kp * error))
        elapsed = now - self._hint_started
        # Phase 1: brake and face the tentative neighbouring cluster before creeping closer.
        if elapsed < 0.8 or abs(error) > math.radians(12.0) or dist <= 2.5:
            self._movement.command_velocity(0, 0, 0, rate, use_yaw_rate=True, immediate_stop=True)
            self._status_reason = f"Checking nearby cluster box {dist:.1f} m away. Turning to confirm."
            return True
        creep = min(1.0, self._settings.mission.align_max_speed_mps, 0.4 * max(0.0, dist - 2.0))
        if (self._boundary is not None and creep > 0.05
                and self._boundary.will_motion_stay_safe(
                    current.north_m, current.east_m,
                    creep * math.cos(yaw), creep * math.sin(yaw),
                    self._settings.control.boundary_lookahead_s,
                )):
            self._movement.command_velocity(creep, 0, 0, rate, use_yaw_rate=True)
            self._status_reason = f"Investigating nearby cluster box {dist:.1f} m away ({creep:.2f} m/s)."
            return True
        self._movement.command_velocity(0, 0, 0, rate, use_yaw_rate=True, immediate_stop=True)
        self._status_reason = f"Checking nearby box {dist:.1f} m away. Holding for confirmation."
        return True

    def _step_searching(self, snap: TelemetrySnapshot, now_mono: float) -> None:
        if self._remote_hold_active or self._inspection_rejected_info is not None:
            self._movement.hold_position()
            return
        with self._nav_lock:
            planner = self._planner
        assert planner is not None
        pos = snap.position
        alt_m = self._current_alt_m(snap)
        yaw_rad = snap.attitude.yaw_rad if snap.attitude is not None else 0.0
        if pos is None or pos.north_m is None or pos.east_m is None or alt_m is None:
            self._movement.hold_position()
            return

        cur_pt = LocalPointNE(pos.north_m, pos.east_m)
        previous_wp = planner.current_waypoint_index
        vision_evt: VisionDetectionEvent | None = _latest_from_queue(self._vision_queue)
        max_age = qr_trial.MAX_IMAGE_AGE_S
        fresh_image = (vision_evt is not None and vision_evt.timestamp_mono >= self._vision_after
                       and 0 <= now_mono - vision_evt.timestamp_mono <= max_age)
        new_image = (fresh_image and vision_evt is not None
                     and vision_evt.timestamp_mono > max(self._vision_after, self._last_detection_mono))
        # Only the image pose, never a telemetry-only tick, can add coverage.
        planner.update_position(
            cur_pt, altitude_m=alt_m - self._settings.vision.box_height_m if new_image else 0.0,
            yaw_rad=yaw_rad, timestamp_mono=vision_evt.timestamp_mono if new_image else None,
            camera_pitch_deg=self._settings.vision.camera_pitch_deg,
            footprint_ne=vision_evt.footprint_ne if new_image else (),
        )
        asgs_eng = planner.asgs_planner
        if new_image and vision_evt is not None and asgs_eng is not None:
            att_now = snap.attitude
            gspd_now = math.hypot(pos.vn_mps or 0.0, pos.ve_mps or 0.0)
            fqual = (
                vision_evt.frame_quality
                if isinstance(vision_evt.frame_quality, FrameQualityReport)
                else self._frame_quality_assessor.evaluate(
                    None,
                    frame_width=vision_evt.frame_width,
                    frame_height=vision_evt.frame_height,
                    frame_timestamp_mono=vision_evt.timestamp_mono,
                    now_mono=now_mono,
                    pose_timestamp_mono=pos.local_timestamp_mono,
                    altitude_m=alt_m,
                    groundspeed_mps=gspd_now,
                    rollspeed_rad_s=att_now.rollspeed_rad_s if att_now else 0.0,
                    pitchspeed_rad_s=att_now.pitchspeed_rad_s if att_now else 0.0,
                    yawspeed_rad_s=att_now.yawspeed_rad_s if att_now else 0.0,
                )
            )
            self._last_frame_quality = fqual
            asgs_eng.record_observation(
                drone_north_m=cur_pt.north_m,
                drone_east_m=cur_pt.east_m,
                altitude_m=alt_m,
                roll_rad=att_now.roll_rad if att_now else 0.0,
                pitch_rad=att_now.pitch_rad if att_now else 0.0,
                yaw_rad=yaw_rad,
                timestamp_mono=vision_evt.timestamp_mono,
                quality=fqual,
                frame_width=vision_evt.frame_width,
                frame_height=vision_evt.frame_height,
                current_pos=cur_pt,
            )
            if vision_evt.tentative and vision_evt.box_ne is not None:
                cand_conf = vision_evt.box_state.candidate.confidence if vision_evt.box_state.candidate else 0.5
                asgs_eng.grid.mark_box_candidate(
                    vision_evt.box_ne[0],
                    vision_evt.box_ne[1],
                    confidence=cand_conf,
                    confirmed=False,
                    timestamp_mono=vision_evt.timestamp_mono,
                )
        if new_image and not self._staged_approach:
            self._last_detection_mono = vision_evt.timestamp_mono
        if self._staged_approach:
            if self._trial_observe(vision_evt, now_mono):
                self._movement.hold_position()
                self._grid_hint = None
                box = self._target_box_ne
                assert box is not None
                box_range = distance_ne_m(cur_pt, box)
                if asgs_eng is not None:
                    cand_c = vision_evt.box_state.candidate.confidence if (vision_evt and vision_evt.box_state.candidate) else 0.9
                    asgs_eng.grid.mark_box_candidate(
                        box.north_m, box.east_m, confidence=cand_c, confirmed=True, timestamp_mono=now_mono
                    )
                self._box_detected_mono = self._target_lock_mono = self._step_move_start_mono = now_mono
                self._box_coord_locked = True
                if self._trial:
                    self._qr_step_altitudes = list(self._settings.vision.qr_step_down_altitudes_m)
                else:
                    self._qr_step_altitudes = qr_trial.grid_scan_levels(
                        self._settings, alt_m,
                        box_range_m=box_range if planner.boundary.definition.grid_meta else None,
                    )
                    if not self._qr_step_altitudes:
                        if not self._trial and alt_m < qr_trial.scan_floor(self._settings):
                            self._resume_grid(now_mono, "Below the QR floor. Recovering search altitude.")
                            return
                        if not self._trial:
                            self._qr_step_altitudes = [qr_trial.scan_floor(self._settings)]
                        else:
                            self._trial_return("No valid scan height inside the configured limits.")
                            return
                self._qr_step_index = 0
                self._last_plan_status = planner.evaluate_status(cur_pt, 0.0, target_found=True)
                self._transition(
                    MissionState.BOX_DETECTED,
                    f"Box locked at N {box.north_m:.1f}, E {box.east_m:.1f} m | range {box_range:.1f} m | "
                    f"braking before approach to {self._qr_step_altitudes[0]:.1f} m scan height.",
                )
                return
            det_age_limit = qr_trial.MAX_IMAGE_AGE_S if self._trial else max(qr_trial.MAX_IMAGE_AGE_S, 1.5)
            det_stall_limit = (
                self._settings.mission.box_lost_timeout_s
                if self._trial
                else max(10.0, self._settings.mission.box_lost_timeout_s * 3.0)
            )
            if (self._last_detection_mono <= self._vision_after
                    or now_mono - self._last_detection_mono > det_age_limit):
                self._movement.hold_position()
                self._status_reason = "Waiting for fresh detector output."
                if now_mono - max(self._last_detection_mono, self._vision_after) > det_stall_limit:
                    self._trial_return("Detector unavailable during search.")
                return
            if self._recover_search_height:
                climb = self._settings.navigation.search_altitude_m - alt_m
                if climb > 0.15:
                    self._movement.command_velocity(0, 0, -min(0.5, self._settings.control.alt_kp * climb))
                    self._status_reason = "Recovering search altitude before resuming the grid."
                    return
                self._recover_search_height = False
                self._movement.hold_position()
                return
        elif (fresh_image and vision_evt is not None
              and vision_evt.box_state.confirmed and vision_evt.box_state.seen_in_current_frame):
            self._box_detected_mono = now_mono
            self._last_box_seen_mono = vision_evt.timestamp_mono
            self._last_ground_offset = vision_evt.ground_offset
            cand = vision_evt.box_state.candidate
            self._last_box_bbox = (cand.a3_sheet_bbox or cand.bbox) if cand else None
            lock_tag = "strong_confirm" if self._strong_box_confirmed else ("early_lock_2of5" if self._early_box_locked else "confirmed")
            if self._inspect:
                self._movement.hold_position()
                if not vision_evt.box_ne or not all(map(math.isfinite, vision_evt.box_ne)):
                    self._enter_failsafe("Confirmed target without reliable world projection")
                    return
                candidate_box = LocalPointNE(*vision_evt.box_ne)
                inner_clearance = self._boundary.signed_margin_distance_m(candidate_box.north_m, candidate_box.east_m)
                if self._inspect.orbit_count == 0:
                    direct_views = inspection.viewpoints(
                        self._settings, self._boundary, candidate_box, cur_pt, self._camera_calibration
                    )
                    if not direct_views:
                        required_clearance = self._inspect.clearance(self._settings.vision) + self._inspect.arrival_m
                        self._reject_infeasible_inspection(
                            snap,
                            candidate_box,
                            inner_clearance,
                            required_clearance,
                            reason="No safe direct inspection viewpoint inside geofence",
                        )
                        return
                    self._views = direct_views
                else:
                    required_clearance = self._inspect.orbit_radius_m + self._inspect.orbit_deviation_m
                    if inner_clearance < required_clearance:
                        self._reject_infeasible_inspection(snap, candidate_box, inner_clearance, required_clearance)
                        return
                self._inspection_rejected_info = None
                self._target_box_ne = self._initial_center = candidate_box
                self._target_lock_mono = now_mono
                self._box_coord_locked = True
                self._observations = {(0, 0): self._initial_center}
                self._transition(
                    MissionState.BOX_DETECTED,
                    f"Box detected [{lock_tag} {vision_evt.box_state.hits}/{vision_evt.box_state.window_size}] at {self._initial_center}. Braking.",
                )
                return
            locked = self._lock_or_refine_box_target(snap, vision_evt.ground_offset, now_mono, initial_lock=True)
            self._movement.hold_position()
            if not locked and vision_evt.ground_offset is not None:
                self._status_reason = "Rejected a box outside the geofence."
                return
            if locked and self._target_box_ne is not None and asgs_eng is not None:
                cand_c = cand.confidence if cand is not None else 0.9
                asgs_eng.grid.mark_box_candidate(
                    self._target_box_ne.north_m,
                    self._target_box_ne.east_m,
                    confidence=cand_c,
                    confirmed=True,
                    timestamp_mono=now_mono,
                )
            lock_note = (
                f" Locked box NE=({self._target_box_ne.north_m:.1f}, {self._target_box_ne.east_m:.1f})m."
                if (locked and self._target_box_ne is not None)
                else ""
            )
            self._transition(
                MissionState.BOX_DETECTED,
                f"Confirmed box detection (multi-frame cluster).{lock_note}",
            )
            return
        if self._inspect:
            age = now_mono - max(self._vision_after, self._last_detection_mono)
            if age > qr_trial.MAX_IMAGE_AGE_S:
                self._movement.hold_position()
                self._status_reason = "Waiting for fresh detector frames"
                if age > self._settings.mission.box_lost_timeout_s:
                    self._trial_return("Detector unavailable during search.")
                return
        if new_image and vision_evt is not None and vision_evt.tentative:
            self._tentative_hit_until_mono = now_mono + 3.0

        elapsed_s = now_mono - self._search_start_mono if self._search_start_mono is not None else 0.0
        # The watchdog already checks both reserves on every control tick,
        # including during approach. Do not bypass its grace on a single dip.
        bat = None if isinstance(self._failsafe_check, FailsafeWatchdog) else snap.battery
        status = planner.evaluate_status(
            current_pos=cur_pt,
            elapsed_search_s=elapsed_s,
            battery_voltage_v=bat.voltage_v if bat else None,
            battery_remaining_pct=bat.remaining_pct if bat else None,
            target_found=False,
            # ASGS tracks home return reserve explicitly; classic modes keep travel time separate.
            home_pos=self._home_pos if asgs_eng is not None else None,
        )
        self._last_plan_status = status

        if status.outcome == SearchOutcome.BUDGET_BATTERY_LOW:
            self._enter_failsafe(status.reason)
            return
        if (self._forward_grid and status.outcome == SearchOutcome.CONTINUE
                and self._check_grid_hint(vision_evt if new_image else None, now_mono, cur_pt, yaw_rad)):
            return
        if status.outcome == SearchOutcome.CONTINUE and status.next_waypoint is None:
            self._movement.hold_position()
            self._status_reason = status.reason
            return
        if (status.outcome in {SearchOutcome.COMPLETE_COVERAGE_REACHED, SearchOutcome.INCOMPLETE_COVERAGE}
                and now_mono < self._tentative_hit_until_mono):
            # The last covered cell may contain the first hit on the box.
            if self._final_check_until is None:
                self._final_check_until = now_mono + self._settings.mission.box_lost_timeout_s
            if now_mono < self._final_check_until:
                self._movement.hold_position()
                self._status_reason = "Checking a possible box at the end of the search."
                return
        if (
            status.outcome in {SearchOutcome.BUDGET_TIME_EXHAUSTED, SearchOutcome.COMPLETE_COVERAGE_REACHED}
            or status.next_waypoint is None
        ):
            self._movement.hold_position()
            self._transition(MissionState.RETURN_OR_LAND, status.reason)
            return

        wp = status.next_waypoint
        if self._trial and self._sweep_progress_rad < math.tau:
            if self._sweep_last_yaw is not None:
                self._sweep_progress_rad += math.remainder(yaw_rad - self._sweep_last_yaw, math.tau)
            self._sweep_last_yaw = yaw_rad
            speed = self._settings.control.max_yaw_rate_deg_s
            if elapsed_s > 1.5 * 360.0 / speed:
                self._trial_return("Initial yaw sweep did not complete.")
                return
            if self._sweep_progress_rad < math.tau:
                self._status_reason = f"QR trial scanning from hover | {math.degrees(self._sweep_progress_rad):.0f} of 360 deg"
                self._movement.set_yaw_rate(math.radians(speed))
                return
            self._status_reason = "QR trial searching along parallel strips."
        if asgs_eng is not None and not self._trial:
            asgs_cmd = planner.compute_asgs_guidance(cur_pt, yaw_rad, now_mono)
            if asgs_cmd is None:
                self._movement.hold_position()
                self._transition(MissionState.RETURN_OR_LAND, status.reason)
                return
            asgs_speed = (
                min(asgs_cmd.cruise_speed_mps, 1.0)
                if now_mono < self._tentative_hit_until_mono
                else asgs_cmd.cruise_speed_mps
            )
            outcome = self._movement.fly_toward_ne(
                target_north_m=asgs_cmd.target_north_m,
                target_east_m=asgs_cmd.target_east_m,
                target_alt_m=asgs_cmd.target_alt_m,
                cruise_speed_mps=asgs_speed,
                yaw_toward_target=False,
                target_yaw_rad=asgs_cmd.target_yaw_rad,
            )
            cov_pct_now = asgs_eng.grid.get_metrics()["reliable_coverage_pct"]
            if outcome.boundary_blocked or (not outcome.sent and not outcome.rate_limited):
                self._status_reason = f"{asgs_cmd.note} | {cov_pct_now:.1f}% clear | Blocked: {outcome.reason}"
            elif outcome.sent:
                spd_out = math.hypot(outcome.vx_fwd_mps, outcome.vy_right_mps)
                self._status_reason = f"{asgs_cmd.note} | {cov_pct_now:.1f}% clear | Commanded {spd_out:.2f} m/s"
            return

        cmd_speed = (
            min(self._settings.navigation.search_speed_mps or 2.0, 1.0)
            if now_mono < self._tentative_hit_until_mono
            else self._settings.navigation.search_speed_mps
        )
        distance = distance_ne_m(cur_pt, wp.as_point())
        leg = "Detour" if wp.connector else "Revisit" if wp.is_revisit else planner.strategy
        progress = f"{leg} | WP {status.waypoints_completed + 1}/{status.total_waypoints} | {distance:.1f} m to go"
        if self._boundary:
            if not self._boundary.is_segment_safe(cur_pt, wp.as_point()):
                self._movement.hold_position()
                self._status_reason = f"{progress} | Holding: path crosses the safe grid boundary."
                return
            if status.waypoints_completed != previous_wp and (wp.view_yaw_rad is None or wp.is_revisit):
                # Drop the old strip velocity before slewing into the next leg.
                self._movement.hold_position()
                self._status_reason = f"{progress} | Braking at search turn."
                return
        outcome = self._movement.fly_toward_ne(
            target_north_m=wp.north_m,
            target_east_m=wp.east_m,
            target_alt_m=wp.altitude_m,
            cruise_speed_mps=cmd_speed,
            yaw_toward_target=self._staged_approach or bool(self._inspect),
            target_yaw_rad=planner.grid_scan_yaw(cur_pt, wp) if self._forward_grid or self._inspect else wp.view_yaw_rad,
        )
        if outcome.boundary_blocked or (not outcome.sent and not outcome.rate_limited):
            self._status_reason = f"{progress} | Blocked: {outcome.reason}"
        elif outcome.sent:
            speed = math.hypot(outcome.vx_fwd_mps, outcome.vy_right_mps)
            slow = " | checking possible box" if now_mono < self._tentative_hit_until_mono else ""
            self._status_reason = f"{progress} | Commanded {speed:.2f} m/s{slow}"

    def _step_box_detected(self, snap: TelemetrySnapshot, now_mono: float) -> None:
        self._movement.hold_position()
        if self._remote_hold_active:
            return
        vision_evt: VisionDetectionEvent | None = _latest_from_queue(self._vision_queue)
        if self._staged_approach:
            self._trial_observe(vision_evt, now_mono)
        elif vision_evt is not None and vision_evt.box_state.seen_in_current_frame:
            self._last_box_seen_mono = vision_evt.timestamp_mono
            self._last_ground_offset = vision_evt.ground_offset
            cand = vision_evt.box_state.candidate
            self._last_box_bbox = (cand.a3_sheet_bbox or cand.bbox) if cand else self._last_box_bbox
            self._lock_or_refine_box_target(snap, vision_evt.ground_offset, now_mono, initial_lock=not self._box_coord_locked)

        if not self._box_coord_locked and (now_mono - self._last_box_seen_mono) > self._settings.mission.box_lost_timeout_s:
            self._box_tracker.reset()
            self._box_verifier.reset()
            self._transition(MissionState.SEARCHING, "Lost box during settle; resuming search.")
            return

        if (self._box_detected_mono is not None
                and now_mono - self._box_detected_mono >= self._settings.mission.box_settle_s):
            msg = ("Turning toward the locked box for a close QR scan."
                   if self._box_coord_locked else "Settled after detection. Aligning over box.")
            self._transition(MissionState.TARGET_ALIGNMENT, msg)

    def _edge_guidance(
        self, cmd: qr_trial.Guidance, pos: LocalPointNE, yaw: float,
        height: float, level: float, distance: float,
    ) -> qr_trial.Guidance:
        """Keep a visible edge target in view without driving into the flight margin."""
        if self._trial or cmd.forward_mps <= 0 or self._boundary is None:
            return cmd
        cfg = self._settings
        for scale in (1.0, 0.5, 0.25, 0.125):
            speed = cmd.forward_mps * scale
            if self._boundary.will_motion_stay_safe(
                pos.north_m, pos.east_m, speed * math.cos(yaw), speed * math.sin(yaw),
                cfg.control.boundary_lookahead_s,
            ):
                return dataclasses.replace(cmd, forward_mps=speed)
        # At the edge, keep the current standoff. Descend vertically only
        # when the box will remain in the usable image at the next height.
        view = CameraFootprint.project(cfg.camera, level - cfg.vision.box_height_m,
                                       cfg.navigation.footprint_usable_ratio, cfg.vision.camera_pitch_deg)
        if not view.contains(distance, 0):
            self._qr_step_altitudes = self._qr_step_altitudes[:self._qr_step_index] + [height]
            return qr_trial.Guidance("scan")
        if height - level <= 0.10:
            return qr_trial.Guidance("scan")
        return qr_trial.Guidance("descend", down_mps=min(0.25, cfg.control.alt_kp * (height - level)))

    def _step_trial_alignment(self, snap: TelemetrySnapshot, now: float) -> None:
        mission = self._settings.mission
        self._trial_observe(_latest_from_queue(self._vision_queue), now)
        box, pos, att = self._target_box_ne, snap.position, snap.attitude
        if self._step_move_start_mono is None or now - self._step_move_start_mono > mission.approach_timeout_s:
            if self._trial:
                self._trial_return("QR approach timed out.")
            else:
                self._resume_grid(now, "QR approach timed out; resuming search.")
            return
        img_age_limit = qr_trial.MAX_IMAGE_AGE_S
        box_visible_fresh = bool(self._trial_visible and 0 <= now - self._last_box_seen_mono <= img_age_limit)
        if not box_visible_fresh:
            self._movement.hold_position()
            self._aligned_since = self._stationary_since = None
            self._status_reason = "Holding to reacquire the same box."
            if now - max(self._last_box_seen_mono, self._vision_after) > mission.box_lost_timeout_s:
                if not self._trial and now - self._last_detection_mono <= img_age_limit:
                    self._resume_grid(now, "Box lost with detector running. Resuming search.")
                else:
                    self._trial_return("Box lost. Ending the approach.")
            return
        assert box and pos and att and pos.north_m is not None and pos.east_m is not None
        assert pos.relative_alt_m is not None
        dn, de = box.north_m - pos.north_m, box.east_m - pos.east_m
        bearing = math.atan2(de, dn)
        error = math.remainder(bearing - att.yaw_rad, 2 * math.pi)
        ref_mono = self._last_box_seen_mono
        if abs(error) > qr_trial.HEADING_TOLERANCE_RAD:
            self._aligned_since = None
        elif self._aligned_since is None:
            self._aligned_since = ref_mono
        # Measure alignment dwell in camera time when visually tracking so one cached image cannot satisfy it.
        dwell = ref_mono - self._aligned_since if self._aligned_since is not None else 0.0
        level = self._qr_step_altitudes[self._qr_step_index]
        distance = math.hypot(dn, de)
        floor = qr_trial.scan_floor(self._settings)
        # In normal outdoor missions, a tiny baro dip below floor must gently climb back, never abort and land!
        if not self._trial and pos.relative_alt_m < floor and distance > 0:
            climb = min(0.35, self._settings.control.alt_kp * (level - pos.relative_alt_m))
            self._movement.command_velocity(0.0, 0.0, -climb, 0.0, use_yaw_rate=False)
            self._status_reason = f"Box {distance:.2f} m away | climbing back to {level:.1f} m scan floor."
            return
        cmd = qr_trial.guide(self._settings, pos.relative_alt_m, level, distance, error, dwell)
        current = LocalPointNE(pos.north_m, pos.east_m)
        cmd = self._edge_guidance(cmd, current, att.yaw_rad, pos.relative_alt_m, level, distance)
        level = self._qr_step_altitudes[self._qr_step_index]
        approach = self._compute_approach_point_ne(box, bearing, level)
        if (distance_ne_m(box, approach) > distance
                or (self._boundary and not self._boundary.is_segment_safe(current, approach))):
            approach = current
        with self._nav_lock:
            self._target_approach_ne = approach
            self._target_approach_yaw_rad = bearing
        progress = f"Box {distance:.2f} m away | scan height {level:.1f} m"
        if cmd.phase == "stop":
            if self._trial:
                self._trial_return("QR height or range invalid.")
            else:
                self._movement.hold_position()
                self._qr_scan_in_progress = False
                self._trial_scan_started = now
                self._transition(
                    MissionState.QR_SCANNING,
                    f"At locked box pose ({pos.relative_alt_m:.2f} m, range {distance:.2f} m). Scanning QR.",
                )
            return
        if cmd.phase == "scan":
            self._movement.hold_position()
            self._status_reason = f"{progress} | Settling for QR capture."
            if not self._stationary(snap):
                self._stationary_since = None
            elif self._stationary_since is None:
                self._stationary_since = now
            elif ref_mono - self._stationary_since >= qr_trial.SETTLE_S:
                _latest_from_queue(self._qr_queue)
                self._qr_scan_in_progress = False
                self._trial_scan_started = now
                self._transition(MissionState.QR_SCANNING,
                                 f"Stationary at {pos.relative_alt_m:.2f} m. Reading QR from {distance:.2f} m away.")
            return
        self._stationary_since = None
        outcome = self._movement.command_velocity(
            cmd.forward_mps, 0.0, cmd.down_mps, cmd.yaw_rate_rad_s, use_yaw_rate=True,
            immediate_stop=cmd.phase == "turn",
        )
        if outcome.boundary_blocked:
            if self._trial:
                self._trial_return("QR approach blocked by geofence.")
            else:
                # Never abort/land when reaching the geofence edge near the box: hover & scan QR from here!
                self._movement.hold_position()
                self._qr_scan_in_progress = False
                self._trial_scan_started = now
                self._transition(
                    MissionState.QR_SCANNING,
                    f"Reached geofence edge near locked box ({distance:.2f} m away). Scanning QR from safe edge.",
                )
        elif not outcome.sent and not outcome.rate_limited:
            self._status_reason = f"QR approach blocked: {outcome.reason}"
        elif cmd.phase == "turn":
            self._status_reason = f"{progress} | Aligning heading {math.degrees(error):+.1f} deg."
        else:
            self._status_reason = (f"{progress} | Commanded forward {outcome.vx_fwd_mps:.2f}, "
                                   f"down {outcome.vz_down_mps:.2f} m/s")

    def _step_target_alignment(self, snap: TelemetrySnapshot, now_mono: float) -> None:
        if self._remote_hold_active:
            self._movement.hold_position()
            return

        if self._staged_approach:
            self._step_trial_alignment(snap, now_mono)
            return

        if self._start_early_burst(now_mono):
            return

        fresh_seen = False
        vision_evt: VisionDetectionEvent | None = _latest_from_queue(self._vision_queue)
        if vision_evt is not None and vision_evt.box_state.seen_in_current_frame:
            fresh_seen = True
            self._last_box_seen_mono = vision_evt.timestamp_mono
            self._last_ground_offset = vision_evt.ground_offset
            cand = vision_evt.box_state.candidate
            self._last_box_bbox = (cand.a3_sheet_bbox or cand.bbox) if cand else self._last_box_bbox
            self._lock_or_refine_box_target(snap, vision_evt.ground_offset, now_mono, initial_lock=not self._box_coord_locked)

        if isinstance(self._camera, FastCamera) and self._last_box_bbox is not None:
            self._camera.set_metering_roi(
                self._last_box_bbox,
                highlight_clip_pct=self._settings.vision.qr_box_highlight_clip_pct,
            )

        alt_m = self._current_alt_m(snap)
        target_alt = self._current_qr_target_alt_m(snap)
        vz_down = 0.0
        alt_aligned = True
        if target_alt is not None and alt_m is not None:
            alt_err = target_alt - alt_m
            alt_aligned = abs(alt_err) <= self._settings.mission.align_tolerance_m
            vz_down = -self._settings.control.alt_kp * alt_err

        # If a fresh nadir visual hit is already within alignment tolerance, begin QR scan immediately
        offset = self._last_ground_offset
        if (
            fresh_seen
            and offset is not None
            and offset.horizontal_distance_m <= self._settings.mission.align_tolerance_m
            and alt_aligned
        ):
            self._movement.hold_position()
            self._qr_scan_in_progress = False
            self._pending_qr_event = None
            _latest_from_queue(self._qr_queue)
            self._transition(
                MissionState.QR_SCANNING,
                f"Aligned within {offset.horizontal_distance_m:.2f}m; starting non-blocking QR scan.",
            )
            return

        # Do not descend on old coordinates or move toward an expired observation.
        if not 0 <= now_mono - self._last_box_seen_mono <= qr_trial.MAX_IMAGE_AGE_S:
            self._movement.hold_position()
            if now_mono - self._last_box_seen_mono > self._settings.mission.box_lost_timeout_s:
                self._resume_grid(now_mono, "Lost visual target. Resuming search.")
            return
        pos = snap.position
        with self._nav_lock:
            locked = self._box_coord_locked
            box_ne = self._target_box_ne
            approach_ne = self._target_approach_ne
            move_start_mono = self._step_move_start_mono or self._target_lock_mono

        if locked and box_ne is not None and approach_ne is not None and pos is not None and pos.north_m is not None and pos.east_m is not None:
            cur_pt = LocalPointNE(pos.north_m, pos.east_m)
            dist_to_approach = distance_ne_m(cur_pt, approach_ne)
            if dist_to_approach <= self._settings.mission.align_tolerance_m and alt_aligned:
                self._movement.hold_position()
                self._qr_scan_in_progress = False
                self._pending_qr_event = None
                _latest_from_queue(self._qr_queue)
                self._transition(
                    MissionState.QR_SCANNING,
                    f"Reached locked QR viewing point ({dist_to_approach:.2f}m from target, box NE=({box_ne.north_m:.1f},{box_ne.east_m:.1f})m); starting QR scan.",
                )
                return

            if move_start_mono is not None and (now_mono - move_start_mono) > float(self._settings.mission.approach_timeout_s):
                self._clear_box_target_lock()
                self._box_tracker.reset()
                self._box_verifier.reset()
                self._movement.hold_position()
                self._transition(MissionState.SEARCHING, "Timed out approaching locked box coordinates; resuming search.")
                return

            dn = approach_ne.north_m - cur_pt.north_m
            de = approach_ne.east_m - cur_pt.east_m
            yaw_rad = snap.attitude.yaw_rad if snap.attitude is not None else 0.0
            desired_speed = min(self._settings.mission.align_max_speed_mps, self._settings.mission.align_kp * dist_to_approach)
            if dist_to_approach > 1e-4:
                vn = desired_speed * (dn / dist_to_approach)
                ve = desired_speed * (de / dist_to_approach)
            else:
                vn, ve = 0.0, 0.0
            cos_y, sin_y = math.cos(yaw_rad), math.sin(yaw_rad)
            vx = vn * cos_y + ve * sin_y
            vy = -vn * sin_y + ve * cos_y

            # Keep forward-pitched (45 deg) camera aimed straight at the locked box during approach
            yaw_rate = 0.0
            use_yaw = False
            if abs(self._settings.vision.camera_pitch_deg) > 1.0:
                bn_err = box_ne.north_m - cur_pt.north_m
                be_err = box_ne.east_m - cur_pt.east_m
                if math.hypot(bn_err, be_err) > 0.35:
                    desired_yaw = math.atan2(be_err, bn_err)
                    yaw_err = math.atan2(math.sin(desired_yaw - yaw_rad), math.cos(desired_yaw - yaw_rad))
                    yaw_rate = self._settings.control.yaw_kp * yaw_err
                    use_yaw = True

            self._movement.command_velocity(
                vx_fwd_mps=vx,
                vy_right_mps=vy,
                vz_down_mps=vz_down,
                yaw_rate_rad_s=yaw_rate,
                use_yaw_rate=use_yaw,
            )
            return

        # Legacy pixel-only fallback when local NED position is unavailable
        if (now_mono - self._last_box_seen_mono) > self._settings.mission.box_lost_timeout_s:
            self._box_tracker.reset()
            self._box_verifier.reset()
            self._movement.hold_position()
            self._transition(MissionState.SEARCHING, "Box lost during alignment; resuming search.")
            return

        if offset is None:
            self._movement.hold_position()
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

    def _retry_stationary_scan(self, now: float, reason: str) -> bool:
        """Reacquire and settle on the same box before another independent burst."""
        if self._trial or self._level_retries + 1 >= self._settings.mission.qr_max_scan_attempts:
            return False
        self._level_retries += 1
        self._vision_after = self._step_move_start_mono = now
        self._trial_visible = False
        self._aligned_since = self._stationary_since = None
        self._trial_scan_started = None
        self._transition(MissionState.TARGET_ALIGNMENT, f"{reason} Reacquiring at the same scan height.")
        return True

    def _inspection_ready(self, snap, now):
        cfg, safety = self._inspect, self._settings.safety
        if self._remote_hold_active:
            self._movement.hold_position()
            self._aligned_since = None
            if self._qr_scan_in_progress:
                self._scan_epoch += 1
                self._qr_scan_in_progress = False
            return False
        if (not self._trial_pose_valid(snap) or self._navigation_blocker(snap)
                or not self._evaluate_telemetry_freshness(snap)[2]
                or not 0 <= snap.ekf.pos_horiz_variance <= cfg.max_ekf_variance):
            self._movement.hold_position()
            self._aligned_since = None
            if self._qr_scan_in_progress:
                self._scan_epoch += 1
                self._qr_scan_in_progress = False
            self._status_reason = "Holding for reliable telemetry and position inside geofence."
            if self._pose_missing_since is None:
                self._pose_missing_since = now
            elif now - self._pose_missing_since >= safety.telemetry_stale_timeout_s:
                self._enter_failsafe(self._status_reason)
            return False
        self._pose_missing_since = None
        if not safety.min_altitude_m <= snap.position.relative_alt_m <= safety.max_altitude_m:
            raise ValueError("Altitude outside limits")
        if self._state != MissionState.SEARCHING:
            if not self._box_coord_locked or not self._target_box_ne:
                raise ValueError("Missing inspection target")
            if self._state in (MissionState.QR_SCANNING, MissionState.RESULT_VALIDATION, MissionState.MISSION_COMPLETE):
                if cfg.orbit_count == 0:
                    if not self._view:
                        raise ValueError("Missing direct inspection viewpoint")
                elif not self._orbit or not self._orbit.complete(cfg.orbit_count, cfg) or self._scatter is None or not self._view:
                    raise ValueError("Missing two-orbit inspection proof")
            if self._state in (MissionState.ORBIT_1, MissionState.ORBIT_2):
                if now - self._orbit.started > cfg.orbit_timeout_s:
                    raise ValueError("Two-orbit timeout")
            elif self._state != MissionState.QR_SCANNING:
                if now - self._transitions[-1].timestamp_mono > self._settings.mission.approach_timeout_s:
                    raise ValueError(f"{self._state.value} timed out")
        return True

    def _inspection_tolerances(self, *, in_capture: bool = False) -> tuple[float, float, float, float, float]:
        """Return (horiz_m, vert_m, yaw_rad, max_vh_mps, max_vv_mps) for inspection hover gating.

        Strategy C direct inspection (orbit_count == 0) uses realistic outdoor GPS/baro/wind
        hover tolerances with hysteresis during active capture while keeping all geofence and
        collision-clearance checks unchanged.
        """
        cfg = self._inspect
        if cfg is not None and cfg.orbit_count == 0:
            h_m = max(cfg.arrival_m, 0.50)
            v_m = max(cfg.arrival_m, 0.35)
            yaw_r = math.radians(12.0)
            vh = 0.35
            vv = 0.25
            if in_capture:
                # Hysteresis band so normal outdoor hover jitter does not abort an in-progress burst.
                return h_m * 1.5, v_m * 1.5, yaw_r * 1.5, 0.55, 0.35
            return h_m, v_m, yaw_r, vh, vv
        return cfg.arrival_m, cfg.arrival_m, qr_trial.HEADING_TOLERANCE_RAD, 0.20, 0.15

    def _hover_stationary(self, snap: TelemetrySnapshot, max_vh_mps: float, max_vv_mps: float) -> bool:
        p = snap.position
        return bool(
            p and p.vn_mps is not None and p.ve_mps is not None and p.vd_mps is not None
            and math.hypot(p.vn_mps, p.ve_mps) <= max_vh_mps and abs(p.vd_mps) <= max_vv_mps
        )

    def _move_inspection(self, snap, goal, height, yaw):
        cfg, p = self._inspect, snap.position
        here = LocalPointNE(p.north_m, p.east_m)
        if not inspection.safe_leg(self._boundary, here, goal, self._target_box_ne,
                                   cfg.clearance(self._settings.vision)):
            raise ValueError("Unsafe leg near box or geofence")
        h_tol, v_tol, yaw_tol, max_vh, max_vv = self._inspection_tolerances(
            in_capture=bool(self._aligned_since is not None)
        )
        dist_m = distance_ne_m(here, goal)
        alt_err = abs(height - p.relative_alt_m)
        yaw_err = abs(math.remainder(yaw - snap.attitude.yaw_rad, math.tau))
        stat_ok = self._hover_stationary(snap, max_vh, max_vv)
        at_goal = dist_m <= h_tol and alt_err <= v_tol and yaw_err <= yaw_tol and stat_ok
        if at_goal:
            self._movement.hold_position()
            return True
        result = self._movement.fly_toward_ne(goal.north_m, goal.east_m, height,
                                              cfg.approach_speed_mps, target_yaw_rad=yaw)
        self._check_motion(result)
        return False

    @staticmethod
    def _check_motion(result):
        if result.boundary_blocked or not (result.sent or result.rate_limited):
            raise ValueError(f"Inspection motion blocked: {result.reason}")

    def _reject_infeasible_inspection(
        self,
        snap: TelemetrySnapshot,
        center: LocalPointNE,
        inner_clearance_m: float,
        required_clearance_m: float,
        reason: str = "Inspection circle does not fit inside geofence",
    ) -> None:
        """Pause safely and record INSPECTION_REJECTED without triggering FAILSAFE/LAND or operator HOLD."""
        self._movement.hold_position()
        obj_id = None
        if self._object_registry is not None:
            try:
                from mission.object_registry import CAT_INSPECTION_TARGET, INSP_MANUAL_REVIEW, GroundEstimate
                rec = self._object_registry.register_detection(
                    object_class="box",
                    category=CAT_INSPECTION_TARGET,
                    confidence=0.0,
                    ground=GroundEstimate(
                        local_north_m=center.north_m,
                        local_east_m=center.east_m,
                        latitude=None,
                        longitude=None,
                        ground_elevation_m=0.0,
                        uncertainty_m=0.0,
                        range_m=0.0,
                    ),
                )
                obj_id = rec.object_id
                rec.inspection_status = INSP_MANUAL_REVIEW
                rec.qr_status = "INSPECTION_REJECTED"
                with self._object_registry._lock:  # persist immediately
                    self._object_registry._save_locked()
            except Exception:
                LOGGER.exception("Failed recording INSPECTION_REJECTED in object registry.")
        msg = (
            f"INSPECTION_REJECTED: target_id={obj_id or 'unknown'} "
            f"inner_clearance_m={inner_clearance_m:.2f} required_clearance_m={required_clearance_m:.2f} "
            f"reason={reason}"
        )
        LOGGER.warning("%s", msg)
        self._status_reason = msg
        self._inspection_rejected_info = {
            "target_id": obj_id or "unknown",
            "inner_clearance_m": round(float(inner_clearance_m), 2),
            "required_clearance_m": round(float(required_clearance_m), 2),
            "reason": reason,
            "timestamp_mono": time.monotonic(),
        }
        self._clear_box_target_lock()
        # Safe internal pause only (never LAND, never operator HOLD, never blind resume, never MISSION_COMPLETE).
        if self._state in INSPECTION_STAGES or self._state == MissionState.BOX_DETECTED:
            self._transition(MissionState.SEARCHING, msg)

    def _step_inspection(self, snap, now):
        cfg, p, box = self._inspect, snap.position, self._target_box_ne
        here = LocalPointNE(p.north_m, p.east_m)
        yaw = inspection.bearing(here, box) - math.radians(self._settings.vision.camera_yaw_offset_deg)
        event = _latest_from_queue(self._vision_queue)
        if self._state == MissionState.BOX_DETECTED:
            self._movement.hold_position()
            if self._stationary(snap) and now - self._box_detected_mono >= self._settings.mission.box_settle_s:
                self._transition(MissionState.TARGET_LOCK, f"Target locked at {box}")
        elif self._state == MissionState.TARGET_LOCK:
            self._movement.hold_position()
            if cfg.orbit_count == 0:
                self._views = inspection.viewpoints(
                    self._settings, self._boundary, box, here, self._camera_calibration
                )
                if not self._views:
                    inner_clearance = self._boundary.signed_margin_distance_m(box.north_m, box.east_m)
                    required_clearance = cfg.clearance(self._settings.vision) + cfg.arrival_m
                    self._reject_infeasible_inspection(
                        snap,
                        box,
                        inner_clearance,
                        required_clearance,
                        reason="No safe direct inspection viewpoint inside geofence",
                    )
                    return
                self._scatter = 0.0
                self._inliers = 1
                self._transition(
                    MissionState.QR_VIEWPOINT_CALCULATION,
                    f"Direct inspection selected ({len(self._views)} safe viewpoints inside geofence)",
                )
                return
            try:
                self._target_approach_ne = inspection.approach(self._settings, self._boundary, here, box)
            except inspection.InspectionGeometryError as exc:
                self._reject_infeasible_inspection(snap, box, exc.inner_clearance_m, exc.required_clearance_m)
                return
            self._transition(MissionState.TARGET_APPROACH, f"Approaching box from {distance_ne_m(here, box):.1f} m")
        elif self._state == MissionState.TARGET_APPROACH:
            if not self._move_inspection(snap, self._target_approach_ne, cfg.orbit_altitude_m, yaw):
                return
            if not self._entry_leg and cfg.standoff_m != cfg.orbit_radius_m:
                self._entry_leg = True
                self._target_approach_ne = inspection.circle(box, cfg.orbit_radius_m, inspection.bearing(box, here))
                return
            try:
                inspection.approach(self._settings, self._boundary, here, box)
            except inspection.InspectionGeometryError as exc:
                self._reject_infeasible_inspection(snap, box, exc.inner_clearance_m, exc.required_clearance_m)
                return
            self._orbit = inspection.Orbit(box, here, p.local_timestamp_mono, now)
            self._transition(MissionState.ORBIT_1, "Orbit 1 of 2")
        elif self._state in (MissionState.ORBIT_1, MissionState.ORBIT_2):
            lap = 1 if self._state == MissionState.ORBIT_1 else 2
            self._orbit.update(here, p.local_timestamp_mono, self._settings)
            if abs(p.relative_alt_m - cfg.orbit_altitude_m) > cfg.orbit_deviation_m:
                raise ValueError("Orbit height deviation")
            if (event and event.box_ne and event.box_state.seen_in_current_frame
                    and event.box_state.confirmed and event.timestamp_mono > self._last_box_seen_mono
                    and 0 <= now - event.timestamp_mono <= qr_trial.MAX_IMAGE_AGE_S):
                estimate = LocalPointNE(*event.box_ne)
                if distance_ne_m(estimate, box) <= cfg.position_allowance_m:
                    # One vote per 15-degree sector per pass limits dwell bias.
                    sector = int((inspection.bearing(box, here) % math.tau) * 24 / math.tau)
                    self._observations[lap, sector] = estimate
                    self._last_box_seen_mono = event.timestamp_mono
            if self._orbit.complete(lap, cfg):
                if lap == 2:
                    self._movement.hold_position()
                    self._transition(MissionState.CENTER_REFINEMENT, "Both orbits measured. Refining box center.")
                    return
                self._transition(MissionState.ORBIT_2, "Orbit 2 of 2")
            ctrl, heading = self._settings.control, snap.attitude.yaw_rad
            vn, ve, omega = self._orbit.velocity(here, cfg, ctrl.pos_kp)
            c, s = math.cos(heading), math.sin(heading)
            self._check_motion(self._movement.command_velocity(
                vn*c + ve*s, ve*c - vn*s, ctrl.alt_kp * (p.relative_alt_m - cfg.orbit_altitude_m),
                omega + ctrl.yaw_kp * math.remainder(yaw - heading, math.tau), use_yaw_rate=True))
        elif self._state == MissionState.CENTER_REFINEMENT:
            self._movement.hold_position()
            if not self._stationary(snap):
                return
            if len({sector for lap, sector in self._observations if lap}) < 2:
                raise ValueError("Insufficient distinct inspection views")
            self._target_box_ne, self._scatter, self._inliers = inspection.refine(
                box, self._observations.values(), cfg)
            self._transition(MissionState.QR_VIEWPOINT_CALCULATION,
                             f"Refined center {self._target_box_ne}, scatter {self._scatter:.2f} m")
        else:
            self._movement.hold_position()
            self._views = inspection.viewpoints(self._settings, self._boundary, box, here, self._camera_calibration)
            if not self._views:
                self._trial_return("No safe QR viewpoint with this mount, altitude and pixel threshold.")
                return
            self._select_view(now)
            self._transition(MissionState.QR_SCANNING, "Aligning camera with QR")

    def _select_view(self, now):
        self._view = self._views.pop(0)
        self._target_approach_ne = self._view.position
        self._attempt_started = now
        self._unframed_since = None
        self._aligned_since = None
        self._actual_view = None
        self._scan_epoch += 1
        self._qr_scan_in_progress = False
        self._trial_scan_started = None
        _latest_from_queue(self._qr_queue)
        LOGGER.info("QR viewpoint %s", self._view)

    def _retry_view(self, here, now, reason):
        cfg = self._inspect
        self._qr_attempts += 1
        self._scan_epoch += 1
        self._views = [v for v in self._views if inspection.safe_leg(
            self._boundary, here, v.position, self._target_box_ne, cfg.clearance(self._settings.vision))]
        if (self._qr_attempts >= self._settings.mission.qr_max_scan_attempts
                or self._qr_attempts > cfg.max_adjustments or not self._views):
            self._trial_return(f"QR unreadable after bounded attempts. {reason}")
            return
        # Edge loss or blur favours extra framing margin. Decode misses
        # favour high pixel density and lower foreshortening.
        if reason in ("LOW_SHARPNESS", "ROI_CLIPPED", "Alignment lost"):
            self._views.sort(key=lambda v: v.edge, reverse=True)
        elif reason != "CONFLICT_OR_INVALID":
            self._views.sort(key=lambda v: v.pixels * min(1., v.edge / (2*cfg.edge_margin_ratio))
                             * math.cos(math.radians(v.incidence_deg)), reverse=True)
        self._select_view(now)
        self._status_reason = f"{reason}. Adjusting QR viewpoint."
        LOGGER.info("%s", self._status_reason)

    def _scan_view(self, snap, now):
        p, view = snap.position, self._view
        here = LocalPointNE(p.north_m, p.east_m)
        direct_mode = bool(self._inspect and self._inspect.orbit_count == 0)
        h_tol, v_tol, yaw_tol, max_vh, max_vv = self._inspection_tolerances(
            in_capture=bool(self._qr_scan_in_progress or self._aligned_since is not None)
        )
        dist_m = distance_ne_m(here, view.position)
        alt_err = abs(p.relative_alt_m - view.altitude)
        yaw_err_rad = abs(math.remainder(view.yaw - snap.attitude.yaw_rad, math.tau))
        vh_mps = math.hypot(p.vn_mps or 0.0, p.ve_mps or 0.0)
        vv_mps = abs(p.vd_mps or 0.0)
        stat_ok = self._hover_stationary(snap, max_vh, max_vv)

        def _update_diag(ready: bool, unsat: list[str], proj_ok: bool) -> None:
            self._qr_capture_diag = {
                "capture_ready": ready,
                "unsatisfied_conditions": unsat,
                "dist_to_view_m": round(dist_m, 3),
                "dist_limit_m": round(h_tol, 3),
                "alt_err_m": round(alt_err, 3),
                "alt_limit_m": round(v_tol, 3),
                "yaw_err_deg": round(math.degrees(yaw_err_rad), 1),
                "yaw_limit_deg": round(math.degrees(yaw_tol), 1),
                "speed_h_mps": round(vh_mps, 3),
                "speed_v_mps": round(vv_mps, 3),
                "projection_ok": proj_ok,
                "settle_elapsed_s": round(now - self._aligned_since, 2) if self._aligned_since is not None else 0.0,
                "settle_required_s": round(self._settings.mission.box_settle_s, 2),
                "last_worker_error": self._qr_capture_diag.get("last_worker_error"),
            }

        if now - self._attempt_started >= self._settings.mission.approach_timeout_s:
            self._movement.hold_position()
            _update_diag(False, ["approach_timeout"], False)
            self._retry_view(here, now, "Alignment lost")
            return
        if not self._qr_scan_in_progress:
            if not self._move_inspection(snap, view.position, view.altitude, view.yaw):
                self._aligned_since = self._unframed_since = None
                unsat = []
                if dist_m > h_tol:
                    unsat.append(f"dist={dist_m:.2f}m>{h_tol:.2f}m")
                if alt_err > v_tol:
                    unsat.append(f"alt_err={alt_err:.2f}m>{v_tol:.2f}m")
                if yaw_err_rad > yaw_tol:
                    unsat.append(f"yaw_err={math.degrees(yaw_err_rad):.1f}deg>{math.degrees(yaw_tol):.1f}deg")
                if not stat_ok:
                    unsat.append(f"vel={vh_mps:.2f}/{vv_mps:.2f}mps")
                _update_diag(False, unsat or ["approaching_viewpoint"], False)
                return
        else:
            self._movement.hold_position()
        actual = inspection.project(self._settings, self._target_box_ne, here, p.relative_alt_m,
                                    snap.attitude, self._camera_calibration)
        if actual is None and direct_mode:
            # In outdoor wind-hold hover, transient pitch/roll tilt can momentarily push the
            # projected corner past edge_margin_ratio; fall back to level-hover projection so
            # burst capture is not blocked when geometrically within the camera FOV.
            actual = inspection.project(self._settings, self._target_box_ne, here, p.relative_alt_m,
                                        None, self._camera_calibration)
        unsat = []
        if not actual:
            unsat.append("projection_out_of_fov")
        if not stat_ok:
            unsat.append(f"vel={vh_mps:.2f}/{vv_mps:.2f}mps>{max_vh:.2f}/{max_vv:.2f}")
        if dist_m > h_tol:
            unsat.append(f"dist={dist_m:.2f}m>{h_tol:.2f}m")
        if alt_err > v_tol:
            unsat.append(f"alt_err={alt_err:.2f}m>{v_tol:.2f}m")
        if unsat:
            self._aligned_since = None
            _update_diag(False, unsat, bool(actual))
            # The braking pitch transient may put the QR beyond the image
            # edge. Wait for level hover, but never keep a burst across motion.
            if self._unframed_since is None:
                self._unframed_since = now
            if self._qr_scan_in_progress or now - self._unframed_since >= self._settings.mission.box_lost_timeout_s:
                self._retry_view(here, now, "Alignment lost")
            return
        self._unframed_since = None
        if self._aligned_since is None:
            self._aligned_since = now
        if now - self._aligned_since < self._settings.mission.box_settle_s:
            _update_diag(
                False,
                [f"settling={now - self._aligned_since:.2f}s/{self._settings.mission.box_settle_s:.2f}s"],
                True,
            )
            return
        _update_diag(True, [], True)
        if not self._qr_scan_in_progress:
            self._actual_view = actual
            self._last_box_bbox = actual.roi
            self._trial_scan_started = now
            self._status_reason = f"Scanning QR, attempt {self._qr_attempts + 1}"
            self._start_scan_worker(snap)
            return
        evt = _latest_from_queue(self._qr_queue)
        if not evt or evt.epoch != self._scan_epoch:
            return
        self._qr_scan_in_progress = False
        if not self._has_qr_proof(evt, now):
            self._retry_view(here, now, self._qr_reason or "QR evidence rejected")
            return
        self._pending_qr_event = evt
        self._transition(MissionState.RESULT_VALIDATION, "Validating five fresh QR captures")

    def _start_scan_worker(self, snap):
        if not self._qr_scan_in_progress:
            if self._qr_thread is not None and self._qr_thread.is_alive():
                return
            _latest_from_queue(self._qr_queue)
            self._mission_bursts += 1
            self._qr_scan_in_progress = True
            cur_alt = self._current_alt_m(snap)
            is_lowest = self._qr_step_index >= max(0, len(self._qr_step_altitudes) - 1)
            self._qr_thread = threading.Thread(
                target=self._qr_scan_worker,
                args=(self._last_box_bbox, cur_alt, is_lowest, self._scan_epoch),
                name="mission-qr-scan",
                daemon=True,
            )
            self._qr_thread.start()
            return

    def _step_qr_scanning(self, snap: TelemetrySnapshot, now_mono: float) -> None:
        # Keep sending 10 Hz zero-velocity hold while async QR worker executes.
        self._movement.hold_position()
        if self._staged_approach and self._trial_scan_started is not None:
            if now_mono - self._trial_scan_started > self._settings.mission.approach_timeout_s:
                if self._trial:
                    self._trial_return("QR capture timed out.")
                else:
                    if not self._retry_stationary_scan(now_mono, "QR capture timed out."):
                        self._trial_return("QR capture timed out.")
                return
            if self._trial and not self._stationary(snap):
                self._trial_return("Lost stationary hover during QR capture.")
                return

        if not self._qr_scan_in_progress:
            self._start_scan_worker(snap)
            return

        qr_evt: QrScanCompletedEvent | None = _latest_from_queue(self._qr_queue)
        if qr_evt is None:
            return

        self._qr_scan_in_progress = False
        if (qr_evt.error or not 0 <= now_mono - qr_evt.timestamp_mono <= MAX_BURST_S
                or qr_evt.total_frames < max(2, self._settings.vision.qr_burst_min_votes)):
            reason = "QR scan failed or lacked distinct usable captures."
            if not self._retry_stationary_scan(now_mono, reason):
                self._trial_return(reason)
            return
        if self._has_qr_proof(qr_evt, now_mono):
            self._pending_qr_event = qr_evt
            self._transition(MissionState.RESULT_VALIDATION, "Independent QR reads agree. Validating payload.")
            return
        if self._trial and qr_evt.decode_result is not None:
            self._trial_return("Insufficient QR agreement.")
            return

        # Unreadable QR is NOT a decoy: step down cleanly with closer 45-deg standoff, stopping on first valid consensus
        self._qr_attempts += 1
        if self._planner is not None and self._planner.asgs_planner is not None and self._target_box_ne is not None:
            self._planner.asgs_planner.grid.mark_qr_status(
                self._target_box_ne.north_m,
                self._target_box_ne.east_m,
                verified=False,
                unreadable=True,
            )
        if self._box_coord_locked and self._target_box_ne is not None:
            if self._qr_step_index + 1 < len(self._qr_step_altitudes):
                self._vision_after = now_mono
                self._trial_visible = False
                self._aligned_since = self._stationary_since = None
                self._level_retries = 0
                self._qr_step_index += 1
                next_alt = self._qr_step_altitudes[self._qr_step_index]
                yaw_ref = self._target_approach_yaw_rad if self._target_approach_yaw_rad is not None else 0.0
                next_approach = self._compute_approach_point_ne(self._target_box_ne, yaw_ref, next_alt)
                with self._nav_lock:
                    self._target_approach_ne = next_approach
                    self._step_move_start_mono = now_mono
                self._transition(
                    MissionState.TARGET_ALIGNMENT,
                    f"QR unreadable at step {self._qr_step_index}; descending to {next_alt:.1f}m with closer standoff.",
                )
                return

            if self._staged_approach:
                if not self._retry_stationary_scan(now_mono, "QR unreadable at the last scan height."):
                    self._trial_return("QR unreadable at the last scan height. No lower or lateral retry.")
                return
            if not self._qr_alt_heading_tried:
                self._qr_alt_heading_tried = True
                base_yaw = self._target_approach_yaw_rad if self._target_approach_yaw_rad is not None else 0.0
                lowest_alt = (
                    self._qr_step_altitudes[self._qr_step_index]
                    if self._qr_step_altitudes
                    else (self._current_qr_target_alt_m(snap) or 2.0)
                )
                with self._nav_lock:
                    bm = self._boundary
                chosen_yaw = base_yaw + (math.pi / 2.0)
                chosen_pt = self._compute_approach_point_ne(self._target_box_ne, chosen_yaw, lowest_alt)
                for delta in (math.pi / 2.0, -math.pi / 2.0, math.pi):
                    cand_yaw = math.atan2(math.sin(base_yaw + delta), math.cos(base_yaw + delta))
                    cand_pt = self._compute_approach_point_ne(self._target_box_ne, cand_yaw, lowest_alt)
                    if bm is None or bm.is_inside_safe(cand_pt.north_m, cand_pt.east_m):
                        chosen_yaw = cand_yaw
                        chosen_pt = cand_pt
                        break
                with self._nav_lock:
                    self._target_approach_yaw_rad = chosen_yaw
                    self._target_approach_ne = chosen_pt
                    self._step_move_start_mono = now_mono
                self._transition(
                    MissionState.TARGET_ALIGNMENT,
                    f"QR unreadable at lowest step ({lowest_alt:.1f}m); trying alternate approach heading ({math.degrees(chosen_yaw):.0f} deg).",
                )
                return

            self._qr_attempts = 0
            self._transition(
                MissionState.RETURN_OR_LAND,
                "QR unreadable at lowest step-down altitude after alternate heading; returning to launch.",
            )
            return

        if self._qr_attempts >= self._settings.mission.qr_max_scan_attempts:
            self._qr_attempts = 0
            self._clear_box_target_lock()
            self._box_tracker.reset()
            self._box_verifier.reset()
            self._transition(MissionState.SEARCHING, "QR scan attempts exhausted on target; resuming search.")
        else:
            self._transition(MissionState.TARGET_ALIGNMENT, "QR scan missed; re-aligning over box.")

    def _has_qr_proof(self, event: QrScanCompletedEvent, now: float) -> bool:
        if self._inspect:
            ids = [item[0] for item in event.captures]
            times = [item[1] for item in event.captures]
            if (event.image is None or event.epoch != self._scan_epoch or event.total_frames != 5
                    or len(times) != 5 or len(set(ids)) != 5 or not all(ids)
                    or self._trial_scan_started is None or not self._trial_scan_started <= times[0]
                    or not all(a < b for a, b in zip(times, times[1:]))
                    or times[-1] != event.timestamp_mono or now - times[0] > MAX_BURST_S):
                return False
        return (not event.error and event.decode_result is not None
                and max(2, self._settings.vision.qr_burst_min_votes) <= event.votes <= event.total_frames <= 5
                and 0 <= now - event.timestamp_mono <= MAX_BURST_S)

    def _step_result_validation(self, snap: TelemetrySnapshot, _now_mono: float) -> None:
        self._movement.hold_position()
        if self._inspect and (self._result_thread or self._result_save_failed):
            if self._result_save_failed:
                self._enter_failsafe("QR evidence could not be saved")
            elif self._saved_result is not None:
                if self._saved_result.image_path is None:
                    self._enter_failsafe("Missing saved QR image")
                    return
                self._decoded_qr_text = self._saved_result.raw_payload
                self._decoded_two_digit = self._saved_result.two_digit_code
                if self._status_indicator:
                    self._status_indicator.notify_qr_decoded()
                self._transition(MissionState.MISSION_COMPLETE, "QR successfully decoded and saved")
            return
        evt = self._pending_qr_event
        if evt is None or not self._has_qr_proof(evt, _now_mono):
            self._trial_return("Missing, expired or insufficient QR proof.")
            return

        try:
            parsed = extract_two_digit_code(evt.decode_result.payload, self._qr_rule)
        except NotImplementedError as exc:
            self._enter_failsafe(f"QR rule not implemented: {exc}")
            return
        except QRPayloadParseError as exc:
            if self._inspect:
                self._trial_return(f"Invalid QR payload: {exc}")
                return
            if self._planner is not None and self._planner.asgs_planner is not None and self._target_box_ne is not None:
                self._planner.asgs_planner.grid.clear_false_or_decoy_box(
                    self._target_box_ne.north_m, self._target_box_ne.east_m, invalid_qr=True
                )
            if self._trial:
                self._trial_return("QR consensus failed the configured payload rule.")
                return
            LOGGER.warning("Decoded QR failed validation (%s); resuming search.", exc)
            if self._staged_approach:
                self._resume_grid(_now_mono, f"QR payload rejected: {exc}")
                return
            self._clear_box_target_lock()
            self._box_tracker.reset()
            self._box_verifier.reset()
            self._transition(MissionState.SEARCHING, f"QR payload rejected: {exc}")
            return

        if self._planner is not None and self._planner.asgs_planner is not None and self._target_box_ne is not None:
            self._planner.asgs_planner.grid.mark_qr_status(
                self._target_box_ne.north_m,
                self._target_box_ne.east_m,
                verified=True,
                payload=parsed.raw_payload,
            )

        offset_tuple = (
            (self._last_ground_offset.forward_m, self._last_ground_offset.right_m)
            if self._last_ground_offset is not None
            else None
        )
        # An SD card write must never delay the return or the next control tick.
        self._result_thread = threading.Thread(
            target=self._save_evidence,
            name="mission-result-save",
            kwargs=dict(
                raw_payload=parsed.raw_payload,
                two_digit_code=parsed.two_digit_code,
                telemetry_snapshot=snap,
                image=evt.image,
                decoder=evt.decode_result.decoder,
                variant=evt.decode_result.variant,
                votes=evt.votes,
                total_frames=evt.total_frames,
                target_offset_m=None if self._inspect else offset_tuple,
                **({"inspection": {
                    "mode": "direct_inspection" if self._inspect.orbit_count == 0 else "two_orbit",
                    "initial_box_ne": dataclasses.asdict(self._initial_center),
                    "refined_box_ne": dataclasses.asdict(self._target_box_ne),
                    "rms_m": self._scatter, "inliers": self._inliers,
                    "orbit_deg": math.degrees(self._orbit.radians) if self._orbit is not None else 0.0,
                    "view": dataclasses.asdict(self._actual_view),
                    "captures": evt.captures, "matching_fraction": evt.votes / evt.total_frames,
                    "attempt": self._qr_attempts + 1, "home_gps": self._start_home,
                }} if self._inspect else {}),
            ),
        )
        try:
            self._result_thread.start()
        except RuntimeError:
            self._result_thread = None
            self._result_save_failed = True
            LOGGER.exception("Could not start QR evidence writer.")
        if self._inspect:
            self._status_reason = "Saving validated QR evidence"
            return
        self._decoded_qr_text = parsed.raw_payload
        self._decoded_two_digit = parsed.two_digit_code
        if self._status_indicator is not None:
            self._status_indicator.notify_qr_decoded()
        self._transition(
            MissionState.MISSION_COMPLETE,
            f"Validated 2-digit code '{parsed.two_digit_code}'. Returning to the Start position.",
        )

    def _save_evidence(self, **evidence: Any) -> None:
        try:
            self._saved_result = self._result_logger.save_result(**evidence)
        except Exception:
            self._result_save_failed = True
            LOGGER.exception("QR evidence write failed.")

    def _step_mission_complete(self, _snap: TelemetrySnapshot, _now_mono: float) -> None:
        if self._inspect:
            self._handoff_rtl(_snap, _now_mono)
            return
        self._remote_hold_active = False
        self._movement.hold_position()
        self._transition(MissionState.RETURN_OR_LAND, "QR validated. Returning to the Start position to land.")

    def _handoff_rtl(self, snap, now):
        if self._rtl_sent is not None:
            return
        home = snap.home_gps
        age = snap.stream_age_s("HOME_POSITION")
        p = snap.position
        if (not self._saved_result or not self._saved_result.image_path or not home or home != self._start_home
                or age is None or age > self._settings.safety.telemetry_stale_timeout_s
                or not self._boundary.is_segment_safe(LocalPointNE(p.north_m, p.east_m),
                                                        gps_to_local_ne(*home[:2], self._boundary.origin))):
            self._rtl_status = "Blocked: missing, changed, stale or unsafe Pixhawk home"
            self._enter_failsafe(self._rtl_status)
            return
        blocker = snap.rtl_blocker(self._settings.safety)
        if blocker:
            self._rtl_status = blocker
            self._enter_failsafe(f"RTL blocked: {blocker}")
            return
        self._rtl_sent = now
        if not self._movement.request_mission_rtl(home):
            self._rtl_sent = None
            if not self._check_guided_emergency(self._telemetry.get_snapshot()):
                self._enter_failsafe("Pixhawk RTL handoff blocked")
            return
        self._rtl_status = "RTL requested, awaiting heartbeat"
        self._log_rtl_trigger(
            trigger_fn="_handoff_rtl",
            reason=self._rtl_status,
            mav_cmd="MAV_CMD_DO_SET_MODE(RTL=6)",
            source="mission_complete_rtl",
            next_state=MissionState.RTL.value,
        )
        self._transition(MissionState.RTL, self._rtl_status)

    def _monitor_rtl(self, snap, now):
        """Read-only after sending the mode request, including on failure."""
        hb = snap.heartbeat
        if self._rtl_landed:
            return
        reason = None
        if (self._rtl_sent is None or self._movement.emergency_latched or not hb
                or snap.heartbeat_age_s > self._settings.mavlink.heartbeat_timeout_s):
            reason = "RTL monitoring lost heartbeat or control authorization"
        elif (not self._rtl_confirmed and hb.timestamp_mono - self._rtl_sent > self._inspect.rtl_timeout_s):
            reason = "Late RTL mode confirmation"
        elif hb.mode == "RTL" and hb.timestamp_mono >= self._rtl_sent:
            self._rtl_confirmed = True
            self._rtl_status = "Returning to home"
            if not hb.armed:
                age = snap.stream_age_s("EXTENDED_SYS_STATE")
                if snap.landed_state == MAV_LANDED_STATE_ON_GROUND and age is not None and age <= self._settings.safety.telemetry_stale_timeout_s:
                    self._rtl_landed = True
                    self._rtl_status = self._status_reason = "Landed and disarmed"
                    return
                reason = "Disarmed without confirmed touchdown"
        elif self._rtl_confirmed or hb.mode != "GUIDED" or not hb.armed:
            reason = f"Unexpected mode or disarm during RTL: {hb.mode}"
        elif now - self._rtl_sent >= self._inspect.rtl_timeout_s:
            reason = "RTL mode not confirmed before timeout"
        if reason:
            self._rtl_status = reason
            self._transition(MissionState.EMERGENCY, reason)
            return
        if self._failsafe_check:
            result = (self._failsafe_check.evaluate(snap, self._state, now)
                      if isinstance(self._failsafe_check, FailsafeWatchdog)
                      else self._failsafe_check(snap, self._state))
            if isinstance(result, FailsafeDecision):
                result = result.detail if result.triggered else None
            if result:
                self._rtl_status += f" | Failsafe: {result}"
        self._status_reason = self._rtl_status

    def _step_return_or_land(self, snap: TelemetrySnapshot, _now_mono: float) -> None:
        if self._land_requested:
            return

        pos = snap.position
        alt_m = self._current_alt_m(snap)
        if self._settings.mission.return_home_before_land:
            if (self._home_pos is None or pos is None or pos.north_m is None or pos.east_m is None
                    or alt_m is None or not all(map(math.isfinite, (pos.north_m, pos.east_m)))
                    or pos.local_timestamp_mono is None
                    or snap.captured_mono - pos.local_timestamp_mono > self._settings.safety.telemetry_stale_timeout_s):
                self._movement.hold_position()
                self._status_reason = "Waiting for a fresh position and height to return to Start."
                return
            cur = LocalPointNE(pos.north_m, pos.east_m)
            if distance_ne_m(cur, self._home_pos) > self._settings.navigation.waypoint_acceptance_radius_m:
                target_alt = self._settings.navigation.search_altitude_m or alt_m
                route = self._boundary.safe_route(cur, self._home_pos) if self._boundary else None
                if not route:
                    self._movement.hold_position()
                    self._status_reason = "No safe route to Start. Holding for pilot intervention."
                    return
                self._movement.fly_toward_ne(
                    target_north_m=route[0].north_m,
                    target_east_m=route[0].east_m,
                    target_alt_m=target_alt,
                    cruise_speed_mps=self._settings.navigation.search_speed_mps,
                )
                return

        self._movement.hold_position()
        self._land_requested = self._movement.request_land()

    def _step_failsafe(self, _snap: TelemetrySnapshot, _now_mono: float) -> None:
        if self._trial and self._search_start_mono is None:
            return
        self._movement.hold_position()
        if not self._land_requested:
            self._land_requested = self._movement.request_land()

    def _build_base_preflight(
        self,
        *,
        snap: TelemetrySnapshot,
        required_fresh_ok: bool,
        stale_reasons: list[str],
        gps_ok: bool,
        ekf_ok_bool: bool,
        batt_ok: bool,
        stale_batt: bool,
        per_cell_v: float | None,
        cam_ok: bool,
        measured_cam_fps: float,
        cam_status: dict[str, Any] | None,
        qr_rule_ok: bool,
        geofence_ok: bool,
        bm: BoundaryManager | None,
        planner: SearchPlanner | None,
        drone_inside_safe: bool | None,
        distance_to_fence_m: float | None,
    ) -> list[dict[str, Any]]:
        gps = snap.gps
        bat = snap.battery
        ekf = snap.ekf
        cam_backend = str(getattr(self._settings.camera, "backend", "legacy")).strip().lower()
        min_cam_fps = 20.0 if cam_backend == "fast" else 10.0
        cam_go = bool(cam_ok and measured_cam_fps >= min_cam_fps)

        det_alive_fn = getattr(self._box_detector, "is_alive", None)
        det_proc_ok = bool(det_alive_fn()) if callable(det_alive_fn) else True
        vis_thread_ok = True if self._vision_thread is None else self._vision_thread.is_alive()
        det_go = bool(self._box_detector is not None and det_proc_ok and vis_thread_ok)
        if self._trial:
            det_go = det_go and self._trial_vision_ready(snap.captured_mono)

        disk_go = False
        disk_detail = "Disk check unavailable"
        try:
            target_dir = self._settings.logging.log_dir
            if not target_dir.exists():
                target_dir = self._settings.project_root
            du = shutil.disk_usage(target_dir)
            free_mb = du.free / (1024.0 * 1024.0)
            used_pct = (100.0 * du.used / du.total) if du.total > 0 else 100.0
            disk_go = bool(free_mb >= 500.0 and used_pct < 90.0)
            disk_detail = f"{free_mb / 1024.0:.1f} GB free ({used_pct:.1f}% used)"
        except OSError as exc:
            disk_detail = f"Disk check error: {exc}"

        return [
            {
                "id": "telemetry_fresh",
                "label": "Telemetry and arming configuration",
                "go": bool(required_fresh_ok and not snap.arming_checks_disabled),
                "detail": (snap.launch_health_blocker if snap.arming_checks_disabled else
                           "Required MAVLink streams fresh" if required_fresh_ok else ", ".join(stale_reasons)),
            },
            {
                "id": "gps_ekf",
                "label": "GPS / EKF",
                "go": bool(gps_ok and ekf_ok_bool),
                "detail": (
                    f"{gps.fix_type_name if gps else 'NO_GPS'}, "
                    f"{gps.satellites_visible if (gps and gps.satellites_visible is not None) else 0} sats, "
                    f"HDOP {gps.hdop if (gps and gps.hdop is not None) else '--'}, "
                    f"EKF {self._ekf_problem(snap) or 'OK'}"
                ),
            },
            {
                "id": "battery",
                "label": "Battery",
                "go": bool(batt_ok and not stale_batt),
                "detail": (
                    f"{bat.voltage_v:.2f}V ({per_cell_v:.2f}V/cell)"
                    if (bat and bat.voltage_v is not None and per_cell_v is not None)
                    else (f"{bat.voltage_v:.2f}V" if (bat and bat.voltage_v is not None) else "No battery telemetry")
                ),
            },
            {
                "id": "camera_fps",
                "label": "Camera FPS",
                "go": cam_go,
                "detail": (
                    f"{measured_cam_fps:.1f} FPS (min {min_cam_fps:.0f}, "
                    f"{(cam_status or {}).get('profile', cam_backend)})"
                ),
            },
            {
                "id": "detector_alive",
                "label": "Detector Alive",
                "go": det_go,
                "detail": (
                    f"{self._settings.vision.box_detector_backend} @ {self._yolo_fps:.1f} FPS"
                    if det_go
                    else f"{self._settings.vision.box_detector_backend} offline"
                ),
            },
            {
                "id": "qr_rule",
                "label": "QR Rule",
                "go": bool(qr_rule_ok),
                "detail": self._qr_rule.regex if qr_rule_ok else "Regex unset",
            },
            {
                "id": "fence_set",
                "label": "Fence Set",
                "go": bool(geofence_ok),
                "detail": (
                    f"{bm.shape} ({len(planner.waypoints)} waypoints)"
                    if (geofence_ok and bm is not None and planner is not None)
                    else "Not configured"
                ),
            },
            {
                "id": "drone_inside_fence",
                "label": "Drone Inside Fence",
                "go": bool(drone_inside_safe is True),
                "detail": (
                    f"INSIDE (+{distance_to_fence_m:.1f}m margin)"
                    if (drone_inside_safe is True and distance_to_fence_m is not None)
                    else (
                        f"OUTSIDE ({distance_to_fence_m:.1f}m)"
                        if (drone_inside_safe is False and distance_to_fence_m is not None)
                        else ("Fence saved. Waiting for LOCAL_POSITION_NED" if geofence_ok else "Fence unset")
                    )
                ),
            },
            {
                "id": "disk_space",
                "label": "Disk Space",
                "go": disk_go,
                "detail": disk_detail,
            },
        ]

    def _evaluate_telemetry_freshness(
        self,
        snap: TelemetrySnapshot,
        now_mono: float | None = None,
    ) -> tuple[dict[str, float | None], dict[str, bool], bool, list[str]]:
        """Compute per-stream ages, STALE booleans, and Start-Mission freshness gate."""
        now = snap.captured_mono if now_mono is None else float(now_mono)
        hb_limit = max(0.5, float(self._settings.mavlink.heartbeat_timeout_s))
        stale_limit = max(0.5, float(self._settings.safety.telemetry_stale_timeout_s))

        pos = snap.position
        raw_ages: dict[str, float | None] = {
            "heartbeat": None if snap.heartbeat is None else max(0.0, now - snap.heartbeat.timestamp_mono),
            "local_pos": (
                max(0.0, now - pos.local_timestamp_mono)
                if (pos is not None and pos.local_timestamp_mono is not None)
                else None
            ),
            "global_pos": (
                max(0.0, now - pos.global_timestamp_mono)
                if (pos is not None and pos.global_timestamp_mono is not None)
                else None
            ),
            "attitude": None if snap.attitude is None else max(0.0, now - snap.attitude.timestamp_mono),
            "gps": None if snap.gps is None else max(0.0, now - snap.gps.timestamp_mono),
            "battery": None if snap.battery is None else max(0.0, now - snap.battery.timestamp_mono),
            "ekf": None if snap.ekf is None else max(0.0, now - snap.ekf.timestamp_mono),
            "rc": None if snap.rc is None else max(0.0, now - snap.rc.timestamp_mono),
            "vfr_hud": None if snap.vfr_hud is None else max(0.0, now - snap.vfr_hud.timestamp_mono),
        }
        _, raw_ages["altitude"] = snap.control_altitude(stale_limit)
        if self._launch.enabled:
            raw_ages["landed"] = snap.stream_age_s("EXTENDED_SYS_STATE")

        ages_s: dict[str, float | None] = {
            k: (None if v is None else round(v, 2)) for k, v in raw_ages.items()
        }
        stale_map: dict[str, bool] = {}
        for k, age in raw_ages.items():
            limit = hb_limit if k == "heartbeat" else stale_limit
            if k == "landed":
                limit = min(1.5, limit)
            stale_map[k] = age is None or age > limit

        stale_reasons: list[str] = []
        for req_key in ("heartbeat", "local_pos", "altitude", "attitude", "gps", "battery"):
            if stale_map[req_key]:
                age_val = raw_ages[req_key]
                stale_reasons.append(f"{req_key}={'MISSING' if age_val is None else f'STALE({age_val:.1f}s)'}")
        required_fresh_ok = len(stale_reasons) == 0
        return ages_s, stale_map, required_fresh_ok, stale_reasons

    def _current_alt_m(self, snap: TelemetrySnapshot) -> float | None:
        return snap.control_altitude(self._settings.safety.telemetry_stale_timeout_s)[0]

    def _frame_pump_loop(self) -> None:
        """Pump camera frames at full capture FPS to Web GCS preview + single-slot YOLO/QR workers.

        Decoupling preview submission from YOLO (~227 ms) and QR decoding allows the Web GCS
        stream on :8080 to run at smooth 12-15 FPS while stamping the latest detection overlays.
        """
        last_frame_mono: float | None = None
        while not self._stop_event.is_set():
            try:
                if self._state == MissionState.QR_SCANNING or (self._inspect and self._state in {
                        MissionState.CENTER_REFINEMENT, MissionState.QR_VIEWPOINT_CALCULATION,
                        MissionState.RESULT_VALIDATION, MissionState.MISSION_COMPLETE, MissionState.RTL}):
                    self._stop_event.wait(0.05)
                    continue

                frame = self._camera.get_latest_frame(timeout_s=0.1)
                if frame is None:
                    continue

                now_m = time.monotonic()
                if last_frame_mono is not None:
                    dt = now_m - last_frame_mono
                    if dt > 0.005:
                        inst_fps = min(60.0, 1.0 / dt)
                        self._camera_fps = inst_fps if self._camera_fps <= 0.0 else (0.8 * self._camera_fps + 0.2 * inst_fps)
                last_frame_mono = now_m

                with self._frame_slot_lock:
                    self._yolo_pending_frame = frame
                self._yolo_frame_event.set()

                if self._recorder is not None or self._preview_callback is not None:
                    snap = self._telemetry.get_snapshot()
                    alt_m = self._current_alt_m(snap)
                    pos = snap.position
                    bat = snap.battery
                    if (now_m - self._cached_cov_mono) >= 0.30:
                        cur_pt = (
                            LocalPointNE(pos.north_m, pos.east_m)
                            if (pos is not None and pos.north_m is not None and pos.east_m is not None)
                            else None
                        )
                        with self._nav_lock:
                            self._cached_cov_snap = (
                                self._planner.coverage_map.grid_snapshot(cur_pt) if self._planner is not None else None
                            )
                        self._cached_cov_mono = now_m
                    offset = self._last_ground_offset
                    offset_lbl = (
                        f"fwd={offset.forward_m:+.1f}m right={offset.right_m:+.1f}m"
                        if offset is not None
                        else None
                    )
                    frame_pkt = RecordedFrameData(
                        image=frame.image,
                        timestamp_mono=frame.timestamp_mono,
                        mission_state=self._state.value,
                        altitude_m=alt_m,
                        battery_v=bat.voltage_v if bat else None,
                        battery_pct=bat.remaining_pct if bat else None,
                        box_state=self._last_box_state,
                        qr_result=self._live_preview_qr,
                        decoded_qr_text=self._decoded_qr_text,
                        two_digit_code=self._decoded_two_digit,
                        coverage=self._cached_cov_snap,
                        ground_offset_label=offset_lbl,
                    )
                    if self._preview_callback is not None:
                        self._preview_callback(frame_pkt)
                    if self._recorder is not None:
                        self._recorder.enqueue(frame_pkt)
            except Exception:
                LOGGER.exception("Error in non-blocking mission frame pump.")
                self._stop_event.wait(0.05)

    def _frame_footprint(self, frame: CapturedFrame, snap: TelemetrySnapshot) -> tuple[tuple[float, float], ...]:
        """Project the usable detector image at the pose sampled before inference."""
        pos, att = snap.position, snap.attitude
        if not self._trial_pose_valid(snap) or abs(snap.captured_mono - frame.timestamp_mono) > qr_trial.MAX_POSE_AGE_S:
            return ()
        if frame.sharpness is not None and (not math.isfinite(frame.sharpness) or frame.sharpness <= 0):
            return ()
        vision = self._settings.vision
        inset = (1.0 - self._settings.navigation.footprint_usable_ratio) / 2
        far = 1.0 - inset
        corners = []
        upper = inset
        if vision.camera_pitch_deg + self._settings.camera.vfov_deg / 2 >= 90:
            upper = .5 + (far - .5)/2
        for x, y in ((inset, upper), (far, upper), (far, far), (inset, far)):
            try:
                ray = estimate_ground_offset_m(
                    x * frame.width, y * frame.height, pos.relative_alt_m - vision.box_height_m,
                    self._settings.camera, frame.width, frame.height, att.roll_rad, att.pitch_rad,
                    att.yaw_rad, vision.camera_yaw_offset_deg, vision.camera_pitch_deg,
                    calibration=self._camera_calibration,
                    pixel_already_undistorted=bool(getattr(self._box_detector, "is_calibrated", False)),
                )
            except (BoxDetectionError, ValueError):
                return ()
            corners.append((pos.north_m + ray.north_m, pos.east_m + ray.east_m))
        return tuple(corners)

    def _vision_worker_loop(self) -> None:
        """Dedicated box-detection worker running at full detector speed without QR or JPEG blocking."""
        last_processed = -math.inf
        while not self._stop_event.is_set():
            try:
                if self._state == MissionState.QR_SCANNING or (self._inspect and self._state in {
                        MissionState.CENTER_REFINEMENT, MissionState.QR_VIEWPOINT_CALCULATION,
                        MissionState.RESULT_VALIDATION, MissionState.MISSION_COMPLETE, MissionState.RTL}):
                    self._stop_event.wait(0.05)
                    continue

                if not self._yolo_frame_event.wait(timeout=0.1):
                    continue
                self._yolo_frame_event.clear()
                if self._stop_event.is_set():
                    break

                with self._frame_slot_lock:
                    frame = self._yolo_pending_frame
                    self._yolo_pending_frame = None
                if isinstance(self._camera, FastCamera):
                    sharp_frame = self._camera.get_sharpest(window_s=self._settings.camera.fast_sharpest_window_s)
                    if isinstance(sharp_frame, CapturedFrame) and sharp_frame.timestamp_mono > last_processed:
                        frame = sharp_frame
                if frame is None or frame.timestamp_mono <= last_processed:
                    continue
                last_processed = frame.timestamp_mono

                snap = self._telemetry.get_snapshot()
                t_det0 = time.monotonic()
                alive = getattr(self._box_detector, "is_alive", None)
                if callable(alive) and not alive():
                    self._stop_event.wait(0.1)
                    continue
                cands = self._box_detector.detect(frame.image)
                # Pre-Start inference can finish after the tracker and queue were reset.
                if frame.timestamp_mono <= self._vision_after:
                    continue
                det_dt = time.monotonic() - t_det0
                if det_dt > 0.002:
                    inst_yolo = min(120.0, 1.0 / det_dt)
                    self._yolo_fps = inst_yolo if self._yolo_fps <= 0.0 else (0.75 * self._yolo_fps + 0.25 * inst_yolo)

                alt_m = self._current_alt_m(snap)
                if (self._staged_approach or self._inspect) and alt_m is not None:
                    alt_m -= self._settings.vision.box_height_m
                pos = snap.position
                att = snap.attitude
                tentative_hit = False
                box_ne = None
                if (
                    alt_m is not None
                    and alt_m > 0.0
                    and pos is not None
                    and pos.north_m is not None
                    and pos.east_m is not None
                ):
                    with self._nav_lock:
                        bm = self._boundary
                    vres = self._box_verifier.evaluate(
                        cands,
                        frame.width,
                        frame.height,
                        alt_m,
                        (pos.north_m, pos.east_m),
                        roll_rad=att.roll_rad if att else 0.0,
                        pitch_rad=att.pitch_rad if att else 0.0,
                        yaw_rad=att.yaw_rad if att else 0.0,
                        boundary=bm,
                    )
                    self._last_fp_reject_reason = vres.reject_reason
                    if (vres.accepted and (not (self._staged_approach or self._inspect) or
                            (self._trial_pose_valid(snap)
                             and abs(snap.captured_mono - frame.timestamp_mono) <= qr_trial.MAX_POSE_AGE_S))):
                        box_ne = vres.world_ne
                    filtered = [vres.candidate] if (vres.accepted and vres.candidate is not None) else []
                    raw_state = self._box_tracker.update(filtered)
                    # Early 2/5 target lock (spatially consistent in tracker + <=1.0 m world agreement)
                    early_lock_ok = bool(vres.early_locked and raw_state.hits >= 2 and raw_state.seen_in_current_frame)
                    strong_ok = bool(raw_state.confirmed and vres.strong_confirmed)
                    self._strong_box_confirmed = strong_ok
                    self._early_box_locked = bool(early_lock_ok and not strong_ok)
                    box_state = ConfirmedBoxResult(
                        confirmed=bool(strong_ok or early_lock_ok),
                        hits=raw_state.hits,
                        window_size=raw_state.window_size,
                        seen_in_current_frame=raw_state.seen_in_current_frame,
                        candidate=raw_state.candidate,
                    )
                    tentative_hit = bool(vres.accepted and not box_state.confirmed)
                else:
                    box_state = self._box_tracker.update(cands)
                    self._last_fp_reject_reason = None
                self._last_box_state = box_state

                offset: GroundOffsetEstimate | None = None
                if box_state.candidate is not None and alt_m is not None and alt_m > 0.0:
                    try:
                        offset = estimate_ground_offset_m(
                            pixel_x=box_state.candidate.top_center_px[0],
                            pixel_y=box_state.candidate.top_center_px[1],
                            altitude_m=alt_m,
                            camera_cfg=self._settings.camera,
                            image_width_px=frame.width,
                            image_height_px=frame.height,
                            roll_rad=att.roll_rad if att else 0.0,
                            pitch_rad=att.pitch_rad if att else 0.0,
                            yaw_rad=att.yaw_rad if att else None,
                            camera_yaw_offset_deg=self._settings.vision.camera_yaw_offset_deg,
                            camera_pitch_deg=self._settings.vision.camera_pitch_deg,
                            calibration=self._camera_calibration,
                            pixel_already_undistorted=bool(getattr(self._box_detector, "is_calibrated", False)),
                        )
                    except BoxDetectionError:
                        offset = None

                gspd_v = (
                    math.hypot(pos.vn_mps, pos.ve_mps)
                    if (pos is not None and pos.vn_mps is not None and pos.ve_mps is not None)
                    else 0.0
                )
                fqual = self._frame_quality_assessor.evaluate(
                    frame.image,
                    frame_width=frame.width,
                    frame_height=frame.height,
                    frame_timestamp_mono=frame.timestamp_mono,
                    now_mono=time.monotonic(),
                    pose_timestamp_mono=pos.local_timestamp_mono if pos is not None else None,
                    precomputed_sharpness=getattr(frame, "sharpness", None),
                    altitude_m=alt_m,
                    groundspeed_mps=gspd_v,
                    rollspeed_rad_s=att.rollspeed_rad_s if att is not None else 0.0,
                    pitchspeed_rad_s=att.pitchspeed_rad_s if att is not None else 0.0,
                    yawspeed_rad_s=att.yawspeed_rad_s if att is not None else 0.0,
                )
                self._last_frame_quality = fqual
                evt = VisionDetectionEvent(
                    timestamp_mono=frame.timestamp_mono,
                    box_state=box_state,
                    ground_offset=offset,
                    frame_width=frame.width,
                    frame_height=frame.height,
                    tentative=tentative_hit,
                    box_ne=box_ne,
                    footprint_ne=self._frame_footprint(frame, snap) if self._state == MissionState.SEARCHING else (),
                    frame_quality=fqual,
                )
                if self._vision_queue.full():
                    self._dropped_vision_frames += 1
                _push_drop_oldest(self._vision_queue, evt)
                self._last_processed_frame_mono = frame.timestamp_mono
            except Exception:
                LOGGER.exception("Error in non-blocking mission vision worker.")
                self._stop_event.wait(0.1)

    def _qr_preview_worker_loop(self) -> None:
        """Async live-QR preview worker separated from SEARCHING (~4 Hz; uses 2028x1520 main_y ROI when available)."""
        active_preview_states = {
            MissionState.BOOT,
            MissionState.SELF_CHECK,
            MissionState.READY,
            MissionState.ARMED,
            MissionState.AWAIT_START,
            MissionState.BOX_DETECTED,
            MissionState.TARGET_ALIGNMENT,
        }
        is_real_scanner = isinstance(self._qr_scanner, QRScanner)
        recovery = None
        next_recovery = 0.0
        while not self._stop_event.is_set():
            try:
                if self._state not in active_preview_states:
                    self._stop_event.wait(0.08)
                    continue

                if self._staged_approach and self._state in ACTIVE_GUIDED_STATES:
                    self._stop_event.wait(0.15)
                    continue
                if not self._qr_preview_event.wait(timeout=0.15):
                    continue
                self._qr_preview_event.clear()
                if self._stop_event.is_set():
                    break

                now_m = time.monotonic()
                if (now_m - self._last_qr_preview_scan_mono) < 0.25:
                    continue

                with self._frame_slot_lock:
                    frame = self._qr_preview_pending_frame
                    self._qr_preview_pending_frame = None
                if frame is None:
                    continue

                self._last_qr_preview_scan_mono = now_m
                self._preview_scans += 1
                live_qr: Any = None
                box_state = self._last_box_state
                detail = {"stage": "full frame fast"}
                if box_state is not None and box_state.candidate is not None:
                    detail["stage"] = "box preview fast"
                    roi_box = box_state.candidate.a3_sheet_bbox or box_state.candidate.bbox
                    if getattr(frame, "main_y", None) is not None and getattr(frame, "main_size", None) is not None:
                        main_crop, main_xywh = crop_main_y(frame, roi_box, pad_ratio=0.25)
                        if main_crop is not None and main_xywh is not None:
                            try:
                                main_ts = getattr(frame, "main_y_timestamp_mono", None)
                                if (is_real_scanner and self._state in (MissionState.READY, MissionState.SELF_CHECK)
                                        and now_m >= next_recovery and main_ts is not None
                                        and 0 <= now_m - main_ts <= .15 and hasattr(main_crop, "dtype")):
                                    # Diagnostic only. Keep OpenCV detector state separate from mission bursts.
                                    from vision.drone_qr import DroneQR
                                    next_recovery = now_m + .75
                                    if recovery is None:
                                        recovery = DroneQR(self._settings.vision, QRScanner(self._settings.vision))
                                    with trace_decode(200) as preview_trace:
                                        cand_qr = recovery.scan(main_crop, preview_trace, detail)
                                        if preview_trace.stopped():
                                            cand_qr = None
                                        detail.update(expired=preview_trace.expired, conflict=preview_trace.conflict)
                                    detail["ms"] = round((time.monotonic()-now_m)*1000)
                                    self._preview_diagnostics = dict(detail)
                                    if preview_trace.conflict:
                                        continue
                                elif is_real_scanner:
                                    cand_qr = self._qr_scanner.scan_frame(main_crop, fast_preview=True)
                                else:
                                    cand_qr = self._qr_scanner.scan_frame(main_crop)
                                if isinstance(cand_qr, QRDecodeResult):
                                    sx = float(frame.width) / float(frame.main_size[0])
                                    sy = float(frame.height) / float(frame.main_size[1])
                                    mx, my, _, _ = main_xywh
                                    shifted_bbox = (
                                        (
                                            int(round((cand_qr.bbox[0] + mx) * sx)),
                                            int(round((cand_qr.bbox[1] + my) * sy)),
                                            max(1, int(round(cand_qr.bbox[2] * sx))),
                                            max(1, int(round(cand_qr.bbox[3] * sy))),
                                        )
                                        if cand_qr.bbox is not None
                                        else None
                                    )
                                    shifted_poly = [
                                        (int(round((px + mx) * sx)), int(round((py + my) * sy)))
                                        for px, py in cand_qr.polygon
                                    ]
                                    live_qr = QRDecodeResult(
                                        payload=cand_qr.payload,
                                        decoder=cand_qr.decoder,
                                        variant=f"{cand_qr.variant}_main_y",
                                        bbox=shifted_bbox,
                                        polygon=shifted_poly,
                                        decode_time_ms=cand_qr.decode_time_ms,
                                    )
                            except Exception as exc:
                                detail["error"] = type(exc).__name__
                                live_qr = None
                    if not isinstance(live_qr, QRDecodeResult):
                        roi_pad = max(self._settings.vision.qr_roi_padding_px, int(max(roi_box[2], roi_box[3]) * 0.25))
                        try:
                            cand_qr = (
                                self._qr_scanner.scan_roi(frame.image, roi_box, padding_px=roi_pad, fast_preview=True)
                                if is_real_scanner
                                else self._qr_scanner.scan_roi(frame.image, roi_box, padding_px=roi_pad)
                            )
                            if isinstance(cand_qr, QRDecodeResult):
                                live_qr = cand_qr
                        except Exception:
                            live_qr = None
                if not isinstance(live_qr, QRDecodeResult):
                    from vision.qr_scanner import zxingcpp as _zx

                    use_zx_only = bool(_zx is not None)
                    # 1) Fast handheld / close-up QR pass on 640x480 lores_y (~3 ms with zxingcpp, native preview coords)
                    lores_src = (
                        frame.lores_y
                        if getattr(frame, "lores_y", None) is not None
                        else frame.image
                    )
                    if lores_src is not None:
                        live_qr = (
                            self._qr_scanner.scan_frame(lores_src, fast_preview=True, zxing_only=use_zx_only)
                            if is_real_scanner
                            else self._qr_scanner.scan_frame(lores_src)
                        )
                    # 2) Full-FOV high-res main_y pass (zxingcpp only — no blind border crop, preserves off-center 2-3 m QRs)
                    main_y_src = getattr(frame, "main_y", None)
                    main_sz = getattr(frame, "main_size", None)
                    if not isinstance(live_qr, QRDecodeResult) and main_y_src is not None:
                        cand_hi = (
                            self._qr_scanner.scan_frame(
                                main_y_src,
                                fast_preview=True,
                                zxing_only=use_zx_only,
                            )
                            if is_real_scanner
                            else self._qr_scanner.scan_frame(main_y_src)
                        )
                        if isinstance(cand_hi, QRDecodeResult):
                            if (
                                main_sz is not None
                                and len(main_sz) == 2
                                and main_sz[0] > 0
                                and main_sz[1] > 0
                                and frame.width > 0
                                and frame.height > 0
                            ):
                                sx = float(frame.width) / float(main_sz[0])
                                sy = float(frame.height) / float(main_sz[1])
                                hi_bbox = (
                                    (
                                        int(round(cand_hi.bbox[0] * sx)),
                                        int(round(cand_hi.bbox[1] * sy)),
                                        max(1, int(round(cand_hi.bbox[2] * sx))),
                                        max(1, int(round(cand_hi.bbox[3] * sy))),
                                    )
                                    if cand_hi.bbox is not None
                                    else None
                                )
                                hi_poly = [
                                    (int(round(px * sx)), int(round(py * sy)))
                                    for px, py in cand_hi.polygon
                                ]
                                live_qr = QRDecodeResult(
                                    payload=cand_hi.payload,
                                    decoder=cand_hi.decoder,
                                    variant=f"{cand_hi.variant}_main_y",
                                    bbox=hi_bbox,
                                    polygon=hi_poly,
                                    decode_time_ms=cand_hi.decode_time_ms,
                                )
                            else:
                                live_qr = cand_hi
                    # 3) On bench/preview miss in READY/SELF_CHECK, run DroneQR (outdoor10k NCNN) even without a box lock
                    if (
                        not isinstance(live_qr, QRDecodeResult)
                        and is_real_scanner
                        and self._state in (MissionState.READY, MissionState.SELF_CHECK)
                        and now_m >= next_recovery
                        and main_y_src is not None
                        and hasattr(main_y_src, "dtype")
                        and main_sz is not None
                        and len(main_sz) == 2
                    ):
                        try:
                            from vision.drone_qr import DroneQR

                            next_recovery = now_m + 0.50
                            if recovery is None:
                                recovery = DroneQR(self._settings.vision, QRScanner(self._settings.vision))
                            detail["stage"] = "full_main_drone_qr"
                            with trace_decode(220) as preview_trace:
                                cand_dq = recovery.scan(main_y_src, preview_trace, detail)
                                if preview_trace.stopped():
                                    cand_dq = None
                                detail.update(expired=preview_trace.expired, conflict=preview_trace.conflict)
                            detail["ms"] = round((time.monotonic() - now_m) * 1000)
                            self._preview_diagnostics = dict(detail)
                            if isinstance(cand_dq, QRDecodeResult) and not preview_trace.conflict:
                                sx = float(frame.width) / float(main_sz[0])
                                sy = float(frame.height) / float(main_sz[1])
                                dq_bbox = (
                                    (
                                        int(round(cand_dq.bbox[0] * sx)),
                                        int(round(cand_dq.bbox[1] * sy)),
                                        max(1, int(round(cand_dq.bbox[2] * sx))),
                                        max(1, int(round(cand_dq.bbox[3] * sy))),
                                    )
                                    if cand_dq.bbox is not None
                                    else None
                                )
                                dq_poly = [
                                    (int(round(px * sx)), int(round(py * sy)))
                                    for px, py in cand_dq.polygon
                                ]
                                live_qr = QRDecodeResult(
                                    payload=cand_dq.payload,
                                    decoder=cand_dq.decoder,
                                    variant=f"{cand_dq.variant}_main_y",
                                    bbox=dq_bbox,
                                    polygon=dq_poly,
                                    decode_time_ms=cand_dq.decode_time_ms,
                                )
                        except Exception as exc:
                            detail["error"] = type(exc).__name__

                if isinstance(live_qr, QRDecodeResult):
                    detail.update(decoder=live_qr.decoder, variant=live_qr.variant)
                if now_m >= next_recovery or "ms" in detail or "error" in detail or live_qr:
                    self._preview_diagnostics = detail
                if isinstance(live_qr, QRDecodeResult):
                    self._live_preview_qr = live_qr
                    self._live_preview_qr_image = frame.image
                    self._live_preview_qr_mono = frame.timestamp_mono
                    rule_now = self._qr_rule
                    if rule_now.regex:
                        try:
                            parsed_live = extract_two_digit_code(live_qr.payload, rule_now)
                            self._live_preview_qr_code = parsed_live.two_digit_code
                            self._live_preview_qr_note = f"Matched rule -> code {parsed_live.two_digit_code}"
                        except QRPayloadParseError as exc:
                            self._live_preview_qr_code = None
                            self._live_preview_qr_note = f"Rule mismatch: {exc}"
                    else:
                        self._live_preview_qr_code = None
                        self._live_preview_qr_note = "Decoded raw QR (set QR rule regex to extract 2 digits)"
                elif (now_m - self._live_preview_qr_mono) > 1.2:
                    self._live_preview_qr = None
                    self._live_preview_qr_image = None
                    self._live_preview_qr_code = None
                    self._live_preview_qr_note = None
            except Exception:
                LOGGER.exception("Error in non-blocking live QR preview worker.")
                self._stop_event.wait(0.1)

    def _record_qr_attempt(
        self,
        *,
        alt_m: float | None,
        slant_m: float | None,
        ppm: float | None,
        blur_score: float,
        stream_label: str,
        res: QRDecodeResult | None,
        outcome: str,
        elapsed_ms: float,
    ) -> None:
        rec = QrAttemptRecord(
            timestamp_mono=time.monotonic(),
            altitude_m=alt_m,
            slant_range_m=slant_m,
            pixels_per_module=ppm,
            blur_score=blur_score,
            decoder=res.decoder if res is not None else None,
            variant=res.variant if res is not None else None,
            source_stream=stream_label,
            payload=res.payload if res is not None else None,
            outcome=outcome,
            decode_time_ms=elapsed_ms,
        )
        self._qr_attempt_log.append(dict(rec.to_dict(), gate=self._qr_reason))
        LOGGER.info(
            "QR attempt [%s]: alt=%sm slant=%sm ppm=%s blur=%.1f decoder=%s outcome=%s payload=%r (%.1fms)",
            stream_label,
            f"{alt_m:.2f}" if alt_m is not None else "n/a",
            f"{slant_m:.2f}" if slant_m is not None else "n/a",
            f"{ppm:.2f}" if ppm is not None else "n/a",
            blur_score,
            rec.decoder or "none",
            outcome,
            rec.payload,
            elapsed_ms,
        )

    def _decode_crop_with_deskew(self, crop: Any) -> QRDecodeResult | None:
        if hasattr(crop, "dtype"):
            h, w = crop.shape[:2]
            return self._qr_scanner.scan_roi(crop, (0, 0, w, h), padding_px=0)
        return self._qr_scanner.scan_frame(crop)

    def _rank_main(self, latest, bbox, after):
        """Rank fresh Y planes by sharpness of the actual padded box, never by background."""
        recent = self._camera.get_recent_frames(window_s=self._settings.camera.fast_sharpest_window_s)
        candidates = [latest, *recent]
        seen = set()
        best = None
        now = time.monotonic()
        for frame in candidates:
            ts = frame.main_y_timestamp_mono
            if (frame.main_y is None or ts is None or ts in seen or ts <= after
                    or (self._inspect and frame.timestamp_mono != ts)
                    or not 0 <= now - ts <= qr_trial.MAX_IMAGE_AGE_S):
                continue
            seen.add(ts)
            crop, bounds = crop_main_y(frame, bbox, pad_ratio=.25)
            if crop is None:
                self._qr_reason = "ROI_CLIPPED"
                continue
            sharpness = compute_blur_score(crop)
            if best is None or (sharpness, ts) > best[:2]:
                best = sharpness, ts, frame, crop, bounds
        return best

    def _qr_scan_worker(self, box_bbox_lores, scan_alt_m=None, is_lowest_step=True, epoch=None):
        """Read a fresh target burst off the control thread. Never mix sensor modes in a vote."""
        epoch = self._scan_epoch if epoch is None else epoch
        cfg, cam = self._settings.vision, self._settings.camera
        max_frames = min(cfg.qr_burst_frames, 5)
        started = time.monotonic()
        last = started
        fast = isinstance(self._camera, FastCamera)
        burst = Burst(self._qr_rule, max_frames, cfg.qr_burst_min_votes)
        last_image = None
        captures = []
        conflict = False
        self._qr_vision = {}
        self._qr_reason = "NO_FRAME"

        def cancelled():
            return (self._stop_event.is_set() or self._state != MissionState.QR_SCANNING
                    or epoch != self._scan_epoch)

        try:
            if os.environ.get("THEOFFLINE_QR_TRACE") == "1" and self._trace_writer is None:
                try:
                    self._trace_writer = TraceWriter(self._settings.mission.results_dir / f"qr-{time.time_ns()}")
                except OSError:
                    LOGGER.exception("QR trace unavailable")
            if not box_bbox_lores:
                self._qr_reason = "NO_BOX"
                _push_drop_oldest(self._qr_queue, QrScanCompletedEvent(time.monotonic(), None, None, epoch=epoch))
                return

            offset = self._last_ground_offset
            horizontal = offset.horizontal_distance_m if offset else None
            above_top = scan_alt_m - cfg.box_height_m if scan_alt_m else None
            slant = estimate_slant_range_m(above_top, cfg.camera_pitch_deg, horizontal)
            if self._inspect and self._actual_view:
                slant = self._actual_view.slant_m
            for main in ((True, False) if fast else (False,)):
                if fast and not main:
                    if not is_lowest_step and burst.outcome:
                        break
                    if self._inspect and (conflict or (burst.outcome and burst.outcome.vote_counts)):
                        break
                    captures.clear()
                    burst = Burst(self._qr_rule, max_frames, cfg.qr_burst_min_votes)
                if main:
                    self._camera.set_high_res_qr_mode(True)
                try:
                    if main:
                        self._camera.set_metering_roi(box_bbox_lores, highlight_clip_pct=cfg.qr_box_highlight_clip_pct)
                    for index in range(max_frames * (2 if main else 1)):
                        if cancelled():
                            return
                        if burst.outcome and burst.outcome.total_frames >= max_frames:
                            break
                        if time.monotonic() - started >= self._settings.mission.approach_timeout_s:
                            break
                        t0 = time.perf_counter()
                        if main:
                            frame = self._camera.get_latest_frame(timeout_s=.10)
                            if frame is None or frame.main_y is None:
                                self._qr_reason = "NO_FRAME"
                                continue
                            selected = self._rank_main(frame, box_bbox_lores, last)
                            if selected is None:
                                if self._qr_reason != "ROI_CLIPPED":
                                    self._stale_frames += 1
                                    self._qr_reason = "STALE_FRAME"
                                continue
                            sharp, ts, frame, crop, bounds = selected
                            image, size = frame.main_y, frame.main_size or (frame.width, frame.height)
                            low = (frame.width, frame.height)
                            metadata = frame.main_metadata if frame.main_metadata is not None else frame.metadata
                            switch_ms = None
                            stream = "main_y_crop"
                        else:
                            frame = self._camera.capture_full_res_still()
                            switch_ms = round(1000*(time.perf_counter() - t0), 2)
                            ts, image, metadata = frame.timestamp_mono, frame.image, frame.metadata
                            size = (frame.width, frame.height)
                            low = (cam.low_res_width, cam.low_res_height)
                            stream = "still_4056" if fast else "still_legacy"

                        if cancelled():
                            return
                        sensor_id = metadata.get("SensorTimestamp") if self._inspect else metadata.get("SensorTimestamp") or ts
                        if self._inspect and (type(sensor_id) not in (int, float) or not math.isfinite(sensor_id)
                                              or sensor_id <= 0):
                            self._qr_reason = "INVALID_FRAME_ID"
                            continue
                        now = time.monotonic()
                        if ts <= last or not burst.admit(sensor_id, ts, now):
                            self._stale_frames += 1
                            self._qr_reason = "STALE_FRAME"
                            continue
                        last = ts
                        source = Stream(low, (0, 0, 1, 1))
                        target = Stream(size, source.crop)
                        box = source.map_box(target, box_bbox_lores)
                        if not box:
                            self._qr_reason = "ROI_CLIPPED"
                            continue
                        if not main:
                            pad = max(cfg.qr_roi_padding_px, round(max(box[2:]) * .25))
                            x, y, w, h = box
                            bounds = target.map_box(target, (x-pad, y-pad, w+2*pad, h+2*pad))
                            x, y, w, h = bounds
                            crop = image[y:y+h, x:x+w] if hasattr(image, "dtype") else image
                            sharp = compute_blur_score(crop)

                        if not self._inspect:
                            last_image = image
                        if self._qr_ring_buffer is not None and hasattr(crop, "shape"):
                            try:
                                self._qr_ring_buffer.write_photo(
                                    crop,
                                    mission_id=f"epoch_{epoch}",
                                    timestamp_mono=ts,
                                    metadata={"stream": stream, "sharpness": round(float(sharp), 1)},
                                )
                            except Exception as exc:
                                self._qr_capture_diag["last_worker_error"] = f"ring_buffer_write: {exc}"
                                LOGGER.warning("QR ring-buffer write failed: %s", exc)
                        blurred = (hasattr(crop, "dtype") and sharp < cfg.qr_min_sharpness
                                   and (self._inspect or (main and index < max_frames)))
                        capture_pose = self._telemetry.get_snapshot() if self._trace_writer else None
                        t0 = time.perf_counter()
                        res = None
                        stats = dict(sharpness=round(float(sharp), 1), blurred=bool(blurred),
                                     stream=stream, crop=bounds, attempt=index+1)
                        with trace_decode() as trace:
                            if not blurred:
                                if (self._inspect and isinstance(self._qr_scanner, QRScanner)
                                        and hasattr(crop, "dtype")):
                                    from vision.drone_qr import DroneQR
                                    if self._drone_qr is None:
                                        self._drone_qr = DroneQR(cfg, self._qr_scanner)
                                    gray = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                                    res = self._drone_qr.scan(gray, trace, stats)
                                elif main:
                                    res = self._decode_crop_with_deskew(crop)
                                else:
                                    res = self._qr_scanner.scan_roi(image, box, padding_px=pad)
                                if trace.stopped():
                                    res = None
                        elapsed = (time.perf_counter() - t0)*1000
                        if self._inspect:
                            last_try = trace.attempts[-1] if trace.attempts else {}
                            stats.update(candidate=bool(res or stats.get("candidates") or trace.quad is not None),
                                         decoder=res.decoder if res else last_try.get("decoder"),
                                         variant=res.variant if res else last_try.get("variant"),
                                         elapsed_ms=round(elapsed, 1), expired=trace.expired)
                            if not cancelled():
                                self._qr_vision = stats
                        if blurred:
                            self._qr_reason = "LOW_SHARPNESS"
                        else:
                            miss = ("NO_CONSENSUS" if trace.conflict else
                                    "DECODE_FAILED" if trace.quad or trace.expired else "NO_QR_CORNERS")
                            if self._inspect:
                                captures.append((str(sensor_id), ts))
                                conflict |= trace.conflict
                                if res:
                                    last_image = image
                            burst.vote(res, miss)
                            if self._inspect:
                                conflict |= bool(burst.rejected.vote_counts or len(burst.outcome.vote_counts) > 1)
                            self._qr_reason = burst.reason
                        ppm = compute_effective_ppm(slant, cfg.qr_size_m, cfg.qr_default_modules, size[0], cam.hfov_deg)
                        self._record_qr_attempt(
                            alt_m=scan_alt_m, slant_m=slant, ppm=ppm, blur_score=sharp, stream_label=stream,
                            res=res, outcome="blurred" if blurred else "decoded" if res else "unreadable",
                            elapsed_ms=elapsed,
                        )
                        if self._trace_writer and capture_pose:
                            att = capture_pose.attitude
                            pos = capture_pose.position
                            reference = ("relative_home" if pos and pos.relative_alt_m is not None
                                         else "local_ned" if pos and pos.down_m is not None else None)
                            corners = res.polygon if res else trace.quad or []
                            self._trace_writer.submit(dict(
                                frame_id=str(sensor_id), burst_id=epoch, capture_s=ts, age_s=now-ts,
                                captured_alt_m=self._current_alt_m(capture_pose),
                                sensor_timestamp_ns=metadata.get("SensorTimestamp"),
                                stream=stream, size=size, lores_size=low, sensor_crop=metadata.get("ScalerCrop"),
                                calibration_id=self._calibration_id, exposure_us=metadata.get("ExposureTime"),
                                gain=metadata.get("AnalogueGain"), switch_ms=switch_ms, box=box, crop=bounds,
                                attitude_rad=[att.roll_rad, att.pitch_rad, att.yaw_rad] if att else None,
                                pose_s=att.timestamp_mono if att else None, height_reference=reference,
                                scan_alt_m=scan_alt_m, estimated_slant_m=slant, standoff_m=horizontal,
                                sharpness=sharp, corners=corners, short_edge_px=short_edge(corners),
                                raw=res.payload if res else None, attempts=trace.attempts, expired=trace.expired,
                                vision=stats,
                                votes=burst.outcome.vote_counts if burst.outcome else {}, reason=self._qr_reason,
                            ), original=image, raw=crop, transformed=trace.warped)
                        if self._inspect:
                            continue
                        if burst.outcome and burst.outcome.consensus_reached:
                            break
                        if burst.rejected and burst.rejected.consensus_reached and not burst.outcome.vote_counts:
                            break
                finally:
                    if main:
                        self._camera.set_high_res_qr_mode(False)
                        self._camera.set_metering_roi(None)
                if (burst.outcome and burst.outcome.consensus_reached
                        or burst.rejected and burst.rejected.consensus_reached and not burst.outcome.vote_counts):
                    break

            outcome = burst.outcome
            # Repeated invalid text goes through the existing decoy check. Never mark unreadable as a decoy.
            if self._inspect and (conflict or len(captures) != 5):
                if conflict:
                    self._qr_reason = "CONFLICT_OR_INVALID"
                elif self._qr_reason not in ("LOW_SHARPNESS", "ROI_CLIPPED"):
                    self._qr_reason = "INCOMPLETE_BURST"
                outcome = None
            if outcome and not outcome.vote_counts and burst.rejected and burst.rejected.consensus_reached:
                outcome = burst.rejected
            if not cancelled():
                _push_drop_oldest(self._qr_queue, QrScanCompletedEvent(
                    timestamp_mono=last, decode_result=outcome.winning_result if outcome else None,
                    image=last_image, votes=outcome.votes if outcome else 0,
                    total_frames=outcome.total_frames if outcome else 0, captures=tuple(captures), epoch=epoch,
                ))
        except Exception as exc:
            self._qr_reason = "UNEXPECTED_FAILURE"
            LOGGER.exception("Error in async QR scan worker: %s", exc)
            if not cancelled():
                _push_drop_oldest(self._qr_queue, QrScanCompletedEvent(time.monotonic(), None, None, error=str(exc), epoch=epoch))
