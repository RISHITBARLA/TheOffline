"""Mission state definitions, transition rules, and inter-thread event dataclasses."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from vision.box_detection import ConfirmedBoxResult, GroundOffsetEstimate
from vision.qr_scanner import QRDecodeResult


class MissionState(str, Enum):
    """Mission states governing autonomous search and safety handling."""

    BOOT = "BOOT"
    SELF_CHECK = "SELF_CHECK"
    READY = "READY"
    ARMED = "ARMED"
    AWAIT_START = "AWAIT_START"
    SEARCHING = "SEARCHING"
    BOX_DETECTED = "BOX_DETECTED"
    TARGET_LOCK = "TARGET_LOCK"
    TARGET_APPROACH = "TARGET_APPROACH"
    ORBIT_1 = "ORBIT_1"
    ORBIT_2 = "ORBIT_2"
    CENTER_REFINEMENT = "CENTER_REFINEMENT"
    QR_VIEWPOINT_CALCULATION = "QR_VIEWPOINT_CALCULATION"
    RTL = "RTL"
    TARGET_ALIGNMENT = "TARGET_ALIGNMENT"
    QR_SCANNING = "QR_SCANNING"
    RESULT_VALIDATION = "RESULT_VALIDATION"
    MISSION_COMPLETE = "MISSION_COMPLETE"
    RETURN_OR_LAND = "RETURN_OR_LAND"
    FAILSAFE = "FAILSAFE"
    EMERGENCY = "EMERGENCY"


INSPECTION_STAGES = (
    MissionState.TARGET_LOCK,
    MissionState.TARGET_APPROACH,
    MissionState.ORBIT_1,
    MissionState.ORBIT_2,
    MissionState.CENTER_REFINEMENT,
    MissionState.QR_VIEWPOINT_CALCULATION,
)

# Active autonomous states where leaving GUIDED mode latches permanent EMERGENCY.
ACTIVE_GUIDED_STATES: frozenset[MissionState] = frozenset(
    {
        *INSPECTION_STAGES,
        MissionState.SEARCHING,
        MissionState.BOX_DETECTED,
        MissionState.TARGET_ALIGNMENT,
        MissionState.QR_SCANNING,
        MissionState.RESULT_VALIDATION,
        MissionState.MISSION_COMPLETE,
        MissionState.RETURN_OR_LAND,
    }
)


ALLOWED_TRANSITIONS: dict[MissionState, frozenset[MissionState]] = {
    MissionState.BOOT: frozenset({MissionState.SELF_CHECK, MissionState.FAILSAFE, MissionState.EMERGENCY}),
    MissionState.SELF_CHECK: frozenset({MissionState.READY, MissionState.FAILSAFE, MissionState.EMERGENCY}),
    MissionState.READY: frozenset({MissionState.ARMED, MissionState.FAILSAFE, MissionState.EMERGENCY}),
    MissionState.ARMED: frozenset(
        {MissionState.AWAIT_START, MissionState.READY, MissionState.FAILSAFE, MissionState.EMERGENCY}
    ),
    MissionState.AWAIT_START: frozenset(
        {MissionState.SEARCHING, MissionState.READY, MissionState.FAILSAFE, MissionState.EMERGENCY}
    ),
    MissionState.SEARCHING: frozenset(
        {MissionState.BOX_DETECTED, MissionState.RETURN_OR_LAND, MissionState.FAILSAFE, MissionState.EMERGENCY}
    ),
    **{
        state: frozenset(
            {
                following,
                *(
                    (MissionState.QR_VIEWPOINT_CALCULATION,)
                    if state == MissionState.TARGET_LOCK
                    else ()
                ),
                MissionState.SEARCHING,
                MissionState.FAILSAFE,
                MissionState.EMERGENCY,
                MissionState.RETURN_OR_LAND,
            }
        )
        for state, following in zip(INSPECTION_STAGES, (*INSPECTION_STAGES[1:], MissionState.QR_SCANNING))
    },
    MissionState.RTL: frozenset({MissionState.EMERGENCY}),
    MissionState.BOX_DETECTED: frozenset(
        {
            MissionState.TARGET_LOCK,
            MissionState.TARGET_ALIGNMENT,
            MissionState.SEARCHING,
            MissionState.RETURN_OR_LAND,
            MissionState.FAILSAFE,
            MissionState.EMERGENCY,
        }
    ),
    MissionState.TARGET_ALIGNMENT: frozenset(
        {
            MissionState.QR_SCANNING,
            MissionState.SEARCHING,
            MissionState.RETURN_OR_LAND,
            MissionState.FAILSAFE,
            MissionState.EMERGENCY,
        }
    ),
    MissionState.QR_SCANNING: frozenset(
        {
            MissionState.RESULT_VALIDATION,
            MissionState.TARGET_ALIGNMENT,
            MissionState.SEARCHING,
            MissionState.RETURN_OR_LAND,
            MissionState.FAILSAFE,
            MissionState.EMERGENCY,
        }
    ),
    MissionState.RESULT_VALIDATION: frozenset(
        {
            MissionState.MISSION_COMPLETE,
            MissionState.RETURN_OR_LAND,
            MissionState.SEARCHING,
            MissionState.FAILSAFE,
            MissionState.EMERGENCY,
        }
    ),
    MissionState.MISSION_COMPLETE: frozenset(
        {MissionState.RTL, MissionState.RETURN_OR_LAND, MissionState.FAILSAFE, MissionState.EMERGENCY}
    ),
    MissionState.RETURN_OR_LAND: frozenset({MissionState.FAILSAFE, MissionState.EMERGENCY}),
    MissionState.FAILSAFE: frozenset({MissionState.RETURN_OR_LAND, MissionState.EMERGENCY}),
    MissionState.EMERGENCY: frozenset(),
}


def is_transition_allowed(current: MissionState, target: MissionState) -> bool:
    """Return True if transitioning from ``current`` to ``target`` is permitted."""
    if current == target:
        return True
    return target in ALLOWED_TRANSITIONS.get(current, frozenset())


@dataclass(frozen=True)
class StartButtonEvent:
    """Posted onto a queue when the GPIO17 start button (or UI start) is triggered."""

    timestamp_mono: float
    gpio_pin: int
    hold_duration_s: float
    source: str = "gpio"


@dataclass(frozen=True)
class RemoteCommandEvent:
    """Thread-safe operator command posted from the offline Web GCS."""

    timestamp_mono: float
    command: str  # "start_mission", "hold", "resume", "return_guided", "rtl", "land_now"
    detail: str | None = None


@dataclass(frozen=True)
class VisionDetectionEvent:
    """Non-blocking vision worker output passed to the mission loop via queue."""

    timestamp_mono: float
    box_state: ConfirmedBoxResult
    ground_offset: GroundOffsetEstimate | None
    frame_width: int
    frame_height: int
    tentative: bool = False
    # Absolute local position projected using the pose sampled before inference.
    box_ne: tuple[float, float] | None = None
    # Calibrated corners at box-top height. Empty means invalid projection.
    footprint_ne: tuple[tuple[float, float], ...] | None = None
    # Optional ASGS FrameQualityReport evaluated on the source frame + pose.
    frame_quality: Any = None


@dataclass(frozen=True)
class QrScanCompletedEvent:
    """Result from async QR burst/still scan worker posted back to the mission loop."""

    timestamp_mono: float
    decode_result: QRDecodeResult | None
    image: Any
    votes: int = 0
    total_frames: int = 0
    error: str | None = None
    captures: tuple[tuple[str, float], ...] = ()
    epoch: int | None = None


@dataclass(frozen=True)
class MissionTransition:
    """Audit record of a state change in ``MissionManager``."""

    from_state: MissionState
    to_state: MissionState
    reason: str
    timestamp_mono: float
