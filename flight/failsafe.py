"""Pi-side safety watchdogs for heartbeat loss, GPS quality, low battery, and mode changes.

Watchdogs complement Pixhawk's onboard failsafes (FS_GCS_ENABLE, FS_THR_ENABLE,
FS_EKF_ACTION, BATT_FS_LOW_ACT):
- Mode change away from GUIDED during active autonomy -> EMERGENCY_STOP (stop all commands)
- MAVLink heartbeat loss during active autonomy -> EMERGENCY_STOP (let Pixhawk GCS FS handle)
- Sustained GPS/EKF degradation while airborne -> HOLD_AND_LAND (FAILSAFE)
- Sustained low battery reserve -> HOLD_AND_LAND (FAILSAFE)
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from enum import Enum

from core.config_loader import MavlinkConfig, SafetyConfig
from flight.telemetry import TelemetrySnapshot
from mission.mission_states import ACTIVE_GUIDED_STATES, MissionState

LOGGER = logging.getLogger(__name__)


class FailsafeReason(str, Enum):
    """Specific safety condition detected by the Pi-side watchdog."""

    NONE = "NONE"
    HEARTBEAT_LOSS = "HEARTBEAT_LOSS"
    MODE_CHANGE = "MODE_CHANGE"
    GPS_QUALITY_LOSS = "GPS_QUALITY_LOSS"
    LOW_BATTERY = "LOW_BATTERY"
    TELEMETRY_STALE = "TELEMETRY_STALE"


class FailsafeAction(str, Enum):
    """Recommended state-machine action upon watchdog trigger."""

    NONE = "NONE"
    HOLD_AND_LAND = "HOLD_AND_LAND"
    EMERGENCY_STOP = "EMERGENCY_STOP"


@dataclass(frozen=True)
class FailsafeDecision:
    """Result of evaluating all Pi-side safety watchdogs on the latest telemetry."""

    triggered: bool
    reason: FailsafeReason
    action: FailsafeAction
    detail: str


class FailsafeWatchdog:
    """Debounced safety monitor evaluating telemetry against SafetyConfig thresholds."""

    def __init__(self, safety_cfg: SafetyConfig, mavlink_cfg: MavlinkConfig) -> None:
        self._safety = safety_cfg
        self._mav = mavlink_cfg
        self._gps_bad_since: float | None = None
        self._batt_low_since: float | None = None
        self._last_decision = FailsafeDecision(False, FailsafeReason.NONE, FailsafeAction.NONE, "OK")

    @property
    def last_decision(self) -> FailsafeDecision:
        """Most recent watchdog evaluation outcome."""
        return self._last_decision

    def reset(self) -> None:
        """Clear debounce timers and latched diagnostic decision."""
        self._gps_bad_since = None
        self._batt_low_since = None
        self._last_decision = FailsafeDecision(False, FailsafeReason.NONE, FailsafeAction.NONE, "OK")

    def evaluate(
        self,
        snap: TelemetrySnapshot,
        current_state: MissionState,
        now_mono: float | None = None,
    ) -> FailsafeDecision:
        """Evaluate heartbeat, mode, GPS/EKF, telemetry staleness, and battery health."""
        now = time.monotonic() if now_mono is None else now_mono

        if current_state in {MissionState.BOOT, MissionState.SELF_CHECK}:
            self._gps_bad_since = None
            self._batt_low_since = None
            return self._record(False, FailsafeReason.NONE, FailsafeAction.NONE, "Pre-flight state")

        if current_state == MissionState.EMERGENCY:
            return self._record(True, FailsafeReason.MODE_CHANGE, FailsafeAction.EMERGENCY_STOP, "Already in EMERGENCY")

        # 1. Heartbeat / MAVLink loss watchdog
        hb = snap.heartbeat
        if hb is None or snap.heartbeat_age_s is None or snap.heartbeat_age_s > self._mav.heartbeat_timeout_s:
            age_str = "NONE" if snap.heartbeat_age_s is None else f"{snap.heartbeat_age_s:.2f}s"
            action = (
                FailsafeAction.EMERGENCY_STOP
                if current_state in ACTIVE_GUIDED_STATES
                else FailsafeAction.HOLD_AND_LAND
            )
            return self._record(
                True,
                FailsafeReason.HEARTBEAT_LOSS,
                action,
                f"MAVLink heartbeat lost/stale (age={age_str}, timeout={self._mav.heartbeat_timeout_s:.1f}s).",
            )

        # 2. Mode change watchdog (pilot override or RC failsafe switching out of GUIDED)
        if current_state in ACTIVE_GUIDED_STATES and hb.mode != self._safety.guided_mode_name:
            return self._record(
                True,
                FailsafeReason.MODE_CHANGE,
                FailsafeAction.EMERGENCY_STOP,
                f"Flight mode changed to {hb.mode} (left {self._safety.guided_mode_name}).",
            )

        # 3. Position / Attitude staleness during active GUIDED flight
        if current_state in ACTIVE_GUIDED_STATES or current_state == MissionState.RTL:
            stale_limit = self._safety.telemetry_stale_timeout_s
            pos = snap.position
            pos_age = (now - pos.local_timestamp_mono) if (pos and pos.local_timestamp_mono is not None) else None
            att_age = (now - snap.attitude.timestamp_mono) if snap.attitude is not None else None
            if pos_age is None or pos_age > stale_limit or att_age is None or att_age > stale_limit:
                return self._record(
                    True,
                    FailsafeReason.TELEMETRY_STALE,
                    FailsafeAction.HOLD_AND_LAND,
                    f"Active telemetry stale (pos_age={pos_age}, att_age={att_age}, limit={stale_limit:.1f}s).",
                )

        # 4. GPS quality + EKF check (debounced over gps_loss_grace_s)
        if current_state in ACTIVE_GUIDED_STATES or current_state in {MissionState.ARMED, MissionState.AWAIT_START, MissionState.RTL}:
            gps_err = self._check_gps_and_ekf(snap, now)
            if gps_err is not None:
                if self._gps_bad_since is None:
                    self._gps_bad_since = now
                if (now - self._gps_bad_since) >= self._safety.gps_loss_grace_s:
                    return self._record(
                        True,
                        FailsafeReason.GPS_QUALITY_LOSS,
                        FailsafeAction.HOLD_AND_LAND,
                        gps_err,
                    )
            else:
                self._gps_bad_since = None

        # 5. Battery reserve check (debounced over battery_low_grace_s)
        batt_err = self._check_battery(snap, now)
        if batt_err is not None:
            if self._batt_low_since is None:
                self._batt_low_since = now
            if (now - self._batt_low_since) >= self._safety.battery_low_grace_s:
                return self._record(
                    True,
                    FailsafeReason.LOW_BATTERY,
                    FailsafeAction.HOLD_AND_LAND,
                    batt_err,
                )
        else:
            self._batt_low_since = None

        return self._record(False, FailsafeReason.NONE, FailsafeAction.NONE, "OK")

    def _check_gps_and_ekf(self, snap: TelemetrySnapshot, now: float) -> str | None:
        gps = snap.gps
        if gps is None:
            return "GPS_RAW_INT missing."
        if (now - gps.timestamp_mono) > self._safety.telemetry_stale_timeout_s:
            return f"GPS telemetry stale ({now - gps.timestamp_mono:.1f}s)."
        if gps.fix_type < self._safety.min_gps_fix_type:
            return f"GPS fix degraded ({gps.fix_type_name}, need >= {self._safety.min_gps_fix_type})."
        if gps.satellites_visible is None or gps.satellites_visible < self._safety.min_satellites:
            return f"GPS satellites low ({gps.satellites_visible}, need >= {self._safety.min_satellites})."
        if gps.hdop is None or gps.hdop > self._safety.max_hdop:
            return f"GPS HDOP too high ({gps.hdop}, max {self._safety.max_hdop:.2f})."
        if snap.ekf is not None:
            if not snap.ekf.attitude_ok or not snap.ekf.pos_horiz_abs_ok:
                return f"EKF unhealthy (flags=0x{snap.ekf.flags:03X})."
        return None

    def _check_battery(self, snap: TelemetrySnapshot, now: float) -> str | None:
        bat = snap.battery
        if bat is None:
            return None
        if (now - bat.timestamp_mono) > max(5.0, self._safety.telemetry_stale_timeout_s * 2.0):
            return None

        if (
            self._safety.min_battery_voltage_v is not None
            and bat.voltage_v is not None
            and bat.voltage_v > 0.0
            and bat.voltage_v <= self._safety.min_battery_voltage_v
        ):
            return (
                f"Battery voltage {bat.voltage_v:.2f}V <= reserve "
                f"{self._safety.min_battery_voltage_v:.2f}V."
            )

        if (
            self._safety.min_battery_remaining_pct is not None
            and bat.remaining_pct is not None
            and bat.remaining_pct <= self._safety.min_battery_remaining_pct
        ):
            return (
                f"Battery remaining {bat.remaining_pct}% <= reserve "
                f"{self._safety.min_battery_remaining_pct}%."
            )
        return None

    def _record(
        self,
        triggered: bool,
        reason: FailsafeReason,
        action: FailsafeAction,
        detail: str,
    ) -> FailsafeDecision:
        if triggered and (not self._last_decision.triggered or self._last_decision.reason != reason):
            LOGGER.error("WATCHDOG TRIGGERED [%s -> %s]: %s", reason.value, action.value, detail)
        decision = FailsafeDecision(triggered=triggered, reason=reason, action=action, detail=detail)
        self._last_decision = decision
        return decision
