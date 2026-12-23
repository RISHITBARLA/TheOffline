"""Guided-mode velocity movement controller with strict safety guards.

Safety guarantees:
- Separate operator launch requests are ground-only and cannot resume an active session.
- Only sends ``SET_POSITION_TARGET_LOCAL_NED`` (velocity-only, ``BODY_OFFSET_NED``)
  while Pixhawk HEARTBEAT reports ``GUIDED`` (and fresh heartbeat).
- If mode leaves ``GUIDED`` during an active session, immediately stops and latches
  an EMERGENCY stop state without ever switching back.
- Clamps horizontal speed vector magnitude, vertical speed, altitude floor/ceiling,
  and yaw rate; enforces slew-rate & send-rate limits; checks ``BoundaryManager``
  before every horizontal movement command (sending zero velocity if unsafe).

References:
- ArduPilot Copter Guided Mode Velocity Commands:
  https://ardupilot.org/dev/docs/copter-commands-in-guided-mode.html
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass

from core.config_loader import ConfigError, ControlConfig, MavlinkConfig, SafetyConfig
from flight.pixhawk_connection import WEB_TAKEOFF_M, PixhawkConnection
from flight.telemetry import MAV_LANDED_STATE_ON_GROUND, TelemetrySnapshot, TelemetryStore
from navigation.boundary_manager import BoundaryManager

LOGGER = logging.getLogger(__name__)


def _wrap_angle_pi(angle_rad: float) -> float:
    """Wrap an angle in radians into [-pi, pi]."""
    return (angle_rad + math.pi) % (2.0 * math.pi) - math.pi


def _extract_yaw_rad(snap: TelemetrySnapshot) -> float | None:
    if snap.attitude is not None:
        return snap.attitude.yaw_rad
    if snap.position is not None and snap.position.heading_deg is not None:
        return math.radians(snap.position.heading_deg)
    return None


def validate_movement_safety_limits(safety_cfg: SafetyConfig) -> tuple[float, float, float, float]:
    """Ensure required TODO safety limits are set before enabling flight motion."""
    missing: list[str] = []
    if safety_cfg.max_horizontal_speed_mps is None or safety_cfg.max_horizontal_speed_mps <= 0:
        missing.append("safety.max_horizontal_speed_mps (> 0)")
    if safety_cfg.max_vertical_speed_mps is None or safety_cfg.max_vertical_speed_mps <= 0:
        missing.append("safety.max_vertical_speed_mps (> 0)")
    if safety_cfg.min_altitude_m is None or safety_cfg.min_altitude_m < 0:
        missing.append("safety.min_altitude_m (>= 0)")
    if safety_cfg.max_altitude_m is None or safety_cfg.max_altitude_m <= 0:
        missing.append("safety.max_altitude_m (> 0)")
    if missing:
        raise ConfigError(
            "MovementController cannot start while safety TODO limits are unset: "
            + ", ".join(missing)
        )

    assert safety_cfg.max_horizontal_speed_mps is not None
    assert safety_cfg.max_vertical_speed_mps is not None
    assert safety_cfg.min_altitude_m is not None
    assert safety_cfg.max_altitude_m is not None

    if safety_cfg.min_altitude_m >= safety_cfg.max_altitude_m:
        raise ConfigError(
            f"safety.min_altitude_m ({safety_cfg.min_altitude_m}) must be < "
            f"safety.max_altitude_m ({safety_cfg.max_altitude_m})."
        )

    return (
        float(safety_cfg.max_horizontal_speed_mps),
        float(safety_cfg.max_vertical_speed_mps),
        float(safety_cfg.min_altitude_m),
        float(safety_cfg.max_altitude_m),
    )


@dataclass(frozen=True)
class CommandOutcome:
    """Result of evaluating and optionally transmitting a velocity command."""

    sent: bool
    vx_fwd_mps: float
    vy_right_mps: float
    vz_down_mps: float
    yaw_rate_rad_s: float
    use_yaw_rate: bool
    boundary_blocked: bool
    speed_clamped: bool
    altitude_clamped: bool
    rate_limited: bool
    emergency_latched: bool
    reason: str


class MovementController:
    """Sends clamped, boundary-checked Guided velocity commands at 5-10 Hz."""

    def __init__(
        self,
        connection: PixhawkConnection,
        telemetry: TelemetryStore,
        safety_cfg: SafetyConfig,
        control_cfg: ControlConfig,
        mavlink_cfg: MavlinkConfig,
        boundary: BoundaryManager | None,
        allow_unbounded: bool = False,
        allow_pending_boundary: bool = False,
        allow_pending_limits: bool = False,
    ) -> None:
        if boundary is None and not allow_unbounded and not allow_pending_boundary:
            raise ConfigError(
                "MovementController requires a BoundaryManager unless allow_unbounded=True or allow_pending_boundary=True."
            )

        self._conn = connection
        self._telemetry = telemetry
        self._safety = safety_cfg
        self._control = control_cfg
        self._mav_cfg = mavlink_cfg
        self._boundary = boundary
        self._allow_unbounded = bool(allow_unbounded)

        if allow_pending_limits:
            try:
                max_h, max_v, min_alt, max_alt = validate_movement_safety_limits(safety_cfg)
                self._limits_configured = True
                self._max_horiz_speed: float | None = max_h
                self._max_vert_speed: float | None = max_v
                self._min_alt_m: float | None = min_alt
                self._max_alt_m: float | None = max_alt
            except ConfigError:
                self._limits_configured = False
                self._max_horiz_speed = None
                self._max_vert_speed = None
                self._min_alt_m = None
                self._max_alt_m = None
        else:
            max_h, max_v, min_alt, max_alt = validate_movement_safety_limits(safety_cfg)
            self._limits_configured = True
            self._max_horiz_speed = max_h
            self._max_vert_speed = max_v
            self._min_alt_m = min_alt
            self._max_alt_m = max_alt

        self._max_yaw_rate_rad_s = math.radians(control_cfg.max_yaw_rate_deg_s)

        self._min_send_interval_s = (1.0 / control_cfg.command_hz) * 0.85
        self._last_send_mono: float | None = None
        self._last_vx = 0.0
        self._last_vy = 0.0
        self._last_vz = 0.0

        self._guided_session_active = False
        self._rtl_handoff = False
        self._emergency_latched = False

    @property
    def emergency_latched(self) -> bool:
        """True if mode changed away from GUIDED during an active control session."""
        return self._emergency_latched

    @property
    def guided_session_active(self) -> bool:
        """True once at least one GUIDED check succeeded in the current session."""
        return self._guided_session_active

    def reset_session(self) -> None:
        """Reset emergency latch and slew history ONLY when explicitly authorized by mission/operator."""
        self._emergency_latched = False
        self._guided_session_active = False
        self._last_vx = 0.0
        self._last_vy = 0.0
        self._last_vz = 0.0
        self._last_send_mono = None
        LOGGER.info("MovementController session reset.")

    def latch_emergency(self) -> None:
        """Inhibit autonomous commands even if a later heartbeat reports GUIDED."""
        self._emergency_latched = True
        self._guided_session_active = False
        self._last_vx = self._last_vy = self._last_vz = 0.0

    def _check_mode_and_telemetry_guard(self, snap: TelemetrySnapshot) -> str | None:
        """Return None if movement command is allowed, otherwise a rejection reason."""
        if self._rtl_handoff:
            return "Guidance permanently released for RTL."
        if self._emergency_latched:
            return "EMERGENCY latched: mode changed away from GUIDED; controller will not auto-resume."
        if not self._limits_configured:
            return "Safety speed/altitude limits are not configured yet; movement blocked."

        hb = snap.heartbeat
        if hb is None or snap.heartbeat_age_s is None:
            return "No autopilot HEARTBEAT received yet."
        if snap.heartbeat_age_s > self._mav_cfg.heartbeat_timeout_s:
            return f"Autopilot HEARTBEAT stale ({snap.heartbeat_age_s:.2f}s > {self._mav_cfg.heartbeat_timeout_s:.1f}s)."

        if hb.mode != self._safety.guided_mode_name:
            if self._guided_session_active:
                self.latch_emergency()
                LOGGER.critical(
                    "EMERGENCY STOP: Pixhawk mode changed from %s to %s! Stopping all movement commands.",
                    self._safety.guided_mode_name,
                    hb.mode,
                )
            return f"Mode guard active: Pixhawk is in {hb.mode}, requires {self._safety.guided_mode_name}."

        if self._control.require_armed_for_motion and not hb.armed:
            return "Vehicle is disarmed."

        self._guided_session_active = True
        return None

    def _clamp_velocities(
        self,
        vx_fwd: float,
        vy_right: float,
        vz_down: float,
        yaw_rate: float,
    ) -> tuple[float, float, float, float, bool]:
        """Clamp speed magnitude, vertical speed and yaw rate."""
        if not all(math.isfinite(val) for val in (vx_fwd, vy_right, vz_down, yaw_rate)):
            LOGGER.warning("Non-finite velocity input detected; forcing zero velocity.")
            return (0.0, 0.0, 0.0, 0.0, True)

        assert self._max_horiz_speed is not None
        assert self._max_vert_speed is not None

        speed_clamped = False
        horiz_norm = math.hypot(vx_fwd, vy_right)
        if horiz_norm > self._max_horiz_speed:
            scale = self._max_horiz_speed / horiz_norm
            vx_fwd *= scale
            vy_right *= scale
            speed_clamped = True

        if abs(vz_down) > self._max_vert_speed:
            vz_down = math.copysign(self._max_vert_speed, vz_down)
            speed_clamped = True

        if abs(yaw_rate) > self._max_yaw_rate_rad_s:
            yaw_rate = math.copysign(self._max_yaw_rate_rad_s, yaw_rate)
            speed_clamped = True

        return (vx_fwd, vy_right, vz_down, yaw_rate, speed_clamped)

    def _guard_altitude(self, vz_down: float, snap: TelemetrySnapshot) -> tuple[float, bool]:
        assert self._min_alt_m is not None and self._max_alt_m is not None
        altitude_clamped = False
        alt_m, _ = snap.control_altitude(self._safety.telemetry_stale_timeout_s)
        if vz_down != 0.0:
            if alt_m is None:
                vz_down = 0.0
                altitude_clamped = True
                LOGGER.warning("Altitude telemetry missing; zeroing vertical velocity.")
            elif alt_m <= self._min_alt_m and vz_down > 0.0:
                vz_down = 0.0
                altitude_clamped = True
            elif alt_m >= self._max_alt_m and vz_down < 0.0:
                vz_down = 0.0
                altitude_clamped = True

        return vz_down, altitude_clamped

    def _apply_slew_limit(
        self,
        vx_fwd: float,
        vy_right: float,
        vz_down: float,
        now_mono: float,
        bypass_slew: bool,
    ) -> tuple[float, float, float]:
        """Smooth sudden velocity changes unless executing an immediate zero-velocity stop."""
        if bypass_slew or self._last_send_mono is None:
            return (vx_fwd, vy_right, vz_down)

        dt = max(0.02, min(0.5, now_mono - self._last_send_mono))
        max_dh = self._control.max_horizontal_accel_mps2 * dt
        max_dv = self._control.max_vertical_accel_mps2 * dt

        dvx = vx_fwd - self._last_vx
        dvy = vy_right - self._last_vy
        dh = math.hypot(dvx, dvy)
        if dh > max_dh and dh > 1e-9:
            scale = max_dh / dh
            vx_fwd = self._last_vx + dvx * scale
            vy_right = self._last_vy + dvy * scale

        dvz = vz_down - self._last_vz
        if abs(dvz) > max_dv:
            vz_down = self._last_vz + math.copysign(max_dv, dvz)

        return (vx_fwd, vy_right, vz_down)

    def _passes_boundary_check(
        self,
        vx_fwd: float,
        vy_right: float,
        snap: TelemetrySnapshot,
    ) -> tuple[bool, str]:
        """Verify current position & lookahead trajectory remain inside safe boundary."""
        if abs(vx_fwd) < 1e-6 and abs(vy_right) < 1e-6:
            return (True, "")
        if self._boundary is None:
            if self._allow_unbounded:
                return (True, "")
            return (False, "No geofence boundary configured yet; holding zero velocity.")

        pos = snap.position
        yaw_rad = _extract_yaw_rad(snap)
        if pos is None or pos.north_m is None or pos.east_m is None or yaw_rad is None:
            return (False, "Missing LOCAL_POSITION_NED or yaw for boundary check; holding zero velocity.")

        cos_y = math.cos(yaw_rad)
        sin_y = math.sin(yaw_rad)
        vn_mps = vx_fwd * cos_y - vy_right * sin_y
        ve_mps = vx_fwd * sin_y + vy_right * cos_y

        safe = self._boundary.will_motion_stay_safe(
            north_m=pos.north_m,
            east_m=pos.east_m,
            vn_mps=vn_mps,
            ve_mps=ve_mps,
            lookahead_s=self._control.boundary_lookahead_s,
        )
        if not safe:
            return (False, "Boundary check blocked motion toward safe edge; holding zero velocity.")
        return (True, "")

    def command_velocity(
        self,
        vx_fwd_mps: float,
        vy_right_mps: float,
        vz_down_mps: float = 0.0,
        yaw_rate_rad_s: float = 0.0,
        use_yaw_rate: bool = False,
        immediate_stop: bool = False,
    ) -> CommandOutcome:
        """Validate mode, clamp, check boundary, rate-limit, and send Guided velocity."""
        now_mono = time.monotonic()
        snap = self._telemetry.get_snapshot()

        guard_err = self._check_mode_and_telemetry_guard(snap)
        if guard_err is not None:
            return CommandOutcome(
                sent=False,
                vx_fwd_mps=0.0,
                vy_right_mps=0.0,
                vz_down_mps=0.0,
                yaw_rate_rad_s=0.0,
                use_yaw_rate=False,
                boundary_blocked=False,
                speed_clamped=False,
                altitude_clamped=False,
                rate_limited=False,
                emergency_latched=self._emergency_latched,
                reason=guard_err,
            )

        if not immediate_stop and self._last_send_mono is not None:
            if (now_mono - self._last_send_mono) < self._min_send_interval_s:
                return CommandOutcome(
                    sent=False,
                    vx_fwd_mps=self._last_vx,
                    vy_right_mps=self._last_vy,
                    vz_down_mps=self._last_vz,
                    yaw_rate_rad_s=0.0,
                    use_yaw_rate=False,
                    boundary_blocked=False,
                    speed_clamped=False,
                    altitude_clamped=False,
                    rate_limited=True,
                    emergency_latched=self._emergency_latched,
                    reason="Rate-limited to configured command_hz.",
                )

        vx, vy, vz, yr, speed_clamped = self._clamp_velocities(
            vx_fwd_mps,
            vy_right_mps,
            vz_down_mps,
            yaw_rate_rad_s if use_yaw_rate else 0.0,
        )

        is_zero_cmd = abs(vx) < 1e-6 and abs(vy) < 1e-6 and abs(vz) < 1e-6
        vx, vy, vz = self._apply_slew_limit(vx, vy, vz, now_mono, bypass_slew=(immediate_stop or is_zero_cmd))
        # A previous descent/climb can survive slew limiting even on a reversal.
        vz, alt_clamped = self._guard_altitude(vz, snap)

        boundary_ok, boundary_reason = self._passes_boundary_check(vx, vy, snap)
        boundary_blocked = not boundary_ok
        if boundary_blocked:
            LOGGER.warning(boundary_reason)
            vx, vy, vz, yr = 0.0, 0.0, 0.0, 0.0
            use_yaw_rate = False

        self._conn.send_velocity_body_offset_ned(
            vx_fwd_mps=vx,
            vy_right_mps=vy,
            vz_down_mps=vz,
            yaw_rate_rad_s=yr,
            use_yaw_rate=use_yaw_rate,
        )
        self._last_send_mono = now_mono
        self._last_vx, self._last_vy, self._last_vz = vx, vy, vz

        return CommandOutcome(
            sent=True,
            vx_fwd_mps=vx,
            vy_right_mps=vy,
            vz_down_mps=vz,
            yaw_rate_rad_s=yr,
            use_yaw_rate=use_yaw_rate,
            boundary_blocked=boundary_blocked,
            speed_clamped=speed_clamped,
            altitude_clamped=alt_clamped,
            rate_limited=False,
            emergency_latched=self._emergency_latched,
            reason=boundary_reason if boundary_blocked else "OK",
        )

    def hold_position(self) -> CommandOutcome:
        """Command immediate zero velocity in BODY_OFFSET_NED to hold current position."""
        return self.command_velocity(0.0, 0.0, 0.0, yaw_rate_rad_s=0.0, use_yaw_rate=False, immediate_stop=True)

    def set_yaw_rate(self, yaw_rate_rad_s: float) -> CommandOutcome:
        """Hold horizontal/vertical position while rotating at clamped ``yaw_rate_rad_s``."""
        return self.command_velocity(0.0, 0.0, 0.0, yaw_rate_rad_s=yaw_rate_rad_s, use_yaw_rate=True)

    def yaw_toward_heading(self, target_yaw_rad: float) -> CommandOutcome:
        """Rotate in place toward ``target_yaw_rad`` using proportional yaw rate."""
        snap = self._telemetry.get_snapshot()
        current_yaw = _extract_yaw_rad(snap)
        if current_yaw is None:
            return self.hold_position()
        err_rad = _wrap_angle_pi(target_yaw_rad - current_yaw)
        yaw_rate = self._control.yaw_kp * err_rad
        return self.set_yaw_rate(yaw_rate)

    def fly_toward_ne(
        self,
        target_north_m: float,
        target_east_m: float,
        target_alt_m: float,
        cruise_speed_mps: float | None = None,
        yaw_toward_target: bool = False,
        target_yaw_rad: float | None = None,
    ) -> CommandOutcome:
        """Drive toward a local NE+alt target using Guided body-offset velocity commands."""
        snap = self._telemetry.get_snapshot()
        pos = snap.position
        yaw_rad = _extract_yaw_rad(snap)
        alt_m, _ = snap.control_altitude(self._safety.telemetry_stale_timeout_s)
        if pos is None or pos.north_m is None or pos.east_m is None or yaw_rad is None or alt_m is None:
            return self.hold_position()

        dn = target_north_m - pos.north_m
        de = target_east_m - pos.east_m
        horiz_dist = math.hypot(dn, de)

        assert self._max_horiz_speed is not None
        desired_speed = min(
            self._max_horiz_speed,
            cruise_speed_mps if cruise_speed_mps is not None else self._max_horiz_speed,
        )
        # Proportional velocity tapering smoothly near target
        raw_speed = min(desired_speed, self._control.pos_kp * horiz_dist)
        # Avoid projecting beyond a safe waypoint into the margin at a strip end.
        # The post-slew boundary guard still checks the actual command.
        if self._boundary is not None and self._control.boundary_lookahead_s > 0:
            raw_speed = min(raw_speed, horiz_dist / self._control.boundary_lookahead_s)
        if horiz_dist > 1e-4:
            vn = raw_speed * (dn / horiz_dist)
            ve = raw_speed * (de / horiz_dist)
        else:
            vn, ve = 0.0, 0.0

        # Rotate NED velocity into body Forward/Right frame
        cos_y = math.cos(yaw_rad)
        sin_y = math.sin(yaw_rad)
        vx_fwd = vn * cos_y + ve * sin_y
        vy_right = -vn * sin_y + ve * cos_y

        # Positive vz is DOWN; climbing to higher target_alt_m requires negative vz
        alt_err = target_alt_m - alt_m
        vz_down = -self._control.alt_kp * alt_err

        yaw_rate = 0.0
        use_yaw = False
        if target_yaw_rad is not None or (yaw_toward_target and horiz_dist > 0.5):
            desired_yaw = target_yaw_rad if target_yaw_rad is not None else math.atan2(de, dn)
            yaw_err = _wrap_angle_pi(desired_yaw - yaw_rad)
            yaw_rate = self._control.yaw_kp * yaw_err
            use_yaw = True

        return self.command_velocity(
            vx_fwd_mps=vx_fwd,
            vy_right_mps=vy_right,
            vz_down_mps=vz_down,
            yaw_rate_rad_s=yaw_rate,
            use_yaw_rate=use_yaw,
        )

    def request_land(self) -> bool:
        """Safely request Pixhawk LAND mode (never disarms in air).

        Returns True if LAND command was transmitted while heartbeat was active.
        """
        snap = self._telemetry.get_snapshot()
        if snap.heartbeat is None or snap.heartbeat_age_s is None:
            LOGGER.error("Cannot send LAND: no autopilot heartbeat.")
            return False
        if snap.heartbeat_age_s > self._mav_cfg.heartbeat_timeout_s:
            LOGGER.error("Cannot send LAND: autopilot heartbeat stale (%.2fs).", snap.heartbeat_age_s)
            return False
        if self._rtl_handoff or self._emergency_latched or not snap.heartbeat.armed or snap.heartbeat.mode != self._safety.guided_mode_name:
            LOGGER.warning("LAND inhibited outside an armed, active GUIDED session.")
            return False
        LOGGER.warning("Requesting Pixhawk LAND (MAV_CMD_NAV_LAND)...")
        self._conn.send_land_command()
        self._last_vx = 0.0
        self._last_vy = 0.0
        self._last_vz = 0.0
        return True

    def request_mission_rtl(self, home: tuple[float, float, float]) -> bool:
        """Last-moment mode/home check. Inhibit all further setpoints before transmitting."""
        snap = self._telemetry.get_snapshot()
        age = snap.stream_age_s("HOME_POSITION")
        if (not home or snap.home_gps != home or snap.armed_home_gps != home or age is None
                or snap.rtl_blocker(self._safety)
                or not 0 <= age <= self._safety.telemetry_stale_timeout_s
                or not snap.heartbeat or not snap.heartbeat.armed
                or self._check_mode_and_telemetry_guard(snap)):
            return False
        self._rtl_handoff = True
        self._guided_session_active = False
        self._conn.send_rtl_command()
        return True

    def request_rtl(self) -> bool:
        """Hand control to Pixhawk hardware RTL (mode 6) and latch permanent EMERGENCY stop.

        Never switches back to GUIDED; stops all Pi velocity commands so Pixhawk
        flies home and lands uncontested.
        """
        snap = self._telemetry.get_snapshot()
        if snap.heartbeat is None or snap.heartbeat_age_s is None:
            LOGGER.error("Cannot send RTL: no autopilot heartbeat.")
            return False
        if snap.heartbeat_age_s > self._mav_cfg.heartbeat_timeout_s:
            LOGGER.error("Cannot send RTL: autopilot heartbeat stale (%.2fs).", snap.heartbeat_age_s)
            return False
        if self._rtl_handoff:
            return False
        LOGGER.warning("Requesting Pixhawk RTL (MAV_CMD_DO_SET_MODE -> RTL) and latching Pi EMERGENCY stop...")
        self._conn.send_rtl_command()
        self._emergency_latched = True
        self._guided_session_active = False
        self._last_vx = 0.0
        self._last_vy = 0.0
        self._last_vz = 0.0
        return True

    def set_boundary(self, boundary: BoundaryManager | None) -> None:
        """Replace BoundaryManager ONLY when disarmed and not in an active Guided session."""
        snap = self._telemetry.get_snapshot()
        if self._guided_session_active or (snap.heartbeat is not None and snap.heartbeat.armed):
            raise RuntimeError("Refusing to change geofence boundary while aircraft is armed or actively guided.")
        self._boundary = boundary

    def update_safety_limits_disarmed(self, safety_cfg: SafetyConfig) -> None:
        """Update speed & altitude limits ONLY while disarmed and not actively guided."""
        snap = self._telemetry.get_snapshot()
        if self._guided_session_active or (snap.heartbeat is not None and snap.heartbeat.armed):
            raise RuntimeError("Refusing to change speed/altitude limits while aircraft is armed or actively guided.")
        max_h, max_v, min_alt, max_alt = validate_movement_safety_limits(safety_cfg)
        self._safety = safety_cfg
        self._max_horiz_speed = max_h
        self._max_vert_speed = max_v
        self._min_alt_m = min_alt
        self._max_alt_m = max_alt
        self._limits_configured = True

    def web_launch_blocker(self, action: str, snap: TelemetrySnapshot) -> str | None:
        """Check ground state independently of browser state and mission readiness."""
        hb, endpoint = snap.heartbeat, self._conn.endpoint
        if self._emergency_latched or self._guided_session_active:
            return "Pi control stopped or mission guidance active."
        if not hb or snap.heartbeat_age_s is None or snap.heartbeat_age_s > min(2.0, self._mav_cfg.heartbeat_timeout_s):
            return "Waiting for a fresh Pixhawk heartbeat."
        if (not endpoint or hb.autopilot != 3 or hb.mav_type != 2
                or (hb.system_id, hb.component_id) != (endpoint.system_id, endpoint.component_id)):
            return "Waiting for the connected ArduPilot quadcopter."
        limit = min(1.5, self._safety.telemetry_stale_timeout_s)
        age = snap.stream_age_s("EXTENDED_SYS_STATE")
        if age is None or age > limit:
            return "Waiting for fresh EXTENDED_SYS_STATE from Pixhawk."
        if snap.landed_state != MAV_LANDED_STATE_ON_GROUND:
            return "Pixhawk must confirm the aircraft is on the ground."
        alt, _ = snap.control_altitude(limit)
        pos = snap.position
        if (alt is None or abs(alt) > 0.75 or not snap.position_pair_fresh(limit)
                or not pos or pos.vd_mps is None or not abs(pos.vd_mps) <= 0.25):
            return "Check ground height, vertical speed and position telemetry."
        if action == "disarm":
            return None if hb.armed else "Already disarmed."
        if hb.system_status not in (3, 4):
            return f"Pixhawk reports {hb.system_status_name}."
        if hb.armed != (action == "takeoff_5m"):
            return "Arm first." if not hb.armed else "Already armed."
        if action == "mode_guided":
            return "Already in GUIDED." if hb.mode == "GUIDED" else None
        if hb.mode != "GUIDED" or self._safety.guided_mode_name != "GUIDED":
            return "Select GUIDED and wait for Pixhawk confirmation."
        if (self._min_alt_m is None or self._max_alt_m is None
                or not self._min_alt_m <= WEB_TAKEOFF_M <= self._max_alt_m):
            return "5 m is outside the configured flight limits."
        rc = snap.rc
        if (not rc or snap.captured_mono - rc.timestamp_mono > limit or rc.chancount < 3
                or not 975 <= (rc.chan3_throttle_us or 0) <= 1150 or snap.rc_healthy is False):
            return "Check RC link and low throttle (CH3 975–1150 µs)."
        age = snap.stream_age_s("SYS_STATUS")
        if age is None or age > limit:
            return "Waiting for fresh SYS_STATUS from Pixhawk."
        if snap.launch_health_blocker:
            return snap.launch_health_blocker
        bat = snap.battery
        reserve = self._safety.min_battery_remaining_pct
        if (not bat or bat.voltage_v is None or not math.isfinite(bat.voltage_v)
                or not bat.voltage_v > (self._safety.min_battery_voltage_v or 0)
                or (reserve is not None and (bat.remaining_pct is None or bat.remaining_pct <= reserve))):
            return "Check battery telemetry and reserve."
        return None

    def request_web_launch(self, action: str) -> int:
        reason = self.web_launch_blocker(action, self._telemetry.get_snapshot())
        if reason:
            raise ValueError(reason)
        return self._conn.send_web_launch_command(action)

    def request_disarmed_mode(self, mode_name: str) -> bool:
        """Switch Pixhawk to a manual bench mode (STABILIZE/ALT_HOLD/LOITER) ONLY while DISARMED."""
        snap = self._telemetry.get_snapshot()
        if snap.heartbeat is None or snap.heartbeat_age_s is None:
            LOGGER.error("Cannot switch mode: no autopilot heartbeat.")
            return False
        if snap.heartbeat_age_s > self._mav_cfg.heartbeat_timeout_s:
            LOGGER.error("Cannot switch mode: autopilot heartbeat stale (%.2fs).", snap.heartbeat_age_s)
            return False
        if snap.heartbeat.armed or self._guided_session_active:
            LOGGER.error("Refused mode switch to %s: aircraft is armed or in active GUIDED session.", mode_name)
            return False
        self._conn.send_manual_mode_disarmed(mode_name)
        LOGGER.info("Requested disarmed manual mode %s via MAVLink.", mode_name.strip().upper())
        return True
