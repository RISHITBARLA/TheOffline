"""Simulation only. No transport, hardware or motor interfaces.

Each tick consumes one capture and returns a bounded request in body axes.
The session start is supplied by the shared round clock, never reset on lock.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, replace

from mission.qr_evidence import Burst
from mission.qr_payload_parser import extract_two_digit_code
from mission.qr_trial import MAX_IMAGE_AGE_S, MAX_LOCK_SHIFT_M, scan_floor
from vision.qr_geometry import Lens, Pose
from vision.qr_readability import diagnose, measure, quad, quad_center
from vision.qr_scanner import QRDecodeResult, trace_decode


@dataclass(frozen=True)
class Observation:
    now: float
    capture: float
    sensor_id: str
    pose: Pose
    relative_alt: float  # separate flight limit, never used as measured clearance
    velocity_ned: tuple[float, float, float]
    lens: Lens
    target_id: str | None
    metrics: dict
    range_check_m: float | None  # independent horizontal range, not derived from this pixel
    confirmed: bool
    reading: QRDecodeResult | None = None
    digest: str | None = None
    preview: bool = False
    nav_error: float = .08
    height_error: float = .08
    target_error: float = .10
    angle_error_deg: float = .5
    battery_ok: bool = True
    telemetry_ok: bool = True
    camera_ok: bool = True
    mode: str = "GUIDED"
    pilot_override: bool = False
    emergency: bool = False


@dataclass(frozen=True)
class Decision:
    state: str
    reason: str
    forward: float = 0.
    down: float = 0.
    yaw_rate: float = 0.
    distance: float | None = None
    uncertainty: float | None = None
    stop_margin: float | None = None
    code: str | None = None


def scan(image, scanner, *, box, top, modules, qr=None, **metadata):
    """Decode the current unscaled Y crop before any movement decision."""
    from vision.qr_readability import find_qr
    x, y, w, h = box
    pad = round(max(w, h)*.25)
    bounds = (x-pad, y-pad, w+2*pad, h+2*pad)
    with trace_decode() as trace:
        result = scanner.scan_roi(image, box, padding_px=pad)
        if trace.stopped() or trace.conflict:
            result = None
    corners = result.polygon if result and len(result.polygon) == 4 else qr
    if corners is None:
        corners = find_qr(image, bounds)
    metrics = measure(image, box=box, top=top, qr=corners, crop=bounds, modules=modules, **metadata)
    return dict(metrics=metrics, reading=result, digest=hashlib.sha256(image.tobytes()).hexdigest())


def stopping_guard(obs, settings, fence, target, uncertainty, proposed, points):
    """Independent worst-case travel bound including reaction, braking and drift."""
    s, ctrl, p = settings.safety, settings.control, obs.pose
    vn, ve, vd = obs.velocity_ned
    speed = max(math.hypot(vn, ve), proposed.forward)
    down = max(0., vd, proposed.down)
    delay = max(ctrl.boundary_lookahead_s, obs.now-obs.capture+1/settings.mission.control_loop_hz)
    travel = speed*delay + speed**2/(2*ctrl.max_horizontal_accel_mps2)
    drop = down*delay + down**2/(2*ctrl.max_vertical_accel_mps2)
    climb = max(0., -vd)*delay + min(0., vd)**2/(2*ctrl.max_vertical_accel_mps2)
    distance = math.dist((p.north, p.east), target)
    box_radius = math.hypot(settings.vision.box_width_m, settings.vision.box_length_m)/2
    # Extra simulated separation from the nearest corner. Not a measured airframe envelope.
    margin = distance - travel - uncertainty - box_radius - .75
    if (margin <= 0 or p.height_agl-settings.vision.box_height_m-obs.height_error-drop <= .75
            or obs.relative_alt-obs.height_error-drop < scan_floor(settings)
            or obs.relative_alt+obs.height_error+climb > s.max_altitude_m):
        return "INSUFFICIENT_CLEARANCE", margin
    if speed > s.max_horizontal_speed_mps or down > s.max_vertical_speed_mps:
        return "SPEED_LIMIT", margin
    # A safe disc covers all velocity directions, including cross-track residual motion.
    if fence.signed_margin_distance_m(p.north, p.east) < travel + obs.nav_error:
        return "GEOFENCE", margin
    yaw = p.attitude[2]
    for heading in (yaw, math.atan2(ve, vn)):
        for descent in (0., drop):
            for shift in (0., travel):
                future = replace(p, north=p.north+shift*math.cos(heading),
                                 east=p.east+shift*math.sin(heading), height_agl=p.height_agl-descent,
                                 attitude=(*p.attitude[:2], yaw+proposed.yaw_rate*delay))
                for corner in points:
                    if not obs.lens.contains(obs.lens.pixel(corner, p, settings.vision.box_height_m),
                                             settings.navigation.footprint_usable_ratio):
                        return "LINE_OF_SIGHT", margin
                    px = obs.lens.pixel(corner, future, settings.vision.box_height_m)
                    if not obs.lens.contains(px, settings.navigation.footprint_usable_ratio):
                        return "LINE_OF_SIGHT", margin
    return None, margin


class Servo:
    """After detection, retain an identity anchor but reproject every fresh observation."""
    def __init__(self, settings, rule, fence, round_start):
        self.cfg, self.rule, self.fence, self.start = settings, rule, fence, round_start
        self.anchor = self.identity = self.terminal = self.lock_time = None
        self.last_seen = self.last_capture = self.last_now = -math.inf
        self.ids, self.digests = set(), set()
        self.misses = 0
        self._reset_votes()

    def _reset_votes(self):
        self.burst = Burst(self.rule, self.cfg.vision.qr_burst_frames, self.cfg.vision.qr_burst_min_votes)

    def _end(self, reason, state="RETURN_OR_LAND", code=None):
        self.terminal = Decision(state, reason, code=code)
        return self.terminal

    def _lost(self, o, reason):
        self._reset_votes()
        if self.anchor is None:
            return Decision("SEARCHING", reason)
        if o.now-self.last_seen >= self.cfg.mission.box_lost_timeout_s:
            return self._end(reason)
        return Decision("TARGET_REACQUISITION", reason)

    def step(self, o):
        if self.terminal:
            return self.terminal
        s, m, p = self.cfg.safety, self.cfg.mission, o.pose
        if o.emergency:
            return self._end("EMERGENCY", "EMERGENCY")
        if o.pilot_override or o.mode != s.guided_mode_name:
            return self._end("PILOT_OVERRIDE" if o.pilot_override else o.mode, "PILOT_OVERRIDE")
        if (not all(map(math.isfinite, (self.start, o.now, o.capture, o.relative_alt, *o.velocity_ned,
                                        o.nav_error, o.target_error, o.angle_error_deg, o.height_error)))
                or o.now < self.start or o.now < self.last_now
                or min(o.nav_error, o.target_error, o.angle_error_deg, o.height_error) < 0):
            return self._end("INVALID_GEOMETRY")
        self.last_now = o.now
        if o.now-self.start >= min(300., m.max_uav_phase_time_s):
            return self._end("MISSION_TIMEOUT")
        if not o.telemetry_ok or not 0 <= o.now-p.time_s <= MAX_IMAGE_AGE_S:
            return self._end("TELEMETRY_LOSS", "FAILSAFE")
        if not o.battery_ok:
            return self._end("BATTERY_RESERVE", "FAILSAFE")
        if not o.camera_ok:
            return self._end("CAMERA_FAILURE")
        if not self.fence or self.fence.signed_margin_distance_m(p.north, p.east) < o.nav_error:
            return self._end("GEOFENCE", "FAILSAFE")
        if (s.min_altitude_m is None or s.max_altitude_m is None
                or not s.min_altitude_m <= o.relative_alt <= s.max_altitude_m):
            return self._end("ALTITUDE", "FAILSAFE")
        if self.lock_time is not None and o.now-self.lock_time >= m.approach_timeout_s:
            return self._end("APPROACH_TIMEOUT")
        if (not 0 <= o.now-o.capture <= MAX_IMAGE_AGE_S or o.capture <= self.last_capture
                or not o.sensor_id or o.sensor_id in self.ids):
            return self._lost(o, "STALE_FRAME")
        self.ids.add(o.sensor_id)
        self.last_capture = o.capture
        if not o.confirmed or not o.target_id or (self.identity and o.target_id != self.identity):
            return self._lost(o, "TARGET_LOST" if self.anchor else "NO_BOX")
        try:
            return self._observe(o)
        except (ValueError, ArithmeticError):
            return self._end("INVALID_GEOMETRY")

    def _observe(self, o):
        v, m, p = self.cfg.vision, self.cfg.mission, o.pose
        lens, q = o.lens, o.metrics
        surface = q.get("qr") or q.get("top")
        if not surface or not q.get("box"):
            return self._lost(o, "TARGET_LOST")
        if (not lens or tuple(q["size"]) != lens.stream.size or o.nav_error > .5
                or o.range_check_m is None or not math.isfinite(o.range_check_m) or o.range_check_m <= 0
                or not 0 <= o.angle_error_deg <= 5):
            return self._end("INVALID_GEOMETRY")
        if any(not lens.contains(corner) for corner in surface):
            return self._lost(o, "QR_OUT_OF_FRAME")
        center = quad_center(surface)
        if q.get("qr") and q.get("top"):
            import cv2
            # Padding can reach a neighbouring label. Never let it take over the lock.
            if cv2.pointPolygonTest(quad(q["top"]), center, False) < 0:
                return self._lost(o, "TARGET_LOST")

        def project(pixel, camera=lens, pose=p):
            hit = camera.intersect(pixel, pose, v.box_height_m, o.capture)
            return hit["north_m"], hit["east_m"]

        pos = (p.north, p.east)
        target = project(center)
        distance = math.dist(target, pos)
        uncertainty = o.nav_error + o.target_error + max(
            math.dist(target, project(center, replace(lens, tilt_deg=lens.tilt_deg+a*o.angle_error_deg),
                                      replace(p, height_agl=p.height_agl+b*o.height_error)))
            for a in (-1, 1) for b in (-1, 1))
        if (uncertainty >= MAX_LOCK_SHIFT_M or abs(distance-o.range_check_m) > uncertainty
                or not self.fence.is_inside_outer(*target)):
            return self._end("INVALID_GEOMETRY")
        if self.anchor and math.dist(self.anchor, target) > MAX_LOCK_SHIFT_M:
            return self._lost(o, "TARGET_LOST")
        if not self.anchor:
            self.anchor, self.identity, self.lock_time = target, o.target_id, o.now
        self.last_seen = o.capture
        flags = diagnose(q, age_s=o.now-o.capture, stable=True, min_ppm=v.qr_min_pixels_per_module,
                         min_sharpness=v.qr_min_sharpness, locked=True)
        if o.preview:
            return Decision("QR_QUALITY_CHECK", "PREVIEW_ONLY")
        if o.reading is not None:
            if not o.digest or o.digest in self.digests:
                return Decision("QR_VALIDATION", "STALE_FRAME")
            self.digests.add(o.digest)
            if not self.burst.admit(o.sensor_id, o.capture, o.now):
                return Decision("QR_VALIDATION", "STALE_FRAME")
            outcome = self.burst.vote(o.reading)
            if outcome.consensus_reached:
                digits = extract_two_digit_code(outcome.confirmed_payload, self.rule).two_digit_code
                return self._end("SUCCESS", code=digits)
            flags = [self.burst.reason]
        elif self.burst.outcome and self.burst.outcome.vote_counts:
            # A single valid read buys a bounded stationary verification window.
            if self.burst.admit(o.sensor_id, o.capture, o.now):
                if self.burst.vote(None).vote_counts:
                    flags = ["NO_CONSENSUS"]
        if flags != ["QR_TOO_SMALL"]:
            self.misses += 1
            if self.misses >= m.qr_max_scan_attempts * min(v.qr_burst_frames, 5):
                return self._end(flags[0])
            return Decision("QR_VALIDATION" if o.reading else "QR_QUALITY_CHECK",
                            flags[0], distance=distance, uncertainty=uncertainty)
        # Aim at the observed top. Spread remaining forward travel over the available descent.
        self._reset_votes()
        error = math.remainder(math.atan2(target[1]-p.east, target[0]-p.north)
                               - p.attitude[2] - math.radians(lens.yaw_deg), math.tau)
        yaw_cap = math.radians(min(self.cfg.control.max_yaw_rate_deg_s, 8.))
        turn = max(-yaw_cap, min(yaw_cap, error))
        room = o.relative_alt-scan_floor(self.cfg)-o.height_error
        if abs(error) > math.radians(4):
            proposal = Decision("TARGET_ALIGNMENT", "BEARING", yaw_rate=turn)
        else:
            # A lower target in the image requires more descent per metre forward.
            vertical = center[1]/lens.stream.size[1]-.5
            down = min(.24, max(0., room*.35), max(0., .18+.5*vertical))
            forward = float(min(m.align_max_speed_mps, .45, max(0., .34-.6*vertical)))
            down = float(down)
            proposal = Decision("VISUAL_APPROACH", flags[0], forward, down, turn)
        corners = [project(corner) for corner in quad(q.get("top") or surface)]
        block, margin = stopping_guard(o, self.cfg, self.fence, target, uncertainty, proposal, corners)
        if block:
            return self._end(block)
        return replace(proposal, distance=distance, uncertainty=uncertainty, stop_margin=margin)
