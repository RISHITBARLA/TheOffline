"""Offline ADDC scoring clock and approach envelope. No transport, launch or hardware API."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import math
from pathlib import Path

from core.config_loader import load_settings
from mission.qr_trial import guide, MAX_IMAGE_AGE_S
from navigation.boundary_manager import BoundaryDefinition, BoundaryManager, point_to_segment_distance_m
from navigation.geo import GeoOrigin, LocalPointNE, distance_ne_m


@dataclass
class Round:
    boundary: BoundaryManager
    start: LocalPointNE
    assigned_home: LocalPointNE
    landing_center: LocalPointNE
    radius: float
    exclusions: tuple = ()
    signal_s: float | None = None
    aborted: bool = False
    recovering: bool = False
    handoff_s: float | None = None
    touchdown_s: float | None = None
    operative_s: float | None = None

    def clear(self, a, b):
        return self.boundary.is_segment_safe(a, b) and all(
            point_to_segment_distance_m(n, e, a.north_m, a.east_m, b.north_m, b.east_m)
            > r + self.boundary.margin_m for n, e, r in self.exclusions
        )

    def signal(self, t, *, marshal, disarmed, origin, autonomous):
        if (self.signal_s is not None or self.aborted or not math.isfinite(t) or t < 120
                or not marshal or not disarmed or not autonomous or origin != self.boundary.origin
                or not math.isfinite(self.radius) or self.radius <= 0
                or not self.clear(self.start, self.assigned_home)
                or not self.clear(self.assigned_home, self.landing_center)
                or distance_ne_m(self.assigned_home, self.landing_center) > self.radius):
            return False
        self.signal_s = t
        return True

    def remaining(self, t):
        if self.signal_s is None or not math.isfinite(t) or t < self.signal_s:
            raise ValueError("Official start signal required")
        return max(0., 300 - (t - self.signal_s))

    def action(self, t, current, predicted, *, capture_s, pose_s, same_target=True,
               nav_ok=True, override=False, energy_ok=True, reserve_s=60):
        if override or self.aborted:
            self.aborted = True
            return "ABORT"
        if self.signal_s is None:
            return "INHIBIT"
        if not nav_ok or not self.clear(current, current):
            self.aborted = True
            return "FAILSAFE"
        if self.recovering or self.handoff_s is not None or self.remaining(t) <= reserve_s or not energy_ok:
            self.recovering = True
            return "RETURN" if self.clear(current, self.assigned_home) else "HOLD"
        if (not same_target or not 0 <= t - capture_s <= MAX_IMAGE_AGE_S
                or not 0 <= t - pose_s <= .5 or not self.clear(current, predicted)):
            return "HOLD"
        return "APPROACH"

    def handoff(self, t, digits):
        if (not self.aborted and not self.recovering and self.handoff_s is None and self.remaining(t) > 0
                and len(digits) == 2 and digits.isascii() and digits.isdigit()):
            self.handoff_s = t

    def touchdown(self, t, position):
        if (self.remaining(t) > 0 and self.clear(position, position)
                and distance_ne_m(position, self.landing_center) <= self.radius
                and distance_ne_m(position, self.assigned_home) <= self.radius):
            self.touchdown_s = t

    def operative_return(self, t):
        if self.handoff_s is not None and t >= self.handoff_s and self.remaining(t) > 0:
            self.operative_s = t

    @property
    def completed(self):
        return not self.aborted and self.touchdown_s is not None and self.operative_s is not None


def fixture():
    origin = GeoOrigin(-35.36, 149.16)
    boundary = BoundaryManager(BoundaryDefinition(shape="circle", circle_center_gps=(-35.36, 149.16),
                                                 circle_radius_m=15), margin_m=2, origin=origin)
    return Round(boundary, LocalPointNE(0, 0), LocalPointNE(0, 0), LocalPointNE(.2, 0), 1.5)


def simulate():
    """Level, north-facing mock with fresh observations and a scripted early QR handoff."""
    settings = load_settings("config/settings.json")
    trial = fixture()
    trial.signal(120, marshal=True, disarmed=True, origin=trial.boundary.origin, autonomous=True)
    dt = 1 / settings.mission.control_loop_hz
    n, h, vx, vz = 0., settings.navigation.search_altitude_m, 0., 0.
    for tick in range(int(settings.mission.approach_timeout_s/dt)):
        t = 140 + tick*dt  # setup, launch and search already consumed 20 seconds
        cmd = guide(settings, h, 2.5, 5.25-n, 0, tick*dt)
        ax, az = settings.control.max_horizontal_accel_mps2, settings.control.max_vertical_accel_mps2
        vx += max(-ax*dt, min(ax*dt, cmd.forward_mps-vx))
        vz += max(-az*dt, min(az*dt, cmd.down_mps-vz))
        current = LocalPointNE(n, 0)
        predicted = LocalPointNE(n + vx*settings.control.boundary_lookahead_s + vx**2/(2*ax), 0)
        if tick == 50:
            trial.handoff(t, "07")
        action = trial.action(t, current, predicted, capture_s=t-.05, pose_s=t-.02,
                              same_target=not 20 <= tick < 25)
        if action != "APPROACH":
            vx = vz = 0.  # requested hold, not measured aircraft deceleration
        inner = trial.boundary.signed_margin_distance_m(n, 0)
        if (inner < 0 or vx > settings.safety.max_horizontal_speed_mps
                or vz > settings.safety.max_vertical_speed_mps
                or h - vz*dt - vz**2/(2*az) < settings.safety.min_altitude_m
                or h > settings.safety.max_altitude_m or cmd.phase == "stop"):
            raise ValueError("Unsafe simulated approach")
        yield dict(t_s=t, remaining_s=trial.remaining(t), action=action, height_m=h, north_m=n,
                   predicted_north_m=predicted.north_m, inner_m=inner, outer_m=inner+trial.boundary.margin_m,
                   request_forward=vx, request_down=vz)
        if action == "RETURN":
            return
        n, h = n+vx*dt, h-vz*dt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    rows = list(simulate())
    with args.csv.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "simulation steps", rows[-1]["action"])
