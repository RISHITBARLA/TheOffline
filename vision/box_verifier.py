"""Multi-gate false-positive filter for downward/45-degree box detections (Task 5).

Before locking a candidate target in autonomous flight, enforces:
1. Slant-range minimum pixel floor (drops distant pixel noise).
2. Projected physical ground size vs measured box ``L x W x H`` dimensions.
3. Projected world coordinate inside ``BoundaryManager`` outer geofence.
4. Multi-frame world-position agreement within 1.0 m across recent frames.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Sequence

from core.config_loader import CameraConfig, VisionConfig
from navigation.boundary_manager import BoundaryManager
from vision.box_detection import (
    BoxCandidate,
    BoxDetectionError,
    CameraCalibration,
    estimate_ground_offset_m,
)


@dataclass(frozen=True)
class BoxVerificationResult:
    """Outcome of multi-gate false-positive evaluation for one detection cycle."""

    accepted: bool
    lock_approved: bool
    tentative: bool
    reject_reason: str | None
    candidate: BoxCandidate | None
    world_ne: tuple[float, float] | None
    projected_width_m: float | None
    projected_depth_m: float | None
    slant_range_m: float | None
    agreed_hits: int
    required_hits: int
    strong_confirmed: bool = False
    early_locked: bool = False


class BoxVerifier:
    """Rejects oversized tiles/mats, distant noise, out-of-fence blobs, and unstable ghosts."""

    def __init__(
        self,
        vision_cfg: VisionConfig,
        camera_cfg: CameraConfig,
        calibration: CameraCalibration | None = None,
        *,
        size_min_factor: float = 0.45,
        size_max_factor: float = 1.85,
        min_expected_box_px: float = 8.0,
        world_agree_radius_m: float = 1.0,
        early_lock_hits: int = 2,
    ) -> None:
        self._vision = vision_cfg
        self._camera = camera_cfg
        self._calib = calibration
        self._size_min_factor = float(size_min_factor)
        self._size_max_factor = float(size_max_factor)
        self._min_expected_box_px = float(min_expected_box_px)
        self._world_agree_radius_m = float(world_agree_radius_m)
        self._required_hits = max(1, int(vision_cfg.confirmation_frames))
        self._early_lock_hits = max(1, min(self._required_hits, int(early_lock_hits)))
        self._window_size = max(self._required_hits, int(vision_cfg.confirmation_window))
        self._world_history: deque[tuple[float, float] | None] = deque(maxlen=self._window_size)

    def reset(self) -> None:
        """Clear accumulated world-position agreement history."""
        self._world_history.clear()

    def _focal_px(self, frame_w: int, frame_h: int) -> float:
        if self._calib is not None:
            fx, fy, _, _ = self._calib.scaled_intrinsics(frame_w, frame_h)
            return 0.5 * (fx + fy)
        fx = float(frame_w) / (2.0 * math.tan(math.radians(self._camera.hfov_deg / 2.0)))
        fy = float(frame_h) / (2.0 * math.tan(math.radians(self._camera.vfov_deg / 2.0)))
        return 0.5 * (fx + fy)

    def _estimate_physical_span_m(
        self,
        cand: BoxCandidate,
        frame_w: int,
        frame_h: int,
        altitude_m: float,
        roll_rad: float,
        pitch_rad: float,
        yaw_rad: float | None,
        slant_range_m: float,
    ) -> tuple[float, float]:
        bx, by, bw, bh = cand.bbox
        cx, cy = bx + 0.5 * bw, by + 0.5 * bh
        f_avg = self._focal_px(frame_w, frame_h)
        is_cal = False

        try:
            left = estimate_ground_offset_m(
                bx,
                cy,
                altitude_m,
                self._camera,
                frame_w,
                frame_h,
                roll_rad=roll_rad,
                pitch_rad=pitch_rad,
                yaw_rad=yaw_rad,
                camera_yaw_offset_deg=self._vision.camera_yaw_offset_deg,
                camera_pitch_deg=self._vision.camera_pitch_deg,
                calibration=self._calib,
                pixel_already_undistorted=is_cal,
            )
            right = estimate_ground_offset_m(
                bx + bw,
                cy,
                altitude_m,
                self._camera,
                frame_w,
                frame_h,
                roll_rad=roll_rad,
                pitch_rad=pitch_rad,
                yaw_rad=yaw_rad,
                camera_yaw_offset_deg=self._vision.camera_yaw_offset_deg,
                camera_pitch_deg=self._vision.camera_pitch_deg,
                calibration=self._calib,
                pixel_already_undistorted=is_cal,
            )
            proj_w = math.hypot(right.forward_m - left.forward_m, right.right_m - left.right_m)
        except (BoxDetectionError, ValueError):
            proj_w = (float(bw) * slant_range_m) / max(1.0, f_avg)

        try:
            top = estimate_ground_offset_m(
                cx,
                by,
                altitude_m,
                self._camera,
                frame_w,
                frame_h,
                roll_rad=roll_rad,
                pitch_rad=pitch_rad,
                yaw_rad=yaw_rad,
                camera_yaw_offset_deg=self._vision.camera_yaw_offset_deg,
                camera_pitch_deg=self._vision.camera_pitch_deg,
                calibration=self._calib,
                pixel_already_undistorted=is_cal,
            )
            bot = estimate_ground_offset_m(
                cx,
                by + bh,
                altitude_m,
                self._camera,
                frame_w,
                frame_h,
                roll_rad=roll_rad,
                pitch_rad=pitch_rad,
                yaw_rad=yaw_rad,
                camera_yaw_offset_deg=self._vision.camera_yaw_offset_deg,
                camera_pitch_deg=self._vision.camera_pitch_deg,
                calibration=self._calib,
                pixel_already_undistorted=is_cal,
            )
            proj_d = math.hypot(top.forward_m - bot.forward_m, top.right_m - bot.right_m)
        except (BoxDetectionError, ValueError):
            proj_d = (float(bh) * slant_range_m) / max(1.0, f_avg)

        return (proj_w, proj_d)

    def _estimate_top_cotangent(
        self,
        cand: BoxCandidate,
        frame_w: int,
        frame_h: int,
        altitude_m: float,
        roll_rad: float,
        pitch_rad: float,
        yaw_rad: float | None,
        center_horiz_m: float,
    ) -> float:
        """Return cot(depression) at the top edge of ``cand`` to bound 3D box height ground shadow."""
        bx, by, bw, _ = cand.bbox
        cx = bx + 0.5 * bw
        try:
            top = estimate_ground_offset_m(
                cx,
                by,
                altitude_m,
                self._camera,
                frame_w,
                frame_h,
                roll_rad=roll_rad,
                pitch_rad=pitch_rad,
                yaw_rad=yaw_rad,
                camera_yaw_offset_deg=self._vision.camera_yaw_offset_deg,
                camera_pitch_deg=self._vision.camera_pitch_deg,
                calibration=self._calib,
                pixel_already_undistorted=False,
            )
            horiz = top.horizontal_distance_m
        except (BoxDetectionError, ValueError):
            horiz = center_horiz_m
        return min(5.0, max(0.0, float(horiz) / max(0.25, float(altitude_m))))

    def evaluate(
        self,
        candidates: Sequence[BoxCandidate],
        frame_w: int,
        frame_h: int,
        altitude_m: float,
        drone_ne: tuple[float, float] | None,
        roll_rad: float = 0.0,
        pitch_rad: float = 0.0,
        yaw_rad: float | None = None,
        boundary: BoundaryManager | None = None,
    ) -> BoxVerificationResult:
        """Validate candidates against slant pixel floor, physical dimensions, fence, and 1m agreement."""
        if not candidates or altitude_m <= 0.0 or frame_w <= 0 or frame_h <= 0:
            self._world_history.append(None)
            return BoxVerificationResult(
                accepted=False,
                lock_approved=False,
                tentative=False,
                reject_reason="no_candidates" if candidates else None,
                candidate=None,
                world_ne=None,
                projected_width_m=None,
                projected_depth_m=None,
                slant_range_m=None,
                agreed_hits=0,
                required_hits=self._required_hits,
            )

        box_l = float(self._vision.box_length_m)
        box_w = float(self._vision.box_width_m)
        box_h = float(self._vision.box_height_m)
        top_diag_m = math.hypot(box_l, box_w)
        min_dim_m = min(box_l, box_w) * self._size_min_factor
        is_oblique = abs(float(self._vision.camera_pitch_deg)) >= 12.0
        # Nadir fallback symmetric bound; oblique views compute exact 3D height ground-shadow below.
        max_dim_m = (top_diag_m + box_h) * self._size_max_factor
        f_avg = self._focal_px(frame_w, frame_h)

        last_reject = "no_valid_candidate"
        for cand in candidates:
            try:
                center_off = estimate_ground_offset_m(
                    pixel_x=cand.top_center_px[0],
                    pixel_y=cand.top_center_px[1],
                    altitude_m=altitude_m,
                    camera_cfg=self._camera,
                    image_width_px=frame_w,
                    image_height_px=frame_h,
                    roll_rad=roll_rad,
                    pitch_rad=pitch_rad,
                    yaw_rad=yaw_rad,
                    camera_yaw_offset_deg=self._vision.camera_yaw_offset_deg,
                    camera_pitch_deg=self._vision.camera_pitch_deg,
                    calibration=self._calib,
                )
            except (BoxDetectionError, ValueError):
                last_reject = "ray_above_horizon"
                continue

            slant_m = math.hypot(altitude_m, center_off.horizontal_distance_m)
            expected_min_px = (min(box_l, box_w) * f_avg) / max(0.2, slant_m)
            bw, bh = int(cand.bbox[2]), int(cand.bbox[3])
            if expected_min_px < self._min_expected_box_px or min(bw, bh) < max(5.0, 0.30 * expected_min_px):
                last_reject = "slant_too_small_px"
                continue

            proj_w, proj_d = self._estimate_physical_span_m(
                cand, frame_w, frame_h, altitude_m, roll_rad, pitch_rad, yaw_rad, slant_m
            )
            if is_oblique:
                cot_top = self._estimate_top_cotangent(
                    cand, frame_w, frame_h, altitude_m, roll_rad, pitch_rad, yaw_rad,
                    center_off.horizontal_distance_m,
                )
                px_w_margin_m = (3.5 * slant_m) / max(100.0, f_avg)
                px_d_margin_m = (3.5 * altitude_m * (1.0 + cot_top * cot_top)) / max(100.0, f_avg)
                max_w_m = (top_diag_m + 0.35 * box_h) * self._size_max_factor + px_w_margin_m
                max_d_m = (top_diag_m + box_h * cot_top) * self._size_max_factor + px_d_margin_m
                size_invalid = (
                    min(proj_w, proj_d) < min_dim_m
                    or proj_w > max_w_m
                    or proj_d > max_d_m
                )
            else:
                size_invalid = (
                    min(proj_w, proj_d) < min_dim_m
                    or max(proj_w, proj_d) > max_dim_m
                )
            if size_invalid:
                last_reject = "size_out_of_range"
                continue

            world_ne: tuple[float, float] | None = None
            if drone_ne is not None:
                if center_off.north_m is not None and center_off.east_m is not None:
                    wn = float(drone_ne[0]) + float(center_off.north_m)
                    we = float(drone_ne[1]) + float(center_off.east_m)
                else:
                    y_use = 0.0 if yaw_rad is None else float(yaw_rad)
                    wn = float(drone_ne[0]) + (center_off.forward_m * math.cos(y_use) - center_off.right_m * math.sin(y_use))
                    we = float(drone_ne[1]) + (center_off.forward_m * math.sin(y_use) + center_off.right_m * math.cos(y_use))
                world_ne = (wn, we)
                if boundary is not None and not boundary.is_inside_outer(wn, we):
                    last_reject = "outside_geofence"
                    continue

            # Candidate passed all single-frame physical & geofence gates -> track 1m world agreement
            self._world_history.append(world_ne)
            if world_ne is None:
                agreed_hits = sum(1 for item in self._world_history if item is not None)
                if agreed_hits == 0:
                    agreed_hits = 1
            else:
                agreed_hits = sum(
                    1
                    for prev in self._world_history
                    if prev is not None and math.hypot(prev[0] - world_ne[0], prev[1] - world_ne[1]) <= self._world_agree_radius_m
                )

            strong_ok = agreed_hits >= self._required_hits
            early_ok = agreed_hits >= self._early_lock_hits and not strong_ok
            lock_ok = strong_ok or early_ok
            return BoxVerificationResult(
                accepted=True,
                lock_approved=lock_ok,
                tentative=(agreed_hits >= 1) and not lock_ok,
                reject_reason=None if lock_ok else "awaiting_world_agreement",
                candidate=cand,
                world_ne=world_ne,
                projected_width_m=round(proj_w, 3),
                projected_depth_m=round(proj_d, 3),
                slant_range_m=round(slant_m, 3),
                agreed_hits=agreed_hits,
                required_hits=self._required_hits,
                strong_confirmed=strong_ok,
                early_locked=early_ok,
            )

        self._world_history.append(None)
        return BoxVerificationResult(
            accepted=False,
            lock_approved=False,
            tentative=False,
            reject_reason=last_reject,
            candidate=None,
            world_ne=None,
            projected_width_m=None,
            projected_depth_m=None,
            slant_range_m=None,
            agreed_hits=0,
            required_hits=self._required_hits,
        )
