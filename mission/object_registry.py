"""Multi-object aerial survey registry, ground geolocation, evidence archive & revisit planner.

Architecture:
- Decoupled from the 30-slot rolling CircularQrPhotoBuffer: temporary buffer slots cycle freely
  while ``MultiObjectRegistry`` (registry.json) and ``EvidenceArchive`` preserve object identities
  and important verified/unresolved photographs permanently (until explicit retention cleanup).
- Never issues MAVLink flight commands directly; ``RevisitPlanner`` only recommends prioritized
  candidates after checking uncertainty, battery reserve, hazard class, and max retry bounds.
"""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)

# Logical object categories (distinct from raw detector class names)
CAT_INSPECTION_TARGET = "INSPECTION_TARGET"
CAT_FLIGHT_HAZARD = "FLIGHT_HAZARD"
CAT_QR_CANDIDATE = "QR_CANDIDATE"
CAT_UNKNOWN_OBJECT = "UNKNOWN_OBJECT"

# QR verification states
QR_NOT_FOUND = "QR_NOT_FOUND"
QR_CANDIDATE = "QR_CANDIDATE"
QR_DECODE_FAILED = "QR_DECODE_FAILED"
QR_DECODED = "QR_DECODED"
QR_VERIFIED = "QR_VERIFIED"
QR_AMBIGUOUS = "QR_AMBIGUOUS"
QR_NEEDS_REVISIT = "NEEDS_REVISIT"

# Inspection states
INSP_PENDING = "PENDING"
INSP_IN_PROGRESS = "IN_PROGRESS"
INSP_COMPLETE = "COMPLETE"
INSP_NEEDS_REVISIT = "NEEDS_REVISIT"
INSP_MANUAL_REVIEW = "MANUAL_REVIEW"
INSP_SKIPPED_HAZARD = "SKIPPED_HAZARD"

_EARTH_RADIUS_M = 6378137.0


@dataclass(frozen=True)
class GroundEstimate:
    """Estimated ground position and horizontal uncertainty (NOT survey-grade)."""

    local_north_m: float
    local_east_m: float
    latitude: float | None
    longitude: float | None
    ground_elevation_m: float
    uncertainty_m: float
    range_m: float


def estimate_object_ground_position(
    *,
    drone_north_m: float,
    drone_east_m: float,
    drone_alt_agl_m: float,
    body_forward_m: float,
    body_right_m: float,
    drone_yaw_deg: float,
    drone_lat: float | None = None,
    drone_lon: float | None = None,
    ground_elevation_m: float = 0.0,
    gps_hdop: float | None = None,
    camera_pitch_deg: float = 62.0,
    attitude_sigma_deg: float = 2.0,
    calibration_is_nominal: bool = True,
) -> GroundEstimate:
    """Convert body-frame ground offset into local NE, optional lat/lon, and uncertainty."""
    yaw_rad = math.radians(float(drone_yaw_deg))
    cos_y, sin_y = math.cos(yaw_rad), math.sin(yaw_rad)
    dn = body_forward_m * cos_y - body_right_m * sin_y
    de = body_forward_m * sin_y + body_right_m * cos_y

    obj_n = float(drone_north_m) + dn
    obj_e = float(drone_east_m) + de
    horiz_range = math.hypot(body_forward_m, body_right_m)
    slant_range = math.hypot(horiz_range, max(0.0, float(drone_alt_agl_m)))

    lat: float | None = None
    lon: float | None = None
    if drone_lat is not None and drone_lon is not None:
        lat = float(drone_lat) + math.degrees(dn / _EARTH_RADIUS_M)
        cos_lat = max(1e-6, math.cos(math.radians(float(drone_lat))))
        lon = float(drone_lon) + math.degrees(de / (_EARTH_RADIUS_M * cos_lat))

    # Conservative horizontal 1-sigma uncertainty combining attitude error, GPS HDOP, and calib fallback.
    pitch_err_m = slant_range * math.radians(max(0.5, float(attitude_sigma_deg))) / max(
        0.25, math.sin(math.radians(max(10.0, min(89.0, 90.0 - float(camera_pitch_deg)))))
    )
    gps_err_m = max(0.5, float(gps_hdop) * 1.2) if gps_hdop is not None else 1.5
    calib_factor = 1.4 if calibration_is_nominal else 1.0
    uncertainty_m = round(math.hypot(pitch_err_m, gps_err_m) * calib_factor, 2)

    return GroundEstimate(
        local_north_m=round(obj_n, 3),
        local_east_m=round(obj_e, 3),
        latitude=round(lat, 7) if lat is not None else None,
        longitude=round(lon, 7) if lon is not None else None,
        ground_elevation_m=round(float(ground_elevation_m), 2),
        uncertainty_m=uncertainty_m,
        range_m=round(horiz_range, 2),
    )


@dataclass
class ObjectRecord:
    """Persistent registry entry for one unique detected ground/scene object."""

    object_id: str
    object_class: str
    category: str
    first_seen: float
    last_seen: float
    detection_count: int
    confidence: float
    latitude: float | None
    longitude: float | None
    local_north: float
    local_east: float
    ground_elevation: float
    location_uncertainty: float
    first_image: str | None = None
    latest_image: str | None = None
    qr_status: str = QR_NOT_FOUND
    qr_candidate_confidence: float = 0.0
    decoded_payload: str | None = None
    inspection_status: str = INSP_PENDING
    retry_count: int = 0
    association_uncertain: bool = False
    evidence_reference: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EvidenceArchive:
    """Copies important photographs out of the 30-slot rolling buffer so overwrites never lose evidence."""

    def __init__(self, archive_dir: str | Path) -> None:
        self.archive_dir = Path(archive_dir)
        self.archive_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def preserve(self, object_id: str, source_path: str | Path, *, tag: str = "evidence") -> str | None:
        src = Path(source_path)
        if not src.is_file():
            LOGGER.warning("EvidenceArchive: source missing for %s: %s", object_id, src)
            return None
        with self._lock:
            obj_dir = self.archive_dir / object_id
            obj_dir.mkdir(parents=True, exist_ok=True)
            stamp = int(time.time() * 1000)
            dest = obj_dir / f"{tag}_{stamp}_{src.name}"
            tmp = obj_dir / f".{dest.name}.tmp"
            try:
                shutil.copy2(src, tmp)
                os.replace(tmp, dest)
                if dest.stat().st_size != src.stat().st_size:
                    raise OSError("evidence copy size mismatch")
                return str(dest)
            except Exception as exc:
                try:
                    tmp.unlink(missing_ok=True)
                except Exception:
                    pass
                LOGGER.warning("EvidenceArchive failed for %s: %s", object_id, exc)
                return None


class MultiObjectRegistry:
    """Thread-safe persistent object registry with spatial deduplication & atomic JSON storage."""

    def __init__(
        self,
        registry_path: str | Path,
        *,
        match_radius_m: float = 1.2,
        ambiguity_radius_m: float = 2.0,
        evidence_archive: EvidenceArchive | None = None,
    ) -> None:
        self.registry_path = Path(registry_path)
        self.match_radius_m = max(0.2, float(match_radius_m))
        self.ambiguity_radius_m = max(self.match_radius_m, float(ambiguity_radius_m))
        self.evidence_archive = evidence_archive
        self._lock = threading.RLock()
        self._objects: dict[str, ObjectRecord] = {}
        self._next_id = 1
        self._load()

    def _load(self) -> None:
        if not self.registry_path.is_file():
            return
        try:
            raw = json.loads(self.registry_path.read_text(encoding="utf-8"))
            for item in raw.get("objects", []):
                rec = ObjectRecord(**item)
                self._objects[rec.object_id] = rec
            self._next_id = max(
                int(raw.get("next_id", 1)),
                len(self._objects) + 1,
            )
        except Exception as exc:
            LOGGER.warning("MultiObjectRegistry load failed (%s); starting fresh.", exc)

    def _save_locked(self) -> None:
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "next_id": self._next_id,
            "updated_wall": time.time(),
            "objects": [r.to_dict() for r in self._objects.values()],
        }
        tmp = self.registry_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.registry_path)

    def register_detection(
        self,
        *,
        object_class: str,
        category: str,
        confidence: float,
        ground: GroundEstimate,
        image_path: str | None = None,
        timestamp: float | None = None,
    ) -> ObjectRecord:
        """Associate detection with an existing object (spatial dedup) or create a new unique ID."""
        now = float(timestamp if timestamp is not None else time.time())
        with self._lock:
            best_rec: ObjectRecord | None = None
            best_dist = float("inf")
            ambiguous = False
            for rec in self._objects.values():
                if rec.object_class != object_class:
                    continue
                d = math.hypot(rec.local_north - ground.local_north_m, rec.local_east - ground.local_east_m)
                if d <= self.match_radius_m and d < best_dist:
                    best_dist = d
                    best_rec = rec
                elif d <= self.ambiguity_radius_m and rec is not best_rec:
                    ambiguous = True

            if best_rec is not None:
                n = best_rec.detection_count
                best_rec.detection_count = n + 1
                best_rec.last_seen = now
                best_rec.confidence = round((best_rec.confidence * n + float(confidence)) / (n + 1), 3)
                # Keep better (lower uncertainty) position estimate weighted slightly higher
                if ground.uncertainty_m <= best_rec.location_uncertainty * 1.2:
                    best_rec.local_north = round((best_rec.local_north * n + ground.local_north_m) / (n + 1), 3)
                    best_rec.local_east = round((best_rec.local_east * n + ground.local_east_m) / (n + 1), 3)
                    best_rec.latitude = ground.latitude if ground.latitude is not None else best_rec.latitude
                    best_rec.longitude = ground.longitude if ground.longitude is not None else best_rec.longitude
                    best_rec.location_uncertainty = min(best_rec.location_uncertainty, ground.uncertainty_m)
                if image_path:
                    best_rec.latest_image = str(image_path)
                best_rec.association_uncertain = best_rec.association_uncertain or ambiguous
                self._save_locked()
                return best_rec

            obj_id = f"obj_{self._next_id:03d}"
            self._next_id += 1
            insp = INSP_SKIPPED_HAZARD if category == CAT_FLIGHT_HAZARD else INSP_PENDING
            rec = ObjectRecord(
                object_id=obj_id,
                object_class=str(object_class),
                category=str(category),
                first_seen=now,
                last_seen=now,
                detection_count=1,
                confidence=round(float(confidence), 3),
                latitude=ground.latitude,
                longitude=ground.longitude,
                local_north=ground.local_north_m,
                local_east=ground.local_east_m,
                ground_elevation=ground.ground_elevation_m,
                location_uncertainty=ground.uncertainty_m,
                first_image=str(image_path) if image_path else None,
                latest_image=str(image_path) if image_path else None,
                inspection_status=insp,
                association_uncertain=ambiguous,
            )
            self._objects[obj_id] = rec
            self._save_locked()
            return rec

    def update_qr_result(
        self,
        object_id: str,
        *,
        qr_status: str,
        qr_candidate_confidence: float = 0.0,
        decoded_payload: str | None = None,
        evidence_source_path: str | Path | None = None,
        increment_retry: bool = False,
    ) -> ObjectRecord | None:
        """Update QR status and archive important evidence outside the rolling buffer."""
        with self._lock:
            rec = self._objects.get(object_id)
            if rec is None:
                return None
            rec.qr_status = str(qr_status)
            if qr_candidate_confidence > 0.0:
                rec.qr_candidate_confidence = max(rec.qr_candidate_confidence, round(float(qr_candidate_confidence), 3))
            if decoded_payload is not None:
                rec.decoded_payload = str(decoded_payload)
            if increment_retry:
                rec.retry_count += 1

            if qr_status in (QR_VERIFIED, QR_DECODED):
                rec.inspection_status = INSP_COMPLETE
            elif qr_status in (QR_NEEDS_REVISIT, QR_DECODE_FAILED, QR_AMBIGUOUS, QR_CANDIDATE):
                rec.inspection_status = INSP_NEEDS_REVISIT
            elif qr_status == QR_NOT_FOUND and rec.category != CAT_FLIGHT_HAZARD:
                rec.inspection_status = INSP_COMPLETE

            should_archive = qr_status in (QR_VERIFIED, QR_DECODED, QR_NEEDS_REVISIT, QR_DECODE_FAILED, QR_AMBIGUOUS, QR_CANDIDATE)
            if should_archive and evidence_source_path and self.evidence_archive is not None:
                archived = self.evidence_archive.preserve(
                    object_id,
                    evidence_source_path,
                    tag=qr_status.lower(),
                )
                if archived:
                    rec.evidence_reference = archived

            self._save_locked()
            return rec

    def get(self, object_id: str) -> ObjectRecord | None:
        with self._lock:
            return self._objects.get(object_id)

    def all_objects(self) -> list[ObjectRecord]:
        with self._lock:
            return list(self._objects.values())

    def get_summary(self) -> dict[str, Any]:
        with self._lock:
            objs = list(self._objects.values())
            return {
                "objects_registered": len(objs),
                "objects_inspected": sum(1 for o in objs if o.inspection_status == INSP_COMPLETE),
                "objects_verified": sum(1 for o in objs if o.qr_status == QR_VERIFIED),
                "objects_needs_revisit": sum(1 for o in objs if o.inspection_status == INSP_NEEDS_REVISIT),
                "objects_hazards": sum(1 for o in objs if o.category == CAT_FLIGHT_HAZARD),
                "objects": [o.to_dict() for o in objs],
            }


@dataclass(frozen=True)
class RevisitDecision:
    """Safe, bounded revisit recommendation (never directly commands Pixhawk)."""

    revisit_requested: bool
    object_id: str | None
    reason: str
    target_north_m: float | None = None
    target_east_m: float | None = None
    uncertainty_m: float | None = None
    priority_score: float = 0.0


class RevisitPlanner:
    """Selects highest-priority unresolved objects within safety, uncertainty, battery, and retry bounds."""

    def __init__(
        self,
        *,
        max_retries: int = 2,
        max_uncertainty_m: float = 3.0,
        min_battery_pct: float = 35.0,
    ) -> None:
        self.max_retries = max(0, int(max_retries))
        self.max_uncertainty_m = max(0.2, float(max_uncertainty_m))
        self.min_battery_pct = float(min_battery_pct)

    def select_next(
        self,
        registry: MultiObjectRegistry,
        *,
        navigation_ready: bool,
        battery_pct: float | None,
    ) -> RevisitDecision:
        if not navigation_ready:
            return RevisitDecision(False, None, "navigation_not_ready")
        if battery_pct is not None and battery_pct < self.min_battery_pct:
            return RevisitDecision(False, None, f"battery_low_{battery_pct:.0f}pct")

        candidates: list[tuple[float, ObjectRecord]] = []
        for rec in registry.all_objects():
            if rec.category == CAT_FLIGHT_HAZARD:
                continue
            if rec.inspection_status != INSP_NEEDS_REVISIT:
                continue
            if rec.retry_count >= self.max_retries:
                rec.inspection_status = INSP_MANUAL_REVIEW
                continue
            if rec.location_uncertainty > self.max_uncertainty_m:
                continue
            score = (
                rec.qr_candidate_confidence * 0.45
                + rec.confidence * 0.30
                + max(0.0, 1.0 - rec.location_uncertainty / self.max_uncertainty_m) * 0.15
                + max(0.0, 1.0 - rec.retry_count / max(1, self.max_retries)) * 0.10
            )
            candidates.append((score, rec))

        if not candidates:
            return RevisitDecision(False, None, "no_eligible_revisit_targets")

        candidates.sort(key=lambda pair: pair[0], reverse=True)
        best_score, best_rec = candidates[0]
        return RevisitDecision(
            revisit_requested=True,
            object_id=best_rec.object_id,
            reason="unresolved_qr_candidate",
            target_north_m=best_rec.local_north,
            target_east_m=best_rec.local_east,
            uncertainty_m=best_rec.location_uncertainty,
            priority_score=round(best_score, 3),
        )
