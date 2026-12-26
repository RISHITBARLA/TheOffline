# Multi-Object Aerial Survey, GPS Target Mapping, 30-Photo Rolling Buffer & Revisit Architecture

**Date:** 2026-12-24  
**Repository:** `c:\Antigravityyyyy\OFFLINE\TheOffline`

## 1. Live Pi Status Confirmed from Latest Screenshot
- **`Preview frames 0`** — continuous live QR preview decoding is **100% stopped**.
- **`PI 73°C · 75%`** — dropped **9°C** from `82°C HOT`!
- **`yolo 4.3 FPS`** — up from `3.2 FPS`.
- **`BOX: CONFIRMED 5/5 conf=0.46`** — box detection working cleanly.
- **`QR STATUS: BOX CONFIRMED | APPROACH BLOCKED (disarmed_self_check) | BUFFER: 0/30`** — honest safety-gate reporting working cleanly.
- **When does camera burst start?** **ONLY after the mission starts and reaches the inspection viewpoint** (never automatically while disarmed in `SELF_CHECK`).

## 2. Phase 3 Modules Added
- **[`mission/object_registry.py`](../mission/object_registry.py):**
  - `estimate_object_ground_position()`: body-frame offset + yaw + GPS + HDOP + camera pitch + calibration flag → local NE, optional lat/lon, and conservative horizontal uncertainty (`uncertainty_m`, explicitly marked *not survey-grade*).
  - `EvidenceArchive`: atomically copies verified and unresolved (`NEEDS_REVISIT`, `QR_CANDIDATE`, `QR_AMBIGUOUS`, `QR_DECODE_FAILED`) photographs out of the 30-slot rolling ring buffer into `evidence_archive/<object_id>/` so cyclic slot overwrites never lose important evidence.
  - `MultiObjectRegistry`: thread-safe persistent `object_registry.json` with spatial + class deduplication (`match_radius_m=1.2`, ambiguity flagging up to `2.0 m`), distinct logical categories (`INSPECTION_TARGET`, `FLIGHT_HAZARD`, `QR_CANDIDATE`, `UNKNOWN_OBJECT`), and full survival across rolling buffer overwrites.
  - `RevisitPlanner`: recommends prioritized `NEEDS_REVISIT` targets after checking `navigation_ready`, `battery_pct >= min_battery_pct`, `location_uncertainty <= max_uncertainty_m`, `category != FLIGHT_HAZARD`, and `retry_count < max_retries` (never commands Pixhawk directly; exhausts cleanly to `MANUAL_REVIEW`).
- **[`mission/mission_manager.py`](../mission/mission_manager.py):**
  - Instantiates `self._evidence_archive`, `self._object_registry`, and `self._revisit_planner`, exposing `"object_survey"` inside `get_gcs_snapshot()` while preserving all Phase 1/2 flight safety, `2/5` early locking, `RTL_AUDIT`, two-circle inspection, and 30-slot circular buffer behaviour.
- **[`tests/test_multi_object_survey.py`](../tests/test_multi_object_survey.py):**
  - Covers geolocation/uncertainty, multi-object deduplication, hazard exclusion, persistence across 40+ rolling-buffer overwrites, evidence archive survival, and `RevisitPlanner` safety/battery/retry gates.

## 3. Verification Boundaries (Laptop vs Pi vs SITL vs Real Flight)
- **Measured on Pi 4:** `Preview frames 0`, `PI 73°C · 75%`, `yolo 4.3 FPS`, `BOX: CONFIRMED 5/5`, `box_oblique_320` isolated FP32 `115.2 ms` (~8.7 FPS), `outdoor10k` deployed (`cf568ed3...`).
- **Verified offline (laptop pytest):** 30-slot ring buffer, atomic overwrite, multi-object registry, evidence archive, geolocation math, revisit planner, safety gates.
- **Not yet verified on hardware:** live multi-object GPS accuracy against surveyed ground markers, live multi-object revisit flights, and close-range IMX477 burst decoding under flight vibration. Keep autonomous flight supervised and grounded until preflight checks (`GPS 3D Fix`, `EKF`, `LOCAL_POS`, calibrated camera intrinsics, geofence) pass.
