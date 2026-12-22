# Adaptive Stabilized Grid Search (ASGS) — Implementation, Configuration & Validation Guide

> **Historical 45-degree evaluation.** The provisional mount is now 28 degrees below horizontal, equivalent to 62 degrees forward from nadir. Earlier ranges, scan schedules and coverage figures below describe the old assumptions. See the [updated analysis](camera/README.md).

> **Hardware Validation Status:** ASGS has been verified in offline closed-loop simulation and automated unit/regression tests (`tests/test_asgs.py`, `tools/asgs_benchmark.py`). **Real-world Raspberry Pi 4 + Pixhawk flight testing of ASGS has NOT yet been performed** and must follow the supervised Hardware-Testing & Safety-Validation Checklist in Section 6 before competition use.

---

## 1. Architecture Overview

Adaptive Stabilized Grid Search (**ASGS**) is an optional, selectable search algorithm (`"asgs"`) integrated alongside the existing **Lawn Mower Grid Search** (`"lawnmower"`) and **Zigzag Search** (`"zigzag"`).

Instead of physically flying every narrow parallel lane, ASGS separates:
1. **Virtual ground-coverage grids** ([asgs_grid.py](file:///c:/Antigravityyyyy/OFFLINE/TheOffline/navigation/asgs_grid.py)) — representing visual ground evidence across configurable ground cells (`asgs_grid_size_m`, automatically clamped to the validated camera detection footprint).
2. **Sparse shared-observation flight corridors** ([asgs_planner.py](file:///c:/Antigravityyyyy/OFFLINE/TheOffline/navigation/asgs_planner.py)) — decoupling aircraft **travel velocity** from **camera viewing heading** (`MovementController.fly_toward_ne(..., target_yaw_rad=...)`) so a single corridor simultaneously scans **Front**, **Left-neighbour**, and **Right-neighbour** virtual grids.
3. **Frame-quality & slant-range gating** ([frame_quality.py](file:///c:/Antigravityyyyy/OFFLINE/TheOffline/vision/frame_quality.py)) — rejecting or downgrading negative observations when frames exhibit motion blur, over/underexposure, low contrast, high angular rate / rolling-shutter risk, telemetry pose desynchronization, or excessive slant range where a minimum-sized box projects below `asgs_min_box_pixels`.

All existing Pixhawk/Pi safety layers (`BoundaryManager` 2 m inward safety margin and 1.5 s velocity lookahead, manual `GUIDED` exit `EMERGENCY_STOP`, battery/GPS/heartbeat watchdogs, and disarmed-only geofence lock) remain 100% independent of ASGS.

---

## 2. Configuration Reference (`config/settings.json` -> `navigation`)

| Key | Default | Type | Description |
|---|---:|---|---|
| `search_algorithm` | `"zigzag"` | `string` | Selectable search mode: `"lawnmower"`, `"zigzag"`, or `"asgs"`. Also selectable in Web GCS **Flight Limits & QR Setup** while disarmed. |
| `asgs_grid_size_m` | `2.5` | `float` | Target virtual coverage cell side length (m). Automatically clamped to `<= 85%` of the usable single-frame detection footprint at `search_altitude_m`. |
| `asgs_min_valid_views` | `2` | `int` | Distinct quality-verified, in-range frame observations (separated by `>= 0.18 s`) required before a cell turns **Green** (`SCANNED_CLEAR`). |
| `asgs_min_quality_score` | `0.55` | `float` | Minimum composite `FrameQualityReport.quality_score` (`0.0–1.0`) required to credit negative coverage. |
| `asgs_stabilize_dwell_s` | `0.35` | `float` | Stabilized viewing window (s) held on active Front/Left/Right sectors before rotating to the next needed sector (auto-extended when blur is detected). |
| `asgs_max_yaw_rate_deg_s` | `18.0` | `float` | Smooth sector-transition yaw rate limit (deg/s), kept below motion-blur / rolling-shutter thresholds and capped by `control.max_yaw_rate_deg_s`. |
| `asgs_min_box_pixels` | `14.0` | `float` | Minimum projected pixel span of `min(box_length_m, box_width_m)` at 3D slant range; distant visible cells below this threshold become **Yellow** (`NEEDS_REOBSERVATION`), never **Green**. |

---

## 3. Real-Time 7-State Virtual Grid Colouring

Rendered directly on the existing Offline Web GCS map canvas (`mdata.asgs_cells`) when `search_algorithm == "asgs"`:

- **Grey (`grey`)**: Grid has not been scanned.
- **Blue (`blue`)**: Grid is currently being scanned in the active camera frustum.
- **Green (`green`)**: Reliably scanned negative observation (`>= asgs_min_valid_views`, `>= 77%` sub-cell coverage, `>= asgs_min_quality_score`, and within `asgs_min_box_pixels` slant range). Never triggered merely by flying over a cell.
- **Yellow (`yellow`)**: Observed with insufficient coverage%, motion blur, poor exposure/contrast, excessive slant distance, or single unconfirmed view — queued for closer/stabilized re-observation.
- **Orange (`orange`)**: Possible (tentative) box detected, awaiting multi-frame physical/world verification.
- **Red (`red`)**: Confirmed multi-frame box candidate locked for approach.
- **Purple (`purple`)**: QR code on the box decoded and verified against `config/qr_rule.json`. *(An unreadable QR remains unverified; a decoy/non-matching QR clears the decoy lock and resumes search.)*

---

## 4. Measured Simulation Performance Comparison (`tools/asgs_benchmark.py`)

Reproduce with:
```powershell
.venv-gpu\Scripts\python.exe -m tools.asgs_benchmark --json logs/asgs_benchmark.json
```

Conditions: `search_altitude_m = 5.5 m`, `search_speed_mps = 2.0 m/s`, `camera_pitch_deg = 45°`, `hfov = 55°`, `vfov = 45°`, `margin = 2.0 m`, `asgs_grid_size_m = 2.5 m`, `asgs_min_valid_views = 2`, 8 seeded random box placements per field, and periodic vibration/motion-blur spikes every 11th frame (~`91%` valid images).

| Geofence Scenario | Algorithm | Reliable Cov % | Full Sweep Dist (m) | Mean Dist to Find Box (m) | Repeated Obs | Missed / 8 | False Positives | Valid Img % | Mean Compute (ms) | Sim Duration (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Rectangle (`30 × 22 m`)** | `lawnmower` | `100.0%` | `136.7` | `23.7` | `4041` | `0` | `0` | `91.1%` | `0.733` | `85.1` |
| | `zigzag` | `98.1%` | `144.1` | `20.5` | `3323` | `0` | `0` | `91.1%` | `0.850` | `76.3` |
| | **`asgs`** | **`95.4%`** | **`72.0` (`-47.3%`)** | **`23.6`** | **`2247` (`-44.4%`)** | **`0`** | **`0`** | **`91.1%`** | **`0.859`** | **`49.1` (`-42.3%`)** |
| **Square (`24 × 24 m`)** | `lawnmower` | `100.0%` | `131.6` | `43.3` | `4449` | `0` | `0` | `90.9%` | `0.781` | `92.3` |
| | `zigzag` | `100.0%` | `142.2` | `47.5` | `4309` | `0` | `0` | `90.9%` | `0.762` | `92.3` |
| | **`asgs`** | **`95.0%`** | **`65.4` (`-50.3%`)** | **`21.0` (`-51.5%`)** | **`2141` (`-51.9%`)** | **`0`** | **`0`** | **`91.1%`** | **`1.028`** | **`44.9` (`-51.4%`)** |
| **Irregular L (`32 × 32 m`)** | `lawnmower` | `100.0%` | `155.1` | `32.7` | `6395` | `0` | `0` | `90.9%` | `0.938` | `127.9` |
| | `zigzag` | `100.0%` | `201.7` | `35.3` | `5794` | `0` | `0` | `91.0%` | `0.799` | `131.7` |
| | **`asgs`** | **`95.0%`** | **`83.5` (`-46.2%`)** | **`24.2` (`-26.0%`)** | **`2617` (`-59.1%`)** | **`0`** | **`0`** | **`91.0%`** | **`1.242`** | **`55.7` (`-56.5%`)** |
| **Irregular U-Grid (`30 × 30 m`)** | `lawnmower` | `100.0%` | `154.0` | `54.3` | `5338` | `0` | `0` | `91.0%` | `1.455` | `121.5` |
| | `zigzag` | `100.0%` | `148.9` | `55.1` | `4766` | `0` | `0` | `91.1%` | `1.635` | `111.7` |
| | **`asgs`** | **`95.5%`** | **`90.9` (`-41.0%`)** | **`29.1` (`-46.4%`)** | **`3218` (`-39.7%`)** | **`0`** | **`0`** | **`91.1%`** | **`5.494`** | **`62.5` (`-48.6%`)** |

---

## 5. Known Limitations

1. **Flat-terrain plane projection:** Ground projection assumes a planar ground / box-top height (`altitude_m - box_height_m`). Sloped terrain (`> 8–10°`) shifts oblique 45° ray intersections and increases positional uncertainty.
2. **Fixed 45° camera nadir blind zone:** Because the IMX477 is hard-mounted at 45° forward with no gimbal, ground directly underneath the drone (`0` to `near_m ≈ 3.1 m` at `5.5 m` altitude) is not visible without backing up (`_select_shared_gap_viewpoint` handles this within the safe flight inset).
3. **Unobservable acute boundary corners:** In very small geofences (`< 10 m × 10 m`) or razor-sharp acute polygon corners, the `2.0 m` aircraft inward safety margin combined with the `~3.1 m` oblique camera standoff can make outer corner slivers physically unreachable from inside `is_inside_safe()`; ASGS marks those cells `unobservable_from_safe` and reports actual achieved coverage (`INCOMPLETE_COVERAGE` if below threshold) rather than claiming false 100% completion.
4. **No real-time dynamic LiDAR/depth obstacle sensor:** `ExclusionZone` and `obstacles` avoid known/configured static hazards; live dynamic obstacles (birds, people entering the arena) require immediate pilot RC mode-switch takeover (`GUIDED -> LOITER`).
5. **Hardware flight validation pending:** Thresholds (`asgs_stabilize_dwell_s = 0.35 s`, `asgs_min_box_pixels = 14.0`) were tuned against Pi 4 camera/detector specs and kinematic simulation; outdoor wind and vibration on the S500 frame must be validated using Section 6.

---

## 6. Supervised Hardware-Testing & Safety-Validation Checklist

### Stage A — Bench Verification (**PROPS OFF**)
- [ ] Remove all 4 propellers and power Pi 4 + Pixhawk on bench.
- [ ] Run `python -m unittest tests.test_asgs tests.test_safety_no_arming` inside `.venv` on the Raspberry Pi.
- [ ] Start `python main.py --gcs-setup`, open `http://10.42.0.1:8080` -> **Flight Limits & QR Setup**, select **`Adaptive Stabilized Grid Search (ASGS)`**, and click **Save Flight Limits & QR Rule**.
- [ ] Paint a test grid geofence on **Live Map & Geofence**, click **Save Grid Geofence**, and verify the virtual grid renders in **Grey** (`Unscanned`) with sparse ASGS spine corridors and the 7-colour legend visible.
- [ ] Tilt/shake the drone by hand in front of the test box and verify `/api/status["vision"]["frame_quality"]` flags `"motion_blur"` / `"high_angular_rate"` during rapid motion and clears to `usable_for_negative_coverage: true` when held steady.

### Stage B — Supervised Outdoor Hover & Short-Fence Validation
- [ ] Verify Pixhawk battery calibration (`BATT_VOLT_MULT` matches multimeter voltage) and hardware backup fence (`FENCE_ENABLE=1`, `FENCE_TYPE=3`, `FENCE_RADIUS=50`, `FENCE_ALT_MAX=15`, `FENCE_ACTION=4`).
- [ ] Verify all **Pre-Flight GO / NO-GO** checks are **GO** (`DGPS/3D_FIX`, `>= 8` sats, `HDOP <= 1.5`, camera `>= 30 FPS`, detector alive).
- [ ] Set a compact `20 m × 20 m` geofence well inside Pixhawk's 50 m circle, place the real box + QR inside a neighbouring grid off the primary spine, keep a dedicated safety pilot with thumb on the RC `LOITER` switch, launch to `5.5 m` in `GUIDED`, and press **Start Mission**.
- [ ] Confirm on the Web GCS map:
  1. Active frustum cells highlight **Blue** and transition to **Green** only after stabilized crisp views (never immediately under the drone).
  2. Neighbouring-grid box transitions **Orange -> Red** upon multi-frame lock.
  3. Drone executes forward-descent QR scan, transitions cell to **Purple** upon regex match, saves `results/result_XXXX.json` + `.jpg`, and returns cleanly to Start to land.
  4. Flip RC switch to `LOITER` on a separate test pass to re-verify instant `EMERGENCY_STOP` command halt.
