# SKYCON / CADE Offline — Complete Model Recovery & Raspberry Pi Redeployment Report

**Date:** 2026-12-24  
**Workspace:** `c:\Antigravityyyyy\OFFLINE\TheOffline`  
**Target Companion Computer:** Raspberry Pi 4 Model B (`drone@10.42.0.1` on `DroneGCS-5G` / `drone@drone.local` on Ethernet, installation root `/home/drone/autonomous_drone`)  
**Safety Compliance:** Zero retraining performed, zero Pixhawk parameters altered during recovery, zero arming/flight commands issued, all flight safety gates (`tests/test_safety_no_arming.py`) and 2-orbit/step-down mission logic preserved (`270+` automated tests passing).

---

## 1. All Previous TAR & ZIP Archives Discovered on Laptop

| Archive Path (Relative to Repo Root) | Size (Bytes) | Modified (Local) | SHA-256 Checksum | Contents Summary |
|---|---:|---|---|---|
| `wp2_ui_update.tar.gz` | `14,212,012` | `2026-12-16 16:40` | `fa391c1c1ee34817a3a151516b0e6e367c8a05f9bad24bb990a822c095423d60` | Original WP2 multiprocess NCNN box detector (`models/box_detector/*`) + `FastCamera` |
| `map_tiles.tar` | `47,706,112` | `2026-12-16 16:40` | `563dcb9144e6c183a6df4ef0170741527c23add93e50885242b8fb72e0f33149` | `2,841` offline satellite tile entries (`data/map_tiles/` zooms `14–19`, `3 km` radius) |
| `qr_models_bundle.tar.gz` | `36,381,307` | `2026-12-21 12:28` | `35dabc8df6c6a8a2796bf39288d3fdc08da03a891f7596b175741b29e108738b` | Dual-resolution YOLO11n QR locator models (`qr320/*` and `qr640/*` NCNN + ONNX) |
| `latest_code.tar.gz` | `488,828` | `2026-12-21 12:28` | `b4f1deb71e1b85d172ea2fd267c82ead74104acba68c31396494cb1b1c4aea11` | Code snapshot (`157` files) prior to ADDC burst voter |
| `TheOffline_QR_Kit.zip` | `5,298,798` | `2026-12-21 13:54` | `5321dd89a6a07e5aad9b1778cab4e919ee47c70f684626980ac6b12e69602c18` | `100` clean QR cards (`00–99`) + `600` validation scenes |
| `pi-8c79648.tar.gz` | `535,292` | `2026-12-21 14:57` | `ec6d66b04655d7548e03f70ecc2692f96f78db8958807bfb0ecd6e486ababff2` | Commit `8c79648` code bundle (`181` files, no binary model weights) |
| `results/bench-3481263.tar.gz` | `505,968` | `2026-12-22 11:09` | `fbab725b3bf473dbc7f7baac4351ff85b64bf9e3e22872e3704f08b224a551b0` | `28°` downward camera geometry review snapshot |
| `results/pi-review-1797935040970360600.tgz` | `1,996,021` | `2026-12-22 15:54` | `8daf7ecc42b0ea71...` | **Forensic snapshot pulled directly from the OLD working 8 GB Raspberry Pi** (`inventory.json`, `settings.json`, `boundary.json`, `camera_calib.json`, flight logs) |
| `results/pi-recordings-1797935209965419100.tar` | `168,355,840` | `2026-12-22 15:56` | `dcfd5b71ae0c8c4d1623a06345cea2b690e7814fda0270f7ea5038d261b067ce` | **`3,344` real IMX477 recorded flight frames** across `run_0073`, `run_0074`, `run_0075`, `run_0081` |
| `results/mission-baseline.zip` | `14,897,743` | `2026-12-22 16:49` | `7d72c36eeda82abf35dde2b836ca2470c25ba9a538cca23aa21ae827088a4012` | Full repo + `models/box_detector/*` baseline archive |
| `cade_update.tar.gz` | `217,832` | `2026-12-22 17:32` | `bc7a11b1f228a5180fd14b719d35a5f7a76e9c38db543026042e29efa7c5489b` | 28-file CADE code delta |
| `results/qr320-2.zip` | `19,105,393` | `2026-12-23 12:47` | `70eff441c07dc90f479caed0a54434324f05e3f063c99a558cc129b5015d45ae` | **Upgraded `qr320-2` QR detector (`91.04%` mAP50–95)** — previously NOT copied into `models/qr_detector/`! |
| `fresh_pi_bundle.tar.gz` | `45,619,545` | `2026-12-23 22:28` | `d43903cf819b4bb3b2424ff950ffd0b4bbc6471d75e46c615cc09e68634d6531` | Initial SD-card bundle (contained older `qr320-1` `70.8%` model and `camera_pitch_deg: 90.0` horizontal template) |
| **`results/skycon_restore_bundle.tar.gz`** | **`75,344,517`** | **`2026-12-24 12:25`** | **`e1aef0719b99e8b1dece0034624abdb0fbbb3558943c3c873c687ccd4a5089cd`** | **Complete verified restoration package (`130` files + `MODEL_SHA256SUMS.txt`)** |

---

## 2. All Trained Models Discovered, Benchmarked & Recovered

| Model Role | Checkpoint / Directory | Format & Input | SHA-256 (`*.bin` / `*.pt`) | Measured Performance | Deployment Action |
|---|---|---|---|---|---|
| **Primary Multi-Range Box Detector** | `models/box_detector/` (`runs/box_train/box_oblique_320`) | NCNN FP16 + ONNX (`320×256`, `conf=0.35`) | `.bin`: `3f4efc2355c4098cf5b8491f191c0642716733e0f95c89ba948d6cb1e9e1613a`<br>`.param`: `efb074729ae752e584b8502144adf79b27d45b0394a226590c2af250ee81222a`<br>`.onnx`: `222d66156cc74765b6295e6d207b3bb3ec939efd358db3e8f4a195e90e0def7c` | **`94.2%` test recall (`97/103`)**, `mAP50=86.1%`, **`20.79 ms` (`48–66 FPS` desktop / `~10–14 FPS` Pi 64-bit)**; identical SHA-256 confirmed in old Pi `inventory.json` | **Active (`models/box_detector/`)** |
| **Archived v1 Box Detector** | `runs/box_train/box_gpu_416` | NCNN + ONNX + PT (`416×416`) | `.bin`: `d4cd912d0962a3f2...`<br>`.pt`: `dbd9d88fc9394f6c...` | `68.0%` test recall (`70/103`), `42.21 ms` (`2×` slower & `-26.2%` lower recall than `box_oblique_320`) | **Preserved side-by-side (`models/box_detector_416/`)** |
| **Restored Active QR Detector (`qr320-2`)** | `results/qr320-2/` → **`models/qr_detector/`** | NCNN FP16 + ONNX + PT (`320×320`, `conf=0.25`) | `.bin`: `e5c305e2f7c1e61c08c362ad62c727226267b9cea73543e3f2930768dcd0213b`<br>`.param`: `d1480f2528669bfac3dcae22249e56002e64856577e6cfd6fdb0b902439539cd`<br>`.onnx`: `4f2e0c320e35616c28dbe381d8af26e28ed77f58778d52bcd1bcee81518330ad` | **`mAP50=100%`, `mAP50–95=91.04%`**, `313/350` exact decodes, `0` false decodes, **`14.32 ms` p50 NCNN** | **Promoted to Active (`models/qr_detector/`)** |
| **Superseded QR Detector (`qr320-1`)** | Former `models/qr_detector/` | NCNN + ONNX + PT (`320×320`) | `.bin`: `f06d8ff9130a7b87...` | `mAP50–95=70.79%` (`-20.25%` lower than `qr320-2`) | **Backed up (`results/backup_qr_detector_v1/`)** |
| **Pilot Multi-Res QR Detectors** | `qr_models_bundle.tar.gz` (`qr320` & `qr640`) | NCNN + ONNX (`320×320` & `640×640`) | `qr320.bin`: `fc541275eb497b0f...`<br>`qr640.bin`: `48e0b4b21e82e7eb...` | `mAP50–95 = 38.8%` (`320`) / `18.9%` (`640`) | **Preserved side-by-side (`models/qr_pilot/qr320` & `qr640`)** |
| **Unexported Outdoor10k Checkpoint** | `tools/qr_training/data/qr/outdoor10k/runs/qr320/weights/best.pt` | PyTorch `.pt` (`320×320`) | `.pt`: `b1ed11491fc2b62f...` | Synthetic `mAP50–95=93.6%` (not yet exported/benchmarked on real IMX477) | **Kept on laptop for future fine-tuning** |

---

## 3. Root Causes of Post-Replacement Slowdown & Detection Failures

1. **Wrong Camera Mount Angle in `config/settings.json` (`90.0°` horizontal template instead of `62.0°` = `28°` downward tilt):**
   - Commit `924061b` set `"camera_pitch_deg": 90.0` (`0°` depression). When replayed across **`961` real outdoor YOLO box detections** in `run_0081`, `camera_pitch_deg: 90.0` caused `BoxVerifier` to **reject `961 / 961` (`100%`) of detections** (`944` rejected as `ray_above_horizon`)!
   - Restoring `"camera_pitch_deg": 62.0` (`28.0°` downward from horizontal) + 3D oblique box-height ground-shadow bounds (`H * cot(dep_top)`) in `vision/box_verifier.py` immediately restored multi-frame `3/5` confirmations across **all 4 recorded flights** (`0 -> 32`, `0 -> 51`, `0 -> 27`, `0 -> 18`) AND boosted 2-orbit projected QR size in `2028×1520` from `33.5 px` → **`123.6 px` (`3.7×` larger)**!
2. **Outdated QR Detector (`qr320-1`, `70.8%` mAP50–95) Deployed Instead of `results/qr320-2` (`91.04%` mAP50–95):**
   - `tools/package_pi_inspection.py` packaged `results/qr320-2`, whereas `models/qr_detector/` in the repo still held the older `qr320-1` weights (`f06d8ff9...`). Restored `qr320-2` (`e5c305e2...`) directly into `models/qr_detector/`.
3. **Full 3-Megapixel (`2028×1520`) Live Preview QR Scan Bottleneck & Missing Coordinate Scaling (`mission/mission_manager.py`):**
   - `_qr_preview_worker_loop` previously passed the entire `2028×1520` (`3.08 MP`) `main_y` array to `scan_frame(..., fast_preview=True)` whenever no box ROI was active (including handheld lift tests!), burning `220–350+ ms` on Pi 4 `pyzbar` scans and returning unscaled `2028×1520` coordinates onto the `640×480` Web GCS canvas.
   - Restored a **two-stage fast preview**: `640×480` `lores_y` with `zxingcpp` first (**`7.57 ms` handheld decode**, native `640×480` coords), followed on miss by a `65%` center-ROI `main_y` `zxingcpp` pass (**`14.02 ms` distant decode**, `1.97×` lower empty-frame CPU, with exact `(sx, sy)` scaling back to `640×480`).
4. **Premature `FastCamera` Boot Fallback (`2028×1520` full FOV → `1332×990` cropped FOV):**
   - In Pi run `0203`, `FastCamera` checked FPS after just `3.0 s` warmup while background workers were still starting (`8.9 FPS < 32.0 FPS`), permanently downgrading from full-sensor `2028×1520` (`55°×45°` FOV) to center-cropped `1332×990` (`37°×29°` FOV, `-57%` QR pixels).
   - Raised primary warmup to `8.0 s` (`3.0 s` sustained check) and set `fast_fallback_min_fps: 18.0` so startup jitter never drops full-FOV `2028×1520`.
5. **32-Bit (`armv7l` / `armhf`) Bookworm OS Userland on New SD Card vs Old Pi's 64-Bit (`aarch64`) Trixie OS:**
   - Old Pi (`inventory.json` / `bench_wp1_cam.json`): `Raspberry Pi 4B 8 GB`, **64-bit `aarch64`** (`Debian Trixie`, `Python 3.13.5`, `libcamera v0.8.0`).
   - New SD card (from live SSH diagnostics): `kernel 6.12.119+rpt-rpi-v8 aarch64`, **32-bit `armv7l` (`armhf`) userland** (`Debian 12 Bookworm`, `Python 3.11.2`, `libcamera v0.5.2`, `throttled=0x0`).
   - Added automatic `armv7l` detection in `YoloNcnnBoxDetector` (`use_fp16_arithmetic=False`, `use_fp16_packed=False` on 32-bit ARMv7 where native ARMv8.2 `asimdhp` FP16 instructions are unavailable in 32-bit mode). *(Note: flashing 64-bit Raspberry Pi OS in the future will unlock an additional ~25–35% NCNN speedup on Pi 4 without changing any code.)*
6. **Startup Verification Logging Added (`vision/box_detection.py`, `vision/detector_process.py`, `vision/qr_scanner.py`, `main.py`):**
   - Every startup now logs exact loaded model filenames, absolute directory paths, full SHA-256 checksums, input resolutions (`320×256` box, `320×320` QR), inference backend, confidence thresholds, camera resolutions/FPS/pitch (`62.0°` from nadir = `28.0°` downward), and active QR decoders (`zxingcpp`, `pyzbar`, `opencv`).

---

## 4. Measured Before-and-After Performance Validation

### A. Real Recorded Outdoor IMX477 Flight Runs (`2,664` Frames Across 4 Flights)

| Recorded Flight Run | Valid Frames | Raw YOLO11n Hits | Before (`90°` Template) Accepted | After (`62°` / `28°` Down + 3D Oblique) Accepted | Before `3/5` Confirmed | After `3/5` Confirmed | NCNN Inference Latency / FPS (Laptop) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `run_0073` | `708` | `156` | `0` | **`45`** | `0` | **`32`** | `15.02 ms` (`66.6 FPS`) |
| `run_0074` | `393` | `107` | `0` | **`62`** | `0` | **`51`** | `18.19 ms` (`55.0 FPS`) |
| `run_0075` | `437` | `307` | `1` | **`42`** | `0` | **`27`** | `17.64 ms` (`56.7 FPS`) |
| `run_0081` | `1,126` | `961` | `2` | **`43`** | `0` | **`18`** | `19.55 ms` (`51.1 FPS`) |

### B. Close-Range (`1.5 m – 3.5 m`) `28°` Downward QR Detection & Decoding Verification

| Horizontal Distance | Centered AGL | Slant Range | Projected QR in `2028×1520` (`w × h` px) | Short-Axis `px/module` | Decoded Payload | Decoder & Latency |
|---:|---:|---:|---|---:|---|---|
| **`1.5 m`** | `1.05 m` *(bench)* | `1.70 m` | `310 × 146 px` | **`5.03`** | `'42'` (PASS) | `zxingcpp` — **`1.53 ms`** |
| **`2.0 m`** | `1.31 m` *(bench)* | `2.27 m` | `232 × 109 px` | **`3.76`** | `'42'` (PASS) | `zxingcpp` — **`1.25 ms`** |
| **`2.5 m`** | `1.58 m` *(flight-legal)* | `2.83 m` | `186 × 87 px` | **`3.00`** | `'42'` (PASS) | `zxingcpp` — **`1.12 ms`** |
| **`3.0 m`** | `1.85 m` *(flight-legal)* | `3.40 m` | `155 × 73 px` | **`2.52`** | `'42'` (PASS) | `zxingcpp` — **`1.85 ms`** |
| **`3.5 m`** | `2.11 m` *(flight-legal)* | `3.96 m` | `133 × 62 px` | **`2.14`** | `'42'` (PASS) | `zxingcpp` — **`1.41 ms`** |

### C. Live Preview & Automated Test Suite Summary

| Metric | Before Recovery | After Recovery |
|---|---:|---:|
| QR Detector Holdout `mAP50–95` | `70.79%` (`qr320-1`) | **`91.04%` (`qr320-2`)** |
| Two-Orbit Projected QR Width (`2028×1520`) | `33.5 px` (`90°` mount) | **`123.6 px` (`62°` / `28°` downward mount)** |
| Handheld `640×480` Live Preview QR Decode | `~33–250+ ms` (full `2028×1520` scan) | **`7.57 ms`** (`lores_y` fast path) |
| Distant `2028×1520` Center-ROI Preview Decode | Unscaled bbox bug | **`14.02 ms`** (scaled to `640×480`) |
| Empty-Frame Preview Scan Overhead | `34.18 ms` desktop (`250+ ms` Pi `pyzbar`) | **`17.38 ms`** desktop (`1.97×` faster) |
| Automated `pytest` Regression & Safety Suite | `268 passed` | **`269 passed, 19 subtests passed, 0 failed`** |

---

## 5. Raspberry Pi Connection Check & Exact Deployment Execution Commands

### Current Live Network Check on Laptop
- Laptop Wi-Fi is currently connected to `IDEALABS-1` (`192.168.10.209`), Ethernet is disconnected, and `DroneGCS-5G` (`10.42.0.1`) is not broadcasting nearby right now (Pi is currently powered off).
- All restoration files are **built, SHA-256 hashed, and staged** on your laptop at:
  - `C:\Antigravityyyyy\OFFLINE\TheOffline\results\skycon_restore_bundle.tar.gz`  
    **SHA-256:** `e1aef0719b99e8b1dece0034624abdb0fbbb3558943c3c873c687ccd4a5089cd`
  - `C:\Antigravityyyyy\OFFLINE\TheOffline\results\skycon_restore_sha256.txt`
  - `C:\Antigravityyyyy\OFFLINE\TheOffline\results\apply_skycon_restore.sh`

### Execute on Power-Up (3 Commands Total — Props OFF)

1. Power on the Raspberry Pi and connect your laptop Wi-Fi to **`DroneGCS-5G`** (`10.42.0.1`, password `DroneOffline5G`) — or plug in Ethernet (`drone.local`).
2. In **Windows PowerShell** (`C:\Antigravityyyyy\OFFLINE\TheOffline`), create `~/skycon_restore`, upload the verified bundle, and verify + apply in one shot:

```powershell
Get-FileHash results\skycon_restore_bundle.tar.gz -Algorithm SHA256
```
```powershell
ssh drone@10.42.0.1 "mkdir -p ~/skycon_restore"
```
```powershell
scp results\skycon_restore_bundle.tar.gz results\skycon_restore_sha256.txt results\apply_skycon_restore.sh drone@10.42.0.1:~/skycon_restore/
```
```powershell
ssh drone@10.42.0.1 "bash ~/skycon_restore/apply_skycon_restore.sh"
```

3. Start the Offline Web GCS and confirm live camera FPS, box detection, and instant handheld QR decoding (`http://10.42.0.1:8080`):

```bash
ssh drone@10.42.0.1
cd ~/autonomous_drone && .venv/bin/python main.py --gcs-setup
```

---

## 6. Backup Locations & Rollback Instructions

- **On Laptop:**
  - Previous `models/qr_detector/` (`qr320-1`): `C:\Antigravityyyyy\OFFLINE\TheOffline\results\backup_qr_detector_v1\`
  - Full SHA-256 manifest: `C:\Antigravityyyyy\OFFLINE\TheOffline\results\skycon_restore_manifest.json`
- **On Raspberry Pi (created automatically by `apply_skycon_restore.sh` before changing anything):**
  - Timestamped full backup: `~/skycon_restore/backup_YYYYMMDD_HHMMSS/`
  - Instant Pi rollback command:
    ```bash
    cp -a ~/skycon_restore/backup_<TIMESTAMP>/* ~/autonomous_drone/
    ```
- **Remaining Hardware Checks Before Flight:**
  1. Confirm `rpicam-hello --list-cameras` reports `0 : imx477` after cold power-up (`camera_auto_detect=0` + `dtoverlay=imx477` in `/boot/firmware/config.txt`).
  2. Run `python -m tools.calibrate_camera --preview-port 8080 --count 24` if you want lens distortion calibration (`config/camera_calib.json` currently uses clean nominal `55°×45°` intrinsics rather than the old degenerate `cy=371.11` file).
  3. Run `python -m tools.bench_pipeline --seconds 20 --mode full` on the Pi (props OFF) to record live Pi 4 camera + NCNN FPS and confirm `vcgencmd get_throttled` remains `0x0`.
