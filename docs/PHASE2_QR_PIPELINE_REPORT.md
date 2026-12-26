# Phase 2 Engineering Report — Historical Flight Image Analysis, QR Decoder Optimization, Burst Capture & Async Verification

**Date:** 2026-12-24  
**Repository:** `c:\Antigravityyyyy\OFFLINE\TheOffline` (`main` @ `e7c022b` + Phase 1/2 uncommitted updates)  
**Target Platform:** Raspberry Pi 4B (8 GB RAM, Raspbian 12 `bookworm`, `aarch64` kernel / **32-bit `armhf` userland**), Pixhawk 2.4.8 (ArduCopter), Sony IMX477 (6 mm lens, `28°` downward = `camera_pitch_deg: 62.0`), Offline Web GCS `:8080`.

> **Core Principle:** *Analyse historical images → Validate the model → Optimize preprocessing → Benchmark decoders → Validate on Raspberry Pi → Capture image burst (5–6 originals) → Process asynchronously in background → Verify across independent images → Report result.*

---

## 1. Historical Flight Data Inventory (Real IMX477 Frames)

Source archive analysed locally (non-destructive, originals untouched): `results/pi-recordings-1797935209965419100.tar`  
Structured output: [`results/phase2_historical_qr_analysis.json`](../results/phase2_historical_qr_analysis.json)

| Run ID | Total Entries | Valid `640×480` Frames | `outdoor10k` Detections | Mean Det. Conf | Mean Det. Time (Laptop) | Decoded (Full / Crop) | Mean Sharpness | Mean Brightness |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `run_0073` | 864 | 708 | 602 (85.0%) | 0.675 | 12.51 ms | `0 / 0` | 2202.5 | 103.8 |
| `run_0074` | 539 | 393 | 256 (65.1%) | 0.497 | 12.15 ms | `0 / 0` | 2173.2 | 108.3 |
| `run_0075` | 589 | 437 | 48 (11.0%) | 0.613 | 12.24 ms | `0 / 0` | 2324.0 | 112.1 |
| `run_0081` | 1278 | 1126 | 563 (50.0%) | 0.592 | 13.56 ms | `0 / 0` | 2233.4 | 106.1 |
| **Total** | **3270** | **2664** | **1469 (55.1%)** | — | — | **`0 / 0`** | — | — |

### Key Findings from Real Flight Frames
1. **No close-range QR inspection burst frames exist on the laptop archive.** All four flights (`run_0073`–`run_0081`) are high-altitude (~5 m) **box-search** recordings at `640×480` JPEG where QR modules are sub-pixel/unreadable.
2. **High full-frame false-positive rate confirmed:** On `640×480` outdoor frames containing grass/shadows/ground textures, `outdoor10k` fired on **48–602 frames per flight** (frequently spanning the full frame `[0, 0, 640, 480]`).
3. **Engineering decision:** `outdoor10k` **must never run as a full-frame search detector**. It must only run **inside a box-localized ROI** (`2028×1520` `main_y` or `4056×3040` still) during inspection bursts.

---

## 2. Existing Trained QR Model Capability (`outdoor10k`)

- **Model files (`models/qr_detector/`):**
  - `qr.bin` (`5.1 MB`, SHA-256: `cf568ed3eab64f82c7208033f2c0a5606091dee36a6bdc121bc05b8070f2110f`)
  - `qr.param` (SHA-256: `d1480f2528669bfac3dcae22249e56002e64856577e6cfd6fdb0b902439539cd`)
  - `qr.onnx` (`10.0 MB`, SHA-256: `37a714900cd582156f022138e6f9f2ed53780901da31b6f4f9be5a9bbb304b6f`)
- **Architecture:** YOLO11n object detector, single class (`0: qr`), `320×320` input, NCNN FP16 + ONNX export.
- **Capability distinction:** **Detection/localization ONLY.** It does **not** decode QR text payloads; a dedicated decoder (`zxing-cpp` primary, `pyzbar`/`OpenCV` fallback) is required.
- **Retraining decision:** **No retraining performed in Phase 2.** Synthetic/holdout localization is already strong (`mAP50–95 = 93.61%`, `90/100` holdout hits at `0.900` mean conf, `5/5` on 2–4 m oblique `28°` scenes). Real-world false positives are mitigated structurally by restricting localization to the box-top ROI rather than wasting time retraining without close-range real IMX477 QR flight bursts.

---

## 3. Decoder & Selective Preprocessing Benchmark (**Laptop Results**)

Dataset: **150 challenge PNGs** from `TheOffline_QR_Kit.zip`  
Structured output: [`results/phase2_decoder_benchmark.json`](../results/phase2_decoder_benchmark.json)

| Variant | `zxing-cpp` Decoded | `zxing-cpp` Mean Time | OpenCV Decoded | OpenCV Mean Time | Notes |
|---|---:|---:|---:|---:|---|
| `original` | **72 / 150** | **0.93 ms** | 38 / 150 | 7.26 ms | Always try first (lowest latency) |
| `sharpen` | **82 / 150** | **1.04 ms** | 43 / 150 | 7.22 ms | **Best single enhancement (+10 decodes!)** |
| `upscale2x` | **78 / 150** | 3.41 ms | **55 / 150** | 24.47 ms | **Best for small/distant QRs** |
| `adaptive` | 75 / 150 | **0.90 ms** | 44 / 150 | 7.25 ms | Best for uneven shadows/lighting |
| `clahe` | 71 / 150 | 1.02 ms | 37 / 150 | 7.27 ms | Low-contrast fallback |
| `otsu` | 70 / 150 | 0.93 ms | 39 / 150 | 7.63 ms | High-contrast binary fallback |

**Takeaway:** `zxing-cpp` is **~1.9× more accurate and ~7.8× faster** than OpenCV's `QRCodeDetector` on `original` images (`0.93 ms` vs `7.26 ms`). Selective enhancement is applied **only when the original crop fails to decode**, ordered by measured image-quality issues (`sharpen` → `adaptive` → `upscale2x` → `clahe`/`otsu`).

---

## 4. Raspberry Pi Hardware Validation (**Actual Pi 4 Measurements**)

Verified live on `drone@10.42.0.1` (Raspbian 12 `bookworm`, `aarch64` kernel, **32-bit `armhf` userland**):

| Measurement | Value | Context |
|---|---|---|
| Python / Userland | `Python 3.11.2`, **`bits: 32`** (`armhf`) | `platform.machine()` returns `'aarch64'` — fixed in `vision/box_detection.py` |
| `box_oblique_320` (`fp16=True, thr=2`) | `152.4 ms` | Isolated Pi benchmark |
| `box_oblique_320` (`fp16=False, thr=2`) | **`128.3 ms`** | **24.1 ms faster** with FP32 on 32-bit userland |
| `box_oblique_320` (`fp16=True, thr=3`) | `116.9 ms` | Isolated Pi benchmark |
| `box_oblique_320` (`fp16=False, thr=3`) | **`115.2 ms`** (~8.7 FPS) | **Fastest isolated Pi config** |
| Power / Thermal (idle → load) | `throttled=0x0`, `50.6°C` → `53.0°C` | Down from `75°C` after fixing OpenMP spin-wait |
| Deployed `box_detector` SHA-256 | `3f4efc2355c4098cf5b8491f191c0642716733e0f95c89ba948d6cb1e9e1613a` | Confirmed on Pi (`models/box_detector/box_detector.ncnn.bin`) |
| Deployed `qr_detector` SHA-256 | `cf568ed3eab64f82c7208033f2c0a5606091dee36a6bdc121bc05b8070f2110f` | Confirmed on Pi (`models/qr_detector/qr.bin`) |

### Fixes Applied During Pi Validation
- **[`vision/box_detection.py`](../vision/box_detection.py):** Added `sys.maxsize <= 2**32` check so 32-bit `armhf` userland on `aarch64` kernels disables `use_fp16_storage`, `use_fp16_packed`, and `use_fp16_arithmetic` and logs `"bits": 32|64` in `model_info`.
- **[`vision/detector_process.py`](../vision/detector_process.py):** Set `os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")` inside the child process to eliminate OpenMP spin-wait contention with `FastCamera`, `WebGCS`, and `RunRecorder`.

*(Note: Live Raspberry Pi batch-timing of a real 5–6 still QR inspection burst at 2028×1520 / 4056×3040 remains pending propeller-off hardware capture.)*

---

## 5. Phase 2 Software Architecture

New & updated modules:

1. **[`vision/qr_burst_pipeline.py`](../vision/qr_burst_pipeline.py):**
   - `ImageQualityReport` & `assess_qr_image_quality()`: Laplacian sharpness, directional gradient motion-blur isotropy, brightness, contrast, over/under-exposure, glare, noise, QR pixel dimensions, edge ratio, and composite quality score (not model confidence alone).
   - `select_enhancements()`: Generates **only** problem-targeted variants (`sharpen`, `adaptive`, `upscale2x`, `clahe`, etc.) on decode miss.
   - `BurstCaptureWriter`: Saves originals and processed evidence under `mission_NNN/qr_capture/{original,processed,model_outputs,results}/` with disk-reserve guard and never overwrites originals.
   - `BackgroundQrBatchWorker`: Bounded-queue daemon thread isolated from MAVLink, flight control, camera capture, and box tracking. Ranks captures best-quality-first, reuses loaded locator/scanner, stops early once strong independent consensus is achieved, and catches all exceptions safely.
   - `verify_burst_results()`: Counts **independent photographs only** (multiple variants of one image never vote separately) and returns one of the 7 exact statuses:
     - `SUCCESS_VERIFIED`
     - `SUCCESS_SINGLE_IMAGE`
     - `AMBIGUOUS_RESULT`
     - `QR_DETECTED_NOT_DECODED`
     - `QR_NOT_FOUND`
     - `PROCESSING_TIMEOUT`
     - `PROCESSING_FAILED`
2. **[`mission/mission_manager.py`](../mission/mission_manager.py):**
   - Added `attach_qr_batch_worker()` and `get_qr_batch_status()`.
   - Added non-breaking `"qr_batch_status"` key in `get_gcs_snapshot()` exposing `active`, `images_captured`, `images_processed`, `queue_len`, `verification_status`, `decoded_payload`, `processing_time_ms`, and `failure_reason`.
   - Phase 1 flight-control loops, `2/5` early locking, `RTL_AUDIT`, two-circle inspection, and safety failsafes remain intact.
3. **[`tests/test_qr_burst_pipeline.py`](../tests/test_qr_burst_pipeline.py):**
   - Unit tests covering image quality assessment, selective enhancement, multi-image verification statuses, ambiguity handling, burst directory layout, queue overflow, and background worker lifecycle.

---

## 6. Ethernet Development Workflow (Laptop ↔ Pi)

- Laptop connects to Pi over Ethernet / offline hotspot (`drone@10.42.0.1`).
- Keep original flight logs and images on the Pi untouched; pull only selected archives to laptop `results/` via `scp`.
- Run offline experiments, pytest, and packaging on the laptop.
- Push only validated tarballs + SHA-256 checksums to `~/autonomous_drone/` on the Pi.

---

## 7. Known Limitations & Remaining Risks

1. **No real close-range QR burst photos yet:** Offline validation used `run_0073`–`run_0081` (high-altitude search frames) and `TheOffline_QR_Kit.zip` challenge PNGs. Collect 5–6 real IMX477 burst photos at 2–3 m (props off) to lock final thresholds.
2. **Calibration fallback:** GCS reported `CALIB FALLBACK (re-shoot checkerboard)` — re-shoot a sharp checkerboard calibration on the actual Pi camera for accurate ground-projection distances.
3. **Bench battery voltage:** `mission_run_0021.log` triggered `LOW_BATTERY` failsafe at `10.47V <= 10.50V` on the bench; charge the 3S pack before powered tests.
4. **Systemd unit not installed on new SD card:** `drone-mission.service` is missing on the new SD card (`main.py` is currently launched manually).
5. **Laptop disk space:** `test_preflight_go_no_go_11_checks_and_ui_tab` flags laptop `C:` drive >90% used (environment-only, not a code defect).
6. **Outdoor flight readiness:** Propeller-off burst capture timing, MAVLink responsiveness under burst I/O, and independent safety review remain outstanding before autonomous flight.

---

## 8. Rollback Instructions

Before extracting `phase2_pi_update.tar.gz`, back up the overwritten Python files:

```bash
cd ~/autonomous_drone && mkdir -p ~/phase2_backup && cp -a vision/box_detection.py vision/detector_process.py mission/mission_manager.py ~/phase2_backup/
```

To roll back:

```bash
cd ~/autonomous_drone && cp -a ~/phase2_backup/*.py . ; mv ~/phase2_backup/box_detection.py ~/phase2_backup/detector_process.py vision/ ; mv ~/phase2_backup/mission_manager.py mission/
```

*(Or restore the full earlier recovery backup from `/home/drone/skycon_restore/backup_20261224_001203`.)*
