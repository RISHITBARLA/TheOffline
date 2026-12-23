# TheOffline · ADDC implementation brief

Work as the engineer responsible for my existing TheOffline project in Antigravity or Codex. Inspect the actual repository, implement the offline changes, run tests and return a patch summary with measured results. Preserve unrelated work. Do not deploy, connect to flight hardware, change live parameters, arm or fly. Use recorded inputs, mocks and ArduPilot SITL only. Keep the pilot override, flight-controller failsafes and all existing safety checks. Explicitly mark anything unverified.

## Mission and rulebook

The intended platform is Raspberry Pi 4B 8 GB, Pixhawk 2.4.8 with ArduCopter, IMX477 with 6 mm lens fixed approximately 45 degrees forward from nadir, offline GCS and MAVLink. Verify actual versions. Keep existing YOLO11n NCNN box detection, search and QR decoders as the baseline.

Use ADDC RULE BOOK.pdf sections 3.2–3.6 and 4.4, PDF pages 11–12 and 17–18, plus scoring page 14. Prepare for two minutes while disarmed until marshal authorization. One attempt per round. The official signal starts ONE shared 300 s clock including the ground operative's return. Parallel ground tasks, early digit handoff and autonomous recovery matter. No manual mission flight. Preserve immediate emergency takeover and record abort. Autonomous takeoff scores 20 points. Keep manual-launch practice clearly separated from a competition simulation with authorized autonomous launch. No automatic arming on boot, reconnection or timer expiry.

Stay inside assigned boundaries, exclude no-fly zones, scan one top-face QR without contact, show the two digits immediately to the team, save proof offline, return to assigned home and autonomously land in the designated zone. Verify home, start and landing zone separately. Do not treat aircraft landing as proof of team completion. Keep two digits as text including leading zero. Confirm actual payload format before changing strict validation. Confirm arena, height limits, target dimensions, radio permissions and latest organizer clarifications. 10 m is the requested search height only if permitted and proven usable. 40 × 30 × 25 cm box, 27 cm QR, 29 modules and nominal FOV are project assumptions. The book requires 2.4 GHz radio. Flag the additional 5 GHz AP for organizer confirmation.

## 1 · Reproduce first

Inspect config/settings.json, boundary.json, camera_calib.json, qr_rule.json, mission/mission_manager.py, mission/qr_trial.py, mission/web_gcs*, flight/failsafe.py, flight/movement_controller.py, navigation/* and vision/*. Find genuine logs and saved camera frames. Report actual paths and missing evidence. Run the current test suite before changes. Do not fabricate the report's 212-test baseline.

Keep separate the Dec 18 screenshot (GCS RTL, emergency latch, fence -0.4 m, 0 mission attempts) and Dec 21 report (box locked, QR_SCANNING at +147.739 s, unreadable, later LOITER takeover). Find transition causes, timestamps and first failed gate per run. Separate preview and mission counters. Show user RTL, pilot takeover, actual FC mode, stale telemetry, boundary inhibit, Pi power warning and unexpected failure distinctly. Preserve stop latching. Never silently resume.

## 2 · Make every failure reproducible

Add a hardware-free replay command and fixtures. It must never initialize camera, GPIO or serial. Feed the existing QR scanner the same frame and metadata as flight. Compare full frame, original ROI, expanded ROI and perspective-rectified ROI on identical frame IDs. Replay raw payload through the parser and voter separately. Save a bounded, asynchronous trace of original frame, box and QR corners, unmodified crop, transformed crop, per-decoder text/latency, vote history and rejection reason. Track dropped records and disk limits. Use monotonic capture timestamps, exposure, gain, calibration ID, sensor crop, actual stream sizes, capture age, attitude, height reference, standoff and sharpness on the exact crop. Never block the 10 Hz control loop.

Differentiate NO_FRAME, STALE_FRAME, NO_BOX, ROI_CLIPPED, LOW_SHARPNESS, NO_QR_CORNERS, DECODE_FAILED, INVALID_PAYLOAD, NO_CONSENSUS and SUCCESS. A clean read outside the crop suggests mapping error. A raw read lost after warping suggests preprocessing error. A correct decoder output with no accepted result points to parsing or voting. Test these paths before retraining.

## 3 · Correct geometry and QR acquisition

Verify calibration for each sensor mode and actual crop. Account for scaling, stride, letterboxing, lens distortion, camera-to-body rotation and offset, roll, pitch, yaw and timestamp alignment. Test 640×480 to 2028×1520 and 4056×3040 mapping using known corners. Project the box top onto its own plane. Prefer a fresh top-face or QR observation over a stale whole-box centre. Measure the shorter projected QR edge and actual module count when known. Do not infer readability from megapixels.

At level attitude on level ground, camera height above top h and tilt from nadir t imply centre offset h*tan(t). For 2.07 m camera height, 0.25 m box and 1.60 m horizontal offset, slant is approximately 2.42 m. Compare reported 3.44 m only after aligning timestamps, frames and reference points. Add regression tests. Reject unreliable projections.

Benchmark the current main Y stream first. Rank distinct fresh frames by QR-region quality, retain quiet zone, try original grayscale before rectification, then existing ZXing, pyzbar and OpenCV fallbacks with a bounded time budget. Compare the reported 40 sharpness gate against ground truth offline. Keep production thresholds until validated. Benchmark 12 MP mode-switch latency and stale frames separately. Preview results must never count as mission proof. Preserve two matching independent reads in five frames with a unique winner. Reject duplicates, conflicting results and stale bursts. Preserve 00 and 07. An unreadable QR is not a decoy. Treat payloads as data only.

## 4 · Search and approach in simulation

Preserve the existing planner. Compare baseline and ASGS using the same seeded arenas. Mark only terrain actually visible at sufficient quality in the forward footprint. Include edge blind spots. Use the 10 m profile only if box recall and boundaries support it. Attempt early QR reads on a confirmed box. If necessary, simulate coordinated forward motion and descent while continuously rechecking fresh target observations and projected safe clearance. Preserve speed, acceleration, braking, altitude, geofence, energy and timeout safeguards. Use bounded navigation requests through Pixhawk only. Never drive motors from pixels. Hold and reacquire on target loss when navigation is healthy. Use the existing approved failsafe otherwise. Stop approaching on verified decode. Reserve time for safe recovery and team completion. Never rush descent to beat the clock.

Test negative inner margin, GPS jitter, inconsistent origins, camera dropout, stale attitude, wrong box, QR near edge, unreadable QR, no target, duplicate frames, low battery, Pi heartbeat loss, RC override, RTL, LOITER, clock expiry and designated landing. Log outer and inner distances and predicted path. Never shrink fences to make tests pass.

## 5 · Data and training

Read README.md and manifest.jsonl from the supplied kit. Keep the existing detector weights untouched. Use cards for decoder checks, scenes for stress testing, and real IMX477 sessions for acceptance. Only train a QR locator if manual crops decode reliably but automatic localization fails. Train box detection separately only if held-out real box recall is poor. Never train a 100-class digit classifier. Check model licenses, environment and local weights. Keep field operation offline.

Implement a dataset validator and session-grouped split with duplicate detection. Use YOLO detection format with separate single-class configs. Compare 320 and 640 on the same real holdout. Start from a compatible local nano checkpoint, seed 426, batch 4 if memory allows, up to 50 epochs with early stopping patience 10. Tune on validation only. Disable flips and mosaic for QR experiments, avoid mirrored symbols. Log versions, seed, model hashes and augmentations. Benchmark exported NCNN or existing ONNX on Pi before enabling. No automatic production replacement. If real data is missing, produce exact collection instructions and runnable commands and mark real training pending.

## 6 · Deliverables and release criteria

Return changed files, exact Windows and Pi commands, reproducible replay tests, CSV metrics, failure gallery, GCS diagnostics, SITL results, known limitations and rollback instructions. Report valid burst success, false accepts, misses, time to first correct pair, crop containment, detector recall by distance, p95 latency, loop timing and dropped frames. Report synthetic and real metrics separately. Require all clean cards correct, zero observed false accepts, no unsafe simulation transitions and no override regressions. Proposed engineering target is at least 95 correct bursts per 100 independent readable real test bursts across multiple sessions. Report sample counts and every failure. This target is not an official rule or flight authorization.

Before field evaluation document Pi power under load, independent battery telemetry verification, vibration and focus checks, valid calibration, geofence and recovery review, propeller protection and supervised safety approval. If blocked on any hardware evidence, finish all independent offline work and identify the precise remaining evidence. Do not claim flight readiness.
