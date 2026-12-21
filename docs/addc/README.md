# ADDC offline validation

**Field acceptance is pending.** This report covers desktop replay, mock telemetry and a local ArduCopter simulator. No physical flight controller, camera, GPIO or serial device was used. Production weights, configuration, arming controls, pilot override and flight-controller failsafes are unchanged.

## Results on 21 December 2026

The baseline command `python -m pytest -q -p no:cacheprovider tests` passed 212 tests and 19 subtests. The expanded command below passed 230 tests and 19 subtests, including the existing locator tools. A clean export of the staged files passed 229 tests and 19 subtests with one skip in `tests/test_detector_process.py`. The trained NCNN/ONNX weights are intentionally ignored by Git. Supply the existing trusted box model under `models/box_detector/` for that integration test. The local NCNN binary had SHA-256 `3f4efc2355c4098cf5b8491f191c0642716733e0f95c89ba948d6cb1e9e1613a`.

Windows used Python 3.12.10, NumPy 2.4.6, OpenCV 5.0.0, zxing-cpp 3.2.2 and pymavlink 2.4.50. Pyzbar 0.1.9 was installed but its native ZBar DLL failed to load. ZXing and OpenCV were available. Each number below comes from the original kit, SHA-256 `5321dd89a6a07e5aad9b1778cab4e919ee47c70f684626980ac6b12e69602c18`.

All **100 clean cards** decoded correctly, including 00 and 07. The validator checked all 600 scene annotations and split counts. Each positive ROI uses the supplied outer label as a proxy for localization. The 100 blank backgrounds were tested full frame only. No wrong digits, invalid-payload accepts or blank accepts were observed. These are single-image checks. Several views can fail on the same image.

| View | Correct / 400 valid scenes | Misses | Correct / 60 test positives | Test positive p95 decode time |
|---|---:|---:|---:|---:|
| Full image | 241 | 159 | 36 | 93.7 ms |
| Original label bounds | 239 | 161 | 36 | 58.1 ms |
| Expanded 25% each side | 240 | 160 | 36 | 52.4 ms |
| Automatic rectification | 235 | 165 | 34 | 120.1 ms |
| Mission ROI with fallbacks | 274 | 126 | 41 | 268.5 ms |

See [all partitions](summary.csv), [every failed valid read](failures.csv) and [trace counters](run.json). The timings exclude crop construction and skipped views. The original and expanded proxy crops contained 500/500 annotated labels by construction. True detector containment and recall by range need measured sessions. Thirty correct full-frame reads were below sharpness 40. No successful mission ROI read fell below 40 in these scenes. The production threshold and low-contrast second pass remain. Seven mission ROI calls exceeded the 350 ms scheduling budget. It stops additional work and rejects late results, but cannot interrupt an active native decoder. The separate worker keeps this off the control thread. All 700 trace records were written with zero drops.

The [payload fixture](fixture/votes.csv) includes previews, repeated IDs, leading zeros, malformed strings, conflicts and old captures. Both positive bursts reached the correct pair at 0.33 simulated seconds and no negative burst was accepted [in five scripted bursts](fixture/bursts.csv). **Zero real bursts** were available. The proposed 95/100 independent readable-burst target remains unmeasured. Do not count repeated images, variants or individual kit cards as independent bursts.

[Desktop resolution benchmark](resolution.json) used a fixed synthetic 07. Main Y crops decoded 30/30 at 4.9 ms p95 and full-size images 10/10 at 60.7 ms p95. These repeated images measure computation only. The projected scale uses nominal dimensions and is independent of the rendered symbol. Pi latency, dropped camera frames, true 12 MP mode-switch cost and stale frames need hardware measurements.

## What changed

- A preview can suggest an early independent scan on a locked target. It supplies zero votes. Mission proof requires at least two matching captures in a window of at most five. Conflicting valid codes, repeated sensor IDs, old or future frames and late results are rejected. Main and still modes have separate votes. Repeated invalid text reaches the existing rejection path. Unreadable targets stay distinct from decoys.
- The worker ranks recent main Y planes by the actual crop, decodes grayscale first and retains quiet-zone recovery, rectification and stretch fallbacks. The GCS displays the validated digits while proof is written asynchronously. It separates preview frame count, mission bursts, stale captures, gate outcome and trace drops. It reports the first rejected start, inner and outer margin, actual FC mode, the stop cause, telemetry freshness and Pi power flags separately. A mode change alone cannot identify the operator. A latched stop survives a return to GUIDED.
- The staged approach holds to reacquire a lost target. Projection prefers a fresh sheet centre. The geometry helper tests common sensor crops, padding, letterboxing, 640?480 to 2028?1520 and 4056?3040 mapping, lens correction, attitude and body offset. With 2.07 m camera height, 0.25 m top and 1.60 m horizontal offset the slant is 2.42 m. At 45? the optical axis intersects that plane 1.82 m ahead. An unmatched 3.44 m reading cannot diagnose a projection error.
- Main Y metadata follows the retained plane. [Libcamera sensor timestamps](https://lists.libcamera.org/pipermail/libcamera-devel/2021-April/019516.html) are translated from boot time when supported. Capture delivery time is the fallback. Verify clock alignment on the actual Pi. The runtime still assumes a shared field of view for scaled outputs. The calibrated offline projection rejects mismatched stream descriptions. A missing calibration ID or differing still crop requires calibration before relying on offsets.

## Reproduce from the repository root

Use a new output folder for each replay. The original ZIP, generated images, raw logs and model binaries stay local. The commands below use saved inputs only. No credentials or network are required after dependencies and test files are present.

### Windows PowerShell

~~~powershell
python -m pip install -r requirements.txt pytest opencv-python zxing-cpp PyYAML pillow reportlab
python -m pytest -q -p no:cacheprovider tests tools/qr_training/test_locator.py
python -m tools.qr_training.field_dataset TheOffline_QR_Kit.zip
python -m tools.qr_replay --kit TheOffline_QR_Kit.zip --split all --out results/kit-check
python -m tools.qr_replay --payloads tests/fixtures/qr_votes.jsonl --out results/vote-check
python -m tools.bench_qr_crop_vs_still --synthetic --frames 30 --stills 10 --json results/resolution.json
python -m tools.asgs_benchmark --csv results/search.csv
python -m tools.sim_only.competition --csv results/approach.csv
~~~

Open `results/kit-check/gallery.html` locally for all 199 scenes with a miss in at least one view. Match the frame ID to `frames.csv` and the numbered JSON/PNG files in `trace`. Use `--split val` for development. Keep test data out of tuning. For a checkout without the supplied ZIP, run `python -m tools.qr_training.make_replay_kit results/generated.zip` and substitute that path. This regenerates the fixtures only. With ReportLab 5.1.0 and Pillow 12.3.0, 67 scenes differed by a combined 2,731 pixels from the original, with small floating-point differences in corner coordinates. Use the original for exact comparisons.

### Raspberry Pi, offline replay

Use a prepared environment with NumPy, OpenCV, libzbar, pyzbar, zxing-cpp and the project dependencies. Copy the ZIP beside the checkout. On an 8 GB Pi these commands should be run separately from any mission process.

~~~sh
python3 -m tools.qr_replay --kit TheOffline_QR_Kit.zip --split all --out results/pi-kit
python3 -m tools.qr_replay --payloads tests/fixtures/qr_votes.jsonl --out results/pi-votes
python3 -m tools.bench_qr_crop_vs_still --synthetic --frames 30 --stills 10 --json results/pi-resolution.json
python3 -m tools.qr_training.benchmark_pi ./qr320 ./crops --iterations 100
python3 -m tools.qr_training.benchmark_pi ./qr640 ./crops --iterations 100
~~~

The last two commands require the optional exported directories and representative saved crops. Run the camera benchmark without `--synthetic` only in a separately approved stationary setup with propellers removed. Its output separates mode-switch latency, stale captures and decoding. No Pi run was performed here.

### Saved sessions

`THEOFFLINE_QR_TRACE=1` opts the QR worker into an asynchronous session directory under the configured results folder. Four records can queue, each session defaults to 128 MiB, and the writer reserves 256 MiB of free space. Rotate sessions separately. Storage errors, disk limits and queue drops have separate counters. Raw frames remain sensitive. Copy only authorized recordings into a local analysis directory.

~~~sh
python3 -m tools.qr_replay --recorded results/session01 --out results/session01-review
python3 -m tools.qr_replay --payloads results/reads.jsonl --out results/parser-review
~~~

Each numbered JSON file refers to its sibling original, raw crop and optional transformed PNG. Records include the sensor ID, monotonic time, age, stream dimensions, exposure, gain, sensor crop, calibration ID, pose sample, height reference, estimated slant and standoff, crop bounds, measured sharpness, decoder texts, timing, corners, votes and rejection. Decoder coordinates are local to the attempted image. Add independently measured `expected` as a string or null and `valid` as a boolean for scoring. Add `label` with four outside corners and a verified QR `version` when known. Unknown truth stays unscored. The raw replay schema is illustrated by [the fixture](../../tests/fixtures/qr_votes.jsonl). Each line needs a session, burst, unique frame ID, capture and decision time in seconds, raw text or null, and expected digits or null. Keep digits as text when importing CSV. Missing/stale frames and missed boxes are distinct from clipped crops, low sharpness, missing corners, decoder failure, invalid text and missing consensus.

## Recovery, timing and SITL

The [seed 426 planner comparison](search.csv) used the same 12 virtual targets per arena, including four near the outer edge. At the existing 5.5 m search altitude, lawnmower and zigzag saw 48/48 geometric targets. ASGS saw 46/48 and missed two edge targets in the square. Coverage here requires quality-filtered projected views. This does not measure neural detector recall. The default remains zigzag. No 10 m profile was enabled.

The [mock approach](approach.csv) checks predicted horizontal braking clearance, hold during dropout and early return on a scripted handoff. The simulated competition clock models 120 s disarmed preparation, a single authorized autonomous attempt, 300 s from the official signal, a configurable 60 s recovery reserve and separate ground return and touchdown. It checks assigned home, start, landing zone, exclusions and origin separately. Manual launch practice is excluded. The mock generates no vehicle commands. The existing live timer still starts at search handoff and the live return uses the recorded start position. It cannot certify team completion or substitute for a verified competition launch and recovery plan.

For the isolated Windows SITL suite, prepare the [official stable Mission Planner build](https://firmware.ardupilot.org/Tools/MissionPlanner/sitl/Stable/) in `results/sitl-local`. Save ArduCopter.elf as ArduCopter.exe beside cygwin1.dll, cygstdc++-6.dll, cyggcc_s-seh-1.dll, cygiconv-2.dll, cygintl-8.dll and the [tested quad defaults](https://raw.githubusercontent.com/ArduPilot/ardupilot/87818d913b8d65f954a31dccbca64999e1b83dcb/Tools/autotest/default_params/copter.parm). The stable URL can change. Compare hashes in the report.

~~~powershell
python -m tools.sim_only.run_local results/sitl-local/ArduCopter.exe results/sitl-local/copter.parm --out results/sitl-check
python -m tools.sim_only.run_local results/sitl-local/ArduCopter.exe results/sitl-local/copter.parm --out results/sitl-check-override --scenario pilot_override
~~~

Each scenario starts a separate simulated copter with temporary storage and a loopback MAVLink endpoint. The camera, detector and QR reads are scripted. The edge case probes an injected position against the actual movement guard. The [first suite](sitl-first.json) passed 7/7. In the [repeat](sitl-repeat.json), one simulator timed out reaching 3.6 m before the override check. Its cause is unresolved. The [isolated repeat](sitl-override-retest.json) confirmed that LOITER stops control and switching back to GUIDED does not resume it. GPS loss and low voltage triggered their respective failsafes. The repeat happy, decoy and unreadable cases landed within 0.008, 1.098 and 0.594 m of simulated start. Their p95 control-step compute times were 1.555, 0.877 and 0.659 ms with no measured step over 100 ms. This measures execution time, not scheduling jitter. The unreadable case returned without a result after bounded retries. No unsafe transition was observed in completed cases.

## Missing evidence and release checks

- The two reported incidents are separate. The Dec 18 description gives operator RTL, latched emergency, ?0.4 m inner margin and zero mission attempts. The screenshot and transition timestamps were unavailable. The reported Dec 21 lock and QR_SCANNING at +147.739 s ended unreadable before a later LOITER change. There is no matching scan image, transition log or timestamp-aligned telemetry to establish the first failed QR gate or who changed modes.
- Local `logs/mission_run_0005.log` and `logs/mission_run_0029.log` end at +0.344 s and +0.312 s with missing /dev/serial0. The approximate `logs/mission_run_0099_start_checks.csv` covers Dec 17 rejected starts in LOITER. The training pilot's `real.json` is empty. No matching real IMX477 sessions were identified. Actual Pi, IMX477, Pixhawk and installed firmware versions remain unverified.
- The cited ADDC rulebook and current clarifications were unavailable. Confirm sections 3.2?3.6 and 4.4, scoring, official signal and launch authorization, team deadline, exact two-digit payload, radio permissions including the additional 5 GHz AP versus the stated 2.4 GHz requirement, arena, exclusion zones, recovery zone and height limits. Do not assume the 20-point launch, 40 ? 30 ? 25 cm box, 27 cm square, 29 modules, lens FOV or 45? mount are confirmed.
- `config/boundary.json` has no shape and `config/camera_calib.json` has no matrix or distortion coefficients. Verify each sensor mode and crop with 25?40 sharp board views at centre, corners and varied angles, holding back validation views. Record the measured camera lever arm and mount, focus, vibration, independent height above top and synchronized pose. Review loaded Pi power, independent battery readings, propeller protection, boundaries, braking and recovery with a qualified supervisor before any field evaluation.

## Data and rollback

Use the kit's `field.csv` with unique session IDs for complete days and locations. Keep bursts together and preserve original files and timestamps. Hold out at least 100 independent readable five-frame bursts and 100 negative or ambiguous bursts across sessions. Include 00, 07, glare, edge views, invalid formats, blank boxes and conflicting codes. Record full, automatic and manual crops, true corners, distance, exposure and failures. Never use acceptance bursts for training.

For separate detection experiments, collect about 1,200 positive and 400 negative whole-box frames or 800 positive and 300 negative QR crops if justified. Use class 0 normalized YOLO centre/width/height. Label the outer border even for an invalid symbol. Use empty files for negatives. Set paths relative to the index. Supply all split values or leave all blank for a seeded approximate 70/15/15 session split. Preserve the assignment file for future revisions. Review near-duplicates manually. The validator rejects repeated decoded pixels.

~~~powershell
python -m tools.qr_training.field_dataset field.csv --task qr --out results/field-qr
python -m tools.qr_training.field_dataset field.csv --task box --out results/field-box
python -m tools.detector_eval --images-dir holdout --labels holdout/boxes.csv --report-json results/box-recall.json
~~~

Include `filename,has_box,x,y,w,h,surface,distance_m` for two-metre recall bins. Only consider a QR locator if real manual crops decode and calibrated automatic localization still fails. Train the box model separately only if measured real recall warrants it. No training or replacement was performed. Installed Ultralytics 8.4.157 reports AGPL-3.0. Verify checkpoint and data rights separately. Local yolo11n.pt SHA-256 was `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`. The opt-in commands below require a verified local checkpoint and training dependencies. They use seed 426, batch 4, patience 10 and no flips or mosaic. Use validation for selection and compare both sizes on the same untouched sessions before Pi profiling.

~~~powershell
python -m tools.qr_training.train_qr_locator --field results/field-qr/qr.yaml --sizes 320 640 --epochs 50 --batch 4
python -m tools.qr_training.train_qr_locator --field results/field-box/box.yaml --sizes 320 640 --epochs 50 --batch 4
~~~

To roll back, unset `THEOFFLINE_QR_TRACE` and use `git revert <ADDC-commit>` on a clean development branch. The preceding local QR locator work remains at `6b9490b`. The previous GitHub main was `ee8b6ef`. No firmware, aircraft parameters or production models need restoration.
