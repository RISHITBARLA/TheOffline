# Offline validation record

**22 December 2026.** Windows desktop, Python 3.12, NumPy 2.4.6, OpenCV 5.0.0, zxing-cpp 3.2.2, pyzbar 0.1.9 and pymavlink 2.4.50. All results below used files, synthetic inputs, recording transports or isolated localhost SITL. No Pi timings or physical flight trials were obtained.

## Regression checks

The baseline was 230 tests and 19 subtests. The final suite passed **269 tests and 19 subtests**, both with the default local environment (26.54 s) and with the native ZBar dependency loaded (26.69 s). Five previous tests relied implicitly on a 45° mount. Their original expected schedules and distances remain under an explicit 45° fixture. New tests cover 62° separately. Three camera fixtures now supply distinct sensor exposures. A regression rejects byte-identical copies with new IDs. The embedded GCS JavaScript passed Node syntax checking. A local canvas stub verified the two reference polygons and the overlay off switch. GCS endpoint, snapshot and frame tests ran locally. There was no visual inspection in a live browser.

The Windows Pyzbar wheel initially could not load a native dependency. For the three-decoder runs a local Microsoft runtime DLL directory was made available only inside the test Python process via `os.add_dll_directory`. No system path, dependency installation or field configuration changed. Use a prepared environment with a working native ZBar library to reproduce those results.

## Images and logs

[Kit summary](kit.csv) uses the supplied `TheOffline_QR_Kit.zip`, SHA-256 `5321dd89a6a07e5aad9b1778cab4e919ee47c70f684626980ac6b12e69602c18`. All 100 clean cards decoded. There were 400 valid synthetic scenes, 100 invalid and 100 blanks across all splits. Blank scenes have no box and only run full frame. **Zero false accepts were observed** across evaluated views. These are single-frame reads. No independent real capture burst was supplied.

| Same-frame view | Correct / 400 | With reported corners / 400 | Test positives / 60 | Test p95 ms |
|---|---:|---:|---:|---:|
| Full | 250 | 294 | 37 | 153.0 |
| Supplied label bounds | 247 | 308 | 37 | 64.8 |
| Expanded 25% | 247 | 310 | 37 | 65.0 |
| Automatic rectification | 237 | 287 | 35 | 168.0 |
| Mission crop with fallbacks | 276 | 382 | 41 | 359.4 |

The bounds and expansion contain all 500 supplied outer labels by construction. These are localization proxies. Corner counts include candidate quadrilaterals in decoder traces and can include a paper outline. They are not measured QR detector recall. The manual view runs only for an independently supplied rectangle. A unit fixture exercised it. Six of 60 test-positive rectifications produced no image. Per-view timing excludes crop preparation, skipped calls and gallery writes. The CSV includes p10/median/p90 sharpness by split and view. The full-frame median on test positives was 110.73 and the mission-crop median was 1,671.04. Different regions give different scores.

The mission crop's correct reads came from ZXing (249), Pyzbar (24) and OpenCV (3). With all three available, 42 valid and 9 invalid mission crops exceeded the 350 ms decoder budget. The scheduler can decline late results but cannot preempt a native call. A separate two-decoder run with ZXing and OpenCV recovered 274/400 with no mission-crop deadline misses. The desktop runs had different load. This is insufficient to remove Pyzbar or change a threshold.

[Vote replay](votes.csv) recovered `00` and `07` after 0.33 simulated seconds each, with no acceptance in three negative bursts. Preview, conflicts, duplicate identities, stale exposures and invalid text were exercised. [Saved log review](logs.json) found seven approximate rejected LOITER starts and no QR attempts in the two short mission logs. The local 128×96 trace containing scripted `COMP:42` metadata had two synthetic frames and no decoded result on pixel replay. None of these files establishes where the field aircraft stopped or what was visible in its QR crop.

[Resolution benchmark](resolution.json) decoded a fixed synthetic `07` on 30/30 main crops and 10/10 stills. Desktop decoder p95 was 2.92 ms and 32.31 ms respectively. Repetition measures computation only. No sensor-switch time was inferred. The old width-based scale and the nominal foreshortened short axis are both reported. Neither controls the synthetic texture size.

The native-size calibration CLI fit 22 synthetic 2028×1520 checkerboards at 0.1225 px RMS. The original matrix used 1,949 px focal lengths, recovered as 1,949.85 and 1,950.24 px. [Two rendered Y exposures](synthetic.jsonl) at 8 m horizontal and 4.25 m above top gave 45° range errors of −3.749 and −3.750 m and 62° errors of −0.005 and −0.006 m. Pixel residuals went from about 561 px to 0.66 and 0.61 px. The renderer and corrected estimator share a pinhole model. This measures consistency under the assumed mount. It cannot validate the real angle. Both images yielded reference measurements. The second required a cropped view. The printed module count in this example is 21.

## Motion and recovery

[Offline simulation](simulation.json) passed 28 deterministic cases. They cover orientation, uncertainty, offset targets, boundary and image edges, decodes, blur, cropping, false detections, identity changes, loss and reacquisition, camera interruptions, navigation drift, independent range disagreement, excessive momentum, floor, battery, telemetry, pilot takeover, RTL, LOITER, emergency and timeout. The kinematic path had 151 observations and stopped unreadable. The rendered path validated `07` on two distinct synthetic exposures at 0.10 simulated seconds. Both paths had zero recorded overshoots and clearance violations. The kinematic horizontal MAE for the old mount was 2.57 m and effectively zero for the generating geometry. The fault matrix records the requested interventions separately from the nominal trajectories.

[Search replay](search.csv) used the current nominal model and existing planners. With four seeded arenas and 12 virtual targets per arena, zigzag saw 46/48, lawnmower 44/48 and ASGS 48/48. Zigzag missed two in the square. The default remains zigzag. This validates geometric visibility only. The 7 m ideal sweep-plus-route benchmark covered 97.4% and 99.2% of cells in 20 m and 30 m circles at 4 processed images/s.

[Isolated ArduCopter runs](sitl.json) passed **9/9**. The simulator executable and quad-default hashes matched the prior repository report. The seven original cases exercise successful evidence and return, invalid QR recovery, unreadable return, LOITER takeover with the latch persisting after GUIDED, simulated GPS loss, simulated low battery and a boundary probe. The first three landed within 0.008, 1.096 and 0.544 m of start. These cases use scripted detections and QR responses.

The two added cases run the experimental handler under the existing mission clock, mode latch, watchdog, movement checks and recovery. The simulated box is fixed 8 m ahead of the initial aircraft. Pose and vehicle response come from SITL. Flat ground, independent range and detected surface corners come from the simulated world. The early case renders images and runs actual QR decoding. The unreadable case deliberately supplies scripted quality observations and no payload. The 28 additional checks per hover are **fault injections on a snapshot**, not 28 separate flying simulations. Emergency and failover tests do not claim every aircraft landed.

| Visual cases after association check | Result | Minimum forward separation | Minimum approach AGL | Landing error | p95 step |
|---|---|---:|---:|---:|---:|
| Early read | `07` then return | 8.00 m | 4.53 m | 0.044 m | 3.23 ms |
| Unreadable | No result, return | 3.17 m | 2.22 m | 0.644 m | 3.71 ms |

[Repeat evidence](sitl-repeat.json) shows no sampled crossing or clearance breach. An earlier synchronous rendering test took 113.6 ms p95 with five steps above 100 ms. Rendering and decoding now use a single worker with at most one pending capture. Both final visual runs and repeats had zero measured control steps over 100 ms. These timings measure computation, not end-to-end jitter. The last change rejected a QR centered outside its top and was verified in the repeat. No field performance or aircraft safety certification follows from these results.

## Reproduce offline

Run from the repo root in a prepared environment. Use new output directories. Model weights, kit, native dependencies and simulator are local inputs. No command below opens a real camera, serial link or GCS socket to a physical vehicle.

~~~powershell
python -m pytest -q -p no:cacheprovider tests tools/qr_training/test_locator.py
python -m tools.qr_replay --kit TheOffline_QR_Kit.zip --split all --trace-mb 0 --out results/kit-recheck
python -m tools.qr_replay --payloads tests/fixtures/qr_votes.jsonl --out results/vote-recheck
python -m tools.camera_review --log logs/mission_run_0099_start_checks.csv --log logs/mission_run_0005.log --log logs/mission_run_0029.log --out results/log-recheck
python -m tools.bench_qr_crop_vs_still --synthetic --frames 30 --stills 10 --json results/bench-recheck.json
python -m tools.asgs_benchmark --csv results/search-recheck.csv
python -m tools.qr_trial_benchmark --radius 20 30 --fps 4
python -m tools.sim_only.visual_scenarios --out results/visual-recheck
python -m tools.camera_review results/visual-recheck/synthetic-0.png results/visual-recheck/synthetic-1.png --calibration results/visual-recheck/synthetic-calibration.json --out results/reference-recheck
python -m tools.sim_only.run_local results/sitl-local/ArduCopter.exe results/sitl-local/copter.parm --out results/sitl-recheck
~~~

The original kit, logs and ArduCopter files are outside version control. The local runner starts an isolated quad process per scenario with temporary storage and a loopback UDP client. Simulator-only parameter changes are confined to those disposable processes. The renderer writes synthetic proof PNG and JSON in its output directory. Do not copy those calibration or reference files into the physical settings. The reference command may need different frame indices if a decoder first succeeds later. For saved field frames see [calibration and replay](CALIBRATION.md).
