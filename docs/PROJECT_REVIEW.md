# TheOffline project review

**16 December 2026 · Revision `0911ad0` · Windows software review**

**Recommendation — keep this revision in simulation and bench testing.** All 135 automated tests passed with the local assets present. Additional tests using simulated telemetry found that the software could send a descent at the configured altitude floor, use an incorrect geofence origin and request landing after the pilot had changed modes. These are the first three issues to address.

The repository also blocks normal startup because [the boundary shape](../config/boundary.json#L3) is unset. Adding a boundary would clear that particular check while leaving the defects below.

## Scope and evidence

I reviewed the [README](../README.md), [bench checklist](BENCH_TEST_CHECKLIST.md), [competition procedure](COMPETITION_DAY_SOP.md), local logs, training outputs and code. I could not locate a separate report in the project, its Git history or connected documents. The comparisons below use the available material. The two checklists have no recorded sign-off.

- [File inventory](review_inventory.csv) covers all 104 tracked files, including 82 Python files with 33,735 lines. It records each file's role or finding and counts the test methods.
- [Detector results by image](detector_review.csv) covers 220 validation images and 160 test images. Rows with errors appear first within each split.
- Before creating this review, I inventoried and hashed 13,183 project files. This excludes Git internals, the installed GPU environment and Python bytecode caches. I checked generated data and binaries by format, metadata, hashes or inference as appropriate. I did not manually judge every image label.
- I ran the tests and startup checks in temporary copies to keep the original logs and configuration intact. Extra tests used fake MAVLink transport, simulated telemetry, temporary files and mocked camera or decoder inputs. I did not connect to an aircraft, operate a Pi camera, run a live ArduPilot simulator or change device settings.

## What passed and what remains open

| Check | Observed result | Interpretation |
| --- | --- | --- |
| `python -B -m unittest discover -s tests -v` with local models and maps | 135 passed, zero skipped | Python 3.12 on Windows used the OpenCV ONNX fallback. The tests include mocks, local HTTP and real image processing. |
| Same suite with only the 104 tracked files | 134 passed, one skipped | The trained-model test skipped. Constructing the configured detector separately raised `NotImplementedError` because the weights were missing. |
| Detector process tests in the GPU environment | 3 passed | Confirmed NCNN initialization and the process comparison on a blank frame. |
| `python -B main.py --check-config` | Exit 0 | Found 2,731 local map images. Reported the pending boundary and optional camera calibration. |
| `python -B main.py --validate-ready` | Exit 2 | The current blocking item is the unset boundary. |
| Static checks | All tracked Python parsed, both shell scripts passed Bash syntax checks and the embedded browser script passed Node syntax checking | All literal browser element lookups resolved. This does not establish Pi service or browser behavior on a device. |
| Local mission records | Both mission logs, runs 0005 and 0008, ended because `/dev/serial0` was absent | These were Windows runs. The workspace contains no completed flight recording, QR result, parameter snapshot or signed bench record. |

## Highest-priority findings

Each of the following was reproduced with simulated data. Command observations refer to a recording test double. They describe what the companion software requested, without assuming what a real flight controller would do.

### 1. The final velocity can contradict the altitude limit

At the configured 1.5 m floor, the controller reported `altitude_clamped=True` and sent **0.899 m/s downward**. The previous command had been 1.0 m/s downward about 101 ms earlier, with horizontal motion continuing. The altitude check zeroed the vertical component, then the acceleration limiter restored part of the previous descent.

Apply altitude constraints to the final transmitted vector. Test the floor and ceiling with prior vertical motion, simultaneous horizontal motion and a change of direction. Assert the recorded packet values as well as the status flags. See [the clamp](../flight/movement_controller.py#L259), [the acceleration limiter](../flight/movement_controller.py#L299) and [the sending order](../flight/movement_controller.py#L387).

### 2. A saved fence can shift in setup mode

Normal startup estimates the flight controller's local coordinate origin. Setup mode constructs an existing boundary with `origin=None`, which defaults to the fence center or mean vertex coordinates. The manager treats any existing boundary as aligned and skips realignment.

In a test of this initialization path with a 30 m circle centered 40 m from the simulated origin, the manager reached `READY` and classified local position (0, 0) as inside. Using the telemetry origin placed that same point outside.

Keep the map editing origin separate from the flight controller's origin. Require verified alignment before readiness and rebuild the boundary and plan together. Cover saved circles, polygons and grids on both startup paths. See [startup](../main.py#L245), [default origins](../navigation/boundary_manager.py#L181), [the alignment flag](../mission/mission_manager.py#L240) and [self-check](../mission/mission_manager.py#L1499).

### 3. Heartbeat recovery can trigger a landing request after a mode change

With an eight-second-old heartbeat, the standalone watchdog returned `EMERGENCY_STOP`. The mission loop checked the heartbeat first and entered `FAILSAFE`. When telemetry returned in `LOITER`, the movement guard latched an emergency during the hold attempt, yet the next call still sent a LAND request. This contradicts the README's pilot override guarantee.

Use one decision path for heartbeat loss and pilot override. Check authority again before sending any subsequent mode request. Include the interrupted-link and changed-mode sequence in the integration tests. See [watchdog](../flight/failsafe.py#L92), [mission check order](../mission/mission_manager.py#L1340), [the early branch](../mission/mission_manager.py#L1409), [failsafe handling](../mission/mission_manager.py#L2183) and [LAND guard](../flight/movement_controller.py#L507).

### 4. Displayed data age can disagree with the value used for control

With a 30-second-old global altitude of 5.5 m and a fresh local altitude of 1.0 m, the start check reported fresh data and the mission entered `SEARCHING`. Both altitude readers selected 5.5 m. The configured minimum was 1.5 m. The freshness calculation used the newest available source while the readers preferred global altitude regardless of its age.

In another test, ten successive one-second status reports with unavailable battery values preserved a previous 12.0 V reading. Its apparent age stayed at zero. Both battery handlers timestamp the merged record even when they copy a previous measurement.

Use a shared altitude selection function that returns the chosen value, source and sample time. Track the last valid sample time for each battery field. Test independently stale sources, missing data and disagreement. See [position merging](../flight/telemetry.py#L453), [battery merging](../flight/telemetry.py#L501), [freshness and mission altitude](../mission/mission_manager.py#L2320) and [controller altitude](../flight/movement_controller.py#L38).

### 5. Some accepted commands terminate the state machine with an exception

During `RESULT_VALIDATION`, both `return_guided` and `land_now` were accepted into the queue. Processing either raised `RuntimeError` because this state cannot transition directly to `RETURN_OR_LAND`. In the landing case, the mock recorded the request before the exception.

Derive command availability and legal transitions from a common table. Recheck on dequeue, before side effects. Exercise every command in every state, including state changes while a command waits. See [transition rules](../mission/mission_states.py#L87), [command acceptance](../mission/mission_manager.py#L414) and [execution](../mission/mission_manager.py#L1288).

## Readiness, navigation and results

| Finding | Evidence | Suggested acceptance test |
| --- | --- | --- |
| The web checklist is advisory in practice | With camera FPS failing, the checklist showed NO-GO, the start button was enabled and a simulated button event reached `SEARCHING`. The [web server](../mission/web_gcs.py#L94) adds tiles and power checks for display. [Start permission](../mission/mission_manager.py#L1230) and [event handling](../mission/mission_manager.py#L1541) use separate conditions. | Explicitly classify required checks and warnings. Verify that the same required checks govern the browser, physical button and backend. |
| Detector health can be overstated | [The checklist](../mission/mission_manager.py#L2216) assumes health when no callable `is_alive` exists. [DetectorProcess](../vision/detector_process.py#L91) exposes no such public method. The vision thread catches errors and keeps looping. | Simulate a stopped worker and a live worker producing no recent results. Both should be distinguishable from healthy inference. |
| Strict configuration validation accepts unusable inputs | In isolated copies, a negative circle radius, a radius smaller than the margin and a missing regex capture group each returned exit 0. The runtime loaders, geometry builder or sample parser rejected them later. See [CLI](../main.py#L387), [configuration checks](../core/config_loader.py#L869), [boundary loader](../navigation/boundary_manager.py#L75) and [QR parser](../mission/qr_payload_parser.py#L101). | Run the same semantic checks before reporting readiness. Verify the sample payload, capture group, model assets and usable boundary geometry. |
| Concave plans can contain unusable connections | A valid U-shaped grid of 10 m cells with rows `1111 / 1001 / 1001 / 1001` yielded 40 waypoints. The project's own segment check rejected **9 of 39** connecting segments. The [planner](../navigation/search_planner.py#L273) appends the next point even when its anchor detour fails. The motion guard can then block progress. | Check every connector, including revisits and the route home. Return a planning error when a continuous route cannot be found. |
| Coverage uses different geometry from detection | [Settings](../config/settings.json#L148) specify 45° forward pitch. [Coverage](../navigation/coverage_map.py#L89) marks a rectangle centered below the aircraft whenever [position updates](../navigation/search_planner.py#L409) arrive. The mission's [pixel projection](../vision/box_detection.py#L1340) includes pitch. At 5.5 m with level attitude the modeled center ray falls 5.5 m ahead. | Compare projected footprints against known ground markers and require a usable frame before counting a cell. Check stopped camera input as well. |
| Two QR votes can come from one capture | The [preview shortcut](../mission/mission_manager.py#L1744) saved a matching code with one vote despite the two-vote burst setting. Separately, a mocked [burst](../mission/mission_manager.py#L2786) with one frame in the camera ring produced two votes because [the latest frame](../vision/fast_camera.py#L791) could be returned twice. | Require distinct capture IDs for consensus. Make any single-frame policy explicit and verify the code belongs to the selected box. |
| Saving evidence can interrupt the control loop | The [result step](../mission/mission_manager.py#L2131) calls [JPEG encoding and synchronous file writes](../mission/result_logger.py#L127) directly. An injected write failure propagated out of the control tick. Preview and fast crop paths save the low-resolution frame even when a larger image was decoded. | Test slow and failed writes. Preserve the actual winning frame, handle incomplete saves explicitly and verify the mission loop remains responsive. |

## Detector evidence

Both training runs completed 80 epochs. The local NCNN parameter file, NCNN weights and ONNX file matched the `box_oblique_320` best exports byte for byte. The runs used different datasets and image sizes, so the change in score cannot be attributed to a single model change.

| Training run | Train / validation / test images | Best validation mAP50–95 | Final validation mAP50–95 |
| --- | --- | --- | --- |
| [`box_gpu_416` on V1](../runs/box_train/box_gpu_416/results.csv) | 804 / 166 / 121 | 54.82% at epoch 70 | 53.05% |
| [`box_oblique_320` on V2](../runs/box_train/box_oblique_320/results.csv) | 1,089 / 220 / 160 | 68.31% at epoch 74 | 66.87% |

All 7,891 JPEG and PNG files decoded successfully, including the maps and training plots. The 2,560 prepared dataset images had matching label files. I found no invalid class IDs, out-of-bounds label coordinates or exact image hashes shared across splits within either dataset. The project's filename-based session keys were also disjoint. These checks cannot rule out visually similar scenes or mislabeled objects. The training CSV links above point to local files excluded from Git.

I reran the configured V2 detector in process against both splits using [the model settings](../models/box_detector/model_meta.json). Confidence was 0.35 and non-maximum suppression used 0.45. Predictions were matched in descending confidence order to one unmatched ground-truth box at intersection over union of at least 0.50. The following are fixed-threshold metrics before tracking, physical-size filtering and QR validation. They measure individual images. The training mAP values above summarize performance across thresholds.

| Split and backend | Matched | Extra detections | Missed | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| V2 test, NCNN | 97 | 7 | 6 | 93.27% | 94.17% |
| V2 test, ONNX | 97 | 9 | 6 | 91.51% | 94.17% |
| V2 validation, each backend | 133 | 17 | 33 | 88.67% | 80.12% |
| Open Images subset of validation, each backend | 30 | 16 | 30 | 65.22% | 50.00% |

**The test split contains no photographed positive boxes.** Its 103 labeled boxes are 68 synthetic oblique boxes and 35 other synthetic boxes, including composites on photographic backgrounds. All 45 Open Images test photos are labeled negative. Across all 57 negative test images, NCNN produced hits on six and ONNX on seven. These counts describe raw detections and do not measure false mission confirmations.

The Open Images validation subset contains 60 labeled boxes across 48 positive photos and 30 negative photos. Both backends found 30 of those 60 boxes. This subset differs from the competition scene, so it cannot establish field recall either. Both project field-photo folders are empty. The most useful next evidence is an independent set of labeled photos and consecutive video frames of the actual competition box and realistic distractors, separated by capture session.

The [image CSV](detector_review.csv) lists the source, label count, true positives, false positives, false negatives and maximum returned score for each backend. A blank score means no returned detection. NCNN ran under Python 3.11 with OpenCV 5.1 and ONNX under Python 3.12 with OpenCV 5.0. The environments also differ, so the two extra ONNX detections cannot be attributed solely to the model format.

## Packaging and verification gaps

- **Simulator startup fails in the current runner.** [The full-mission script](../tools/sitl_full_mission_test.py#L137) passes a telemetry store as the second argument where [the service constructor](../flight/telemetry.py#L716) expects MAVLink configuration. With the transport and threads mocked, startup raised `AttributeError` on `gcs_heartbeat_hz` before the first scenario. The fence-edge scenario also checks only whether an emergency latched. Require an explicit boundary assertion.
- **Empty negative replay passes.** [The replay tool](../tools/replay_negative_footage.py#L143) reported `passed=True` with zero frames from the empty negatives directory using the classical backend. Require readable input and report an inconclusive run when no frames are processed.
- **The update archive is seven commits behind the reviewed code in six files.** Of 15 files in `wp2_ui_update.tar.gz`, six match revision `9d73490` after newline normalization. They are `config/settings.json`, `core/config_loader.py`, `mission/mission_manager.py`, `mission/web_gcs.py`, `mission/web_gcs_ui.py` and `vision/fast_camera.py`. Overlaying it would revert those changes and leave mixed versions. Build a complete versioned bundle with hashes for source, dependencies, weights and maps.
- **Map contents and index disagree.** All 2,733 regular files in `map_tiles.tar` match the local map directory. Its index reports 2,535 tiles at zooms 14–18. The cache contains 196 more at zoom 19. Refresh the index and check actual local coverage.
- **The control interface assumes a trusted local network.** [The configured server](../config/settings.json#L193) listens on all interfaces and [the write handlers](../mission/web_gcs.py#L826) lack application-level operator authentication. The hotspot script has a shared default passphrase and prints it. Restrict access, require operator authorization for changes and remove the printed credential.
- **Documentation has drifted.** The README lists 89 tests and a 400 px, 5 fps preview. The reviewed configuration uses 640 px and 15 fps. The evaluation example references JSON and omits the required image directory. [Field capture](../tools/field_capture.py#L124) generates CSV and [the evaluator](../tools/detector_eval.py#L365) expects it. Calibration remains empty and the physical box and QR dimensions are marked for measurement.

## Recommended order of work

1. Add regression tests for the first five findings. Correct the final motion checks, coordinate alignment, command authority, telemetry age and state transitions together with their tests.
2. Align the readiness checks, make route feasibility explicit, verify QR votes against distinct images and handle evidence-write failures.
3. Repair the simulator runner and empty-input checks. Repeat the suite against a complete, versioned deployment bundle and retain the results.
4. Verify the camera geometry and collect independent field evidence. Record detector and QR results, timing on the intended hardware and the completed bench checklist before reassessing readiness.

This review adds documentation and analysis data only. Application code, configuration, models, logs and deployment archives remain unchanged.
