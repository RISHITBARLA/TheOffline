# Circular search and QR approach trial

> **Historical 45-degree evaluation.** The provisional mount is now 28 degrees below horizontal, equivalent to 62 degrees forward from nadir. Earlier ranges, scan schedules and coverage figures below describe the old assumptions. See the [updated analysis](camera/README.md).

**16 December 2026 · Software tests only.** The trial profile is opt-in. Keep it in simulation and bench testing until the camera geometry, height reference and flight controller behavior have been verified. The saved boundary is unset and both calibration arrays are empty. No aircraft parameters, coordinates, saved flight settings or detector thresholds were changed.

## Recommendation

Use one slow turn in place to search nearby, followed by parallel strips inside the circle. Stop searching as soon as the same box is confirmed on multiple images. Turn in place to face the box, close the horizontal gap and combine forward movement with descent between stationary QR bursts. This gives the decoder stationary images, with a decision at each height about whether to continue. A continuous descent without pauses was not implemented or compared in flight.

The [profile and guidance](../mission/qr_trial.py) apply when selecting `--qr-trial`. The [mission manager](../mission/mission_manager.py) uses the existing flight controller connection. Selecting this flag alone can run the real application. The commands below only validate configuration, run software tests or simulate visibility.

```powershell
python -B main.py --qr-trial --validate-ready
python -B -m unittest tests.test_qr_trial -v
python -B -m tools.qr_trial_benchmark --radius 20 30 --fps 4
python -B -m tools.qr_trial_benchmark --radius 20 --fps 4 --yaw-limit-deg-s 30
```

The first command currently exits with code 2. Use the existing [Web GCS setup](../README.md) separately while disarmed to save the actual center latitude, longitude and radius in metres. Review the plotted center, margin and start position against surveyed landmarks. The trial locks editing for the session. Normal grid and polygon options remain available outside the trial. Verify the controller's [onboard fence](https://ardupilot.org/copter/docs/common-geofencing-landing-page.html) independently. The Pi's circle is a local search boundary. The onboard cylindrical fence is centered on Home, which can differ from a user-selected center.

## What the pilot observed

The Web GCS showed a confirmed box at **35–50 m horizontal distance**, with the aircraft around **6 m high** and the camera mounted approximately **45° forward from straight down**. QR reads occurred at **3–4 m height**. These observations have different distance references. The workspace has no synchronized recording of that flight.

At level attitude over flat ground, the far centerline ground intersection is `height × tan(mount angle + vertical FOV / 2)`. The configured 45° mount and 45° vertical field of view predict 14.5 m at 6 m height and 16.9 m at 7 m. A ray from 6 m to ground 35–50 m away would be 80.3–83.2° from vertical. That is 12.8–15.7° beyond the nominal upper center ray. The configured box dimensions and [verifier](../vision/box_verifier.py) also imply a nominal 8-pixel cutoff near 22.4 m slant range for a 640 × 480 image. Neither calculation establishes the actual maximum range.

Check the exact deployed revision, camera stream crop, lens calibration, measured mount angle, box dimensions, aircraft pitch and roll, GPS and local position freshness, and the frame that produced the confirmation. A confirmed overlay alone cannot establish a measured position. Keep the verifier thresholds until those checks explain the discrepancy.

## Five-minute mission clock

**05:00 is the deadline to begin returning.** The Raspberry Pi records the current position and starts a monotonic timer when it accepts Start Mission from the Web GCS or the physical button. The climb, 7 m hover before Start and optional preparation timer are outside that window. At [the local Web GCS](http://localhost:8080/) on the Pi, the countdown follows the mission process. Practice and Prep control local clocks only. A browser refresh, a disconnected browser or an operator Hold cannot pause or reset the mission deadline. The Pi mission process must remain running.

With [the checked-in settings](../config/settings.json), the limit is 300 seconds for both search and the overall autonomous task. The planner does not subtract travel time. The first control tick at or after 300 seconds ends search, alignment, scanning or validation, including a held task. It commands a stop and enters guided return. A late QR result cannot resume the approach. A validated result starts return earlier and the Pi saves evidence in the background. The Web GCS shows the save status separately.

The destination is the recorded **Start Mission position**. It can differ from the arming location used by [Pixhawk RTL](https://ardupilot.org/copter/docs/rtl-mode.html). The normal return requests LAND within the configured 1.5 m acceptance radius. Arrival and landing can occur after 05:00. Earlier search completion, a shorter configured search budget, an unsuccessful final scan or lost tracking can also end the task. Pilot overrides and failsafes retain priority. A countdown alone cannot guarantee a return after a fault.

## Sequence and stop conditions

| Stage | Trial behavior |
| --- | --- |
| Handoff | The pilot and flight controller handle arming and the existing climb. Require armed GUIDED flight, fresh pose and detection frames, and a position inside the safe circle. Wait at 7 ± 0.30 m, horizontal speed ≤ 0.20 m/s and vertical speed ≤ 0.15 m/s for 1 second. Require a new explicit Start. |
| Search | Sweep up to 360° using measured yaw, capped at 8°/s or the lower configured limit. Then follow the existing back-and-forth route, turning toward waypoints. Hold on stale detection output. Coverage estimates the forward-tilted view only when a fresh image has been processed. |
| Confirmation | Use the existing physical-size and geographic consistency checks plus 3 hits in 5 images. Require a current observation inside the margin. Brake and settle. Subsequent estimates must stay within 1 m of the original lock. |
| Alignment | Turn left or right using the shortest bearing error. Require error within 4° for at least 0.4 seconds of fresh camera observations before translating or descending. Recheck throughout the approach. |
| Approach | If too far out, close horizontally first. Track the box top at a nominal horizontal distance of `(relative height − box height) × tan(mount angle)`. Couple forward velocity to descent and correct range error. The proposed descent cap is 0.35 m/s. [Guided velocity and yaw-rate commands](https://ardupilot.org/dev/docs/copter-commands-in-guided-mode.html) leave attitude stabilization to the autopilot. |
| Scan | Pause at **7 → 5 → 4 → 3.5 → 3 m**. Check stationary motion and fresh observations before scanning. Respect a higher configured minimum. At 4 m, a level 45° camera centers a 0.25 m box top about 3.75 m ahead. Flying directly overhead would move the QR out of that view. |
| Result | Require at least two agreeing votes from distinct captures in the box region, validate the configured payload and save evidence. Preview reads never count toward mission votes in any profile. The current rule accepts exactly two digits. End the approach on success, invalid consensus, capture failure or an unreadable last scan. There is no lower retry or alternate orbit. |
| Interruptions | Hold on loss of a current matching observation, then use the existing return path after the 3 s loss timeout. Each approach leg and scan has a 30 s timeout within the 300 s total. A stale heartbeat or pilot mode change during active flight latches an emergency stop on companion motion and landing commands. Other watchdog events can request a hold and LAND. |

The current return policy guides to the **Start position** at search height and requests LAND there. It can request LAND in place if already within the acceptance radius. Confirm that the handoff point is an appropriate landing site. The nominal 3 m approach floor applies to velocity guidance and does not constrain the autopilot's landing procedure. The controller uses [altitude relative to Home](https://ardupilot.org/copter/docs/common-understanding-altitude.html). A sloped field or a landing site at a different elevation changes actual clearance. No terrain following or obstacle avoidance was added.

## Search comparison

The [offline benchmark](../tools/qr_trial_benchmark.py) uses synthetic circles, a center start facing north, 2 m boundary margin, 1 m grid, 7 m level flight, assumed 4 processed images/s, 85% usable field of view and the configured 90-pixel tracking radius. Each possible box center must appear in at least 3 of 5 images within that radius of its latest projected center. The table gives the time for half of all eligible centers to meet this test and the percentage that did so before planner completion or the 300 s limit.

| Synthetic radius | Search method | Time to half | Eligible centers seen repeatedly |
| --- | --- | ---: | ---: |
| 20 m | Strips, fixed heading | 67.50 s | 920 / 1,020 (90.2%) |
| 20 m | Strips, turn toward route | 45.00 s | 836 / 1,020 (82.0%) |
| 20 m | Sweep, then turn toward route | **27.25 s** | **938 / 1,020 (92.0%)** |
| 30 m | Strips, fixed heading | 156.50 s | 2,090 / 2,472 (84.5%) |
| 30 m | Strips, turn toward route | 123.50 s | **2,233 / 2,472 (90.3%)** |
| 30 m | Sweep, then turn toward route | **107.00 s** | 2,201 / 2,472 (89.0%) |

At a 20 m radius, raising the yaw limit to 30°/s reduced the sweep result to 61.5%. At the selected 8°/s, reducing processed images from 4 to 3 per second reduced the result from 92.0% to 71.3%. The 30 m case leaves many positions unseen. Size the trial using the measured inference rate and actual field, allowing time for approach and return.

These figures describe viewing opportunities. The benchmark assumes ideal position and yaw response, nominal lens geometry and flat terrain. It omits wind, blur, detector misses, false alarms, image processing delays, tentative-hit slowing, obstacles and turnaround dynamics. The Web GCS coverage map counts a geometric observation after one processed image. It can finish a plan before the repeated-view criterion is met everywhere. Neither percentage is a measured detection probability.

## Verification and next work

1. **Bench calibration and replay.** Measure the box, QR and camera mount, calibrate the actual detection stream using [the calibration tool](../tools/calibrate_camera.py) and verify the crop correspondence with the high-resolution image. Record synchronized images, pilot distance markers, aircraft attitude, relative altitude and independent height above ground. Replay left, right, center, partial and distractor cases. Record time to first confirmed box, false confirmations, image age and time to two matching QR votes.
2. **Simulator and bench.** Run the profile with [ArduPilot SITL](https://ardupilot.org/dev/docs/sitl-simulator-software-in-the-loop.html) and a camera replay before flight. Exercise yaw direction, actual braking, heading loss, a stale image, mode takeover, link loss, an edge-of-circle box, failure to decode, return and landing. Validate independently configured onboard failsafes and the [bench checklist](BENCH_TEST_CHECKLIST.md). Measure return timing with the Web GCS closed, the QR worker busy and the SD card under load.
3. **Supervised trials.** After those checks, isolate search, turn-only alignment and stationary QR capture in separate supervised tests before combining them. Compare time to valid read, minimum clearance, overshoot, boundary margin and aborted runs. Use these results to decide whether continuous scanning between pauses is worthwhile.

The Windows suite passed 158 tests with local assets, including [23 trial tests](../tests/test_qr_trial.py). Tests cover the 300 s deadline across mission stages, early return during a slow save, pilot takeover, and landing at a Start position distinct from the arming point. One test feeds recorded velocity commands back into ideal kinematics from a left-edge sighting through all five heights. Another injects two matching QR votes at 4 m. No live aircraft, Pi camera or running ArduPilot simulator was used. The [earlier project review](PROJECT_REVIEW.md) describes the original revision and remaining concerns.
