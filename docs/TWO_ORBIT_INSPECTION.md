# Two-orbit box inspection

Development report for branch `main`, based on `8c796484f3a869af22b6a47bb3a1300772274310`.

**Status** — Implemented and exercised offline with a recording MAVLink transport and ArduCopter SITL. No physical flight, Pixhawk, Pi camera, printed QR, GPIO success signal or live detector performance was verified. The checked-in boundary is empty. The application refuses normal startup until a real field is configured.

## Running the system

Use the existing Pi environment with the installed offline camera, NCNN model and MAVLink dependencies. Run one instance from the repository root. Leave the existing service stopped if using a foreground instance.

1. Run `python3 main.py --check-config`. This checks the schema and lists pending fields. A successful schema check can still report an unset boundary.
2. With the aircraft disarmed, run `python3 main.py --gcs-setup`. Open `http://10.42.0.1:8080` on the existing hotspot or use the Pi's actual address on port 8080. Save the surveyed geofence and verify the inset, QR rule, mount, search and QR heights. End this instance while disarmed before restarting. The inspection settings are in `config/settings.json`.
3. Run `python3 main.py --validate-ready`. Resolve any missing values. Verify the Pixhawk's actual home, return settings, independent failsafes and obstacle clearance for the route. The Pi reads the parameters listed below. It never writes flight parameters in the mission.
4. Run `python3 main.py`. The default serial link is `/dev/serial0` at 57600. The default mission requires RC arming and takeoff. The CLI rejects `--web-launch`. Do not select the separate `--qr-trial` profile for this workflow.
5. After the pilot establishes a stable GUIDED hover inside the inset, check telemetry and home status in the offline GCS. At `AWAIT_START`, use Start Mission or the existing GPIO17 hold. Monitor progress and be ready for RC takeover. A saved result and confirmed RTL are separate events. Check the heartbeat mode and landed status.
6. Inspect `results/result_NNNN.json`, the corresponding JPEG and the mission log under `logs/`. Keep the system under pilot supervision throughout return and landing.

## Architecture and implementation map

The existing `MissionManager.step()` owns the flight commands. `main.py` wires the telemetry service, watchdog, camera, NCNN detector process, search planner, movement guard, recorder, hardware indicators and offline GCS. No new runtime dependency was added.

| Existing path | Work performed |
| --- | --- |
| `main.py`, `core/config_loader.py`, `config/settings.json` | Enforce RC launch for inspection, load the horizontal mount and validate the inspection configuration. |
| `mission/mission_states.py`, `mission/mission_manager.py` | Extend the existing transition table, command dispatch, search interruption, observation collection, guarded movement, QR worker and asynchronous save. |
| `mission/inspection.py` (new) | Calculate safe segments, standoff, circular references, measured turns, center scatter, projected QR and ranked views. No flight I/O. |
| `navigation/coverage_map.py`, `navigation/search_planner.py` | Handle the horizon with a finite lower image band and limit zigzag spacing. |
| `flight/telemetry.py`, `flight/pixhawk_connection.py` | Request and source-filter HOME_POSITION, collect RTL parameter readbacks and expose the first valid armed home. |
| `flight/movement_controller.py`, `flight/failsafe.py` | Recheck the last heartbeat and home, inhibit further guidance permanently, monitor health through RTL. |
| `mission/result_logger.py`, `mission/status_indicator.py`, `mission/web_gcs_ui.py` | Save inspection metadata, distinguish stage signals and display measured travel, target, range, projected view, attempts, result and RTL status. |
| `mission/qr_trial.py` | Keep the earlier oblique-camera trial separate. It requires compatible physical configuration. |
| `tests/test_inspection.py` (new) | Test geometry, controller transitions, evidence and handoff with deterministic positions and recorded MAVLink packets. |
| `tests/__init__.py`, `tests/test_asgs.py`, `tests/test_autonomous_flow_e2e.py`, `tests/test_mission.py`, `tests/test_qr_trial.py`, `tests/test_stage10_integration.py`, `tests/test_web_gcs.py` | Explicitly select legacy geometry and launch behavior for pre-existing scenarios. All old assertions remain. |
| `tools/sitl_full_mission_test.py`, `tools/sim_only/run_local.py` | Exercise two physical passes in simulation, bounded QR attempts, RTL confirmation and touchdown. Allow isolated port ranges. |
| `README.md`, this report (new), `docs/two-orbit-sitl.json` (new) | Update operator guidance and retain simulation results. |

### State sequence and safety

```text
BOOT -> SELF_CHECK -> READY -> ARMED -> AWAIT_START -> SEARCHING
-> BOX_DETECTED -> TARGET_LOCK -> TARGET_APPROACH -> ORBIT_1 -> ORBIT_2
-> CENTER_REFINEMENT -> QR_VIEWPOINT_CALCULATION -> QR_SCANNING
-> RESULT_VALIDATION -> MISSION_COMPLETE -> RTL
```

The detector and geometry verifier retain three hits in five frames. The vision worker samples pose before inference and projects onto the box-top plane. The manager brakes on confirmation, logs the lock and waits for low speed. It uses the fixed local North/East estimate throughout approach and both laps. The search remains at 5.5 m and 2 m/s by default. A horizontal camera only sees a band of ground ahead. Some cells may be unobservable from inside the inset.

The existing movement guard applies body-frame velocity and yaw-rate commands, slew limits, altitude bounds and geofence lookahead. The default limits remain a 2 m inward margin, 1.5–10 m altitude, 3 m/s horizontal speed, 1.5 m/s vertical speed, 2 s GPS and battery grace periods, 3 s telemetry timeout, 5 s heartbeat timeout and 3.5 V per cell reserve. Inspection also checks fresh local/global position, attitude, GPS and EKF. The existing 300 s mission budget takes precedence over completion. Invalid geometry, unsafe motion, timeouts or unreliable localization stop normal progress. The watchdog and pilot override take priority.

### Approach and two measured orbits

The exclusion radius is half the box diagonal plus vehicle radius, positioning allowance and clearance margin. The nominal sum is 2.0 m. The first goal is on the ray from the lock toward the UAV, at least the configured standoff and far enough to see the box top at orbit height. The whole disk including deviation must fit within the inset. Every approach and QR leg is checked for fence and box clearance. A separate radial entry is used if the standoff differs from the orbit radius. Position, height, yaw and low velocity must agree before starting.

For center `(Nc, Ec)` and clockwise bearing `φ` from north, the reference is `(Nc + r cos φ, Ec + r sin φ)`. A tangent velocity `v(-sin φ, cos φ)` plus proportional radial correction drives the vehicle. The heading setpoint is `atan2(Ec − E, Nc − N)` less camera yaw offset. The velocity command includes yaw-rate feedforward and wrapped heading correction. Speed tapers near the second finish.

Measured bearing comes from the local position. Each new sample adds the signed difference wrapped into ±π. Reverse motion subtracts progress. Yaw alone contributes zero. The same accumulator crosses 360° and 720° with a 2° tolerance. Timeout, excessive radial or altitude deviation, implausible jumps and discontinuous samples abort the run. The second threshold is required before refinement.

Fresh, confirmed observations near the lock are grouped by pass and 15° sector to limit repeated votes from one direction. A coordinate median rejects distant estimates before averaging the inliers. RMS spatial scatter is saved with the sample count. This is a consistency metric. Systematic pose, terrain and lens errors can remain even with very low scatter.

### Camera geometry and evidence

The confirmed placement is centered on top. In this repository pitch is measured from nadir, so horizontal is **90°**. The active full FOV remains nominally 55° × 45° with half-angles 27.5° and 22.5°. No repository value identifies the reported 28°. Its proximity to half the horizontal FOV does not establish its meaning. The calibration matrix is empty. The planner can scale an existing matrix or derive focal lengths from the image dimensions divided by twice the tangent of the respective half-angle.

For camera C and QR Q, `Dh = hypot(Nq − Nc, Eq − Ec)`, `ΔH = Hc − Hq`, `θ = atan2(ΔH, Dh)` and slant range is `hypot(Dh, ΔH)`. Top incidence from the surface normal is `90° − θ`. A vertical face instead uses the configured outward normal and half box height. The existing inverse camera transform removes vehicle yaw, pitch, roll and the fixed mount rotations. Projection uses `u = fx X/Z + cx` and `v = fy Y/Z + cy`. Each corner must clear the image margin. The minimum projected perpendicular width accounts for foreshortening.

Planning assumes a level hover. The scan rechecks measured attitude and the projected region after stabilization. The default 2 m QR floor plus 0.18 m arrival allowance produces a candidate near 2.18 m height and 5.35 m horizontal range. For the nominal 27 cm print it projects to about 33.5 pixels along its narrow dimension at 2028 × 1520. This is a marginal view. The configurable 32 px acceptance floor does not guarantee decodability. No camera tilt or gimbal is commanded. A blocked view or insufficient resolution leads to recovery.

The existing FastCamera main Y crop, sharpness ranking, rectification, decoder libraries and `mission/qr_evidence.py` voter run off the flight loop. The still fallback uses a separate burst. The inspection requires five unique sensor IDs with increasing fresh capture times, two matching valid reads or more, no conflicting or invalid reads and a current scan epoch. Preview is excluded. A late conflict cancels an early majority. The controller can change distance, altitude and azimuth using projected size, incidence and edge clearance, with time for braking pitch to settle. It never restarts search on a QR miss.

The image associated with a matching read and the JSON are atomically replaced individually, image first. JSON includes timestamps, telemetry, lock, refined center, scatter, inliers, orbit travel, viewpoint, attempt and evidence identities. The save worker must finish before the buzzer and mission completion. An interrupted pair can leave an orphan JPEG. A failed write cannot authorize success.

### RTL and recovery

The companion requests [Pixhawk home](https://ardupilot.org/dev/docs/mavlink-get-set-home-and-origin.html) and compares a fresh source-checked reply to the first valid armed home and mission-start home. It checks the direct segment against the inset. The first armed home is the available reference for takeoff. If another controller had already changed home before the Pi received its first sample, software cannot independently reconstruct the original location.

[ArduCopter RTL](https://ardupilot.org/copter/docs/rtl-mode.html) can select a rally point and use its own climb and landing settings. The inspection requires zero rally points, home-relative altitude, a return height and minimum climb within limits, zero final altitude for landing, and compatible horizontal and waypoint climb/descent speed targets. The readback supports [older centimeter parameters](https://ardupilot.org/copter/docs/parameters-Copter-stable-V4.6.2.html) and [newer SI parameters](https://ardupilot.org/copter/docs/parameters.html). Missing or incompatible values block automatic RTL and invoke the existing failsafe. These checks cannot guarantee the actual trajectory or obstacle clearance.

The mission sends [MAV_CMD_DO_SET_MODE](https://ardupilot.org/dev/docs/mavlink-get-set-flightmode.html) once with custom mode enabled and Copter mode 6. Guidance is inhibited before transmission. The manager accepts pending GUIDED only within the confirmation window, then requires an RTL heartbeat. An unexpected mode, heartbeat loss or confirmation timeout latches emergency without sending competing velocity or landing commands. GPS, position, attitude and battery monitoring continue. Ground contact and disarm are required for the landed indication. An operator-requested RTL remains a separate emergency handoff. A bounded no-result outcome uses the existing guided return to Start and LAND, without a success indication.

## Configuration reference

| Settings under `inspection` | Defaults |
| --- | --- |
| `orbit_count`, `orbit_radius_m`, `orbit_speed_mps`, `orbit_altitude_m` | Exactly 2, 5.5 m, 1.15 m/s, 2.2 m |
| `orbit_tolerance_deg`, `orbit_deviation_m`, `orbit_timeout_s` | 2°, 0.75 m, 110 s total |
| `standoff_m`, `approach_speed_mps`, `arrival_m` | 5.5 m, 1.25 m/s, 0.18 m |
| `vehicle_radius_m`, `clearance_margin_m`, `position_allowance_m` | 0.45 m, 0.5 m, 0.8 m |
| `max_center_scatter_m`, `max_ekf_variance` | 0.45 m, 0.8 on reported EKF horizontal position variance |
| `qr_surface`, `face_bearing_deg` | top, 0° clockwise from north. Vertical requires a print that fits the face. |
| `edge_margin_ratio`, `min_projected_px`, `max_incidence_deg` | 0.025 per edge, 32 px, 73° |
| `qr_altitude_step_m`, `qr_range_step_m`, `qr_azimuth_step_deg` | 0.2 m, 0.25 m, 12° |
| `max_adjustments`, `rtl_timeout_s` | 2 adjustments, 5 s for mode confirmation |

Existing `mission` settings control the 30 s approach and per-view timeout, 0.5 s settle, 2 m QR floor and three attempts. Existing `vision` settings control the box dimensions, QR size, five-frame vote, mount pitch and yaw. The supplied dimensions and new footprint, uncertainty and motion values are engineering defaults pending verification. No obstacle sensor, wind compensation model, terrain mapping or moving-target tracking was added.

## Verification

Run from the repository root with the existing Python environment. For the localhost simulator on Windows use a fresh output directory and the existing local binaries. Set a different `--base-port` for concurrent runs.

```powershell
python -B -m pytest tests -q -p no:cacheprovider --tb=short
python -B -m tools.sim_only.run_local results/sitl-local/ArduCopter.exe results/sitl-local/copter.parm --out results/inspection-repeat --base-port 14810
python -B main.py --check-config
python -B main.py --validate-ready
```

SITL uses scripted world observations and QR payloads with simulated launch and compatible return parameters in the localhost harness only. The decoder test separately uses a synthetic, foreshortened QR in a 2028 × 1520 luminance plane. It verifies crop selection and real software decoding under those synthetic conditions. It does not establish the detection or read range of the physical system.

### Results on Windows with Python 3.12.10

The full suite passed 248 tests and 19 subtests, including 25 inspection tests. The separate safety audit passed four tests and six subtests. The configuration schema check passed. The readiness check returned exit 2 for the unset geofence. The web launch flag was rejected as expected. The [combined simulator report](two-orbit-sitl.json) includes the executable and defaults hashes, transitions, readbacks and timings.

| Final isolated SITL scenario | Result |
| --- | --- |
| Successful read | Passed. 718.19 degrees, one burst, saved 42, RTL confirmed, landed and disarmed. |
| Invalid code then valid read | Passed. 718.72 degrees, two bursts on the same target, RTL confirmed, landed and disarmed. |
| Unreadable QR | Passed. 718.65 degrees, three bursts, no saved success, guided recovery and landing. |
| Pilot override | Passed. LOITER latched emergency. Returning to GUIDED did not restore guidance. |
| GPS loss | Passed. Watchdog triggered failsafe. |
| Low battery | Passed. Simulated 9 V triggered the reserve failsafe. |
| Fence edge | Passed. A synthetic position near the inset triggered the movement guard. |

The three complete paths recorded no control step over 100 ms. These are host compute times, excluding scheduling jitter and physical camera load. Earlier runs exposed alignment retries consumed during braking and an unexpected STABILIZE heartbeat when two simulator runs overlapped on one port. The updated controller allows settling before counting a framing failure. Final runs used distinct port ranges. The simulated aircraft starts in a scripted hover and receives a confirmed observation early in search. SITL does not test full-field visual coverage or prove the real camera can resolve the QR.

The actual flight controller, original home, RTL readbacks, QR print and field remain unverified. In particular, an incompatible or unavailable RTL readback can result in failsafe landing at the current position after a saved read. Review the return settings and projected resolution before relying on autonomous completion.
