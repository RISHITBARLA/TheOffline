# Competition-Day Field Standard Operating Procedure (SOP)

> [!CAUTION]
> Never test autonomous flight indoors. Never touch propellers while the battery is plugged in.
> Ensure `tools/live_preview.py` is **NOT** running before disabling Wi-Fi or approaching the flight line.

---

## 1. Ground Station & Config Verification (Pi Connected on Bench / Tent)

- [ ] **Boundary config loaded & verified on screen:**
  - Open `config/boundary.json`, verify `shape` (`"polygon"` or `"circle"`), every `[lat, lon]` vertex (clockwise/CCW) or `center_lat`/`center_lon`/`radius_m`, and compare corners directly against the competition map/GPS pins.
- [ ] **QR rule loaded & tested:**
  - Open `config/qr_rule.json`, verify `regex`, `capture_group`, and `case_sensitive` match the competition briefing sample.
  - Test against a printed A3 competition-style QR sheet using `python -m tools.qr_test --image <sample.jpg>` (never guess "last two digits").
- [ ] **Altitude & speed limits confirmed in `config/settings.json`:**
  - Verify `safety.min_altitude_m`, `safety.max_altitude_m`, `safety.max_horizontal_speed_mps`, `safety.max_vertical_speed_mps`.
  - Verify `navigation.boundary_margin_m`, `navigation.search_altitude_m`, `navigation.search_speed_mps`, `navigation.max_search_time_s`, and `mission.qr_scan_altitude_m`.
  - Confirm both `mission.max_uav_phase_time_s` and `navigation.max_search_time_s` are 300, and `mission.return_home_before_land` is true. The [Pi timer](QR_TRIAL.md#five-minute-mission-clock) begins on accepted Start Mission. Confirm the Start position is clear for landing. At 05:00 guided return begins if the task is still active.
- [ ] **Strict READY validation passes on Pi:**
  ```bash
  cd ~/autonomous_drone
  source .venv/bin/activate
  python -m unittest discover -s tests -v
  python main.py --validate-ready
  ```
  *(Must print `Competition configuration VALIDATED: ready for SELF_CHECK -> READY.` with exit code `0`.)*

---

## 2. Battery & Pixhawk Failsafe Verification

- [ ] **3S 5200 mAh LiPo check:**
  - Pack fully charged (`~12.60 V`, all 3 cells balanced within `<= 0.03 V`); battery strap tight and CG balanced.
  - Confirm `config/settings.json -> safety.battery_cells = 3`, `battery_capacity_mah = 5200`, `min_battery_voltage_v` derives cleanly to `10.50 V`.
- [ ] **Pixhawk (`ArduCopter 4.7.2`) failsafes verified:**
  - Run `python -m tools.read_pixhawk_params` (or check Mission Planner) -> confirm `FS_THR_ENABLE > 0`, `FS_GCS_ENABLE > 0`, `BATT_FS_LOW_ACT > 0`, `BATT_FS_CRT_ACT > 0`, `FS_EKF_ACTION = 1`, `SYSID_MYGCS = 255`.

---

## 3. Propellers, Frame & Downward IMX477 Camera

- [ ] **Camera focus & exposure:**
  - Confirm lens focus lock screw is tight and lens glass is clean/dust-free.
  - If lighting changed significantly, check outdoor exposure & A3 detection first with `python -m tools.field_capture --no-pixhawk --alt 4.0 --duration 10` and `tools.detector_eval`.
  - Confirm `config/camera_calib.json` is populated (`tools/calibrate_camera.py`) if calibrated.
- [ ] **Propellers installed LAST (only on flight line):**
  - Check hub nuts secure, CW/CCW blade rotation direction matches S500 motor directions, zero nicks or cracks, camera mount clear of props and wires.

---

## 4. Offline Radio Lock (Wi-Fi & Bluetooth OFF)

- [ ] Stop any bench preview server (`live_preview.py`).
- [ ] Run offline lock script on the Pi (or via Pi console/monitor before closing SSH):
  ```bash
  cd ~/autonomous_drone
  bash scripts/offline_mode.sh
  ```
- [ ] Verify `rfkill list` prints **`ALL RADIOS BLOCKED (100% OFFLINE READY)`** (`Soft blocked: yes` on both `wifi` and `bluetooth`).

---

## 5. Pilot Briefing & Launch Sequence

- [ ] **Brief the RC Safety Pilot before arming:**
  1. Use the default RC launch for this procedure. Keep the optional `--web-launch` test controls disabled.
  2. Pilot switches TX flight mode switch positions: confirm `STABILIZE`/`LOITER`, `GUIDED`, and `RTL`/`LAND` visually or via status check.
  3. **Start companion software (`python main.py` or `systemctl start drone-mission.service`)** while drone sits level & disarmed on the pad.
  4. Wait for status LED **`READY` slow blink** (`0.8s` ON / `0.8s` OFF). If LED/buzzer enters rapid `FAILSAFE` beep, **DO NOT ARM** — fix config/GPS/EKF first!
  5. Pilot switches TX to `GUIDED`, **arms with TX**, and **manually climbs to safe altitude** (`>= safety.min_altitude_m`). Status LED switches `ARMED` -> `AWAIT_START` (chirp prompt).
  6. Operator/ground team holds **GPIO17 start button for 1.0 second** -> LED shifts to **`SEARCHING` fast blink**.
  7. Pilot keeps hands on TX sticks throughout autonomous search:
     - **Immediate Abort / Override:** Flip TX flight mode switch out of `GUIDED` (`LOITER` / `STABILIZE` / `RTL`) -> Pi immediately halts velocity and permanently latches `EMERGENCY`.
  8. Upon QR decode + validation -> buzzer plays **3 beeps**, saves atomic JSON + evidence JPEG to `results/`, and enters `RETURN_OR_LAND` (`LAND` / `RTL` until disarmed).
- [ ] Retrieve SD card logs (`logs/runs/`, `results/`) afterward (`tools/review_run.py`)!
