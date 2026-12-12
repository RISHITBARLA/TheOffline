# Autonomous Search-and-Detect Drone (Offline)

Companion computer software for a Raspberry Pi 4 (`drone`) wired to a Pixhawk 2.4.8 (`TELEM2` -> `/dev/serial0`) on an S500 quadcopter running ArduCopter. Everything runs **100% offline** (no internet, no cloud APIs, no runtime downloads).

## Non-Negotiable Safety Rules

1. **No motor/ESC/PWM control from the Pi** — Pixhawk handles all flight stabilization.
2. **Never arm or take off from software** — Pilot arms and takes off with the RC transmitter. A unit test (`tests/test_safety_no_arming.py`) enforces that no arming/takeoff command exists anywhere in the codebase.
3. **GUIDED mode guard** — Movement commands (added in Stage 7) are only sent while Pixhawk reports `GUIDED`. Any mode switch triggers immediate stop (`EMERGENCY` state).
4. **Guided velocity-only control** — Uses `SET_POSITION_TARGET_LOCAL_NED` (velocity-only mask, body-offset frame) at 5–10 Hz with speed clamping and boundary checks.
5. **Non-blocking vision** — Vision runs in its own thread/process, passing results via queue.
6. **Never disarm mid-air** — Stopping means zero-velocity hold or `LAND`.
7. **Props-off and SITL first** — Nothing is flight-ready until tested props-off and in ArduPilot SITL.

---

## Project Layout (Current: Stages 1–9)

| File / Folder | Plain-Language Purpose |
|---|---|
| `main.py` | Safe startup skeleton that checks config and initializes logging (never arms or flies). |
| `config/settings.json` | Central config file for UART baud rate, telemetry rates, control loop, camera, vision, navigation, and safety limits (`TODO` marks unknowns). |
| `config/boundary.json` | Search area boundary in GPS coordinates (`polygon` or `circle`) — `TODO` until competition rules are known. |
| `config/qr_rule.json` | Regex rule to extract the required 2-digit number from a QR string — `TODO` until format is known. |
| `config/camera_calib.json` | Camera calibration matrix (`TODO`, populated in later calibration tool). |
| `core/config_loader.py` | Reads and validates JSON config files and converts relative paths safely for Linux/Pi. |
| `core/logging_setup.py` | Offline logger using monotonic uptime (`time.monotonic()`), Pixhawk boot/GPS time, and sequential run log files (safe without a Pi battery clock). |
| `flight/pixhawk_connection.py` | MAVLink link manager: opens `/dev/serial0`, waits for Pixhawk `HEARTBEAT`, sends 1 Hz GCS `HEARTBEAT`, requests telemetry rates, and sends velocity/LAND packets. |
| `flight/telemetry.py` | Background threads that read MAVLink messages and decode GPS, position, attitude, flight mode, armed status, battery, and EKF health safely. |
| `flight/movement_controller.py` | Stage 7 Guided-mode velocity controller (`SET_POSITION_TARGET_LOCAL_NED`, `BODY_OFFSET_NED`), speed/altitude clamping, boundary lookahead check, rate limiting, hold, yaw, and permanent EMERGENCY latch if mode leaves `GUIDED`. |
| `flight/failsafe.py` | Stage 9 Pi-side debounced watchdogs for heartbeat loss, mode override, GPS/EKF quality degradation, telemetry staleness, and low battery reserve. |
| `navigation/geo.py` | WGS84 GPS-to-local North/East metre conversions, distances, and bearings matching `LOCAL_POSITION_NED`. |
| `navigation/boundary_manager.py` | Loads polygon or circle GPS boundaries, enforces inward safety margins, and validates safe points/segments/velocity lookahead. |
| `navigation/coverage_map.py` | Tracks camera ground-footprint grid coverage inside the safe boundary and returns unvisited cells for revisit passes. |
| `navigation/search_planner.py` | Generates onboard lawn-mower search strips, schedules revisit waypoints, and enforces battery/time budgets and completion criteria. |
| `vision/camera.py` | Downward IMX477 `Picamera2` wrapper: fast `640x480` detection stream (with optional background queue), on-demand `4056x3040` full-res still capture, and manual exposure support. |
| `vision/qr_scanner.py` | Multi-variant QR decoder (`pyzbar` first, OpenCV fallback; `gray`, `CLAHE`, `upscale`, `Otsu`), burst voting across frames, and pixels-per-module altitude helper. |
| `vision/box_detection.py` | Stage 5 classical OpenCV box + white A3 paper detector (with clean `BoxDetector` interface for future YOLO/NCNN), 3-of-5 frame tracker, and pixel-to-ground offset estimator. |
| `mission/qr_payload_parser.py` | Config-driven two-digit extractor using `config/qr_rule.json` (raises `NotImplementedError` until filled in). |
| `mission/mission_states.py` | Defines the 14 mission states, allowed transitions, and queue event objects. |
| `mission/start_button.py` | Reads GPIO17 (`gpiozero.Button`, hold 1 s) and pushes a start event to a queue for the state machine to evaluate. |
| `mission/result_logger.py` | Crash-safe atomic writer (`flush` + `os.fsync` + `os.replace`) saving raw QR payload, 2 digits, timestamp, GPS/local position, and evidence JPEG to `results/`. |
| `mission/mission_manager.py` | Non-blocking 10 Hz mission state machine coordinating telemetry, vision thread queue, start button, alignment, async QR burst scanning, and emergency/failsafe stops. |
| `tools/link_check.py` | Stage 2 standalone diagnostic script to test the Pi <-> Pixhawk link and print live telemetry + message rates. |
| `tools/camera_test.py` | Stage 3 diagnostic script to stream `640x480`, measure FPS, test manual exposure, save sample frames, and capture a `4056x3040` full-resolution still. |
| `tools/qr_test.py` | Stage 4 diagnostic script to compute expected QR pixels-per-module by altitude and test live or image-file QR burst decoding. |
| `tools/benchmark.py` | Stage 5 FPS and latency benchmark script for box detection (synthetic CPU or live camera + QR ROI) on the Pi. |
| `tools/live_preview.py` | Bench-only LAN MJPEG stream (`http://<pi-ip>:8080`) showing live 640x480 camera video with real-time box/A3 & QR overlays. |
| `tools/sitl_movement_test.py` | Stage 7 ArduPilot SITL movement test script (pilot arms/takes off in MAVProxy; script verifies clamping, hold, yaw, and boundary stop). |
| `tools/sitl_failsafe_scenarios.py` | Stage 9 ArduPilot SITL test runner for all 7 failure modes (`boundary_reached`, `low_battery`, `gps_failure`, `pi_crash`, `mavlink_loss`, `rc_loss`, `pilot_override`). |
| `tests/` | Automated unit and safety tests (including the no-arming enforcement test). |
| `logs/`, `results/` | Runtime log files and saved mission results. |
| `models/box_detector/`, `systemd/` | Package structure prepared for future NCNN model and Stage 10 systemd service. |

---

## Raspberry Pi 4 Setup (Run Once on the Pi)

1. Install required system packages (camera, OpenCV, ZBar QR library, GPIO):

```bash
sudo apt update
sudo apt install -y python3-venv python3-picamera2 python3-opencv libzbar0 python3-gpiozero
```

2. Ensure UART is enabled and Linux login console on `/dev/serial0` is disabled:
   - Run `sudo raspi-config` -> **Interface Options** -> **Serial Port**:
     - *"Would you like a login shell to be accessible over serial?"* -> **No**
     - *"Would you like the serial port hardware to be enabled?"* -> **Yes**
   - Reboot if prompted (`sudo reboot`), and confirm `/dev/serial0` exists (`ls -l /dev/serial0`) and your user is in the `dialout` group (`groups`, or `sudo usermod -aG dialout $USER`).

3. Create the Python virtual environment with `--system-site-packages` (so `picamera2` and `cv2` from `apt` remain visible):

```bash
cd ~/autonomous_drone
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Copying Files From Windows Laptop to Pi

From PowerShell on Windows (inside `c:\Users\brish\OneDrive\Desktop\TheOffline`):

```powershell
scp -r main.py requirements.txt README.md config core flight navigation vision mission models tools tests systemd pi@drone.local:~/autonomous_drone/
```

*(Replace `pi` with your Raspberry Pi username if different; if `drone.local` does not resolve, use the Pi's IP address instead.)*

---

## Running Stage 1 & Stage 2 Tests on the Pi

```bash
cd ~/autonomous_drone
source .venv/bin/activate

# 1. Run unit & safety tests (no Pixhawk needed)
python3 -m unittest discover -s tests -v

# 2. Validate Stage 1 config and offline logger
python3 main.py --check-config

# 3. Run Stage 2 read-only Pixhawk link check (uses config/settings.json baud)
python3 -m tools.link_check --duration 10

# Optional: override baud rate if SERIAL2_BAUD on Pixhawk is raised:
python3 -m tools.link_check --baud 115200 --duration 10
```

---

## ArduPilot SITL Setup & Stage 7 Verification (Ubuntu / WSL2 / Pi)

1. Install ArduPilot SITL once (in Ubuntu/WSL2 or Linux):

```bash
git clone --recurse-submodules https://github.com/ArduPilot/ardupilot.git
cd ardupilot
Tools/environment_install/install-prereqs-ubuntu.sh -y
. ~/.profile
```

2. Launch ArduCopter SITL forwarding MAVLink to UDP `127.0.0.1:14550`:

```bash
cd ~/ardupilot/ArduCopter
sim_vehicle.py -v ArduCopter --console --map --out=udp:127.0.0.1:14550
```

3. In the MAVProxy terminal (simulating pilot RC control):

```text
mode guided
arm throttle
takeoff 5
```

4. In a second terminal inside `autonomous_drone`:

```bash
python3 -m tools.sitl_movement_test --port udp:127.0.0.1:14550
```
