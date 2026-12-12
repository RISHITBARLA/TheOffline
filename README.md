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

## Project Layout (Current: Stages 1–4)

| File / Folder | Plain-Language Purpose |
|---|---|
| `main.py` | Safe startup skeleton that checks config and initializes logging (never arms or flies). |
| `config/settings.json` | Central config file for UART baud rate, telemetry rates, camera, vision, and safety limits (`TODO` marks unknowns). |
| `config/boundary.json` | Search area boundary in GPS coordinates (`polygon` or `circle`) — `TODO` until competition rules are known. |
| `config/qr_rule.json` | Regex rule to extract the required 2-digit number from a QR string — `TODO` until format is known. |
| `config/camera_calib.json` | Camera calibration matrix (`TODO`, populated in later calibration tool). |
| `core/config_loader.py` | Reads and validates JSON config files and converts relative paths safely for Linux/Pi. |
| `core/logging_setup.py` | Offline logger using monotonic uptime (`time.monotonic()`), Pixhawk boot/GPS time, and sequential run log files (safe without a Pi battery clock). |
| `flight/pixhawk_connection.py` | Read-only MAVLink link manager: opens `/dev/serial0`, waits for Pixhawk `HEARTBEAT`, sends 1 Hz GCS `HEARTBEAT`, and requests telemetry message rates. |
| `flight/telemetry.py` | Background threads that read MAVLink messages and decode GPS, position, attitude, flight mode, armed status, battery, and EKF health safely. |
| `vision/camera.py` | Downward IMX477 `Picamera2` wrapper: fast `640x480` detection stream (with optional background queue), on-demand `4056x3040` full-res still capture, and manual exposure support. |
| `vision/qr_scanner.py` | Multi-variant QR decoder (`pyzbar` first, OpenCV fallback; `gray`, `CLAHE`, `upscale`, `Otsu`), burst voting across frames, and pixels-per-module altitude helper. |
| `mission/qr_payload_parser.py` | Config-driven two-digit extractor using `config/qr_rule.json` (raises `NotImplementedError` until filled in). |
| `tools/link_check.py` | Stage 2 standalone diagnostic script to test the Pi <-> Pixhawk link and print live telemetry + message rates. |
| `tools/camera_test.py` | Stage 3 diagnostic script to stream `640x480`, measure FPS, test manual exposure, save sample frames, and capture a `4056x3040` full-resolution still. |
| `tools/qr_test.py` | Stage 4 diagnostic script to compute expected QR pixels-per-module by altitude and test live or image-file QR burst decoding. |
| `tests/` | Automated unit and safety tests (including the no-arming enforcement test). |
| `logs/`, `results/` | Runtime log files and saved mission results. |
| `navigation/`, `models/box_detector/`, `systemd/` | Package structure prepared for Stages 5–10. |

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

# 3. Run Stage 2 read-only Pixhawk link check (default /dev/serial0 @ 921600)
python3 -m tools.link_check --duration 10

# Optional: if your Pixhawk TELEM2 is configured to 115200 baud:
python3 -m tools.link_check --baud 115200 --duration 10
```
