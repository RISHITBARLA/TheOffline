# Real-Pixhawk Bench Failsafe Test Checklist (**PROPS OFF**)

> [!CAUTION]
> **REMOVE ALL FOUR PROPELLERS BEFORE CONNECTING THE BATTERY.**
> Put the propellers in another room or locked box before powering the aircraft on the bench.
> All bench scripts in this stage (`tools/read_pixhawk_params.py` and `tools/bench_failsafe_check.py`) are **strictly read-only** — they never arm, never spin motors, never change parameters, and never send movement commands.

**Board Under Test:** Pixhawk 2.4.8 (ArduCopter `4.7.2`) + Raspberry Pi 4 (`drone`) on `TELEM2` (`/dev/serial0` @ `57600` baud)  
**Battery Config:** `3S 5200 mAh LiPo` (Derived reserve in `config/settings.json`: `10.50 V` @ `3.50 V/cell`; Full: `12.60 V`)  
**Date / Operator:** `______________________`

---

## Step 1 — Read & Record Pixhawk Failsafe Parameters (Read-Only)

Run on the Raspberry Pi:
```bash
cd ~/autonomous_drone
source .venv/bin/activate
python -m tools.read_pixhawk_params
```
This reads all 16 parameters via `PARAM_REQUEST_READ` and writes `logs/pixhawk_failsafe_params.md` + `.json` **without changing anything**. Copy the values into the table below:

| Parameter | Recorded Value | What It Controls on ArduCopter 4.7.2 | Recommended / Safe Bench Check | Pass / Fail |
|---|---:|---|---|---|
| `FS_THR_ENABLE` | `________` | RC throttle/receiver loss failsafe | Non-zero (e.g. `1`=RTL, `3`=Land, `4`=SmartRTL/RTL) | `[ ]` |
| `FS_GCS_ENABLE` | `________` | Companion/GCS heartbeat loss failsafe | Non-zero (e.g. `1`=RTL or `5`=Land) | `[ ]` |
| `FS_GCS_TIMEOUT` | `________` | Seconds of missed GCS heartbeat before `FS_GCS` fires | Typically `3`–`5` s | `[ ]` |
| `FS_EKF_ACTION` | `________` | Action if EKF/GPS+compass estimates diverge | `1`=Land (or `2`=AltHold, `3`=Land in Stabilize) | `[ ]` |
| `BATT_FS_LOW_ACT` | `________` | Low-battery failsafe action | `1`=Land or `2`=RTL (matches 3S cutoff) | `[ ]` |
| `BATT_FS_CRT_ACT` | `________` | Critical-battery failsafe action | `1`=Land (must not be `0`) | `[ ]` |
| `FENCE_ENABLE` | `________` | Onboard Pixhawk geofence backup | `1` (Enabled) | `[ ]` |
| `FENCE_TYPE` | `________` | Active fence geometry bitmask (Alt / Circle / Poly) | `3` (MaxAlt `1` + Circle `2`) | `[ ]` |
| `FENCE_RADIUS` | `________` | Onboard circular geofence radius (m) | `>= 50 m` (outside Pi fence so Pi stops first) | `[ ]` |
| `FENCE_ALT_MAX` | `________` | Onboard max altitude fence (m) | `15 m` (`5 m` above Pi `safety.max_altitude_m = 10 m`) | `[ ]` |
| `FENCE_ACTION` | `________` | Onboard fence breach action (`1`=RTL/Land, `4`=Brake then Land) | `4` (Brake, then Land — leaves `GUIDED` so Pi stops cleanly) | `[ ]` |
| `FENCE_MARGIN` | `________` | Onboard fence margin (m) | Default (must be `< FENCE_RADIUS`) | `[ ]` |
| `FENCE_OPTIONS` | `________` | Onboard fence options bitmask | Bit 0 OFF (allows mode change on breach) | `[ ]` |
| `FENCE_ALT_MAX_TP` | `________` | Onboard max-alt reference frame | Default `1` (above home) | `[ ]` |
| `GUID_TIMEOUT` | `________` | Guided velocity command timeout before stop | Record value (typically `3` s in 4.7.2) | `[ ]` |
| `SYSID_MYGCS` | `________` | GCS MAVLink system ID Pixhawk tracks for `FS_GCS` | Should match `settings.mavlink.source_system` (`255`) | `[ ]` |

---

## Step 2 — Run Live Bench Failsafe Tests (**PROPS OFF**)

Start the read-only live observer on the Raspberry Pi (keep USB telemetry/Mission Planner disconnected OR connected only for display; leave `bench_failsafe_check.py` running in its terminal):
```bash
cd ~/autonomous_drone
source .venv/bin/activate
python -m tools.bench_failsafe_check
```
*(Press `Ctrl+C` when finished; full timestamped output is saved to `logs/bench_failsafe_run_XXXX.log`.)*

### Test Matrix

| # | Test Name | Exact Action to Take (Props Off) | Expected Pixhawk (`4.7.2`) Behavior | Expected Pi (`bench_failsafe_check.py`) Behavior | Pass / Fail & Notes |
|---|---|---|---|---|---|
| 1 | **Baseline Telemetry Sanity** | Power drone on bench (battery or bench supply), RC TX ON in `STABILIZE` or `LOITER`. | Steady telemetry; `DISARMED`; GPS fix shown if outdoors / near window. | Prints periodic `MODE`, `ARM=DISARMED`, `GPS`, `BATT`, `HB_AGE < 1.5s`, `PI_WD=OK`. | `[ ]` |
| 2 | **Mode Switch Out of GUIDED (`pilot_override`)** | Flip RC mode switch to `GUIDED`, wait 2 s, then flip switch to `LOITER` or `STABILIZE`. | Immediate mode change to `LOITER`/`STABILIZE` in `HEARTBEAT`. | `[CHANGE] INITIAL/MODE CHANGED: ... -> GUIDED`, `[CHANGE] Entered GUIDED`, then immediately `[CHANGE] PI WATCHDOG TRIGGERED [MODE_CHANGE -> EMERGENCY_STOP]`. | `[ ]` |
| 3 | **Switch Off RC Transmitter (`rc_loss`)** | Flip TX back to `GUIDED` (wait for `Entered GUIDED` log), then power **OFF** the RC transmitter. Turn TX back ON after 10 s. | If `FS_THR_ENABLE > 0`: Pixhawk announces `[PIXHAWK] STATUSTEXT: Radio Failsafe` and leaves `GUIDED` (into `RTL`/`LAND`). | Logs `[CHANGE] MODE CHANGED: GUIDED -> RTL/LAND` + `PI WATCHDOG TRIGGERED [MODE_CHANGE -> EMERGENCY_STOP]`. | `[ ]` |
| 4 | **Unplug Pi `TELEM2` UART Wire (`mavlink_loss` & `pi_crash`)** | Flip TX back into `GUIDED` (wait for `Entered GUIDED` log), carefully **unplug ONLY the Pi UART jumper/JST connector** (`TELEM2` RX/TX — do **NOT** short pins!). Wait 10 s, then plug it back in. | If `FS_GCS_ENABLE > 0` and `SYSID_MYGCS=255`: after `FS_GCS_TIMEOUT`, Pixhawk buzzer/LED (and Mission Planner over USB if attached) enters GCS failsafe (`RTL`/`LAND`). When reconnected, Pi receives `STATUSTEXT: GCS Failsafe`. | Within `heartbeat_timeout_s` (`5.0 s`), Pi logs `[CHANGE] HEARTBEAT LOST` + `PI WATCHDOG TRIGGERED [HEARTBEAT_LOSS -> EMERGENCY_STOP]`. Re-plugging logs `HEARTBEAT RECOVERED` and Pixhawk's new mode. | `[ ]` |
| 5 | **Unplug GPS Module (`gps_failure`)** | Flip TX to `GUIDED` or `LOITER`. Carefully **unplug the GPS1 connector from Pixhawk** (avoid pulling I2C compass pins blindly if power is hot — or unplug while unpowered only if your hardware warns against hot-unplugging; otherwise place metallic foil/RF shield over GPS puck outdoors!). Observe for 15 s. | Pixhawk logs `STATUSTEXT` GPS lost / EKF variance; if `FS_EKF_ACTION > 0` in GPS mode, switches to failsafe mode (`LAND`/`ALT_HOLD`). | Logs `[CHANGE] GPS FIX -> NO_GPS/NO_FIX` or `GPS TELEMETRY STALE`, `[CHANGE] EKF HEALTH CHANGED`, and (when in `GUIDED`) `PI WATCHDOG TRIGGERED [GPS_QUALITY_LOSS -> HOLD_AND_LAND]`. | `[ ]` |
| 6 | **Low Battery Check (Optional / Bench Supply)** | Only if using a **variable DC bench supply** (set current limit safe, 3S simulated): lower voltage slowly from `12.6 V` below `10.50 V` and hold 3 s. *(Do NOT over-discharge a real LiPo!)* | Below `BATT_LOW_VOLT` + timer, Pixhawk announces `Battery 1 low` and runs `BATT_FS_LOW_ACT`. | Below `10.50 V` for `battery_low_grace_s` (`2.0 s`), Pi logs `[CHANGE] BATTERY LOW_RESERVE_BREACHED` + `PI WATCHDOG TRIGGERED [LOW_BATTERY -> HOLD_AND_LAND]`. | `[ ]` |

---

## Sign-Off Before Proceeding to Later Stages

- Recorded log file name (`logs/bench_failsafe_run_XXXX.log`): `________________________`
- Recorded parameter snapshot (`logs/pixhawk_failsafe_params.md`): `________________________`
- All failsafe mismatches (`FS_THR_ENABLE`, `FS_GCS_ENABLE`, `BATT_FS_*`, `SYSID_MYGCS`) noted and corrected in Mission Planner before any outdoor flight? `[ ] YES  [ ] NO`
