# IMX477 geometry and image checks

This procedure separates lens calibration, installation, timing and optical quality. It is for saved images and a future supervised, stationary bench inspection with propulsion isolated. No aircraft connection is needed for the commands. No physical calibration was performed here.

## Record the physical arrangement

1. Use a level fixture aligned with the body reference. Record the reference point, level error and datum height above the floor. The 6 mm lens has fixed manual focus. Mark and record the focus and aperture at the intended working distance. Recheck after tightening the mount.
2. Measure the optical axis below the forward horizontal with a leveled target and known height and horizontal separation. Center a surveyed mark on the **calibrated principal point**. Compute depression as `atan2(camera height minus mark height, horizontal separation)`. Repeat at multiple distances with the same level fixture. Compare the result to the mechanical mount angle, record repeatability and investigate any offset. A sloping bracket alone does not establish the optical axis.
3. Measure the camera center relative to the vehicle reference in metres along forward, right and down. Record optical roll, mount yaw and any image flips. Use a vertical and horizontal target to verify the signs. Normalize flipped footage before review. The current 28° estimate and the nominal 55° × 45° lens field of view are separate quantities.
4. Measure the actual top height, QR side **excluding the quiet zone**, module count, printed border, surface inclination and placement of the QR relative to the box center. Record ground slope. The planar model assumes a horizontal, stationary target. Record independent height above ground and ground-truth target north/east for each validation position. A relative-home height, especially when disarmed, cannot supply these measurements.

## Calibrate the three image paths separately

Save unannotated images from the actual 640×480 detector stream, 2028×1520 main Y plane and 4056×3040 still path. Keep the original orientation, active dimensions, exposure, analogue gain, focus setting, lens, sensor mode, sensor timestamp, crop in full sensor pixels, letterbox and stride. Do not count YUV chroma or row padding as active pixels. Store one configuration per folder.

Use a flat measured checkerboard. The examples assume 9 by 6 **inner corners** and 25 mm squares. Substitute actual measurements. Collect at least 20 usable, different poses per mode for fitting, ideally 25–40 plus separate held-out views. Cover the center and all edges and corners, with varied board tilt, roll and distances. Reject moving and clipped boards. Keep validation views out of the fit.

Run from the repository root against saved folders. These commands supply both input and output explicitly so the calibration utility uses files. Keep these fits separate from the active configuration.

~~~powershell
python -m tools.calibrate_camera --native-size --images-dir boards/lores --cols 9 --rows 6 --square-mm 25 --output results/lores-fit.json
python -m tools.calibrate_camera --native-size --images-dir boards/main --cols 9 --rows 6 --square-mm 25 --output results/main-fit.json
python -m tools.calibrate_camera --native-size --images-dir boards/still --cols 9 --rows 6 --square-mm 25 --output results/still-fit.json
~~~

Without `--native-size` the historical tool resizes to detector dimensions. Native mode rejects mixed resolutions. Verify the intrinsic matrix, principal point and coefficient ordering. Check held-out reprojection residuals across the image and independent known top-plane points. Investigate systematic corner bias, any large residual or the tool's warning above 1 px fit RMS. A small fitting RMS alone cannot establish mount angle, timing or range accuracy. Compare fits across modes before assuming a common field of view.

## Verify time and crop registration

Keep camera exposure and pose samples on a common monotonic clock. Retain the original sensor ID through decimation and identify any delivery-time fallback. Measure clock offset and frame latency with a visible timed event and a synchronized pose record. Use consecutive images of a stationary target while changing the fixture orientation to verify sign and delay. Do not infer exact pose from a delayed detector completion. For review, use bracketing synchronized poses within 100 ms of capture or supply a matching individual pose. Interpolation follows the shortest angular arc. Reject clock resets and missing intervals.

Mark the same label in the three originals. Compare the mapped edges against manual annotations, including corners, after a mode switch and with any different sensor crop. The geometry maps active pixels through sensor coordinates. It can transfer calibration only within the measured sensor region and with the same optics and distortion model. Record a separate calibration for any path whose registration differs. An undistorted detector box needs conversion back to raw pixels before use on a distorted image.

## Review saved images

Add an optional sibling named `frame.png.json` for `frame.png`. The following is a **schema example with synthetic values**. Coordinates are in active pixels of the saved original. Rectangles are x, y, width, height. List perimeter vertices in order. Remove optional labels or truth you do not know.

~~~json
{
  "frame_id": "bench-01",
  "capture_s": 10.0,
  "age_s": 0.05,
  "pose_s": 10.0,
  "north_m": 0.0,
  "east_m": 0.0,
  "height_agl": 4.5,
  "attitude_rad": [0, 0, 0],
  "offset_frd": [0, 0, 0],
  "mount_roll_deg": 0,
  "box_height_m": 0.25,
  "target_ne": [8, 0],
  "calibration_crop": [0, 0, 4056, 3040],
  "sensor_crop": [0, 0, 4056, 3040],
  "box": [965, 722, 98, 80],
  "top": [[973, 741], [1055, 741], [1057, 780], [971, 780]],
  "manual_crop": [940, 700, 150, 130],
  "modules": 21,
  "expected": "07",
  "valid": true
}
~~~

- Add `qr` for measured **symbol** corners, `label` for the independently verified outer boundary used in containment scoring, `crop` for the actual mission crop, and `content` for the active content rectangle inside letterboxing. Use `lores_size`, `lores_box`, `lores_crop` and `sensor_crop` to transfer detector-space labels. Keep the image, labels and calibration on the same orientation and distortion convention.
- Add `exposure_us`, `gain`, `motion_px_s` and `candidate_confidence` when measured. Motion smear is an estimate of image speed times exposure. Unknown speed leaves blur attribution open. The exposure flag checks extremely one-sided clipping with low contrast because black and white regions are expected in a QR.
- The optional `--poses` file uses one JSON object per line containing the five fields `pose_s`, `north_m`, `east_m`, `height_agl` and `attitude_rad` (roll, pitch, yaw in radians). Use one clock per invocation. For video, use a sibling `clip.mp4.json` with a `frames` object keyed by zero-based frame index as text. Playback time is recorded separately. Video alone cannot establish the age of a mission observation.
- A profile accepts labelled valid reads matching the expected digits with observed symbol corners and no conflicting read. Mark the original source and independently verify that it is a real handheld reference before using it for field comparisons. One frame can supply reference measurements only. Repeated views of it never confirm a mission.

~~~powershell
python -m tools.camera_review good1.png good2.png --calibration results/main-fit.json --out results/good-review
python -m tools.camera_review missed.png clip.mp4 --profile results/good-review/profile.json --calibration results/main-fit.json --poses poses.jsonl --out results/comparison
~~~

Use the GCS camera panel's **Compare a saved reference** control to load the local profile and select a frame. The pink reference outlines scale to the displayed image. Compare only registered modes. Inspect the original, automatic bounds, expanded, manual and rectified views of the same frame and review Laplacian variance on the same pixel scale. Avoid interpreting a sharp background or a browser-scaled image as evidence of a sharp QR.

Before any field release, independently check measured clearances including the entire airframe, braking under load, navigation uncertainty, power and vibration, actual geofence and recovery route, telemetry and capture ages, and the shared competition clock. Profile processor temperature, throttling, capture rate, missed frames, memory use, still-switch time and end-to-end control jitter on the Pi using archived data. Obtain an independent safety review of the experimental controller. No simulator threshold in this repository certifies physical braking or clearance.
