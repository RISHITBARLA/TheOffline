# Inspection bench release

This build uses the existing qr320-2 detector, trained on the original synthetic set. The expanded data has not been used to train these weights. NCNN is preferred. ONNX fallback is included. Review Ultralytics AGPL-3.0 or enterprise terms before redistribution.

Extract pi-inspection-bench.zip into a NEW directory. Never unpack over the existing Pi project. No aircraft connection or flight commands are required. The bundled configuration is a template with a blank boundary and 90 degree nominal camera pitch from straight down. The installed Pi previously showed 45 degrees. Do not copy over field settings. No box weights, tiles or site-specific settings are bundled. Compare with the installed configuration and preserve the actual calibration, rule, geofence, launch settings and serial link. Use the existing box model and map tiles from the installed system when staging a complete installation.

## Offline checks

On a stable bench supply with propellers removed, run from the fresh extracted directory using a compatible Python environment with system Picamera2 and OpenCV. requirements-qr.txt lists the additional Python dependencies. The package has no automatic installer or startup service.

```sh
sha256sum pi-inspection-bench.zip  # before extraction, from the download directory
# After extracting into an empty folder and changing to it
~/autonomous_drone/.venv/bin/python -B -m tools.qr_bench_check
~/autonomous_drone/.venv/bin/python -B main.py --check-config
~/autonomous_drone/.venv/bin/python -B tools/pi_qr_check.py
```

The first Python command checks file hashes, three local symbols and the native backend. Run before editing templates. The config command checks schema only. Missing geofence and tiles are expected here. The last command reports firmware flags for 60 seconds. Resolve active or historical undervoltage, throttling and the stale Pixhawk heartbeat fault before further flight testing. No interlocks are disabled. Never use this template directly for flight.

## Dataset and retraining on the laptop

The separate outdoor10k.zip contains 8,000 training and 1,000 validation images plus 200 independent five-frame test scenes. All are procedural grayscale simulations with QR class 0. Blank label files are negatives. BAD labels are visible symbols that must fail the mission rule. Preserve leading zeros in truth.json. No real captures are included. The decoder was tuned with the blur distribution, so reserve fresh IMX477 sessions for final evaluation.

From the project root with the GPU environment active, use the already generated directory or extract the archive under tools/qr_training/data/qr on a new machine. The existing trainer writes separate runs. Use the new printed checkpoint path for export and benchmark before considering promotion.

```sh
python -B -m tools.qr_training.train_qr_locator --field tools/qr_training/data/qr/outdoor10k/qr.yaml --weights results/qr320-2/best.pt --sizes 320 --batch 16 --epochs 12
```

To reproduce the dataset in a fresh workspace run python -B -m tools.qr_training.expanded. To rebuild the bench ZIP from the project root run python -B -m tools.package_pi_inspection.
