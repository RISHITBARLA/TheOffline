See [current inspection QR training and deployment](../../docs/DRONE_QR.md) for the active model. The following notes describe the earlier standalone pilot.

# QR locator pilot

Run commands from the repository root. No camera, mission or flight process is required.
The QR detector is off by default. The local deliverables live in
[the pilot folder](data/qr/pilot/runs) under pre320 and pre640. Each weights folder
has best.pt, args.yaml, hashes.json, results.csv, and a qr320 or qr640 directory
containing NCNN FP16, a float ONNX fallback and model_meta.json. Generated
weights and raw data are local and ignored by Git.

New training runs use seed 426, up to 50 epochs with patience 10 and batch 4.
Flips and mosaic are disabled. See [the offline validation report](../../docs/addc/README.md)
for the session-based field data workflow. The archived pilot below used older settings.

## What was measured

160 synthetic crops, 128 training and 32 validation, 20 distinct background groups.
Both YOLO11n runs used seed 42, AMP, 80 requested epochs and patience 12. Both
stopped at 33 and selected epoch 21. The pilot used a provisional 50 × 40 × 25 cm
box and a 29.7 cm square with four white modules on each side (21.51 cm active).
The long blank part of an A3 page is not modelled. The focal length is 1948 px.
The CSV records nominal short-axis ppm at the centre before yaw. The native value
is 1948 × sheet width in metres × sin²(pitch) / (29 × height above box).
Augmented scale varies independently. 102 crops fell between 2 and 4 ppm.
The pilot retained 17 native samples outside 1.5–8. Default generation now clamps
that range. Shadows, glare, blur and synthetic chair negatives are approximations.

**Synthetic validation only.** These are the 25 two-digit validation crops.
Four negatives and three decoys are excluded from the digit denominator.
Numbers are correct answers / attempts. The baseline uses the entire generated
crop. There are no full camera frames. The altitude groups include rescaled images
and cannot predict operating altitude.

| Group | Crop | NCNN 320 | NCNN 640 |
|---|---:|---:|---:|
| All | 17/25 | 19/25 | 20/25 |
| 9 m | 3/5 | 4/5 | 4/5 |
| 7 m | 3/4 | 2/4 | 3/4 |
| 5 m | 3/5 | 4/5 | 4/5 |
| 4 m | 4/5 | 4/5 | 4/5 |
| 3 m | 1/1 | 1/1 | 1/1 |
| 2 m | 3/5 | 4/5 | 4/5 |
| <2 ppm | 1/3 | 0/3 | 1/3 |
| 2 to <3 | 5/9 | 7/9 | 7/9 |
| 3 to 4 | 6/8 | 7/8 | 7/8 |
| >4 | 5/5 | 5/5 | 5/5 |

No wrong digits in these runs. Laptop mean times were 20.2 ms for the first
baseline, 38.0 ms at 320 and 74.0 ms at 640. ONNX returned the same counts.
ZXing and OpenCV were available. Windows could not load the native zbar DLL.
The 640 model won by one answer. Benchmark 320 first on Pi. The perfect
high-ppm result has only five examples. No shared background IDs or identical
decoded images were found across training and validation. Similar layouts and
repeat payloads remain. No sustained real 95% threshold can be claimed.

## Reproduce on Windows PowerShell

Use a CUDA PyTorch environment for training. This machine already has
.venv-gpu, Ultralytics 8.4.239, pnnx 20260526, ncnn 1.0.20261020 and yolo11n.pt.
Use a separate Python with project dependencies, qrcode, PyYAML, OpenCV,
NumPy, zxing-cpp, pyzbar and ncnn for the other steps. Install native zbar
on the target. Without ncnn the detector automatically uses ONNX.

~~~powershell
$d = "tools/qr_training/data/qr"
$gpu = ".\.venv-gpu\Scripts\python.exe"
python -m tools.qr_training.fetch_datasets
python -m tools.qr_training.make_synthetic_qr --box-cm 50 40 25 --sheet-cm 29.7 --count 160 --native-extremes
python -m tools.qr_training.split_data
& $gpu -m tools.qr_training.train_qr_locator --epochs 50 --sizes 320 640
$runs = "$d/$(Get-Content $d/current.txt)/runs"
foreach ($s in 320,640) {
    $w = "$runs/pre$s/weights"
    & $gpu -m tools.qr_training.export "$w/best.pt" $s
    python -m tools.qr_training.eval_decode "$w/qr$s" --synthetic-val
}
python -m pytest -q -p no:cacheprovider
~~~

For a larger run omit --native-extremes, use --count 1200 or more and replace
the placeholder dimensions. For an active QR size excluding margins multiply
by 29/21 before supplying --sheet-cm. Scale augmentation uses the training
callback to sample 0.3–1.5. Reduce --batch to 2 if necessary.
Ultralytics increments run names when retraining in the same split. Use the
checkpoint path printed by the trainer. Historical YAML files record original
absolute training paths. Regenerate splits to train in a different directory.

[Source audit](data/qr/SOURCES.md) lists exclusions. No public images were used.
For an independently verified Roboflow project set ROBOFLOW_API_KEY in the
environment and append --project workspace/slug/version to the fetch command.
Only single QR class YOLO exports with allowlisted metadata are accepted.
Review provenance and licence attribution before reuse. Do not mix public
images with the flight holdout.

## Flight data still needed

1. Measure box dimensions, active QR width and white margin. Record multiple
   independent sessions at 9, 7, 5, 4, 3 and 2 m, including misses, vibration,
   glare and shadows. Keep 2028 × 1520 and 4056 × 3040 evaluations distinct.
2. Place frames under one uniquely named directory per session. Keep bursts
   together. Use the lab sheet for truth and synchronized altitude logs.
   Label the outer box and QR in original pixel coordinates. Measure ppm as
   the shorter projected active QR edge divided by 21, including on missed
   reads. Never derive truth from the decoder suggestion.
3. Run the importer below. Without --interactive, edit flight.csv by hand.
   The box and qr cells contain space-separated x y width height. Preserve
   leading zeroes. Existing paths are skipped on repeat imports. Review
   all proposals and keep originals immutable.
4. The first sorted session is reserved for test, second for validation and
   remaining sessions for training. Keep sessions.json between runs. At
   least three sessions are needed for fine-tuning. Check near-duplicates
   across sessions manually. The splitter rejects identical image pixels.
5. Rebuild splits, train and export both fine models. Select size using
   validation decode success and wrong answers before testing once. The
   default comparison uses a fixed annotated box plus 15% padding. Add
   --detected-box for the existing detector's top candidate including misses.
   Each report includes summary.csv, frames.csv and wrong.csv beside the model.
   Sustained thresholds scan observed altitude upward from the lowest height
   and ppm downward from the highest value. Inspect sample counts.

~~~powershell
python -m tools.qr_training.import_flight_frames "D:\recorded_frames" --interactive
python -m tools.qr_training.split_data
& $gpu -m tools.qr_training.train_qr_locator
$runs = "$d/$(Get-Content $d/current.txt)/runs"
foreach ($s in 320,640) {
    $w = "$runs/fine$s/weights"
    & $gpu -m tools.qr_training.export "$w/best.pt" $s
    python -m tools.qr_training.eval_decode "$w/qr$s" --split val
}
$s = Read-Host "Selected validation size (320 or 640)"
python -m tools.qr_training.eval_decode "$runs/fine$s/weights/qr$s" --split test
~~~

## Offline integration and Pi

Instantiate once with QRLocator(settings.vision, **options). The optional
mapping defaults to {}. To opt in use {"enabled": true, "model": "path/to/qr320"}
in JSON. Pass the instance to vision.qr_locator.scan_boxes(frame, detector,
scanner, locator). Results use local crop or warped coordinates. The existing
flight caller and global configuration are unchanged.

Copy the model folder and validation crops to the Pi. From the repository root
run the following with the model and crops at the indicated paths.

~~~sh
python3 -m tools.qr_training.benchmark_pi ./qr320 ./crops --iterations 100
~~~

The benchmark pins to Linux CPUs 1–3 and reports locator latency after warmup
and process CPU usage (100% per core). No Pi timing has been measured.
