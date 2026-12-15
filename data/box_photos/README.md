# Box Photos Dataset (For Offline Training & Calibration)

Place photos of **your exact competition box** here so we can train/calibrate the offline detector
without false positives on random squares/rectangles:

- `positives/` — Photos of your box from all sides and edges (top with A3 QR sheet, angled side views, 6 edges, 1 m / 2 m / 3 m / 5 m heights, indoor & outdoor grass/concrete).
- `negatives/` — Photos of empty floor, grass, concrete, furniture, doors, or decoy rectangles/shapes that should **NOT** be detected as the target box.

Once photos are placed here, run on the Pi (or laptop with OpenCV):
```bash
python -m tools.train_box_detector --dataset data/box_photos --apply-to-settings
```
If you also train an Ultralytics YOLOv8n/v11n model on your laptop/PC, copy `best.onnx` (or NCNN `.param` + `.bin`) into `models/box_detector/` and set `"box_detector_backend": "yolo_ncnn"` in `config/settings.json`.
