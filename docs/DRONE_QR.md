# Inspection QR recognition

## Decision

Use this as a bench candidate for the centered top label with the current horizontal mount and nominal 55° × 45° field of view. Camera calibration, line of sight, real flight performance and Pi 4 scheduling are unverified. A horizontal camera can lose sight of the lid at steep depression angles. Check framing at the planned inspection viewpoint first. Keep the two indoor capture sessions excluded.

The inspection worker ranks fresh padded main Y crops by sharpness, skips reused main planes, and requires the existing sensor timestamp. The predicted box supplies the search region. An easy native read skips neural inference. On a miss the worker lazily loads the separate 320 model, rejects multiple model candidates, tries OpenCV corners on a padded patch and maps a convex quadrilateral to 256 pixels plus 52 white pixels per side. It tries vertical aspect compensation, local variants, then up to 15 regularized line inversions on patches up to 384 pixels with ZXing only. Full crop recovery remains available within the shared 350 ms budget. The budget is cooperative. Native calls can overrun it and late reads are discarded. No frame fusion or generated symbols. An unavailable model falls back to the existing scanner. The box detector, navigation, orbit and RTL logic are independent.

The evidence manager still requires two matching valid reads from distinct fresh captures within five, rejects conflicts, and saves evidence before reporting the mission result. A valid two-digit decoy alone cannot be distinguished from the intended print by syntax. Check target association on real scenes. Boot, self-check and ready retain labeled preview diagnostics. During inspection the offline GCS shows the last attempt with crop-local coordinates and the crop origin on the source stream. Confidence exists only after inference. Edge ratio is shortest over longest side, a geometry indicator. Missing corners mean unavailable geometry. Enable THEOFFLINE_QR_TRACE=1 only for private diagnostics. Its bounded local logs can include source images and raw strings.

## Measured results

Windows laptop, RTX 3050 6 GB for training, CPU for exported inference. YOLO11n trained 12 epochs at 320, batch 16, AdamW, seed 426. See [settings and artifacts](../models/qr_detector/) and [checkpoint comparison](../models/qr_detector/comparison.json). The pilots were separately trained QR checkpoints. Generic COCO weights supplied initialization and have no QR class.

| Synthetic holdout | Precision | Recall | AP50 | AP50–95 |
|---|---:|---:|---:|---:|
| Pilot 320 | .737 | .566 | .637 | .388 |
| Pilot 640 | .585 | .560 | .575 | .189 |
| New 320 | 1.000 | 1.000 rounded | 1.000 | .708 |

NCNN FP16 and PyTorch had equal counts and reference matches at IoU ≥ .90 on 390/390 crops at confidence .25, NMS .45. Gate 97%. Load 68.45 ms. Mean, median and p95 detection took 14.97, 14.35 and 17.76 ms. Scores are optimistic for centrally positioned symbols. [BoofCV](../models/qr_detector/boof.json) full scenes gave 153 matches at IoU ≥ .50 among 428 predictions and 1,232 annotations across 536 images, precision 35.7% and recall 12.4%. Even jittered ground-truth crops of 2.5 times the larger box side recovered only 325/1,232 targets. Do not substitute this detector for a full-frame search.

[NCNN replay](../models/qr_detector/benchmark.json) used OpenCV 5.1 and ZXing-C++ 3.2.2. [ONNX replay](../models/qr_detector/benchmark_onnx.json) used the other Python environment. Timing covers grayscale crops and excludes capture and persistence.

| Method | Exact symbols / 350 | Mean ms | Median ms | p95 ms |
|---|---:|---:|---:|---:|
| Raw OpenCV | 163 | 5.46 | 5.71 | 7.54 |
| Raw ZXing | 251 | .41 | .37 | .62 |
| Existing scan_roi | 310 | 47.20 | .53 | 197.60 |
| New NCNN worker path | 312 | 58.89 | .68 | 301.95 |
| New ONNX worker path | 311 | 61.23 | .64 | 303.55 |

NCNN exact rate 89.1%, zero incorrect returned strings on 390 frames, seven deadline expirations. Corner error on 309 available quadrilaterals averaged .70 pixels, p95 1.25, measured by cyclic vertex alignment. Two additional motion reads came from inversion. Whole synthetic comparison process including all methods and I/O used 74.42 CPU seconds over 44.55 seconds, 167% of one core, peak working set 111.4 MiB. This does not measure control-loop jitter.

Five-frame replay used the actual parser, sharpness gate and Burst with simulated 200 ms spacing. Correct valid groups improved from 56/60 to 57/60. Zero false successes in 78 groups including ten BAD and eight empty groups. This measures voting under simulated timing. The separate mission test exercises evidence saving and RTL. Test scenes informed recovery tuning, so collect a fresh blind holdout before making reliability claims.

| Projected short dimension in pixels | Exact / present |
|---|---:|
| 25–49 | 45/45 |
| 50–74 | 87/110 |
| 75–99 | 86/95 |
| 100–124 | 49/55 |
| 125–149 | 45/45 |

Motion 17/30, defocus 19/25, occlusion 21/25 and brief glimpses 10/25. Other synthetic conditions all decoded. Sizes and conditions are confounded. Do not infer a minimum reliable size. QR-DEB phone sample raw fast decode got four of four references and two of four observations. Translation and free motion failed. No Pi, IMX477, learned deblurring or keypoint benchmark was performed.

## Source and license manifest

- Training uses only project-generated grayscale crops. The generator creates 390 training, 78 validation and 390 test frames with independent scene groups, normalized class 0 boxes, exact string, symbol corners, version, ECC, border and nominal projection metadata. Pixel hashes guard duplicates. Payloads may recur independently. Range uses 27 cm and 1948 px as simulation assumptions. [Hashes](../models/qr_detector/sha256.json) cover local source files, manifests and exported artifacts.
- [BoofCV archive](https://boofcv.org/notwiki/regression/fiducial/qrcodes_v3.zip) and [benchmark index](https://github.com/Lucas-Steinmann/pyqrbench). Downloaded and evaluated hand-selected xy points and SETS. Photo reuse terms unconfirmed. Excluded from training and redistribution.
- [QR-DEB](https://github.com/zengzhi2015/qr-deblur) and [Drive](https://drive.google.com/drive/folders/1tKBJlFb34EyO09QVZq4hT7_R2pXC0vUD). Eight session 01 photographs and metadata by Zhi Zeng, © 2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), converted to grayscale for evaluation. Metadata supplies paired roles and payloads without detection boxes. The MIT implementation estimates corner trajectories and iterates motion fitting and reconstruction. Its learned weights, GPU cost and ARM suitability remain untested. The deployed line filter is a separate classical approximation.
- [Zenodo](https://doi.org/10.5281/zenodo.14886397) returned a CC BY 4.0 PDF pointing to [Kaggle](https://www.kaggle.com/datasets/vincentv/qr-detection-yolo) with CC BY-SA 4.0 terms. No images ingested. [Lihang Xu](https://universe.roboflow.com/lihang-xu/qr-code-oerhe) lists CC BY 4.0 and [additional Roboflow](https://universe.roboflow.com/yolo-uhbxc/qr-nwzh1) has unverified terms. Direct probes returned 403. No verified exports or annotations.
- [QReader](https://github.com/Eric-Canas/QReader) and [QRDet](https://github.com/Eric-Canas/qrdet) illustrate neural localization and decoder retries. [QfaR](https://sizhuom.github.io/project-qfar/) motivates geometric alignment. These were design references, without comparative runtime measurements. [ZXing-C++](https://github.com/zxing-cpp/zxing-cpp) is Apache-2.0. Pyzbar was unavailable in the benchmark. Review [Ultralytics licensing](https://www.ultralytics.com/license) for AGPL-3.0 or enterprise obligations before distributing weights or integrated software.

## Reproduce from the repository root

Use the existing GPU environment with local yolo11n.pt, Ultralytics 8.4.239, Torch 2.6 CUDA 12.4, NumPy, OpenCV, qrcode, psutil, ncnn, zxing-cpp, requests and beautifulsoup4. The research download alone needs network access for source data. Use a fresh output directory for generation. check_drone packages into models/qr_detector and expects both archived pilot checkpoints. Preserve existing results before another run.

```sh
python -m tools.qr_training.research_samples
python -m tools.qr_training.drone_data
python -m tools.qr_training.train_qr_locator --field tools/qr_training/data/qr/horizontal/qr.yaml --sizes 320 --batch 16 --epochs 12
python -m tools.qr_training.export tools/qr_training/data/qr/horizontal/runs/qr320/weights/best.pt 320
python -m tools.qr_training.check_drone
python -m tools.qr_training.evaluate_reads
python -m tools.qr_training.evaluate_boof
python -m pytest tests tools/qr_training -q
```

## IMX477 bench and deployment

Copy the project and models/qr_detector/{qr.param,qr.bin,model_meta.json} to the Pi. Include qr.onnx for fallback. Use the existing Picamera2 environment with matching ARM64 NumPy, OpenCV, NCNN and ZXing-C++ wheels installed offline. The runtime needs no Torch. Verify the printed backend and measure actual latency before running alongside flight control.

```sh
python -m tools.qr_training.benchmark_pi models/qr_detector tools/qr_training/data/qr/horizontal/images/test
python -m tools.qr_training.capture_imx477 raw_captures/qr day01 print01 09 --condition daylight --distance-m 4 --height-m 1 --angle-deg 15
python -m tools.qr_training.field_dataset raw_captures/qr/field.csv --task qr --out tools/qr_training/data/qr/field01
python -m tools.qr_training.train_qr_locator --field tools/qr_training/data/qr/field01/qr.yaml --weights models/qr_detector/best.pt --sizes 320 --epochs 12
```

Run the capture command separately for at least three sessions with independent prints. Preserve leading zeros as text. Include NONE negatives. Vary light, exposure, distance, view direction, tilt, height and motion. Keep original Y PNGs. In field.csv manually enter qr_visible as 1 or 0, blur and quality categories and corners as a JSON list of four [x,y] pairs at the outer symbol boundary excluding the quiet zone. Leave corners blank on negatives. Never derive truth from scanner output. The builder computes short edge, hashes and labels. Assign a split column if needed to keep repeated print IDs together. Review similar bursts manually. The field builder uses full frames, so evaluate both full images and representative box crops before replacing the candidate. Keep tests independent of tuning. Recheck parity, false votes, thermal load, camera timing and 10 Hz control-loop deadlines on hardware. No flight or Pi deployment was performed here.
