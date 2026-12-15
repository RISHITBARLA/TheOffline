"""Offline box detector calibration & trainer for multi-side/6-edge box photos.

Supports:
1. Analyzing user-provided photos in ``data/box_photos/positives/`` (multi-angle
   sides/edges + top A3 QR sheet) and ``data/box_photos/negatives/`` (floor,
   grass, walls, random decoy rectangles) to compute calibrated HSV color bounds
   -> ``models/box_detector/box_profile.json``.
2. Training an offline OpenCV HOG+HSV Linear SVM classifier
   (``models/box_detector/box_svm.xml``) that runs at ~30+ FPS on Raspberry Pi 4 CPU.
3. Optional Ultralytics YOLOv8n/YOLO11n ONNX export when invoked with
   ``--yolo-data <data.yaml> --yolo-export`` on a training workstation.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    import cv2
    import numpy as np
except ImportError:  # pragma: no cover - installed on Raspberry Pi
    cv2 = None
    np = None

from vision.box_detection import extract_box_patch_features

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _list_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(
        p
        for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
    )


def estimate_hsv_bounds_from_images(
    images_bgr: list[Any],
    cv2_mod: Any = None,
    np_mod: Any = None,
) -> tuple[list[int], list[int]]:
    """Compute robust HSV bounds for the colored box surface (excluding white paper & shadows)."""
    c_mod = cv2 if cv2_mod is None else cv2_mod
    n_mod = np if np_mod is None else np_mod
    if c_mod is None or n_mod is None:
        raise RuntimeError("OpenCV (cv2) and NumPy are required to estimate HSV bounds.")
    if not images_bgr:
        raise ValueError("At least one positive BGR image is required.")

    h_vals: list[Any] = []
    s_vals: list[Any] = []
    v_vals: list[Any] = []

    for img in images_bgr:
        h, w = int(img.shape[0]), int(img.shape[1])
        # Focus on central 60% crop where the box normally sits in side/top photos
        y0, y1 = int(h * 0.2), max(int(h * 0.8), int(h * 0.2) + 1)
        x0, x1 = int(w * 0.2), max(int(w * 0.8), int(w * 0.2) + 1)
        crop = img[y0:y1, x0:x1]
        hsv = c_mod.cvtColor(crop, c_mod.COLOR_BGR2HSV)
        ch_h, ch_s, ch_v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

        # Exclude very dark shadows and bright neutral white A3 paper
        valid = (ch_v >= 25) & ~((ch_s <= 40) & (ch_v >= 185))
        if not bool(n_mod.any(valid)):
            valid = ch_v >= 20
        h_vals.append(ch_h[valid])
        s_vals.append(ch_s[valid])
        v_vals.append(ch_v[valid])

    all_h = n_mod.concatenate(h_vals)
    all_s = n_mod.concatenate(s_vals)
    all_v = n_mod.concatenate(v_vals)

    h_lo = max(0, int(n_mod.percentile(all_h, 5)) - 8)
    h_hi = min(180, int(n_mod.percentile(all_h, 95)) + 8)
    s_lo = max(15, int(n_mod.percentile(all_s, 10)) - 15)
    s_hi = min(255, int(n_mod.percentile(all_s, 95)) + 20)
    v_lo = max(25, int(n_mod.percentile(all_v, 10)) - 20)
    v_hi = min(255, int(n_mod.percentile(all_v, 95)) + 20)
    return ([h_lo, s_lo, v_lo], [h_hi, s_hi, v_hi])


def train_svm_and_profile(
    pos_paths: list[Path],
    neg_paths: list[Path],
    model_dir: Path,
    cv2_mod: Any = None,
    np_mod: Any = None,
) -> dict[str, Any]:
    """Build HSV profile + optional OpenCV HOG/HSV SVM model from positive & negative photos."""
    c_mod = cv2 if cv2_mod is None else cv2_mod
    n_mod = np if np_mod is None else np_mod
    if c_mod is None or n_mod is None:
        raise RuntimeError("OpenCV (cv2) and NumPy are required to train box detector.")
    if not pos_paths:
        raise ValueError("No positive box images found in positives/. Add box photos first.")

    pos_imgs = []
    for p in pos_paths:
        img = c_mod.imread(str(p))
        if img is not None:
            pos_imgs.append(img)
    if not pos_imgs:
        raise ValueError("Could not decode any positive images.")

    hsv_lower, hsv_upper = estimate_hsv_bounds_from_images(pos_imgs, cv2_mod=c_mod, np_mod=n_mod)
    model_dir.mkdir(parents=True, exist_ok=True)
    profile = {
        "box_hsv_lower": hsv_lower,
        "box_hsv_upper": hsv_upper,
        "positives_count": len(pos_imgs),
        "negatives_count": len(neg_paths),
        "trained_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    (model_dir / "box_profile.json").write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")

    neg_imgs = []
    for p in neg_paths:
        img = c_mod.imread(str(p))
        if img is not None:
            neg_imgs.append(img)

    svm_trained = False
    train_acc = None
    if len(pos_imgs) >= 2 and len(neg_imgs) >= 2 and hasattr(c_mod, "ml"):
        features: list[Any] = []
        labels: list[int] = []
        for img in pos_imgs:
            for k_rot in range(4):
                rot = img if k_rot == 0 else n_mod.rot90(img, k_rot)
                features.append(extract_box_patch_features(rot, cv2_mod=c_mod, np_mod=n_mod))
                labels.append(1)
        for img in neg_imgs:
            h, w = int(img.shape[0]), int(img.shape[1])
            crops = [img]
            if h >= 120 and w >= 120:
                crops.extend(
                    [
                        img[: h // 2, : w // 2],
                        img[: h // 2, w // 2 :],
                        img[h // 2 :, : w // 2],
                        img[h // 2 :, w // 2 :],
                    ]
                )
            for crop in crops:
                features.append(extract_box_patch_features(crop, cv2_mod=c_mod, np_mod=n_mod))
                labels.append(0)

        x_mat = n_mod.vstack(features).astype(n_mod.float32)
        y_mat = n_mod.array(labels, dtype=n_mod.int32).reshape(-1, 1)
        svm = c_mod.ml.SVM_create()
        svm.setType(c_mod.ml.SVM_C_SVC)
        svm.setKernel(c_mod.ml.SVM_LINEAR)
        svm.setC(1.0)
        svm.train(x_mat, c_mod.ml.ROW_SAMPLE, y_mat)
        svm.save(str(model_dir / "box_svm.xml"))
        _, preds = svm.predict(x_mat)
        pred_labels = n_mod.round(preds).astype(n_mod.int32).reshape(-1)
        train_acc = float(n_mod.mean(pred_labels == y_mat.reshape(-1)))
        svm_trained = True

    profile["svm_trained"] = svm_trained
    profile["train_accuracy"] = None if train_acc is None else round(train_acc, 4)
    (model_dir / "box_profile.json").write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    return profile


def apply_profile_to_settings(
    settings_path: Path,
    hsv_lower: list[int],
    hsv_upper: list[int],
    use_yolo: bool = False,
) -> None:
    """Safely update config/settings.json vision HSV/backend values via atomic replace."""
    raw = json.loads(settings_path.read_text(encoding="utf-8"))
    vis = raw.setdefault("vision", {})
    vis["box_hsv_lower"] = [int(v) for v in hsv_lower]
    vis["box_hsv_upper"] = [int(v) for v in hsv_upper]
    if use_yolo:
        vis["box_detector_backend"] = "yolo_ncnn"
    tmp_path = settings_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, settings_path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train/calibrate offline box detector from photos.")
    parser.add_argument("--dataset", default="data/box_photos", help="Folder with positives/ and negatives/")
    parser.add_argument("--model-dir", default="models/box_detector", help="Output model directory")
    parser.add_argument("--settings", default="config/settings.json", help="Settings JSON path")
    parser.add_argument("--apply-to-settings", action="store_true", help="Write learned HSV bounds to settings.json")
    parser.add_argument("--yolo-data", default=None, help="Optional Ultralytics dataset YAML path")
    parser.add_argument("--yolo-epochs", type=int, default=40, help="Epochs when exporting YOLO ONNX")
    parser.add_argument("--yolo-imgsz", type=int, default=416, help="YOLO inference size (416 fast on Pi 4)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    ds_dir = Path(args.dataset)
    model_dir = Path(args.model_dir)

    if args.yolo_data:
        try:
            from ultralytics import YOLO  # type: ignore
        except ImportError as exc:
            print(f"ultralytics is not installed in this environment: {exc}", file=sys.stderr)
            return 2
        model = YOLO("yolov8n.pt")
        model.train(data=args.yolo_data, epochs=args.yolo_epochs, imgsz=args.yolo_imgsz)
        onnx_path = Path(model.export(format="onnx", imgsz=args.yolo_imgsz, simplify=True))
        model_dir.mkdir(parents=True, exist_ok=True)
        dest_onnx = model_dir / "best.onnx"
        dest_onnx.write_bytes(onnx_path.read_bytes())
        (model_dir / "model_meta.json").write_text(
            json.dumps(
                {
                    "input_size": args.yolo_imgsz,
                    "conf_threshold": 0.4,
                    "iou_threshold": 0.45,
                    "box_class_ids": [0],
                    "a3_class_ids": [1],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"Exported offline YOLO ONNX model to {dest_onnx}")
        return 0

    pos_paths = _list_images(ds_dir / "positives")
    neg_paths = _list_images(ds_dir / "negatives")
    if not pos_paths:
        print(
            f"No positive box photos found in '{ds_dir / 'positives'}'.\n"
            "Save photos of all 6 edges/sides + top A3 QR sheet there (and non-box scenes in negatives/), then re-run.",
            file=sys.stderr,
        )
        return 2

    summary = train_svm_and_profile(pos_paths, neg_paths, model_dir)
    print(f"Trained offline box profile in {model_dir}: {json.dumps(summary)}")
    if args.apply_to_settings:
        apply_profile_to_settings(Path(args.settings), summary["box_hsv_lower"], summary["box_hsv_upper"])
        print(f"Updated box_hsv_lower/box_hsv_upper in {args.settings}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
