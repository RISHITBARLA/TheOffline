"""Offline YOLO training, dataset splitting, hard-negative mining, and NCNN export pipeline.

Workflow (PC / Colab GPU -> Raspberry Pi 4 CPU):
1. Extract de-duplicated 640x480 frames from drone footage (`extract-frames`).
2. Split into leakage-free session/scene train/val/test folders (`split-dataset`).
3. Train single-class `box` YOLO11n/YOLOv8n offline with Albumentations (`train`).
4. Evaluate precision/recall/FP-per-minute (`eval-fp`).
5. Mine false positives on unlabeled video/frames (`mine-negatives`) & retrain.
6. Export NCNN (.param/.bin) + ONNX fallback + `model_meta.json` (`export`).
7. Benchmark FPS + Pi CPU% (`benchmark-pi`).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import random
import re
import shutil
import sys
import time
from typing import Any, Sequence

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.config_loader import load_settings  # noqa: E402
from vision.box_detection import (  # noqa: E402
    BoxConfirmationTracker,
    altitude_box_pixel_bounds,
    create_box_detector,
    detect_ncnn_blob_names,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _list_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def infer_session_key(image_path: Path, dataset_root: Path | None = None) -> str:
    """Derive a scene/session group key to prevent frame leakage across splits.

    Examples:
      - `session_0003/frame_0012.jpg` -> `session_0003`
      - `tile_brownbox_s02_f00045.jpg` -> `tile_brownbox_s02`
      - `tile_box_123.jpg` -> `tile_box`
    """
    if dataset_root is not None:
        try:
            rel = image_path.relative_to(dataset_root)
            if len(rel.parts) >= 2 and rel.parts[-2].lower() not in {"images", "positives", "negatives", "all"}:
                return rel.parts[-2]
        except ValueError:
            pass

    stem = image_path.stem
    for pattern in (r"^(.+?)[_-](?:f|frame)[_-]?\d+$", r"^(.+?)[_-]\d{3,}$"):
        m = re.match(pattern, stem, flags=re.IGNORECASE)
        if m:
            return m.group(1)
    return stem


def extract_frames_from_video(
    video_path: Path,
    output_dir: Path,
    stride: int = 5,
    min_diff: float = 4.5,
    target_size: tuple[int, int] = (640, 480),
    prefix: str | None = None,
    max_frames: int = 0,
) -> dict[str, int]:
    """Extract de-duplicated exact 640x480 frames from drone video or MJPEG/MP4 footage."""
    if cv2 is None or np is None:
        raise RuntimeError("OpenCV (cv2) and NumPy are required for frame extraction.")
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    session_prefix = prefix or re.sub(r"[^A-Za-z0-9_-]+", "_", video_path.stem).strip("_") or "flight"
    prev_thumb: Any = None
    frame_idx = 0
    saved = 0
    skipped_dup = 0
    tw, th = int(target_size[0]), int(target_size[1])

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frame_idx += 1
            if (frame_idx - 1) % max(1, stride) != 0:
                continue

            if frame.shape[1] != tw or frame.shape[0] != th:
                interp = cv2.INTER_AREA if frame.shape[1] > tw else cv2.INTER_LINEAR
                frame = cv2.resize(frame, (tw, th), interpolation=interp)

            thumb = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 48), interpolation=cv2.INTER_AREA)
            if prev_thumb is not None:
                mad = float(np.mean(np.abs(thumb.astype(np.float32) - prev_thumb.astype(np.float32))))
                if mad < min_diff:
                    skipped_dup += 1
                    continue

            prev_thumb = thumb
            saved += 1
            out_path = output_dir / f"{session_prefix}_f{frame_idx:06d}.jpg"
            cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if max_frames > 0 and saved >= max_frames:
                break
    finally:
        cap.release()

    return {"read": frame_idx, "saved": saved, "skipped_near_duplicate": skipped_dup}


def build_session_splits(
    images_dir: Path,
    labels_dir: Path,
    output_dir: Path,
    val_ratio: float = 0.15,
    test_ratio: float = 0.10,
    seed: int = 42,
    class_names: Sequence[str] = ("box",),
) -> dict[str, Any]:
    """Create leakage-free train/val/test YOLO dataset grouped by session/scene key."""
    images = _list_images(images_dir)
    if not images:
        raise FileNotFoundError(f"No images found under {images_dir}")

    groups: dict[str, list[Path]] = defaultdict(list)
    for img in images:
        groups[infer_session_key(img, dataset_root=images_dir)].append(img)

    # Separate positive-bearing groups from empty-negative-only groups so negatives exist in all splits.
    pos_groups: list[tuple[str, list[Path]]] = []
    neg_groups: list[tuple[str, list[Path]]] = []
    for key, items in sorted(groups.items()):
        has_label = False
        for img in items:
            lbl = labels_dir / f"{img.stem}.txt"
            if lbl.is_file() and lbl.read_text(encoding="utf-8").strip():
                has_label = True
                break
        (pos_groups if has_label else neg_groups).append((key, items))

    rng = random.Random(seed)
    rng.shuffle(pos_groups)
    rng.shuffle(neg_groups)

    def _assign(bucket: list[tuple[str, list[Path]]]) -> dict[str, list[Path]]:
        split_map: dict[str, list[Path]] = {"train": [], "val": [], "test": []}
        total_imgs = sum(len(items) for _, items in bucket)
        if total_imgs == 0:
            return split_map
        val_target = int(round(total_imgs * val_ratio))
        test_target = int(round(total_imgs * test_ratio))
        counts = {"train": 0, "val": 0, "test": 0}
        for _, items in bucket:
            if len(bucket) >= 3 and counts["test"] < test_target and test_ratio > 0:
                target = "test"
            elif len(bucket) >= 2 and counts["val"] < val_target and val_ratio > 0:
                target = "val"
            else:
                target = "train"
            split_map[target].extend(items)
            counts[target] += len(items)
        return split_map

    pos_splits = _assign(pos_groups)
    neg_splits = _assign(neg_groups)

    stats: dict[str, Any] = {"splits": {}, "sessions": len(groups)}
    for split in ("train", "val", "test"):
        img_out = output_dir / "images" / split
        lbl_out = output_dir / "labels" / split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        chosen = pos_splits[split] + neg_splits[split]
        pos_count = 0
        neg_count = 0
        for src_img in chosen:
            dst_img = img_out / src_img.name
            shutil.copy2(src_img, dst_img)
            src_lbl = labels_dir / f"{src_img.stem}.txt"
            dst_lbl = lbl_out / f"{src_img.stem}.txt"
            if src_lbl.is_file() and src_lbl.read_text(encoding="utf-8").strip():
                shutil.copy2(src_lbl, dst_lbl)
                pos_count += 1
            else:
                dst_lbl.write_text("", encoding="utf-8")
                neg_count += 1
        stats["splits"][split] = {"images": len(chosen), "positive_images": pos_count, "negative_images": neg_count}

    yaml_lines = [
        f"path: {output_dir.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        f"nc: {len(class_names)}",
        "names:",
    ]
    for idx, name in enumerate(class_names):
        yaml_lines.append(f"  {idx}: {name}")
    data_yaml = output_dir / "data.yaml"
    data_yaml.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    stats["data_yaml"] = str(data_yaml)
    return stats


def paste_synthetic_label_distractors(
    dataset_split_images: Path,
    dataset_split_labels: Path,
    seed: int = 42,
    prob: float = 0.65,
) -> int:
    """Paste random tape/shipping-label/barcode rectangles inside labeled boxes on training copies.

    Forces the detector to treat white stickers, tape strips, and printed lines as irrelevant
    sub-textures of the `box` class so test boxes with logos generalize to clean competition boxes.
    """
    if cv2 is None or np is None:
        raise RuntimeError("OpenCV and NumPy are required for distractor augmentation.")

    rng = random.Random(seed)
    modified = 0
    for img_path in _list_images(dataset_split_images):
        lbl_path = dataset_split_labels / f"{img_path.stem}.txt"
        if not lbl_path.is_file():
            continue
        lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines or rng.random() > prob:
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h_img, w_img = img.shape[:2]
        changed = False
        for ln in lines:
            parts = ln.split()
            if len(parts) != 5:
                continue
            cls_id = int(float(parts[0]))
            if cls_id != 0:
                continue
            cx, cy, bw, bh = float(parts[1]) * w_img, float(parts[2]) * h_img, float(parts[3]) * w_img, float(parts[4]) * h_img
            x0, y0 = max(0, int(cx - 0.5 * bw)), max(0, int(cy - 0.5 * bh))
            x1, y1 = min(w_img - 1, int(cx + 0.5 * bw)), min(h_img - 1, int(cy + 0.5 * bh))
            if x1 - x0 < 28 or y1 - y0 < 28:
                continue

            # Add 1-2 fake tape strips or white shipping labels strictly inside the box face
            for _ in range(rng.randint(1, 2)):
                lw = rng.randint(max(6, (x1 - x0) // 7), max(10, (x1 - x0) // 3))
                lh = rng.randint(max(4, (y1 - y0) // 8), max(8, (y1 - y0) // 4))
                lx = rng.randint(x0 + 2, max(x0 + 2, x1 - lw - 2))
                ly = rng.randint(y0 + 2, max(y0 + 2, y1 - lh - 2))
                shade = rng.randint(215, 250) if rng.random() < 0.7 else rng.randint(20, 60)
                color = (shade, shade, shade) if rng.random() < 0.85 else (180, 200, 215)
                cv2.rectangle(img, (lx, ly), (lx + lw, ly + lh), color, -1)
                if shade > 200:
                    cv2.line(img, (lx + 2, ly + lh // 2), (lx + lw - 2, ly + lh // 2), (35, 35, 35), 1)
                changed = True

        if changed:
            cv2.imwrite(str(img_path), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            modified += 1
    return modified


def build_ultralytics_albumentations() -> list[Any]:
    """Optional Albumentations pipeline for motion blur, shadows, JPEG compression, and tint."""
    try:
        import albumentations as A  # type: ignore
    except ImportError:
        return []

    return [
        A.MotionBlur(blur_limit=(3, 7), p=0.25),
        A.RandomBrightnessContrast(brightness_limit=0.28, contrast_limit=0.28, p=0.45),
        A.RandomShadow(shadow_roi=(0, 0, 1, 1), num_shadows_limit=(1, 2), shadow_dimension=5, p=0.25),
        A.HueSaturationValue(hue_shift_limit=35, sat_shift_limit=45, val_shift_limit=30, p=0.45),
        A.ImageCompression(quality_range=(55, 95), p=0.30),
        A.GaussNoise(p=0.20),
    ]


def train_yolo_box_model(
    data_yaml: Path,
    weights: str = "yolo11n.pt",
    imgsz: int = 416,
    epochs: int = 80,
    batch: int = 32,
    project_dir: Path = REPO_ROOT / "runs" / "box_train",
    name: str = "box_exp",
    patience: int = 20,
    device: str = "0",
    oblique_45: bool = False,
) -> Path:
    """Train YOLO11n or YOLOv8n on GPU (PC/Colab) with aerial-specific augmentations."""
    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "ultralytics is required to train (run on PC/Colab GPU: pip install ultralytics albumentations)."
        ) from exc

    text = data_yaml.read_text(encoding="utf-8")
    train_rel = next((ln.split(":", 1)[1].strip() for ln in text.splitlines() if ln.startswith("train:")), "images/train")
    train_img_dir = (data_yaml.parent / train_rel)
    train_count = len(_list_images(train_img_dir))
    if train_count < 400:
        print(
            f"[WARNING] Only {train_count} training images found (< 400). "
            "High overfitting risk: collect >= 600 positives across 5+ box colors & 3+ floors, "
            "and watch val/box_loss vs train/box_loss divergence.",
            file=sys.stderr,
        )

    model = YOLO(weights)
    aug_list = build_ultralytics_albumentations()
    train_kwargs: dict[str, Any] = {
        "data": str(data_yaml),
        "imgsz": int(imgsz),
        "epochs": int(epochs),
        "patience": int(patience),
        "batch": int(batch),
        "device": device,
        "project": str(project_dir),
        "name": name,
        "optimizer": "AdamW",
        "lr0": 0.002,
        "lrf": 0.01,
        "cos_lr": True,
        "weight_decay": 0.0005,
        "warmup_epochs": 3.0,
        "degrees": 22.0 if oblique_45 else 180.0,
        "translate": 0.15,
        "scale": 0.60 if oblique_45 else 0.55,
        "shear": 3.0 if oblique_45 else 2.0,
        "perspective": 0.0012 if oblique_45 else 0.0005,
        "flipud": 0.0 if oblique_45 else 0.5,
        "fliplr": 0.5,
        "hsv_h": 0.15 if oblique_45 else 0.25,
        "hsv_s": 0.60,
        "hsv_v": 0.55 if oblique_45 else 0.40,
        "mosaic": 0.70,
        "mixup": 0.10,
        "copy_paste": 0.15,
        "close_mosaic": 12,
        "cache": "ram",
        "workers": 4,
    }
    if aug_list:
        train_kwargs["augmentations"] = aug_list

    results = model.train(**train_kwargs)
    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    if not best_pt.is_file():
        raise FileNotFoundError(f"Training completed, but weights missing at {best_pt}")
    return best_pt


def export_for_pi(
    weights_pt: Path,
    out_dir: Path = REPO_ROOT / "models" / "box_detector",
    imgsz: int | Sequence[int] = 416,
    conf_threshold: float = 0.45,
    iou_threshold: float = 0.45,
    ncnn_threads: int = 3,
    box_class_ids: Sequence[int] = (0,),
    a3_class_ids: Sequence[int] = (),
    int8_ncnn: bool = False,
    half_ncnn: bool = False,
    data_yaml: Path | None = None,
) -> dict[str, Any]:
    """Export trained Ultralytics `.pt` weights into NCNN (first) + ONNX (fallback) + `model_meta.json`.

    Supports square ``imgsz=320`` or rectangular ``imgsz=(256, 320)`` ``(height, width)``.
    """
    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError as exc:
        raise RuntimeError("ultralytics is required to export models.") from exc

    if isinstance(imgsz, (list, tuple)):
        if len(imgsz) == 1:
            in_h = in_w = int(imgsz[0])
            export_imgsz: Any = in_h
        elif len(imgsz) == 2:
            in_h, in_w = int(imgsz[0]), int(imgsz[1])
            export_imgsz = [in_h, in_w]
        else:
            raise ValueError(f"imgsz must be an int or [H, W] pair, got {imgsz!r}")
    else:
        in_h = in_w = int(imgsz)
        export_imgsz = in_h

    out_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale artifacts so YoloNcnnBoxDetector loads cleanly
    for old_ext in ("*.param", "*.bin", "*.onnx"):
        for old_file in out_dir.glob(old_ext):
            old_file.unlink()

    model = YOLO(str(weights_pt))
    ncnn_kwargs: dict[str, Any] = {"format": "ncnn", "imgsz": export_imgsz, "half": bool(half_ncnn)}
    if int8_ncnn:
        ncnn_kwargs["int8"] = True
        ncnn_kwargs["half"] = False
        if data_yaml is not None:
            ncnn_kwargs["data"] = str(data_yaml)

    ncnn_dir = Path(model.export(**ncnn_kwargs))
    param_src = next(iter(sorted(ncnn_dir.glob("*.param"))), None)
    bin_src = next(iter(sorted(ncnn_dir.glob("*.bin"))), None)
    if param_src is None or bin_src is None:
        raise FileNotFoundError(f"NCNN export in {ncnn_dir} did not produce .param + .bin files.")

    param_dst = out_dir / "box_detector.ncnn.param"
    bin_dst = out_dir / "box_detector.ncnn.bin"
    shutil.copy2(param_src, param_dst)
    shutil.copy2(bin_src, bin_dst)

    onnx_exported = Path(model.export(format="onnx", imgsz=export_imgsz, opset=12, simplify=True, dynamic=False))
    onnx_dst = out_dir / "box_detector.onnx"
    shutil.copy2(onnx_exported, onnx_dst)

    in_blob, out_blob = detect_ncnn_blob_names(param_dst)
    meta = {
        "input_size": max(in_h, in_w),
        "input_height": in_h,
        "input_width": in_w,
        "conf_threshold": float(conf_threshold),
        "iou_threshold": float(iou_threshold),
        "box_class_ids": [int(x) for x in box_class_ids],
        "a3_class_ids": [int(x) for x in a3_class_ids],
        "allow_standalone_a3": False,
        "ncnn_threads": int(ncnn_threads),
        "ncnn_fp16": bool(half_ncnn and not int8_ncnn),
        "input_blob": in_blob,
        "output_blob": out_blob,
        "min_box_side_px": None,
        "max_box_side_px": None,
    }
    meta_path = out_dir / "model_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return {
        "param": str(param_dst),
        "bin": str(bin_dst),
        "onnx_fallback": str(onnx_dst),
        "meta": str(meta_path),
        "input_blob": in_blob,
        "output_blob": out_blob,
    }


def evaluate_negative_fp_rate(
    source: Path,
    settings_path: Path = REPO_ROOT / "config" / "settings.json",
    assumed_fps: float = 8.0,
    backend: str = "yolo_ncnn",
    altitude_m: float | None = None,
    confirm_3of5: bool = False,
) -> dict[str, Any]:
    """Measure false positives and FP/min on negative-only footage (zero boxes should be detected)."""
    if cv2 is None:
        raise RuntimeError("OpenCV (cv2) is required.")

    settings = load_settings(settings_path)
    vision_cfg = settings.vision.__class__(
        **{**settings.vision.__dict__, "box_detector_backend": backend}
    )
    detector = create_box_detector(vision_cfg)
    tracker = BoxConfirmationTracker(required_hits=3, window_size=5, max_center_jump_px=vision_cfg.box_track_max_jump_px)
    size_bounds = altitude_box_pixel_bounds(altitude_m) if altitude_m is not None else None

    frames_checked = 0
    raw_fp_frames = 0
    raw_fp_boxes = 0
    confirmed_fp_events = 0
    in_confirmed_event = False

    def _process_frame(frame: Any) -> None:
        nonlocal frames_checked, raw_fp_frames, raw_fp_boxes, confirmed_fp_events, in_confirmed_event
        if frame.shape[1] != 640 or frame.shape[0] != 480:
            frame = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_AREA)
        frames_checked += 1
        cands = detector.detect(frame)
        if size_bounds is not None:
            min_s, max_s, min_a, max_a = size_bounds
            cands = [
                c
                for c in cands
                if min_s <= max(c.bbox[2], c.bbox[3]) <= max_s and min_a <= c.area_px <= max_a
            ]
        if cands:
            raw_fp_frames += 1
            raw_fp_boxes += len(cands)
        if confirm_3of5:
            res = tracker.update(cands)
            if res.confirmed and not in_confirmed_event:
                confirmed_fp_events += 1
                in_confirmed_event = True
            elif not res.confirmed:
                in_confirmed_event = False

    if source.is_dir():
        for img_p in _list_images(source):
            img = cv2.imread(str(img_p))
            if img is not None:
                _process_frame(img)
    elif source.is_file():
        cap = cv2.VideoCapture(str(source))
        try:
            while True:
                ok, frm = cap.read()
                if not ok or frm is None:
                    break
                _process_frame(frm)
        finally:
            cap.release()
    else:
        raise FileNotFoundError(f"Negative source not found: {source}")

    duration_min = max(1e-6, (frames_checked / max(0.1, assumed_fps)) / 60.0)
    return {
        "backend": detector.name,
        "frames": frames_checked,
        "duration_min": round(duration_min, 3),
        "raw_fp_frames": raw_fp_frames,
        "raw_fp_boxes": raw_fp_boxes,
        "raw_fp_per_min": round(raw_fp_frames / duration_min, 2),
        "confirmed_3of5_fp_events": confirmed_fp_events if confirm_3of5 else None,
        "confirmed_fp_per_min": round(confirmed_fp_events / duration_min, 2) if confirm_3of5 else None,
    }


def mine_hard_negatives(
    source: Path,
    out_dir: Path,
    settings_path: Path = REPO_ROOT / "config" / "settings.json",
    backend: str = "yolo_ncnn",
    stride: int = 3,
    min_conf: float = 0.25,
    max_saved: int = 300,
) -> dict[str, int]:
    """Run offline detector over negative/unlabeled footage and collect false positives for retraining."""
    if cv2 is None:
        raise RuntimeError("OpenCV (cv2) is required.")

    settings = load_settings(settings_path)
    vision_cfg = settings.vision.__class__(
        **{**settings.vision.__dict__, "box_detector_backend": backend}
    )
    detector = create_box_detector(vision_cfg)

    img_dir = out_dir / "images"
    lbl_dir = out_dir / "labels"
    rev_dir = out_dir / "review"
    for d in (img_dir, lbl_dir, rev_dir):
        d.mkdir(parents=True, exist_ok=True)

    saved = 0
    scanned = 0

    def _check_and_save(tag: str, frame: Any) -> None:
        nonlocal saved, scanned
        scanned += 1
        if frame.shape[1] != 640 or frame.shape[0] != 480:
            frame = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_AREA)
        hits = [c for c in detector.detect(frame) if c.confidence >= min_conf]
        if not hits:
            return
        saved += 1
        cv2.imwrite(str(img_dir / f"hn_{tag}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (lbl_dir / f"hn_{tag}.txt").write_text("", encoding="utf-8")
        vis = frame.copy()
        for h in hits:
            x, y, w, bh = h.bbox
            cv2.rectangle(vis, (x, y), (x + w, y + bh), (0, 0, 255), 2)
            cv2.putText(vis, f"{h.confidence:.2f}", (x, max(16, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        cv2.imwrite(str(rev_dir / f"hn_{tag}_pred.jpg"), vis)

    if source.is_dir():
        for idx, img_p in enumerate(_list_images(source)):
            if idx % max(1, stride) != 0:
                continue
            img = cv2.imread(str(img_p))
            if img is not None:
                _check_and_save(f"{saved:05d}_{img_p.stem}", img)
            if saved >= max_saved:
                break
    elif source.is_file():
        cap = cv2.VideoCapture(str(source))
        idx = 0
        try:
            while saved < max_saved:
                ok, frm = cap.read()
                if not ok or frm is None:
                    break
                idx += 1
                if (idx - 1) % max(1, stride) != 0:
                    continue
                _check_and_save(f"{source.stem}_{idx:06d}", frm)
        finally:
            cap.release()
    else:
        raise FileNotFoundError(f"Source not found: {source}")

    return {"scanned": scanned, "mined_false_positives": saved}


def _read_proc_cpu_ticks() -> tuple[int, int] | None:
    stat = Path("/proc/stat")
    if not stat.is_file():
        return None
    first = stat.read_text(encoding="utf-8").splitlines()[0].split()
    vals = [int(x) for x in first[1:]]
    idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
    return sum(vals) - idle, sum(vals)


def _read_cpu_temp_c() -> float | None:
    therm = Path("/sys/class/thermal/thermal_zone0/temp")
    if not therm.is_file():
        return None
    try:
        return round(float(therm.read_text(encoding="utf-8").strip()) / 1000.0, 1)
    except ValueError:
        return None


def benchmark_pi_detector(
    settings_path: Path = REPO_ROOT / "config" / "settings.json",
    backend: str = "yolo_ncnn",
    frames: int = 100,
) -> dict[str, Any]:
    """Benchmark detector latency, FPS, CPU load %, and SoC temperature on Raspberry Pi 4."""
    if np is None or cv2 is None:
        raise RuntimeError("NumPy and OpenCV are required for benchmarking.")

    settings = load_settings(settings_path)
    vision_cfg = settings.vision.__class__(
        **{**settings.vision.__dict__, "box_detector_backend": backend}
    )
    detector = create_box_detector(vision_cfg)
    sample = np.full((480, 640, 3), 120, dtype=np.uint8)
    cv2.rectangle(sample, (220, 150), (390, 310), (70, 110, 155), -1)

    for _ in range(5):
        detector.detect(sample)

    cpu_before = _read_proc_cpu_ticks()
    latencies_ms: list[float] = []
    t_start = time.perf_counter()
    for _ in range(max(1, frames)):
        t0 = time.perf_counter()
        detector.detect(sample)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    elapsed_s = max(1e-6, time.perf_counter() - t_start)
    cpu_after = _read_proc_cpu_ticks()

    cpu_pct: float | None = None
    if cpu_before is not None and cpu_after is not None:
        db, dt = cpu_after[0] - cpu_before[0], cpu_after[1] - cpu_before[1]
        if dt > 0:
            cpu_pct = round(100.0 * (db / dt), 1)

    ordered = sorted(latencies_ms)
    p95_idx = min(len(ordered) - 1, int(0.95 * (len(ordered) - 1)))
    return {
        "backend": detector.name,
        "frames": len(ordered),
        "fps": round(len(ordered) / elapsed_s, 2),
        "mean_ms": round(sum(ordered) / len(ordered), 2),
        "p95_ms": round(ordered[p95_idx], 2),
        "max_ms": round(ordered[-1], 2),
        "pi_cpu_percent": cpu_pct,
        "pi_temp_c": _read_cpu_temp_c(),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Offline YOLO box training, mining, and NCNN export pipeline.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ext = sub.add_parser("extract-frames", help="Extract de-duplicated 640x480 frames from video.")
    p_ext.add_argument("--video", type=Path, required=True)
    p_ext.add_argument("--out-dir", type=Path, required=True)
    p_ext.add_argument("--stride", type=int, default=5)
    p_ext.add_argument("--min-diff", type=float, default=4.5)
    p_ext.add_argument("--prefix", type=str, default=None)
    p_ext.add_argument("--max-frames", type=int, default=0)

    p_spl = sub.add_parser("split-dataset", help="Leakage-free session/scene train/val/test split.")
    p_spl.add_argument("--images", type=Path, required=True)
    p_spl.add_argument("--labels", type=Path, required=True)
    p_spl.add_argument("--out-dir", type=Path, required=True)
    p_spl.add_argument("--val-ratio", type=float, default=0.15)
    p_spl.add_argument("--test-ratio", type=float, default=0.10)
    p_spl.add_argument("--seed", type=int, default=42)

    p_dist = sub.add_parser("add-distractors", help="Paste fake tape/label rectangles inside train boxes.")
    p_dist.add_argument("--images", type=Path, required=True)
    p_dist.add_argument("--labels", type=Path, required=True)
    p_dist.add_argument("--prob", type=float, default=0.65)

    p_trn = sub.add_parser("train", help="Train YOLO11n/YOLOv8n offline on PC/Colab GPU.")
    p_trn.add_argument("--data", type=Path, required=True)
    p_trn.add_argument("--weights", type=str, default="yolo11n.pt")
    p_trn.add_argument("--imgsz", type=int, default=416)
    p_trn.add_argument("--epochs", type=int, default=80)
    p_trn.add_argument("--batch", type=int, default=32)
    p_trn.add_argument("--device", type=str, default="0")
    p_trn.add_argument("--name", type=str, default="box_exp")
    p_trn.add_argument("--oblique", action="store_true", help="Use 45-deg forward-camera augmentations (no flipud, +/-22 deg)")

    p_exp = sub.add_parser("export", help="Export best.pt -> NCNN (.param+.bin) + ONNX fallback + model_meta.json.")
    p_exp.add_argument("--weights", type=Path, required=True)
    p_exp.add_argument("--out-dir", type=Path, default=REPO_ROOT / "models" / "box_detector")
    p_exp.add_argument("--imgsz", type=int, nargs="+", default=[416], help="Square int (e.g. 320) or H W pair (e.g. 256 320)")
    p_exp.add_argument("--conf", type=float, default=0.45)
    p_exp.add_argument("--iou", type=float, default=0.45)
    p_exp.add_argument("--threads", type=int, default=3)
    p_exp.add_argument("--half", action="store_true", help="Export NCNN with FP16 weight storage")
    p_exp.add_argument("--int8", action="store_true")
    p_exp.add_argument("--data", type=Path, default=None)

    p_ev = sub.add_parser("eval-fp", help="Compute false positives/min on negative-only footage.")
    p_ev.add_argument("--source", type=Path, required=True)
    p_ev.add_argument("--backend", type=str, default="yolo_ncnn")
    p_ev.add_argument("--fps", type=float, default=8.0)
    p_ev.add_argument("--alt", type=float, default=None)
    p_ev.add_argument("--confirm", action="store_true")

    p_mine = sub.add_parser("mine-negatives", help="Collect FP images + empty .txt labels from unlabeled footage.")
    p_mine.add_argument("--source", type=Path, required=True)
    p_mine.add_argument("--out-dir", type=Path, required=True)
    p_mine.add_argument("--backend", type=str, default="yolo_ncnn")
    p_mine.add_argument("--stride", type=int, default=3)
    p_mine.add_argument("--min-conf", type=float, default=0.25)

    p_bm = sub.add_parser("benchmark-pi", help="Measure FPS, latency, and Pi CPU% for yolo_ncnn / hybrid.")
    p_bm.add_argument("--backend", type=str, default="yolo_ncnn")
    p_bm.add_argument("--frames", type=int, default=100)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.cmd == "extract-frames":
        res = extract_frames_from_video(
            args.video, args.out_dir, stride=args.stride, min_diff=args.min_diff,
            prefix=args.prefix, max_frames=args.max_frames,
        )
    elif args.cmd == "split-dataset":
        res = build_session_splits(
            args.images, args.labels, args.out_dir, val_ratio=args.val_ratio, test_ratio=args.test_ratio, seed=args.seed,
        )
    elif args.cmd == "add-distractors":
        res = {"modified_images": paste_synthetic_label_distractors(args.images, args.labels, prob=args.prob)}
    elif args.cmd == "train":
        best = train_yolo_box_model(
            args.data, weights=args.weights, imgsz=args.imgsz, epochs=args.epochs, batch=args.batch,
            device=args.device, name=args.name, oblique_45=args.oblique,
        )
        res = {"best_weights": str(best)}
    elif args.cmd == "export":
        imgsz_arg: Any = args.imgsz[0] if len(args.imgsz) == 1 else tuple(args.imgsz)
        res = export_for_pi(
            args.weights, out_dir=args.out_dir, imgsz=imgsz_arg, conf_threshold=args.conf,
            iou_threshold=args.iou, ncnn_threads=args.threads, int8_ncnn=args.int8,
            half_ncnn=args.half, data_yaml=args.data,
        )
    elif args.cmd == "eval-fp":
        res = evaluate_negative_fp_rate(
            args.source, assumed_fps=args.fps, backend=args.backend, altitude_m=args.alt, confirm_3of5=args.confirm,
        )
    elif args.cmd == "mine-negatives":
        res = mine_hard_negatives(
            args.source, args.out_dir, backend=args.backend, stride=args.stride, min_conf=args.min_conf,
        )
    elif args.cmd == "benchmark-pi":
        res = benchmark_pi_detector(backend=args.backend, frames=args.frames)
    else:
        raise SystemExit(2)

    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
