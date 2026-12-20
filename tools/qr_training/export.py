"""Package native NCNN weights and the OpenCV fallback for the existing detector."""

import argparse
import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("YOLO_OFFLINE", "true")
from ultralytics import YOLO


def export(weights, size):
    out = weights.parent / f"qr{size}"
    out.mkdir(exist_ok=True)
    cwd = Path.cwd()
    try:
        os.chdir(weights.parent)
        ncnn = Path(
            YOLO(str(weights)).export(
                format="ncnn", imgsz=size, half=True, device="cpu"
            )
        )
        onnx = Path(
            YOLO(str(weights)).export(format="onnx", imgsz=size, opset=12, device="cpu")
        )
        for ext in ("param", "bin"):
            shutil.copy2(next(ncnn.glob("*." + ext)), out / f"qr.{ext}")
        shutil.copy2(onnx, out / "qr.onnx")
        for name in ("args.yaml", "results.csv", "hashes.json"):
            shutil.copy2(weights.parent / name, out)
        (out / "model_meta.json").write_text(
            json.dumps(
                {
                    "input_size": size,
                    "box_class_ids": [0],
                    "ncnn_threads": 3,
                    "ncnn_fp16": True,
                    "conf_threshold": 0.25,
                },
                indent=2,
            )
        )
        print(out)
    finally:
        os.chdir(cwd)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("weights", type=Path)
    parser.add_argument("size", type=int, choices=[320, 640])
    args = parser.parse_args()
    export(args.weights.resolve(), args.size)
