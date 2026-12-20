import argparse
import hashlib
import os
import shutil
from pathlib import Path

from .fetch_datasets import ROOT

os.environ.setdefault("YOLO_OFFLINE", "true")
from ultralytics import YOLO


class ScaleRange(float):
    """Ultralytics samples uniform(1-scale, 1+scale)."""

    def __rsub__(self, value):
        return value - 0.7

    def __radd__(self, value):
        return value + 0.5


def set_scale(trainer):
    from ultralytics.data.augment import RandomPerspective

    def visit(transform):
        if isinstance(transform, RandomPerspective):
            transform.scale = ScaleRange(0.5)
        for child in getattr(transform, "transforms", []) or []:
            visit(child)
        if getattr(transform, "pre_transform", None) is not None:
            visit(transform.pre_transform)

    visit(trainer.train_loader.dataset.transforms)


def train(dataset, phase, size, weights, args):
    model = YOLO(str(weights))
    model.add_callback("on_train_epoch_start", set_scale)
    model.train(
        data=str(dataset / f"{phase}.yaml"),
        project=str(dataset / "runs"),
        name=f"{phase}{size}",
        device=args.device,
        imgsz=size,
        batch=args.batch or (8 if size == 320 else 4),
        workers=0,
        epochs=args.epochs,
        patience=12,
        amp=True,
        seed=42,
        deterministic=True,
        optimizer="AdamW",
        lr0=0.001 if phase == "pre" else 0.0001,
        flipud=0.0,
        degrees=25.0,
        perspective=0.0004,
        scale=0.5,
        hsv_v=0.55,
        mosaic=1.0,
        close_mosaic=10,
        plots=False,
        cache="ram",
        verbose=False,
    )
    best = Path(model.trainer.best)
    for path in [
        dataset / "hashes.json",
        dataset / f"{phase}.yaml",
        best.parent.parent / "args.yaml",
        best.parent.parent / "results.csv",
        Path(__file__),
    ]:
        shutil.copy2(path, best.parent)
    (best.parent / "input.sha256").write_text(
        hashlib.sha256(Path(weights).read_bytes()).hexdigest()
    )
    print("Checkpoint", best)
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, choices=range(80, 121), default=80)
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int)
    parser.add_argument("--sizes", type=int, nargs="+", default=[320, 640])
    args = parser.parse_args()
    dataset = ROOT / (ROOT / "current.txt").read_text()
    for size in args.sizes:
        best = train(dataset, "pre", size, Path("yolo11n.pt").resolve(), args)
        if (dataset / "fine.yaml").exists():
            train(dataset, "fine", size, best, args)
        else:
            print("No real training/validation pair. Skipping fine-tuning.")


if __name__ == "__main__":
    main()
