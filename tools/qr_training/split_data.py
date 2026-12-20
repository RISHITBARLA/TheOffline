import csv
import hashlib
import json
import re
from uuid import uuid4

import cv2
import yaml

from .fetch_datasets import ROOT


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def bounds(image, xywh, padding=0.15):
    x, y, w, h = xywh
    if (
        min(w, h) <= 0
        or min(x, y) < 0
        or x + w > image.shape[1]
        or y + h > image.shape[0]
    ):
        raise ValueError(xywh)
    return (
        max(0, x - round(w * padding)),
        max(0, y - round(h * padding)),
        min(image.shape[1], x + w + round(w * padding)),
        min(image.shape[0], y + h + round(h * padding)),
    )


def build():
    dest = ROOT / ("split-" + uuid4().hex[:12])
    dest.mkdir()
    hashes = {}
    seen = {}

    def check(img, split):
        digest = hashlib.sha256(img.tobytes()).hexdigest()
        if digest in seen:
            raise ValueError(f"Repeated frame in {seen[digest]} and {split}")
        seen[digest] = split

    def save(phase, split, name, img, label):
        check(img, split)
        for kind, ext in [("images", ".png"), ("labels", ".txt")]:
            path = dest / phase / kind / split / (name + ext)
            path.parent.mkdir(parents=True, exist_ok=True)
            data = (
                label.encode()
                if kind == "labels"
                else cv2.imencode(".png", img)[1].tobytes()
            )
            path.write_bytes(data)
            hashes[str(path.relative_to(dest))] = hashlib.sha256(data).hexdigest()

    for row in read(ROOT / "synthetic/frames.csv"):
        path = ROOT / "synthetic" / row["file"]
        split = "train" if int(row["background"]) % 5 else "val"
        save(
            "pre",
            split,
            path.stem,
            cv2.imread(str(path)),
            path.with_suffix(".txt").read_text(),
        )
    for path in sorted((ROOT / "public").glob("*.png")):
        save(
            "pre",
            "train",
            path.stem,
            cv2.imread(str(path)),
            path.with_suffix(".txt").read_text(),
        )

    real = read(ROOT / "flight.csv") if (ROOT / "flight.csv").exists() else []
    sessions = sorted({r["session"] for r in real})
    registry = ROOT / "sessions.json"
    assignments = json.loads(registry.read_text()) if registry.exists() else {}
    for session in sessions:
        if session not in assignments:
            assignments[session] = next(
                (s for s in ("test", "val") if s not in assignments.values()), "train"
            )
    if sessions:
        registry.write_text(json.dumps(assignments, indent=2))
        if "test" not in {assignments[s] for s in sessions}:
            raise ValueError("Previously reserved test session missing")
    for row in real:
        split = assignments[row["session"]]
        row["split"] = split
        if not re.fullmatch("[0-9]{2}", row["truth"]) or not (
            0 < float(row["altitude"]) < 1000 and 0 < float(row["ppm"]) < 1000
        ):
            raise ValueError(row["file"])
        img = cv2.imread(row["file"])
        check(img, split)
        row["sha256"] = hashlib.sha256(img.tobytes()).hexdigest()
        left, top, right, bottom = bounds(img, list(map(int, row["box"].split())))
        crop = img[top:bottom, left:right]
        if split == "test":
            if crop.shape != img.shape:
                check(crop, split)
            continue
        x, y, w, h = map(int, row["qr"].split())
        x, y = x - left, y - top
        bounds(crop, (x, y, w, h), 0)
        height, width = crop.shape[:2]
        label = (
            f"0 {(x + w / 2) / width} {(y + h / 2) / height} {w / width} {h / height}"
        )
        if crop.shape == img.shape:
            del seen[row["sha256"]]
        save("fine", split, row["sha256"], crop, label)
    (dest / "real.json").write_text(json.dumps(real, indent=2))
    (dest / "frames.csv").write_bytes((ROOT / "synthetic/frames.csv").read_bytes())
    for phase in ("pre", "fine"):
        base = dest / phase
        if (base / "images/train").exists() and (base / "images/val").exists():
            (dest / f"{phase}.yaml").write_text(
                yaml.safe_dump(
                    {
                        "path": base.as_posix(),
                        "train": "images/train",
                        "val": "images/val",
                        "names": ["qr"],
                    }
                )
            )
    (dest / "hashes.json").write_text(json.dumps(hashes, indent=2))
    (ROOT / "current.txt").write_text(dest.name)
    print(dest, assignments, len(hashes) // 2, "training and validation images")


if __name__ == "__main__":
    build()
