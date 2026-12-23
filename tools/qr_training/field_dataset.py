"""Check kit annotations or build independent, session-grouped real YOLO detection sets."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np


def labels(text):
    boxes = []
    for line in text.splitlines():
        if not line.strip():
            continue
        cls, *values = line.split()
        if cls != "0" or len(values) != 4:
            raise ValueError("Expected class 0 and normalized x y w h")
        x, y, w, h = map(float, values)
        if (not all(map(math.isfinite, (x, y, w, h))) or min(w, h) <= 0
                or min(x-w/2, y-h/2) < -1e-6 or max(x+w/2, y+h/2) > 1+1e-6):
            raise ValueError(f"Invalid YOLO bounds {line}")
        boxes.append((x, y, w, h))
    return boxes


def check_pixels(image, seen, name):
    if image is None:
        raise ValueError(f"Unreadable image {name}")
    digest = hashlib.sha256(image.tobytes()).hexdigest()
    if digest in seen:
        raise ValueError(f"Duplicate pixels in {name} and {seen[digest]}")
    seen[digest] = name
    return digest


def validate_kit(path):
    seen, counts = {}, Counter()
    with ZipFile(path) as z:
        for line in z.read("manifest.jsonl").splitlines():
            item = json.loads(line)
            name = item["image"]
            image = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_GRAYSCALE)
            check_pixels(image, seen, name)
            boxes = labels(z.read(name.replace("images/", "labels/")[:-4]+".txt").decode())
            corners = item["corners_with_border"]
            payload = item["payload"]
            valid = isinstance(payload, str) and len(payload) == 2 and payload.isascii() and payload.isdigit()
            if (image.shape != (480, 640) or item["valid"] != valid or len(boxes) != int(payload is not None)
                    or len(corners) != 4*len(boxes)):
                raise ValueError(f"Label mismatch in {name}")
            if boxes:
                lo, hi = np.min(corners, axis=0), np.max(corners, axis=0)
                truth = np.r_[(lo+hi)/2, hi-lo] / [640, 480, 640, 480]
                if not np.allclose(boxes[0], truth, atol=1e-6):
                    raise ValueError(f"QR border mismatch in {name}")
            counts[name.split("/")[1]] += 1
    if counts != {"train": 420, "val": 90, "test": 90}:
        raise ValueError(f"Unexpected partition counts {counts}")
    return dict(counts)


def split_sessions(rows):
    sessions = sorted({row["session_id"] for row in rows})
    if "" in sessions or len(sessions) < 3:
        raise ValueError("At least three complete sessions required")
    if any(r.get("split") for r in rows):
        assigned = {}
        for r in rows:
            split, session = r["split"], r["session_id"]
            if split not in ("train", "val", "test") or assigned.setdefault(session, split) != split:
                raise ValueError("Missing split or session leakage")
        if len(set(assigned.values())) != 3:
            raise ValueError("All three splits required")
        return assigned
    random.Random(426).shuffle(sessions)
    n = max(1, round(.15 * len(sessions)))
    return {session: "test" if i < n else "val" if i < 2*n else "train"
            for i, session in enumerate(sessions)}


def build(index, out, task):
    with index.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assignments = split_sessions(rows)
    prints = {}
    for row in rows:
        if "print_id" in row:
            label = row["print_id"].strip()
            split = assignments[row["session_id"]]
            if not label or prints.setdefault(label, split) != split:
                raise ValueError("Missing print ID or print leakage")
    seen, ids, stamps, checked = {}, set(), set(), []
    for r in rows:
        session = r["session_id"]
        key = session, r["frame_id"]
        stamp = session, r["stream"], int(r["capture_time_ns"])
        if not key[1] or key in ids or stamp in stamps or stamp[-1] < 0:
            raise ValueError(f"Invalid or repeated capture {key}")
        ids.add(key)
        stamps.add(stamp)
        source = index.parent / r["image_path"]
        image = cv2.imread(str(source))
        digest = check_pixels(image, seen, source)
        visible = r[task+"_visible"].lower()
        if task == "qr" and "corners" in r:
            from vision.drone_qr import checked_quad
            if not all(r[k].strip() for k in ("blur", "quality", "payload")):
                raise ValueError(f"Incomplete manual annotation {source}")
            text = ""
            if visible in {"1","true"}:
                points = checked_quad(json.loads(r["corners"]), image.shape)
                if points is None or r["payload"] == "NONE":
                    raise ValueError(f"Invalid QR corners or payload {source}")
                lo, hi = points.min(0), points.max(0)
                box = np.r_[(lo+hi)/2, hi-lo] / (image.shape[1::-1]*2)
                text = "0 " + " ".join(map(str, box))
                r["short_px"] = float(np.linalg.norm(points-np.roll(points,1,axis=0),axis=1).min())
            elif r["corners"].strip():
                raise ValueError(f"Unexpected corners for negative {source}")
            r["pixel_sha256"] = digest
        else:
            text = (index.parent / r[task+"_label_path"]).read_text(encoding="utf8")
        if (image.shape[1::-1] != (int(r["width"]), int(r["height"]))
                or visible not in {"0", "1", "true", "false"}
                or bool(labels(text)) != (visible in {"1", "true"})):
            raise ValueError(f"Dimension or visibility mismatch {source}")
        checked.append((assignments[session], source, digest, text))
    out.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for split, source, digest, text in checked:
        for folder, ext, data in (("images", ".png", cv2.imencode(".png", cv2.imread(str(source)))[1].tobytes()),
                                  ("labels", ".txt", text.encode())):
            path = out / folder / split / (digest + ext)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            hashes[path.relative_to(out).as_posix()] = hashlib.sha256(data).hexdigest()
    if task == "qr" and "corners" in rows[0]:
        (out / "truth.json").write_text(json.dumps(rows,indent=2),encoding="utf8")
    config = dict(path=out.resolve().as_posix(), train="images/train", val="images/val", test="images/test",
                  names=["cache_box" if task == "box" else "qr"])
    for name, obj in (("sessions.json", assignments), ("hashes.json", hashes), (task+".yaml", config)):
        (out / name).write_text(json.dumps(obj, indent=2), encoding="utf8")
    return dict(Counter(s for s, *_ in checked))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--task", choices=["qr", "box"])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.input.suffix.lower() == ".zip":
        print(validate_kit(args.input))
    elif args.task and args.out:
        print(build(args.input, args.out, args.task))
    else:
        parser.error("For field.csv provide --task and --out")


if __name__ == "__main__":
    main()
