"""Evaluate immutable test frames or explicitly marked synthetic validation crops."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2

from core.config_loader import load_settings
from mission.qr_payload_parser import (
    QRPayloadParseError,
    extract_two_digit_code,
    load_qr_rule,
)
from vision.qr_scanner import QRScanner

from .fetch_datasets import ROOT
from .split_data import read


def bucket(ppm):
    return "<2" if ppm < 2 else "2-3" if ppm < 3 else "3-4" if ppm <= 4 else ">4"


def stats(rows):
    n = len(rows)
    return {
        "n": n,
        "success": sum(r["correct"] for r in rows) / n,
        "false_decode": sum(r["wrong"] for r in rows) / n,
        "ms": sum(r["ms"] for r in rows) / n,
    }


def sustained(rows, field, reverse=False):
    limit = None
    for value in sorted({r[field] for r in rows}, reverse=reverse):
        if stats([r for r in rows if r[field] == value])["success"] < 0.95:
            break
        limit = value
    return limit


def report(rows, out):
    summary = []
    for mode in sorted({r["mode"] for r in rows}):
        group = [r for r in rows if r["mode"] == mode]
        for field in ["mode", "altitude", "bucket"]:
            for value in sorted({r[field] for r in group}):
                sub = [r for r in group if r[field] == value]
                summary.append(dict(mode=mode, field=field, value=value, **stats(sub)))
        print(mode, stats(group))
        if not mode.startswith("synthetic"):
            highest = sustained(group, "altitude")
            print(
                "95% measured altitude range (lowest, highest sustained through descent), minimum ppm:",
                (min(r["altitude"] for r in group), highest) if highest else None,
                sustained(group, "ppm", True),
            )
    for name, data in [
        ("summary", summary),
        ("frames", rows),
        ("wrong", [r for r in rows if r["wrong"]]),
    ]:
        with (out / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list((data or rows)[0]))
            writer.writeheader()
            writer.writerows(data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--synthetic-val", action="store_true")
    parser.add_argument("--detected-box", action="store_true")
    parser.add_argument("--split", choices=["test", "val"], default="test")
    args = parser.parse_args()
    dataset = ROOT / (ROOT / "current.txt").read_text()
    real = json.loads((dataset / "real.json").read_text())
    frames = [r for r in real if r["split"] == args.split]
    if args.synthetic_val:
        frames = [
            dict(r, truth=r["payload"])
            for r in read(dataset / "frames.csv")
            if int(r["background"]) % 5 == 0 and len(r["payload"]) == 2
        ]
    if not frames:
        parser.error("No eligible frames for this split")
    from vision.box_detection import YoloNcnnBoxDetector
    from vision.qr_locator import QRLocator, crop_box, locate_decode

    cfg = load_settings("config/settings.json").vision
    locator = QRLocator(cfg, enabled=True, model=args.model)
    print("Backend", locator.backend.name)
    detector = YoloNcnnBoxDetector(cfg) if args.detected_box else None
    scanner = QRScanner(cfg)
    rule = load_qr_rule()
    rows = []
    for row in frames:
        if args.synthetic_val:
            image = cv2.imread(
                str(dataset / "pre/images/val" / Path(row["file"]).with_suffix(".png"))
            )
            modes = ["synthetic_crop", "synthetic_locator"]
            box = image
        else:
            image = cv2.imread(row["file"])
            if hashlib.sha256(image.tobytes()).hexdigest() != row["sha256"]:
                raise ValueError("Changed test image")
            modes = ["full", "crop", "locator"]
            crop_start = perf_counter()
            if detector:
                candidates = detector.detect(image)
                bbox = candidates[0].bbox if candidates else None
            else:
                bbox = tuple(map(int, row["box"].split()))
            box = crop_box(image, bbox) if bbox else None
            crop_ms = (perf_counter() - crop_start) * 1000
        for mode in modes:
            start = perf_counter()
            result = None
            if mode == "full":
                result = scanner.scan_frame(image)
            elif box is not None:
                result = (
                    locate_decode(box, locator, scanner)
                    if mode.endswith("locator")
                    else scanner.scan_frame(box)
                )
            ms = (perf_counter() - start) * 1000
            if not args.synthetic_val and mode != "full":
                ms += crop_ms
            try:
                answer = (
                    extract_two_digit_code(result.payload, rule).two_digit_code
                    if result
                    else ""
                )
            except QRPayloadParseError:
                answer = ""
            ppm = float(row["ppm"])
            rows.append(
                {
                    "file": row["file"],
                    "mode": mode,
                    "altitude": float(row["altitude"]),
                    "ppm": ppm,
                    "bucket": bucket(ppm),
                    "truth": row["truth"],
                    "answer": answer,
                    "correct": answer == row["truth"],
                    "wrong": bool(answer and answer != row["truth"]),
                    "ms": ms,
                }
            )
    split = "synthetic" if args.synthetic_val else args.split
    out = args.model.parent / (
        args.model.name
        + "-"
        + split
        + ("-detected" if detector else "-fixed")
        + "-"
        + locator.backend.name
    )
    out.mkdir(exist_ok=True)
    report(rows, out)


if __name__ == "__main__":
    main()
