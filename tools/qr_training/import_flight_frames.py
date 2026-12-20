"""One immediate directory per flight. Edit proposals in CSV before splitting."""

import argparse
import csv
from pathlib import Path

import cv2

from core.config_loader import load_settings
from vision.qr_scanner import QRScanner

from .fetch_datasets import ROOT


def select(image, title, proposal=None):
    view = image.copy()
    if proposal:
        x, y, w, h = proposal
        cv2.rectangle(view, (x, y), (x + w, y + h), (0, 255, 0), 2)
    scale = min(1, 1200 / image.shape[1], 750 / image.shape[0])
    box = cv2.selectROI(title, cv2.resize(view, None, fx=scale, fy=scale))
    cv2.destroyWindow(title)
    return [round(v / scale) for v in box] if box[2] else proposal


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--interactive", action="store_true")
    args = parser.parse_args()
    scanner = QRScanner(load_settings("config/settings.json").vision)
    ROOT.mkdir(parents=True, exist_ok=True)
    target = ROOT / "flight.csv"
    seen = set()
    if target.exists():
        with target.open() as stream:
            seen = {row["file"] for row in csv.DictReader(stream)}
    with target.open("a", newline="") as stream:
        writer = csv.writer(stream)
        if not target.stat().st_size:
            writer.writerow(
                ["file", "session", "proposal", "truth", "altitude", "ppm", "box", "qr"]
            )
        for path in sorted(args.folder.resolve().rglob("*")):
            if (
                path.suffix.lower() not in (".png", ".jpg", ".jpeg")
                or str(path) in seen
            ):
                continue
            session = path.relative_to(args.folder.resolve()).parts
            if len(session) < 2:
                raise ValueError("Place frames under a session directory")
            image = cv2.imread(str(path))
            result = scanner.scan_frame(image)
            qr = result.bbox if result else None
            box = None
            truth = altitude = ppm = ""
            if args.interactive:
                print(path)
                box = select(image, "Select cardboard box")
                qr = select(image, "Select QR or cancel to retain green proposal", qr)
                truth = input("Independent two-digit truth: ")
                altitude = input("Altitude m: ")
                ppm = input("Measured short edge pixels / 21: ")
            writer.writerow(
                [
                    path,
                    session[0],
                    result.payload if result else "",
                    truth,
                    altitude,
                    ppm,
                    " ".join(map(str, box or [])),
                    " ".join(map(str, qr or [])),
                ]
            )
            stream.flush()


if __name__ == "__main__":
    main()
