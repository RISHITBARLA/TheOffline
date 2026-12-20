"""Time only QR detection, using existing image crops with no camera or flight process."""

import argparse
import os
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("crops", type=Path)
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args()
    os.sched_setaffinity(0, {1, 2, 3})
    import cv2

    from core.config_loader import load_settings
    from vision.qr_locator import QRLocator

    cv2.setNumThreads(1)
    locator = QRLocator(
        load_settings("config/settings.json").vision, enabled=True, model=args.model
    )
    paths = [
        p
        for p in sorted(args.crops.iterdir())
        if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    ]
    images = [cv2.imread(str(p)) for p in paths[:32]]
    if not images or any(im is None for im in images) or args.iterations < 1:
        parser.error("Need readable crops and positive iterations")
    for _ in range(5):
        locator.detect(images[0])
    start, cpu = time.perf_counter(), time.process_time()
    for i in range(args.iterations):
        locator.detect(images[i % len(images)])
    elapsed = time.perf_counter() - start
    print(
        locator.backend.name,
        "ms/crop",
        1000 * elapsed / args.iterations,
        "CPU % (100 per core)",
        100 * (time.process_time() - cpu) / elapsed,
    )


if __name__ == "__main__":
    main()
