import argparse
import csv
import json
import math
import random
import re
from pathlib import Path

import cv2
import numpy as np
import qrcode

from tools.fetch_and_build_box_dataset import _make_surface_background

from .fetch_datasets import ROOT


def payloads():
    rule = json.loads(Path("config/qr_rule.json").read_text())
    sample = rule["example_payload"]
    match = re.fullmatch(rule["regex"], sample)
    start, end = match.span(rule["capture_group"])
    digits = [f"{i:02}" for i in range(100)]
    variants = [sample[:start] + d + sample[end:] for d in digits]
    return (
        list(dict.fromkeys(digits + variants))
        + ["7", "123456", "SHIP TO DEPOT", "https://a.co"] * 4
    )


def render(bg, payload, args, rng, index):
    length, width, height = np.array(args.box_cm) / 100
    side = args.sheet_cm / 100
    pitch = math.radians(rng.uniform(35, 55))
    sin, cos = math.sin(pitch), math.cos(pitch)
    altitude = rng.choice([2, 3, 4, 5, 7, 9])
    distance = (altitude - height) / sin
    native = 1948 * side * sin / distance / 29
    # Simulate extra sampling scales separately from native camera geometry.
    ppm = (
        native
        if index % 4 == 0
        else rng.uniform(2, 4)
        if index % 4 != 1
        else rng.uniform(1.5, 8)
    )
    if not args.native_extremes:
        ppm = min(8.0, max(1.5, ppm))
    scale = ppm * 29 / (side * sin)
    size = int(scale * (math.hypot(length, width) + height) * rng.uniform(1.1, 1.5))
    image = cv2.resize(bg, (size, size))
    angle = rng.uniform(-math.pi, math.pi)
    rotation = np.array(
        [[math.cos(angle), math.sin(angle)], [-math.sin(angle), math.cos(angle)]]
    )
    center = size * np.array([rng.uniform(0.45, 0.55), 0.46])

    def quad(w, h, z=0):
        x, y = (
            np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [w / 2, h / 2] @ rotation
        ).T
        depth = distance - y * cos + z * sin
        return np.float32(
            center
            + scale
            * distance
            * np.column_stack((x, y * sin + z * cos))
            / depth[:, None]
        )

    top = quad(length, width)
    base = quad(length, width, height)
    hull = cv2.convexHull(np.int32(np.vstack([top, base])))
    cv2.fillConvexPoly(image, hull, (55, 89, 125))
    cv2.fillConvexPoly(image, np.int32(top), (100, 150, 194))
    label = ""
    if payload:
        qr = qrcode.QRCode(
            version=1, border=4, error_correction=qrcode.constants.ERROR_CORRECT_L
        )
        qr.add_data(payload)
        qr.make(fit=False)
        patch = np.uint8(qr.get_matrix())
        patch = cv2.resize(
            255 - patch * 255, (290, 290), interpolation=cv2.INTER_NEAREST
        )
        if rng.random() < 0.25:
            cv2.line(
                patch, (0, 100), (289, rng.randrange(290)), 185, rng.randint(3, 14)
            )
        if rng.random() < 0.3:
            for _ in range(12):
                cv2.circle(
                    patch,
                    (rng.randrange(290), rng.randrange(290)),
                    rng.randint(1, 5),
                    95,
                    -1,
                )
            patch = np.array(
                [
                    np.roll(row, round(3 * math.sin(y / 17)))
                    for y, row in enumerate(patch)
                ]
            )
        transform = cv2.getPerspectiveTransform(
            np.float32([[0, 0], [290, 0], [290, 290], [0, 290]]), quad(side, side)
        )
        cv2.warpPerspective(
            cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR),
            transform,
            (size, size),
            dst=image,
            borderMode=cv2.BORDER_TRANSPARENT,
        )
        points = quad(side * 21 / 29, side * 21 / 29) / size
        label = "0 " + " ".join(
            map(str, [*((points.min(0) + points.max(0)) / 2), *np.ptp(points, axis=0)])
        )
    elif index % 3 == 1:
        cv2.rectangle(
            image, (size // 3, size // 3), (2 * size // 3, size // 2), (255,) * 3, -1
        )
        cv2.putText(image, "EXP", (size // 3, size // 2), 0, size / 220, (0,) * 3, 2)
    elif index % 3 == 2:
        image = cv2.resize(bg, (size, size))
        for x, y in [(3, 3), (3, 6), (6, 3), (6, 6)]:
            cv2.line(
                image,
                (x * size // 10, y * size // 10),
                (x * size // 10, (y + 2) * size // 10),
                (40,) * 3,
                4,
            )
        cv2.rectangle(
            image,
            (size * 3 // 10, size // 4),
            (size * 6 // 10, size * 6 // 10),
            (43, 84, 104),
            -1,
        )
        cv2.rectangle(
            image,
            (size * 3 // 10, size // 8),
            (size * 6 // 10, size // 3),
            (30, 55, 80),
            -1,
        )
    img = image.astype(float)
    if rng.random() < 0.4:
        img[:, : size // 2] *= 0.6
    if rng.random() < 0.25:
        y, x = np.indices((size, size))
        img += (
            180
            * np.exp(
                -((x - rng.random() * size) ** 2 + (y - size / 2) ** 2)
                / (0.03 * size**2)
            )[:, :, None]
        )
    img = (img - 128) * rng.uniform(0.5, 1.35) + rng.uniform(95, 175)
    sigma = rng.uniform(0.2, 1.35)
    motion = rng.randint(1, 5)
    img = cv2.GaussianBlur(img, (0, 0), sigma)
    img = cv2.blur(img, (motion, 1)) + np.random.normal(
        0, rng.uniform(1, 10), img.shape
    )
    return (
        np.uint8(img.clip(0, 255)),
        label,
        [payload, ppm, native, altitude, sigma, motion],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sheet-cm", type=float, default=29.7)
    parser.add_argument("--box-cm", type=float, nargs=3, required=True)
    parser.add_argument("--count", type=int, default=1200)
    parser.add_argument("--native-extremes", action="store_true", help="Keep out-of-range native camera samples")
    args = parser.parse_args()
    if min(args.box_cm[:2]) < args.sheet_cm or not 0 < args.box_cm[2] < 200:
        parser.error("Check box dimensions and sheet fit")
    out = ROOT / "synthetic"
    out.mkdir(exist_ok=True, parents=True)
    rng = random.Random(42)
    np.random.seed(42)
    codes = payloads()
    with (out / "frames.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["file", "background", "payload", "ppm", "native_ppm", "altitude", "sigma", "motion"]
        )
        n = 0
        for i in range(args.count):
            if i % 8 == 0:
                bg = _make_surface_background(
                    rng.choice(["tile", "concrete", "grass", "sand", "carpet"]), rng
                )
            code = "" if i % 5 == 4 else codes[n % len(codes)]
            n += bool(code)
            image, label, meta = render(bg, code, args, rng, i)
            path = out / f"s{i:06}.jpg"
            if not cv2.imwrite(
                str(path), image, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(50, 98)]
            ):
                raise OSError(path)
            path.with_suffix(".txt").write_text(label)
            writer.writerow([path.name, i // 8, *meta])


if __name__ == "__main__":
    main()
