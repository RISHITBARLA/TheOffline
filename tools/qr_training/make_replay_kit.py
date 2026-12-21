"""Reproduce the supplied synthetic fixtures with seed 426, without extracting or executing the kit."""
import argparse
import io
import json
import math
import random
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from reportlab.graphics.barcode import qrencoder


def symbol(payload, version):
    qr = qrencoder.QRCode(version, qrencoder.QRErrorCorrectLevel.M)
    qr.addData(payload)
    qr.make()
    pixels = 255 * (1 - np.pad(np.array(qr.modules, dtype=int), 4))
    return Image.fromarray(pixels.astype("uint8")).resize((512, 512), Image.Resampling.NEAREST)


def project(scene, code, corners):
    matrix, target = [], []
    for (x, y), (u, v) in zip(corners, [(0, 0), (512, 0), (512, 512), (0, 512)]):
        matrix.extend([[x, y, 1, 0, 0, 0, -x*u, -y*u], [0, 0, 0, x, y, 1, -x*v, -y*v]])
        target.extend([u, v])
    coeffs = np.linalg.solve(matrix, target)
    patch = code.convert("LA").transform(scene.size, Image.Transform.PERSPECTIVE, coeffs, Image.Resampling.BILINEAR)
    scene.paste(patch.getchannel(0), mask=patch.getchannel(1))


def png(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def generate(dest):
    rng = random.Random(426)
    manifest = []
    with ZipFile(dest, "x", compression=ZIP_DEFLATED) as archive:
        for i in range(100):
            archive.writestr(f"cards/{i:02}.png", png(symbol(f"{i:02}", 1)))
        for i in range(600):
            split = "train" if i < 420 else "val" if i < 510 else "test"
            payload = f"{i//6:02}" if i % 6 < 4 else {4: "A7", 10: "123"}.get(i % 12)
            version = rng.choice([1, 2, 3])
            scene = Image.new("L", (640, 480), rng.randint(45, 180))
            draw = ImageDraw.Draw(scene)
            for _ in range(40):
                x, y = rng.randrange(640), rng.randrange(480)
                draw.rectangle((x, y, x+rng.randrange(5, 100), y+rng.randrange(5, 65)), rng.randrange(30, 200))
            side, x, y = rng.randint(38, 205), rng.randint(202, 438), rng.randint(150, 307)
            angle = rng.randint(32, 68)
            height = side * math.sin(math.radians(angle))
            z, tilt = rng.uniform(.02, .13), rng.randint(-12, 12)
            points = [(x+u*side*(1+2*w*z)+w*tilt, y+w*height+u*tilt)
                      for u, w in [(-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5)]]
            label = ""
            if payload:
                project(scene, symbol(payload, version).rotate(90*(i % 4)), points)
                lo, hi = np.min(points, axis=0), np.max(points, axis=0)
                xywh = np.r_[(lo+hi)/2, hi-lo] / [640, 480, 640, 480]
                label = "0 " + " ".join(f"{v:.7f}" for v in xywh) + "\n"
            blur = rng.choice([0, .4, .8, 1.3, 2.0])
            name = f"images/{split}/s{i:04}.png"
            archive.writestr(name, png(scene.filter(ImageFilter.GaussianBlur(blur))))
            archive.writestr(f"labels/{split}/s{i:04}.txt", label)
            manifest.append(json.dumps(dict(image=name, payload=payload, valid=i % 6 < 4, angle_proxy_deg=angle,
                                            blur_sigma=blur, version=version if payload else None,
                                            corners_with_border=points if payload else [])))
        archive.writestr("manifest.jsonl", "\n".join(manifest) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    generate(parser.parse_args().dest)
