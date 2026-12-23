"""Deterministic grouped QR crop benchmark. Payload metadata stays outside YOLO."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import qrcode

from .fetch_datasets import ROOT
from .field_dataset import labels

CONDITIONS = "clear small motion defocus perspective rotation contrast glare shadow occlusion lowres clutter glimpse".split()
DEFAULT = ROOT / "horizontal"


def scene(rng, kind, payload):
    size = 320
    bg = cv2.resize(rng.integers(45, 221, (12, 12), dtype=np.uint8), (size, size))
    for _ in range(60 if kind == "clutter" else 5):
        x, y = rng.integers(0, size, 2)
        cv2.rectangle(bg, (x, y), (x+int(rng.integers(4,60)), y+16), int(rng.integers(255)), -1)
    if not payload:
        return bg, None, None, {}
    border = int(rng.choice([1, 2, 4]))
    version = int(rng.choice([1, 1, 2, 3]))
    ecc = int(rng.choice([0, 1, 2, 3]))
    qr = qrcode.QRCode(version=version, error_correction=ecc, border=border)
    qr.add_data(payload)
    qr.make(fit=True)
    bits = np.array(qr.get_matrix(), np.uint8)
    ink = int(rng.integers(0, 42))
    paper = int(rng.integers(203, 256))
    patch = np.repeat(np.repeat(np.where(bits, ink, paper).astype('uint8'), 10, 0), 10, 1)
    # 1948 px nominal main focal length. Sample a wider range for preview/still crops.
    width = rng.uniform(40, 74) if kind == "small" else rng.uniform(92, 165)
    depression = rng.uniform(16, 24) if kind == "perspective" else rng.uniform(25, 77)
    tilt = np.radians(depression)
    a = rng.uniform(-np.pi, np.pi) if kind == "rotation" else rng.uniform(-.55, .55)
    x, y = (np.array([[-1,-1],[1,-1],[1,1],[-1,1]]) @
            np.array([[np.cos(a), np.sin(a)],[-np.sin(a), np.cos(a)]] ) * width/2).T
    quad = np.float32(160 + rng.uniform(-12,12,2) +
                      np.column_stack((x, y*np.sin(tilt))) / (1-y[:,None]*np.cos(tilt)/1948))
    lo, hi = border*10, len(patch)-border*10
    H = cv2.getPerspectiveTransform(np.float32([[lo,lo],[hi,lo],[hi,hi],[lo,hi]]), quad)
    meta = dict(version=qr.version, ecc=ecc, border=border, depression=depression,
                short_px=width*np.sin(tilt), equivalent_range_m=1948*.27/width)
    return bg, (patch,H), quad, meta


def render(scene_data, rng, kind, frame, *, follow=False):
    bg, qr, quad, meta = scene_data
    image = bg.copy()
    if qr:
        shift = np.float32([[1,0,frame*1.3],[0,1,-frame*.7],[0,0,1]])
        cv2.warpPerspective(qr[0], shift @ qr[1], (320,320), dst=image, borderMode=cv2.BORDER_TRANSPARENT)
        quad = quad + shift[:2,2]
    if kind == "motion" or (kind == "glimpse" and frame not in (1,2)):
        n = int(rng.choice([5,7,9])) if kind == "motion" else 13
        kernel = np.zeros((n,n), np.float32)
        y = int(rng.integers(n))
        cv2.line(kernel, (0,y), (n-1,n-1-y), 1.)
        image = cv2.filter2D(image, -1, kernel/kernel.sum())
    if kind == "defocus":
        image = cv2.GaussianBlur(image,(0,0),rng.uniform(.8,1.9))
    if kind == "lowres":
        image = cv2.resize(cv2.resize(image,(145,145),interpolation=cv2.INTER_AREA),(320,320))
    cx, cy = map(int, quad.mean(0)) if follow and qr else (160,160)
    if kind == "occlusion":
        cv2.rectangle(image,(cx-12,cy-5),(cx+14,cy+11),140,-1)
    image = 255 * (image.astype(np.float32)/255)**rng.uniform(.78,1.25)
    if kind == "shadow":
        image[:,:cx+13] *= .47
    if kind == "glare":
        y,x = np.ogrid[:320,:320]
        image += 175*np.exp(-((x-cx-20)**2+(y-cy+8)**2)/530)
    if kind == "contrast":
        image = 85 + image*.29
    image += rng.normal(0,rng.uniform(1,6),image.shape)
    return image.clip(0,255).astype(np.uint8), quad


def build(out):
    out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(426)
    seen, hashes, records = set(), {}, []
    for split, groups, length in (("train",390,1),("val",78,1),("test",78,5)):
        for folder in ("images","labels"):
            (out/folder/split).mkdir(parents=True)
        for g in range(groups):
            kind = CONDITIONS[g % len(CONDITIONS)]
            payload = None if g % 11 == 0 else "BAD" if g % 7 == 0 else f"{rng.integers(100):02}"
            obj = scene(rng, kind, payload)
            for i in range(length):
                image, quad = render(obj, rng, kind, i)
                key = f"{split}_{g:04}_{i}"
                path = out/"images"/split/(key+".jpg")
                assert cv2.imwrite(str(path),image,[cv2.IMWRITE_JPEG_QUALITY,int(rng.integers(68,98))])
                decoded = cv2.imread(str(path),0)
                digest = hashlib.sha256(decoded.tobytes()).hexdigest()
                if digest in seen:
                    raise ValueError("Duplicate rendered image")
                seen.add(digest)
                hashes[key] = digest
                label = ""
                if quad is not None:
                    box = np.r_[(quad.min(0)+quad.max(0))/2,np.ptp(quad,axis=0)]/320
                    label = "0 " + " ".join(map(str,box))
                    labels(label)
                (out/"labels"/split/(key+".txt")).write_text(label)
                records.append(dict(id=key, group=f"{split}_{g}", split=split, condition=kind,
                                    payload=payload, corners=quad.tolist() if payload else [], **obj[3]))
    for name, data in (("truth.json",records),("hashes.json",hashes),("qr.yaml",dict(
            path=out.resolve().as_posix(),train="images/train",val="images/val",test="images/test",names=["qr_code"]))):
        (out/name).write_text(json.dumps(data,indent=2))
    print(len(records), out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT)
    build(parser.parse_args().out)
