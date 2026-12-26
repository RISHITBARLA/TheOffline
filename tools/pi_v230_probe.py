"""Read-only probe on Pi: tests zxing-cpp 2.3.0 options, pyzbar, and OpenCV contrib on ~/real_qr004_rect_v1.png."""
import inspect
import time
from pathlib import Path

import cv2
import numpy as np
import zxingcpp
from pyzbar import pyzbar

print("=== zxingcpp 2.3.0 API ===")
print("read_barcodes doc:", (getattr(zxingcpp.read_barcodes, "__doc__", "") or "").splitlines()[:4])
print("Binarizer members:", [x for x in dir(zxingcpp.Binarizer) if not x.startswith("_")])
print("has cv2.wechat_qrcode:", hasattr(cv2, "wechat_qrcode"))
print("has cv2.QRCodeDetectorAruco:", hasattr(cv2, "QRCodeDetectorAruco"))

im = cv2.imread(str(Path.home() / "real_qr004_rect_v1.png"), 0)
assert im is not None, "Missing ~/real_qr004_rect_v1.png"

lo, hi = float(np.percentile(im, 5)), float(np.percentile(im, 88))
norm = np.clip((im.astype(np.float32) - lo) * 255.0 / max(1.0, hi - lo), 0, 255).astype(np.uint8)
blur = cv2.GaussianBlur(norm, (3, 3), 0)
otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
adap = cv2.adaptiveThreshold(norm, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 6)

cands = {
    "raw": im,
    "norm": norm,
    "otsu": otsu,
    "adap": adap,
    "norm_220": cv2.resize(norm, (220, 220), interpolation=cv2.INTER_AREA),
    "otsu_220": cv2.threshold(cv2.resize(blur, (220, 220), interpolation=cv2.INTER_AREA), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1],
    "norm_180": cv2.resize(norm, (180, 180), interpolation=cv2.INTER_AREA),
    "otsu_180": cv2.threshold(cv2.resize(blur, (180, 180), interpolation=cv2.INTER_AREA), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1],
    "otsu_open": cv2.morphologyEx(otsu, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)),
    "otsu_close": cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)),
}
# Also sweep a few fixed thresholds on norm
for th in (100, 115, 130, 145):
    cands[f"fixed_{th}"] = cv2.threshold(blur, th, 255, cv2.THRESH_BINARY)[1]

bins = [getattr(zxingcpp.Binarizer, x) for x in ("LocalAverage", "GlobalHistogram", "FixedThreshold", "BoolCast") if hasattr(zxingcpp.Binarizer, x)]

hits = []
for name, arr in cands.items():
    c = np.ascontiguousarray(arr, dtype=np.uint8)
    for b in bins:
        t0 = time.perf_counter()
        rs = zxingcpp.read_barcodes(c, formats=zxingcpp.BarcodeFormat.QRCode, binarizer=b)
        ms = (time.perf_counter() - t0) * 1000.0
        if rs and rs[0].text:
            hits.append((name, f"zxing/{b.name}", rs[0].text, round(ms, 1)))
    t0 = time.perf_counter()
    zs = pyzbar.decode(c)
    ms = (time.perf_counter() - t0) * 1000.0
    if zs:
        hits.append((name, "pyzbar", zs[0].data.decode("utf-8", errors="replace"), round(ms, 1)))

print(f"\n=== HITS ON Pi ({len(hits)}) ===")
for h in hits[:20]:
    print(" ", h)
if not hits:
    print("  ZERO hits on real_qr004_rect_v1.png with zxingcpp 2.3.0 and pyzbar!")
