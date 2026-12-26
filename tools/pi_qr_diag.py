"""Minimal read-only diagnostic for Pi session_013 QR bbox, warp, zxing-cpp, and pyzbar."""
import glob
import json
import sys
from pathlib import Path

import cv2
import zxingcpp
from pyzbar import pyzbar

sess = sys.argv[1] if len(sys.argv) > 1 else "session_013"
rp = Path(f"results/qr_bench_test/{sess}/results/report.json")
r = json.loads(rp.read_text(encoding="utf-8"))
recs = r["summary"]["records"]
print(f"=== {sess} ===")
print("zxingcpp:", getattr(zxingcpp, "__version__", "?"), "Binarizer:", hasattr(zxingcpp, "Binarizer"))
for rec in recs:
    if rec["image_id"] in ("qr_004", "qr_005", "qr_006"):
        print(rec["image_id"], "bbox=", rec["qr_bbox"], "conf=", rec["detection_confidence"], "tried=", rec["variants_tried"])

p = Path(f"results/qr_bench_test/{sess}/qr_capture/processed")
for f in sorted(glob.glob(str(p / "qr_004_*"))):
    im = cv2.imread(f, 0)
    if im is None:
        continue
    zd = [x.text for x in zxingcpp.read_barcodes(im)]
    zg = [x.text for x in zxingcpp.read_barcodes(im, binarizer=zxingcpp.Binarizer.GlobalHistogram)] if hasattr(zxingcpp, "Binarizer") else []
    zb = [x.data.decode(errors="replace") for x in pyzbar.decode(im)]
    print(f"{Path(f).name:32s} shape={im.shape} zx_def={zd} zx_gh={zg} zbar={zb}")

# Also test warp_3finder_qr directly on qr_004_tight_roi.jpg
t = p / "qr_004_tight_roi.jpg"
if t.is_file():
    from vision.qr_burst_pipeline import warp_3finder_qr
    tim = cv2.imread(str(t), 0)
    w = warp_3finder_qr(tim, out_size=320, pad=36)
    print("warp_3finder_qr on qr_004_tight_roi:", None if w is None else w.shape)
    if w is not None:
        print("  zx_def:", [x.text for x in zxingcpp.read_barcodes(w)])
        print("  zx_gh :", [x.text for x in zxingcpp.read_barcodes(w, binarizer=zxingcpp.Binarizer.GlobalHistogram)])
        print("  zbar  :", [x.data.decode(errors="replace") for x in pyzbar.decode(w)])
        cv2.imwrite(str(p / "DIAG_warp_3f.jpg"), w)
        print("  saved :", p / "DIAG_warp_3f.jpg")
