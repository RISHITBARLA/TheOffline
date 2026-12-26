"""Direct test of Raspberry Pi's built-in cv2.wechat_qrcode C++ QR decoder (zero new installs)."""
import time
from pathlib import Path
import cv2

det = cv2.wechat_qrcode_WeChatQRCode()
paths = [
    "/home/drone/syn_047.png",
    "/home/drone/real_qr004_rect_v1.png",
    "results/qr_bench_test/session_014/qr_capture/processed/qr_004_tight_roi.jpg",
    "results/qr_bench_test/session_014/qr_capture/processed/qr_004_rectify_gray.jpg",
    "results/qr_bench_test/session_014/qr_capture/processed/qr_004_rectify_otsu.jpg",
    "results/qr_bench_test/session_006/qr_capture/original/qr_004.jpg",
    "results/qr_bench_test/session_006/qr_capture/original/qr_005.jpg",
    "results/qr_bench_test/session_006/qr_capture/original/qr_006.jpg",
]
for p in paths:
    im = cv2.imread(p)
    if im is None:
        print(f"{Path(p).name:30s} -> MISSING")
        continue
    t0 = time.perf_counter()
    res, pts = det.detectAndDecode(im)
    ms = (time.perf_counter() - t0) * 1000.0
    print(f"{Path(p).name:30s} -> res={list(res)} pts={len(pts)} ({ms:.1f} ms)")
