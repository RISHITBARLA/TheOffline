"""Standalone read-only QR decoder isolation test (zero camera, zero MAVLink, zero edits).

Tests:
1. Installed package versions & native library availability (zxingcpp, pyzbar, opencv).
2. A synthetic QR code containing exactly '12' (if qrcode is installed).
3. Exact existing image files passed in (default: session_013 qr_004.jpg & session_014 qr_004_tight_roi.jpg):
   - SHA-256, file size, dimensions, dtype, channel count, contiguity
   - ZXing-C++ directly on grayscale, BGR, RGB (default & GlobalHistogram binarizers)
   - pyzbar directly on grayscale and BGR
   - OpenCV QRCodeDetector.detectAndDecode()
   Prints every returned result, empty result, and exception verbatim.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except Exception as exc:
        return f"NOT_FOUND ({exc})"


def _print_env() -> tuple[Any, Any, Any]:
    print("=== DECODER ENVIRONMENT ===")
    print("python     :", sys.version.replace("\n", " "))
    print("opencv     :", getattr(cv2, "__version__", "?"))
    print("numpy      :", getattr(np, "__version__", "?"))
    print("zxing-cpp  :", _pkg_version("zxing-cpp"))
    print("pyzbar     :", _pkg_version("pyzbar"))
    print("qrcode     :", _pkg_version("qrcode"))

    zx = None
    try:
        import zxingcpp as zx  # type: ignore

        print("zxingcpp   : IMPORT OK | attrs:", [a for a in ("read_barcode", "read_barcodes", "BarcodeFormat", "Binarizer") if hasattr(zx, a)])
    except Exception as exc:
        print(f"zxingcpp   : IMPORT FAILED -> {type(exc).__name__}: {exc}")

    pz = None
    try:
        from pyzbar import pyzbar as pz  # type: ignore

        print("pyzbar     : IMPORT OK")
    except Exception as exc:
        print(f"pyzbar     : IMPORT FAILED -> {type(exc).__name__}: {exc}")

    qr_mod = None
    try:
        import qrcode as qr_mod  # type: ignore

        print("qrcode     : IMPORT OK")
    except Exception as exc:
        print(f"qrcode     : IMPORT UNAVAILABLE -> {type(exc).__name__}: {exc}")
    print()
    return zx, pz, qr_mod


def _run_zxing(zx: Any, label: str, arr: np.ndarray, *, binarizer: Any | None = None) -> None:
    if zx is None:
        print(f"  ZXing[{label}]: SKIPPED (not imported)")
        return
    c = np.ascontiguousarray(arr, dtype=np.uint8)
    t0 = time.perf_counter()
    try:
        kwargs: dict[str, Any] = {}
        qr_fmt = getattr(getattr(zx, "BarcodeFormat", None), "QRCode", None)
        if qr_fmt is not None:
            kwargs["formats"] = qr_fmt
        if binarizer is not None:
            kwargs["binarizer"] = binarizer
        items = zx.read_barcodes(c, **kwargs) if hasattr(zx, "read_barcodes") else [zx.read_barcode(c, **kwargs)]
        ms = (time.perf_counter() - t0) * 1000.0
        out = [
            {"text": repr(getattr(it, "text", None)), "format": str(getattr(it, "format", None)), "valid": getattr(it, "valid", None)}
            for it in (items or [])
            if it is not None
        ]
        print(f"  ZXing[{label}] ({ms:.1f} ms): {out}")
    except Exception as exc:
        ms = (time.perf_counter() - t0) * 1000.0
        print(f"  ZXing[{label}] ({ms:.1f} ms): EXCEPTION {type(exc).__name__}: {exc}")


def _run_pyzbar(pz: Any, label: str, arr: np.ndarray) -> None:
    if pz is None:
        print(f"  pyzbar[{label}]: SKIPPED (not imported)")
        return
    c = np.ascontiguousarray(arr, dtype=np.uint8)
    t0 = time.perf_counter()
    try:
        items = pz.decode(c)
        ms = (time.perf_counter() - t0) * 1000.0
        out = [{"type": it.type, "data": it.data.decode("utf-8", errors="replace")} for it in items]
        print(f"  pyzbar[{label}] ({ms:.1f} ms): {out}")
    except Exception as exc:
        ms = (time.perf_counter() - t0) * 1000.0
        print(f"  pyzbar[{label}] ({ms:.1f} ms): EXCEPTION {type(exc).__name__}: {exc}")


def _run_opencv(label: str, arr: np.ndarray) -> None:
    c = np.ascontiguousarray(arr, dtype=np.uint8)
    t0 = time.perf_counter()
    try:
        det = cv2.QRCodeDetector()
        text, pts, _ = det.detectAndDecode(c)
        ms = (time.perf_counter() - t0) * 1000.0
        print(f"  OpenCV[{label}] ({ms:.1f} ms): text={text!r} has_pts={pts is not None}")
    except Exception as exc:
        ms = (time.perf_counter() - t0) * 1000.0
        print(f"  OpenCV[{label}] ({ms:.1f} ms): EXCEPTION {type(exc).__name__}: {exc}")


def _test_array(name: str, bgr: np.ndarray, zx: Any, pz: Any, *, file_info: str = "") -> None:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    print(f"=== TEST: {name} ===")
    if file_info:
        print(" ", file_info)
    print(f"  bgr: shape={bgr.shape} dtype={bgr.dtype} contiguous={bgr.flags['C_CONTIGUOUS']}")
    print(f"  gray: shape={gray.shape} dtype={gray.dtype} min={int(gray.min())} max={int(gray.max())} mean={float(gray.mean()):.1f}")
    gh = getattr(getattr(zx, "Binarizer", None), "GlobalHistogram", None) if zx is not None else None
    _run_zxing(zx, "gray/default", gray)
    _run_zxing(zx, "bgr/default", bgr)
    _run_zxing(zx, "rgb/default", rgb)
    if gh is not None:
        _run_zxing(zx, "gray/GlobalHistogram", gray, binarizer=gh)
        _run_zxing(zx, "bgr/GlobalHistogram", bgr, binarizer=gh)
        _run_zxing(zx, "rgb/GlobalHistogram", rgb, binarizer=gh)
    else:
        print("  ZXing[GlobalHistogram]: UNAVAILABLE on this version")
    _run_pyzbar(pz, "gray", gray)
    _run_pyzbar(pz, "bgr", bgr)
    _run_opencv("bgr", bgr)
    print()


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    paths = [Path(p) for p in args] if args else [
        Path("results/qr_bench_test/session_013/qr_capture/original/qr_004.jpg"),
        Path("results/qr_bench_test/session_014/qr_capture/processed/qr_004_tight_roi.jpg"),
    ]

    zx, pz, qr_mod = _print_env()

    if qr_mod is not None:
        qr = qr_mod.QRCode(border=4)
        qr.add_data("12")
        qr.make(fit=True)
        arr = np.array(qr.make_image(fill_color="black", back_color="white").convert("RGB"))
        syn_bgr = cv2.resize(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), (320, 320), interpolation=cv2.INTER_NEAREST)
        _test_array("SYNTHETIC_QR_12", syn_bgr, zx, pz, file_info="in-memory generated payload='12'")
    else:
        print("=== TEST: SYNTHETIC_QR_12 ===\n  SKIPPED (qrcode package not installed)\n")

    for p in paths:
        if not p.is_file():
            print(f"=== TEST: {p} ===\n  MISSING FILE\n")
            continue
        raw = p.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            print(f"=== TEST: {p} ===\n  FAILED cv2.imread | size={len(raw)} sha256={sha}\n")
            continue
        _test_array(str(p), bgr, zx, pz, file_info=f"size={len(raw)} bytes | sha256={sha}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
