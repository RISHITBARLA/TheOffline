"""Standalone decoder-only test for Raspberry Pi 4 (zero camera, zero MAVLink, zero YOLO/NCNN).

Usage:
    .venv/bin/python -m tools.qr_decode_test <image_path>

Preserves exact string payloads (including leading zeros such as '07', '047', '1234').
Uses zxingcpp -> cv2.wechat_qrcode_WeChatQRCode (built into Pi libopencv-contrib406) -> pyzbar.
Tries direct raw image first, then 12-corner 3-finder projective homography with paper-matched
quiet-zone fill for oblique captures.
"""

from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    import zxingcpp  # type: ignore
except ImportError:
    zxingcpp = None

try:
    from pyzbar import pyzbar  # type: ignore
    from pyzbar.pyzbar import ZBarSymbol  # type: ignore
except Exception:
    pyzbar = None
    ZBarSymbol = None

_WECHAT_DETECTOR: Any = None
if hasattr(cv2, "wechat_qrcode_WeChatQRCode"):
    try:
        _WECHAT_DETECTOR = cv2.wechat_qrcode_WeChatQRCode()
    except Exception:
        _WECHAT_DETECTOR = None


def _try_decoders(img: np.ndarray, *, allow_wechat: bool = True) -> tuple[str | None, str | None]:
    c = np.ascontiguousarray(img, dtype=np.uint8)
    if zxingcpp is not None:
        qr_fmt = getattr(getattr(zxingcpp, "BarcodeFormat", None), "QRCode", None)
        gh_bin = getattr(getattr(zxingcpp, "Binarizer", None), "GlobalHistogram", None)
        for label, b_opt in (("zxingcpp", None), ("zxingcpp/GlobalHistogram", gh_bin)):
            if label.endswith("GlobalHistogram") and b_opt is None:
                continue
            try:
                kw: dict[str, Any] = {}
                if qr_fmt is not None:
                    kw["formats"] = qr_fmt
                if b_opt is not None:
                    kw["binarizer"] = b_opt
                items = zxingcpp.read_barcodes(c, **kw) if hasattr(zxingcpp, "read_barcodes") else [zxingcpp.read_barcode(c, **kw)]
                for it in items or []:
                    txt = str(getattr(it, "text", "") or "")
                    if txt:
                        return txt, label
            except Exception:
                pass

    if allow_wechat and _WECHAT_DETECTOR is not None and max(int(c.shape[0]), int(c.shape[1])) <= 800:
        try:
            texts, _ = _WECHAT_DETECTOR.detectAndDecode(c)
            for raw_text in texts or ():
                txt = str(raw_text or "")
                if txt:
                    return txt, "wechat_qrcode"
        except Exception:
            pass

    if pyzbar is not None:
        try:
            kw = {"symbols": [ZBarSymbol.QRCODE]} if ZBarSymbol is not None else {}
            for it in pyzbar.decode(c, **kw):
                txt = it.data.decode("utf-8", errors="replace") if isinstance(it.data, bytes) else str(it.data)
                if txt:
                    return txt, "pyzbar"
        except Exception:
            pass

    return None, None


def _order_quad(pts: np.ndarray) -> np.ndarray:
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def _finder_quad(contour: Any) -> np.ndarray:
    hull = cv2.convexHull(contour)
    peri = cv2.arcLength(hull, True)
    for eps in (0.04, 0.05, 0.06, 0.03, 0.08):
        ap = cv2.approxPolyDP(hull, eps * peri, True)
        if len(ap) == 4:
            return _order_quad(ap.reshape(4, 2).astype(np.float32))
    return _order_quad(cv2.boxPoints(cv2.minAreaRect(contour)).astype(np.float32))


def decode_qr_image(bgr: np.ndarray) -> tuple[str | None, str | None]:
    """Decode any QR payload as an exact string without AI, camera, or MAVLink."""
    gray = bgr if bgr.ndim == 2 else cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # 1. Direct raw decode (fast path for flat/perpendicular QRs)
    txt, dec = _try_decoders(gray)
    if txt is not None:
        return txt, f"{dec} [raw]"

    # 2. 12-corner 3-finder projective homography + paper-matched border (for oblique 62 deg captures)
    h_img, w_img = gray.shape[:2]
    scale = 1014.0 / w_img if max(h_img, w_img) > 1200 else 1.0
    work = cv2.resize(gray, (int(w_img * scale), int(h_img * scale)), interpolation=cv2.INTER_AREA) if scale < 1.0 else gray

    masks = (
        cv2.adaptiveThreshold(work, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 8),
        cv2.threshold(work, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1],
    )
    for mask in masks:
        contours, hier = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        if hier is None or not contours:
            continue
        h_arr = hier[0]
        found: list[tuple[float, tuple[float, float], Any]] = []
        max_area = float(work.size) * 0.25
        for i, c in enumerate(contours):
            a = float(cv2.contourArea(c))
            if a < 150.0 or a > max_area:
                continue
            ch = int(h_arr[i][2])
            if ch < 0:
                continue
            gr = int(h_arr[ch][2])
            if gr < 0:
                continue
            ac, ag = float(cv2.contourArea(contours[ch])), float(cv2.contourArea(contours[gr]))
            if ac > 0.0 and 0.12 < (ag / ac) < 0.75 and 0.20 < (ac / a) < 0.85:
                m = cv2.moments(c)
                if m["m00"] > 0.0:
                    found.append((a, (m["m10"] / m["m00"], m["m01"] / m["m00"]), c))

        uniq: list[tuple[float, tuple[float, float], Any]] = []
        for f in sorted(found, key=lambda x: x[0], reverse=True):
            if all(np.hypot(f[1][0] - u[1][0], f[1][1] - u[1][1]) > 15.0 for u in uniq):
                uniq.append(f)
        if len(uniq) < 3:
            continue

        for trip in itertools.combinations(uniq[:5], 3):
            areas = [x[0] for x in trip]
            if max(areas) / max(1.0, min(areas)) > 3.5:
                continue
            pts = [np.array(u[1], dtype=np.float32) / scale for u in trip]
            d01 = float(np.linalg.norm(pts[0] - pts[1]))
            d12 = float(np.linalg.norm(pts[1] - pts[2]))
            d02 = float(np.linalg.norm(pts[0] - pts[2]))
            if d12 >= d01 and d12 >= d02:
                ti, ai, bi = 0, 1, 2
            elif d02 >= d01 and d02 >= d12:
                ti, ai, bi = 1, 0, 2
            else:
                ti, ai, bi = 2, 0, 1
            tl_c, pa, pb = pts[ti], pts[ai], pts[bi]
            cross = (pa[0] - tl_c[0]) * (pb[1] - tl_c[1]) - (pa[1] - tl_c[1]) * (pb[0] - tl_c[0])
            tr_i, bl_i = (ai, bi) if cross > 0 else (bi, ai)

            q_tl = _finder_quad(trip[ti][2]) / scale
            q_tr = _finder_quad(trip[tr_i][2]) / scale
            q_bl = _finder_quad(trip[bl_i][2]) / scale
            all_p = np.vstack([q_tl, q_tr, q_bl])
            x0, y0 = max(0, int(all_p[:, 0].min() - 20)), max(0, int(all_p[:, 1].min() - 20))
            x1, y1 = min(w_img, int(all_p[:, 0].max() + 40)), min(h_img, int(all_p[:, 1].max() + 40))
            paper_val = int(np.percentile(gray[y0:y1, x0:x1], 88))
            src12 = np.vstack([q_tl, q_tr, q_bl])

            for n_mods in (21, 25, 29):
                cell = 12.0
                pad = 4.0 * cell
                sz = int(round((n_mods + 8) * cell))

                def _box(mx: int, my: int) -> np.ndarray:
                    return np.float32(
                        [
                            [pad + mx * cell, pad + my * cell],
                            [pad + (mx + 7) * cell, pad + my * cell],
                            [pad + (mx + 7) * cell, pad + (my + 7) * cell],
                            [pad + mx * cell, pad + (my + 7) * cell],
                        ]
                    )

                dst12 = np.vstack([_box(0, 0), _box(n_mods - 7, 0), _box(0, n_mods - 7)])
                homog, _ = cv2.findHomography(src12, dst12, 0)
                if homog is None:
                    continue
                wp = cv2.warpPerspective(gray, homog, (sz, sz), borderValue=paper_val)
                txt, dec = _try_decoders(wp)
                if txt is not None:
                    return txt, f"{dec} [rectified_gray/V{(n_mods - 17) // 4}]"

                wp_clean = wp.copy()
                qb = int(pad - cell * 1.2)
                wp_clean[:, :qb] = paper_val
                wp_clean[:, -qb:] = paper_val
                wp_clean[:qb, :] = paper_val
                wp_clean[-qb:, :] = paper_val
                for vtag, vim in (
                    ("rectified_clean", wp_clean),
                    ("rectified_otsu", cv2.threshold(wp_clean, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]),
                ):
                    txt, dec = _try_decoders(vim)
                    if txt is not None:
                        return txt, f"{dec} [{vtag}/V{(n_mods - 17) // 4}]"

    return None, None


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if not args:
        print("Usage: python -m tools.qr_decode_test <image_path>", file=sys.stderr)
        return 2
    img_path = Path(args[0])
    if not img_path.is_file():
        print(f"ERROR: image not found: {img_path}", file=sys.stderr)
        return 2

    t0 = time.perf_counter()
    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if bgr is None:
        print(f"ERROR: failed to decode image file: {img_path}", file=sys.stderr)
        return 2

    payload, decoder = decode_qr_image(bgr)
    ms = (time.perf_counter() - t0) * 1000.0
    if payload is not None:
        print("QR DECODED SUCCESSFULLY")
        print(f"PAYLOAD: {payload}")
        print(f"DECODER: {decoder}")
        print(f"SOURCE IMAGE: {img_path.name}")
        print(f"DECODE TIME: {ms:.1f} ms")
        print("VERIFICATION: PASSED")
        return 0

    print("QR DECODE FAILED")
    print(f"SOURCE IMAGE: {img_path.name}")
    print(f"DECODE TIME: {ms:.1f} ms")
    print("VERIFICATION: FAILED")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
