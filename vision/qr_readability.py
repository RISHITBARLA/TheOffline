"""Offline image diagnostics. A quality score or a preview is never QR proof."""
from __future__ import annotations

import math

import cv2
import numpy as np

from vision.qr_scanner import compute_blur_score


def quad(points):
    """Require ordered perimeter vertices. Do not turn an unordered hull into a label."""
    q = np.asarray(points, np.float32)
    if (q.shape != (4, 2) or not np.isfinite(q).all() or not cv2.isContourConvex(q)
            or cv2.contourArea(q) < 1):
        raise ValueError("Invalid quadrilateral")
    return q


def quad_center(points):
    """The diagonal intersection survives a projective transform, unlike the mean."""
    a, b, c, d = quad(points).astype(float)
    t, _ = np.linalg.solve(np.column_stack((c-a, b-d)), b-a)
    return tuple(a + t*(c-a))


def find_qr(gray, box=None):
    x, y, w, h = box or (0, 0, *gray.shape[1::-1])
    left, top = max(0, int(x)), max(0, int(y))
    crop = gray[top:int(y+h), left:int(x+w)]
    if min(crop.shape[:2]) < 16:
        return None
    ok, corners = cv2.QRCodeDetector().detect(crop)
    return (corners.reshape(4, 2) + (left, top)).tolist() if ok else None


def _quiet_zone(gray, q, modules, bounds):
    """Measure white fraction in a four-module ring around the symbol (without border)."""
    pitch, pad = 4, 16
    side = pitch*modules
    square = np.float32([[0, 0], [side, 0], [side, side], [0, side]]) + pad
    transform = cv2.getPerspectiveTransform(q, square)
    size = side + 2*pad
    outside = np.float32([[[0, 0], [size, 0], [size, size], [0, size]]])
    ring = cv2.perspectiveTransform(outside, np.linalg.inv(transform))[0]
    x, y, w, h = bounds
    if any(not (x <= a <= x+w and y <= b <= y+h) for a, b in ring):
        return False, None
    warped = cv2.warpPerspective(gray, transform, (size, size))
    mask = np.ones_like(warped, bool)
    mask[pad-2:-pad+2, pad-2:-pad+2] = False
    threshold, _ = cv2.threshold(warped, 0, 255, cv2.THRESH_OTSU)
    return True, float(np.mean(warped[mask] > max(80, threshold)))


def measure(image, *, box=None, top=None, qr=None, crop=None, modules=None,
            exposure_us=None, gain=None, motion_px_s=None, candidate_confidence=None):
    """Coordinates in original active pixels. Missing labels stay unknown."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if modules is not None and (not isinstance(modules, int) or not 21 <= modules <= 177
                                or (modules-21) % 4):
        raise ValueError("Expected QR version 1-40 module count without quiet zone")
    if top is not None:
        top = quad(top).tolist()
    if box is None and top:
        box = cv2.boundingRect(np.float32(top))
    blur = (abs(motion_px_s)*exposure_us/1e6
            if exposure_us is not None and motion_px_s is not None else None)
    result = dict(size=[w, h], box=box, top=top, qr=None, modules=modules, crop=crop,
                  exposure_us=exposure_us, gain=gain, motion_blur_px=blur,
                  sharpness=compute_blur_score(gray), qr_sharpness=None, short_edge_px=None,
                  candidate_confidence=candidate_confidence, ppm=None, perspective_ratio=None,
                  normalized_box=None, normalized_qr=None, center=None, margins_px=None,
                  quiet_zone_complete=None, quiet_white_fraction=None, crop_complete=None,
                  black_fraction=None, white_fraction=None, contrast=None)
    if box is not None:
        result["normalized_box"] = [float(x)/scale for x, scale in zip(box, (w, h, w, h))]
    if qr is None:
        return result
    q = quad(qr)
    edges = np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1)
    a, b = map(float, q.min(axis=0))
    c, d = map(float, q.max(axis=0))
    x, y, cw, ch = crop or (0, 0, w, h)
    x1, y1 = min(x+cw, w), min(y+ch, h)
    x, y = max(x, 0), max(y, 0)
    complete = a >= x and b >= y and c < x1 and d < y1
    result.update(qr=q.tolist(), center=[float(v) for v in quad_center(q)],
                  normalized_qr=[a/w, b/h, (c-a)/w, (d-b)/h],
                  short_edge_px=float(min(edges)), margins_px=[a, b, w-1-c, h-1-d],
                  perspective_ratio=float(max(edges)/min(edges)), crop_complete=complete)
    if modules:
        result["ppm"] = result["short_edge_px"]/modules
    if min(result["margins_px"]) < 0:
        return result
    patch = gray[int(b):math.ceil(d)+1, int(a):math.ceil(c)+1]
    result.update(qr_sharpness=compute_blur_score(patch), black_fraction=float(np.mean(patch <= 4)),
                  white_fraction=float(np.mean(patch >= 251)), contrast=float(patch.std()))
    if modules:
        complete, fraction = _quiet_zone(gray, q, modules, (x, y, x1-x, y1-y))
        result.update(quiet_zone_complete=complete, quiet_white_fraction=fraction)
    return result


def diagnose(metrics, *, age_s, stable, min_ppm=3., min_sharpness=40., max_age_s=.5,
             locked=False, geometry_ok=True, clearance_ok=True, decode_status="DECODE_FAILED"):
    """Keep all causes. Movement is eligible only on isolated, known scale deficiency."""
    if age_s is None or not 0 <= age_s <= max_age_s:
        return ["STALE_FRAME"]
    if not geometry_ok:
        return ["INVALID_GEOMETRY"]
    if not clearance_ok:
        return ["INSUFFICIENT_CLEARANCE"]
    if not stable or metrics.get("box") is None:
        return ["TARGET_LOST" if locked else "NO_BOX"]
    if not metrics.get("qr"):
        return ["NO_QR_CANDIDATE"]
    flags = []
    if min(metrics["margins_px"]) < 0:
        return ["QR_OUT_OF_FRAME"]
    if not metrics["crop_complete"] or metrics["quiet_zone_complete"] is False:
        flags.append("QR_CROP_CLIPPED")
    if metrics["quiet_white_fraction"] is not None and metrics["quiet_white_fraction"] < .85:
        flags.append("QUIET_ZONE_OBSTRUCTED")
    if max(metrics["white_fraction"], metrics["black_fraction"]) > .90 and metrics["contrast"] < 35:
        flags.append("EXPOSURE_CLIPPED")
    if (metrics["motion_blur_px"] or 0) > 1.5:
        flags.append("MOTION_BLUR")
    if metrics["qr_sharpness"] < min_sharpness:
        flags.append("LOW_SHARPNESS")
    if metrics["perspective_ratio"] > 3.:
        flags.append("EXCESSIVE_PERSPECTIVE")
    if metrics["ppm"] is not None and metrics["ppm"] < min_ppm:
        flags.append("QR_TOO_SMALL")
    return flags or [decode_status]


def compare_reference(metrics, profiles):
    """Descriptive ratios only. Never use a handheld altitude as ground truth."""
    fields = ("short_edge_px", "qr_sharpness", "perspective_ratio", "ppm")
    return [{key: metrics[key]/ref[key] for key in fields
             if metrics.get(key) is not None and ref.get(key)} for ref in profiles]
