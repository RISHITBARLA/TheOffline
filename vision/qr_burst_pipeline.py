"""Phase 2 Burst QR Capture, Quality Assessment, Selective Enhancement & Async Verification.

Workflow:
    Capture 5-6 original frames -> Assess image quality & rank -> Run loaded outdoor10k QR
    locator once per image -> Decode original crop first -> Apply ONLY problem-targeted
    enhancement variants on miss -> Verify across INDEPENDENT photographs (variants of the
    same capture never vote separately) -> Persist structured JSON + original/processed evidence.

SAFETY:
    - Never blocks the flight-control loop (bounded queue, isolated daemon thread).
    - Never modifies Pixhawk parameters, safety checks, or flight mode.
    - Never invents decoded payloads or picks arbitrarily among conflicting reads.
"""

from __future__ import annotations

import json
import logging
import math
import queue
import shutil
import threading
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

from vision.qr_scanner import QRDecodeResult, QRScanner

LOGGER = logging.getLogger(__name__)

# Exact verification statuses specified for Phase 2
STATUS_SUCCESS_VERIFIED = "SUCCESS_VERIFIED"
STATUS_SUCCESS_SINGLE_IMAGE = "SUCCESS_SINGLE_IMAGE"
STATUS_AMBIGUOUS_RESULT = "AMBIGUOUS_RESULT"
STATUS_QR_DETECTED_NOT_DECODED = "QR_DETECTED_NOT_DECODED"
STATUS_QR_NOT_FOUND = "QR_NOT_FOUND"
STATUS_PROCESSING_TIMEOUT = "PROCESSING_TIMEOUT"
STATUS_PROCESSING_FAILED = "PROCESSING_FAILED"


@dataclass(frozen=True)
class ImageQualityReport:
    """Measured optical and geometric quality metrics for one captured photograph."""

    sharpness_laplacian: float
    motion_blur_score: float
    brightness_mean: float
    contrast_std: float
    overexposed_pct: float
    underexposed_pct: float
    glare_pct: float
    noise_estimate: float
    qr_width_px: int
    qr_height_px: int
    edge_ratio: float
    detection_confidence: float
    quality_score: float
    issues: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def assess_qr_image_quality(
    image: Any,
    qr_bbox: tuple[int, int, int, int] | None = None,
    detection_confidence: float = 0.0,
) -> ImageQualityReport:
    """Compute objective quality metrics without relying on model confidence alone."""
    if cv2 is None or np is None or not hasattr(image, "shape"):
        return ImageQualityReport(
            sharpness_laplacian=0.0,
            motion_blur_score=0.0,
            brightness_mean=0.0,
            contrast_std=0.0,
            overexposed_pct=0.0,
            underexposed_pct=0.0,
            glare_pct=0.0,
            noise_estimate=0.0,
            qr_width_px=0,
            qr_height_px=0,
            edge_ratio=0.0,
            detection_confidence=float(detection_confidence),
            quality_score=0.0,
            issues=("missing_cv2_or_image",),
        )

    gray = image if int(image.ndim) == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ih, iw = int(gray.shape[0]), int(gray.shape[1])

    roi = gray
    qw, qh = iw, ih
    if qr_bbox is not None:
        bx, by, bw, bh = map(int, qr_bbox)
        x0, y0 = max(0, bx), max(0, by)
        x1, y1 = min(iw, bx + max(1, bw)), min(ih, by + max(1, bh))
        if (x1 - x0) >= 8 and (y1 - y0) >= 8:
            roi = gray[y0:y1, x0:x1]
            qw, qh = int(x1 - x0), int(y1 - y0)

    sharp = float(cv2.Laplacian(roi, cv2.CV_64F).var())
    # Directional gradient ratio estimates anisotropic motion blur (0=severe directional smear, 1=isotropic)
    gx = float(np.mean(np.abs(cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=3))))
    gy = float(np.mean(np.abs(cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3))))
    motion_iso = min(gx, gy) / max(1e-6, max(gx, gy)) if max(gx, gy) > 1e-3 else 0.0

    brightness = float(np.mean(roi))
    contrast = float(np.std(roi))
    over_pct = float(np.mean(roi >= 245)) * 100.0
    under_pct = float(np.mean(roi <= 15)) * 100.0
    glare_pct = float(np.mean(roi >= 252)) * 100.0
    med = cv2.medianBlur(roi, 3)
    noise_est = float(np.mean(np.abs(roi.astype(np.float32) - med.astype(np.float32))))
    edge_ratio = float(min(qw, qh)) / float(max(1, max(qw, qh)))

    issues: list[str] = []
    if sharp < 40.0:
        issues.append("blur")
    if motion_iso < 0.45 and sharp < 120.0:
        issues.append("motion_blur")
    if brightness < 65.0 or under_pct > 30.0:
        issues.append("underexposed")
    if brightness > 210.0 or over_pct > 30.0:
        issues.append("overexposed")
    if glare_pct > 8.0:
        issues.append("glare")
    if contrast < 35.0:
        issues.append("low_contrast")
    if min(qw, qh) < 60:
        issues.append("small_qr")
    if edge_ratio < 0.65:
        issues.append("perspective_distortion")
    if noise_est > 10.0:
        issues.append("noisy")

    sharp_norm = min(1.0, sharp / 200.0)
    contrast_norm = min(1.0, contrast / 70.0)
    size_norm = min(1.0, float(min(qw, qh)) / 120.0)
    expose_norm = max(0.0, 1.0 - abs(brightness - 135.0) / 135.0)
    conf_norm = max(0.0, min(1.0, float(detection_confidence)))
    score = round(
        100.0 * (
            0.35 * sharp_norm
            + 0.20 * contrast_norm
            + 0.15 * size_norm
            + 0.10 * expose_norm
            + 0.10 * motion_iso
            + 0.10 * conf_norm
        ),
        2,
    )
    return ImageQualityReport(
        sharpness_laplacian=round(sharp, 2),
        motion_blur_score=round(motion_iso, 3),
        brightness_mean=round(brightness, 2),
        contrast_std=round(contrast, 2),
        overexposed_pct=round(over_pct, 2),
        underexposed_pct=round(under_pct, 2),
        glare_pct=round(glare_pct, 2),
        noise_estimate=round(noise_est, 2),
        qr_width_px=qw,
        qr_height_px=qh,
        edge_ratio=round(edge_ratio, 3),
        detection_confidence=round(conf_norm, 3),
        quality_score=score,
        issues=tuple(issues),
    )


def _find_qr_quad(gray_crop: Any) -> Any | None:
    """Locate a 4-corner convex QR quadrilateral inside a tight detector ROI."""
    if cv2 is None or np is None or not hasattr(gray_crop, "shape"):
        return None
    src = gray_crop if int(gray_crop.ndim) == 2 else cv2.cvtColor(gray_crop, cv2.COLOR_BGR2GRAY)
    if min(src.shape[:2]) < 32:
        return None
    from vision.qr_scanner import _order_quad_points

    min_area = src.shape[0] * src.shape[1] * 0.08
    # Try Otsu first (clean lighting), then adaptive Gaussian (shadows/glare on box edge)
    masks = [
        cv2.threshold(src, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1],
        cv2.adaptiveThreshold(src, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 9),
    ]
    for mask in masks:
        for k in (15, 11, 21):
            inv = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
            inv = cv2.morphologyEx(inv, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            contours, _ = cv2.findContours(inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            largest = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest) < min_area:
                continue
            hull = cv2.convexHull(largest)
            peri = cv2.arcLength(hull, True)
            for eps in (0.03, 0.04, 0.05, 0.02, 0.06, 0.08):
                approx = cv2.approxPolyDP(hull, eps * peri, True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    return _order_quad_points(approx.reshape(4, 2).astype(np.float32))
    return None


def rectify_qr_trapezoid(gray_crop: Any, *, expand: float = 1.02, out_size: int = 360) -> Any | None:
    """Automatically rectify an oblique QR trapezoid inside a localized ROI using its dark-module hull."""
    if cv2 is None or np is None or not hasattr(gray_crop, "shape"):
        return None
    src = gray_crop if int(gray_crop.ndim) == 2 else cv2.cvtColor(gray_crop, cv2.COLOR_BGR2GRAY)
    try:
        quad = _find_qr_quad(src)
        if quad is None:
            return None
        ctr = quad.mean(axis=0)
        expanded = (ctr + (quad - ctr) * float(expand)).astype(np.float32)
        pad = int(round(out_size * 0.08))
        dst = np.float32(
            [[pad, pad], [out_size - pad, pad], [out_size - pad, out_size - pad], [pad, out_size - pad]]
        )
        mat = cv2.getPerspectiveTransform(expanded, dst)
        return cv2.warpPerspective(src, mat, (out_size, out_size), borderValue=220)
    except Exception as exc:
        LOGGER.debug("rectify_qr_trapezoid failed: %s", exc)
        return None


def _line_intersect_2d(p1: Any, p2: Any, p3: Any, p4: Any) -> Any | None:
    x1, y1 = float(p1[0]), float(p1[1])
    x2, y2 = float(p2[0]), float(p2[1])
    x3, y3 = float(p3[0]), float(p3[1])
    x4, y4 = float(p4[0]), float(p4[1])
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-6:
        return None
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom
    return np.array([px, py], dtype=np.float32)


def _finder_quad(contour: Any) -> Any:
    hull = cv2.convexHull(contour)
    peri = cv2.arcLength(hull, True)
    for eps in (0.04, 0.06, 0.08, 0.03, 0.10):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float32)
    return cv2.boxPoints(cv2.minAreaRect(contour)).astype(np.float32)


def _order_quad_tl_tr_br_bl(pts: Any) -> Any:
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def warp_3finder_qr(
    gray_crop: Any,
    *,
    n_modules: int = 21,
    cell_px: float = 12.0,
) -> Any | None:
    """Projectively rectify a QR ROI using 12 exact finder corners (findHomography) + paper-matched quiet zone.

    Avoids 4-corner line-extrapolation error and avoids pure-white border artifacts that distort Otsu/binarizers.
    """
    if cv2 is None or np is None or not hasattr(gray_crop, "shape"):
        return None
    src = gray_crop if int(gray_crop.ndim) == 2 else cv2.cvtColor(gray_crop, cv2.COLOR_BGR2GRAY)
    if min(src.shape[:2]) < 32:
        return None
    try:
        masks = (
            cv2.adaptiveThreshold(src, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 8),
            cv2.threshold(src, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1],
        )
        uniq: list[tuple[float, tuple[float, float], Any]] = []
        for bw in masks:
            contours, hier = cv2.findContours(bw, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            if hier is None or not contours:
                continue
            h_arr = hier[0]
            found: list[tuple[float, tuple[float, float], Any]] = []
            max_area = float(src.size) * 0.25
            for i, c in enumerate(contours):
                area = float(cv2.contourArea(c))
                if area < 150.0 or area > max_area:
                    continue
                ch = int(h_arr[i][2])
                if ch < 0:
                    continue
                gr = int(h_arr[ch][2])
                if gr < 0:
                    continue
                a_ch = float(cv2.contourArea(contours[ch]))
                a_gr = float(cv2.contourArea(contours[gr]))
                if a_ch > 0.0 and 0.12 < (a_gr / a_ch) < 0.75 and 0.20 < (a_ch / area) < 0.85:
                    m = cv2.moments(c)
                    if m["m00"] > 0.0:
                        found.append((area, (m["m10"] / m["m00"], m["m01"] / m["m00"]), c))
            cand_uniq: list[tuple[float, tuple[float, float], Any]] = []
            for item in sorted(found, key=lambda x: x[0], reverse=True):
                if all(math.hypot(item[1][0] - u[1][0], item[1][1] - u[1][1]) > 15.0 for u in cand_uniq):
                    cand_uniq.append(item)
            if len(cand_uniq) >= 3:
                uniq = cand_uniq[:3]
                break
        if len(uniq) < 3:
            return None

        pts = [np.array(u[1], dtype=np.float32) for u in uniq]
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

        qt = _order_quad_tl_tr_br_bl(_finder_quad(uniq[ti][2]))
        qtr = _order_quad_tl_tr_br_bl(_finder_quad(uniq[tr_i][2]))
        qbl = _order_quad_tl_tr_br_bl(_finder_quad(uniq[bl_i][2]))
        src12 = np.vstack([qt, qtr, qbl])

        paper_val = int(np.percentile(src, 88))
        pad = 4.0 * float(cell_px)
        sz = int(round((int(n_modules) + 8) * float(cell_px)))

        def _box(mx: int, my: int) -> Any:
            return np.float32(
                [
                    [pad + mx * cell_px, pad + my * cell_px],
                    [pad + (mx + 7) * cell_px, pad + my * cell_px],
                    [pad + (mx + 7) * cell_px, pad + (my + 7) * cell_px],
                    [pad + mx * cell_px, pad + (my + 7) * cell_px],
                ]
            )

        dst12 = np.vstack([_box(0, 0), _box(int(n_modules) - 7, 0), _box(0, int(n_modules) - 7)])
        homog, _ = cv2.findHomography(src12, dst12, 0)
        if homog is None:
            return None
        return cv2.warpPerspective(src, homog, (sz, sz), borderValue=paper_val)
    except Exception as exc:
        LOGGER.debug("warp_3finder_qr failed: %s", exc)
        return None


def build_rectified_qr_variants(gray_crop: Any, *, out_size: int = 360) -> list[tuple[str, Any]]:
    """Build ordered rectified QR representations tuned for oblique high-ISO IMX477 frames.

    Tries 12-corner finder homography with paper-matched quiet zone first (proven on Pi 4
    with wechat_qrcode in ~99 ms and laptop with zxing-cpp 3.2.2 in ~22 ms), then falls
    back to outer-hull trapezoid rectification.
    """
    if cv2 is None or np is None or not hasattr(gray_crop, "shape"):
        return []
    src = gray_crop if int(gray_crop.ndim) == 2 else cv2.cvtColor(gray_crop, cv2.COLOR_BGR2GRAY)
    k3 = np.ones((3, 3), np.uint8)
    variants: list[tuple[str, Any]] = []

    # 1. EXACT 12-corner 3-finder projective homography (paper-matched borderValue)
    for n_mods in (21, 25, 29):
        w3f = warp_3finder_qr(src, n_modules=n_mods, cell_px=12.0)
        if w3f is None:
            break
        vtag = f"v{(n_mods - 17) // 4}"
        variants.append((f"rectify_3f_{vtag}_gray", w3f))
        if n_mods == 21:
            paper_val = int(np.percentile(src, 88))
            wc = w3f.copy()
            qb = int(round(4.0 * 12.0 - 12.0 * 1.2))
            wc[:, :qb] = paper_val
            wc[:, -qb:] = paper_val
            wc[:qb, :] = paper_val
            wc[-qb:, :] = paper_val
            variants.append(("rectify_3f_v1_clean", wc))
            variants.append(("rectify_3f_v1_otsu", cv2.threshold(wc, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]))

    # 2. Fallback: dark-module hull 4-corner trapezoid warp
    quad = _find_qr_quad(src)
    if quad is None:
        return variants
    ctr = quad.mean(axis=0)

    def _warp(size: int, exp: float = 1.02) -> Any:
        qe = (ctr + (quad - ctr) * float(exp)).astype(np.float32)
        pad = int(round(size * 0.08))
        dst = np.float32([[pad, pad], [size - pad, pad], [size - pad, size - pad], [pad, size - pad]])
        return cv2.warpPerspective(src, cv2.getPerspectiveTransform(qe, dst), (size, size), borderValue=220)

    # Primary fallback path: 360x360 gray, Otsu, denoised Otsu, and adaptive threshold
    w360 = _warp(out_size, 1.02)
    variants.append(("rectify_gray", w360))
    ot360 = cv2.threshold(w360, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    variants.append(("rectify_otsu", ot360))
    variants.append(("rectify_otsu_clean", cv2.morphologyEx(ot360, cv2.MORPH_OPEN, k3)))
    # Multi-scale + Gaussian pre-Otsu cleanup (eliminates high-gain speckle on oblique IMX477 frames)
    for sz in (360, 320, 280):
        ws = w360 if sz == out_size else _warp(sz, 1.02)
        wb = cv2.GaussianBlur(ws, (3, 3), 0)
        ob = cv2.threshold(wb, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        variants.append((f"rectify_{sz}_otsu", ob))
        variants.append((f"rectify_{sz}_open", cv2.morphologyEx(ob, cv2.MORPH_OPEN, k3)))
    # Margin sweep for slight detector/hull shifts
    for exp, tag in ((1.00, "e100"), (1.03, "e103"), (1.05, "e105")):
        we = _warp(360, exp)
        oe = cv2.threshold(we, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        variants.append((f"rectify_{tag}_otsu", oe))
        variants.append((f"rectify_{tag}_open", cv2.morphologyEx(oe, cv2.MORPH_OPEN, k3)))
    # Adaptive, sharpened, inverted, and upscaled fallbacks
    variants.append(("rectify_adaptive", cv2.adaptiveThreshold(w360, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 35, 7)))
    sharp = cv2.addWeighted(w360, 1.8, cv2.GaussianBlur(w360, (0, 0), 1.5), -0.8, 0)
    variants.append(("rectify_sharp_otsu", cv2.threshold(sharp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]))
    variants.append(("rectify_inv_otsu", cv2.threshold(w360, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]))
    return variants


def select_enhancements(
    gray_patch: Any,
    quality: ImageQualityReport,
) -> list[tuple[str, Any]]:
    """Generate targeted preprocessing variants based strictly on measured image issues."""
    if cv2 is None or not hasattr(gray_patch, "shape"):
        return []
    variants: list[tuple[str, Any]] = []
    issues = set(quality.issues)
    src = gray_patch

    if "small_qr" in issues and max(src.shape[:2]) < 960:
        src = cv2.resize(src, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        variants.append(("upscale2x", src))

    if "noisy" in issues:
        denoised = cv2.bilateralFilter(src, d=5, sigmaColor=40, sigmaSpace=40)
        variants.append(("denoise", denoised))
        src = denoised

    if "low_contrast" in issues or "underexposed" in issues or "overexposed" in issues:
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(src)
        variants.append(("clahe", clahe))

    if "glare" in issues or "underexposed" in issues or "overexposed" in issues:
        adaptive = cv2.adaptiveThreshold(
            src, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 7
        )
        variants.append(("adaptive", adaptive))

    if "blur" in issues or "motion_blur" in issues:
        blurred = cv2.GaussianBlur(src, (0, 0), 1.5)
        sharp = cv2.addWeighted(src, 1.8, blurred, -0.8, 0)
        variants.append(("sharpen", sharp))

    # Fallback single Otsu pass only if contrast is borderline and no thresholding was selected yet
    if "adaptive" not in {k for k, _ in variants} and quality.contrast_std < 55.0:
        _, otsu = cv2.threshold(src, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        variants.append(("otsu", otsu))

    return variants


@dataclass(frozen=True)
class BurstFrameItem:
    """One captured original frame handed off to the background QR batch worker."""

    image_id: str
    mission_id: str
    timestamp_mono: float
    image: Any
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class FrameDecodeRecord:
    """Per-photograph detection, quality, enhancement, and decode audit record."""

    image_id: str
    qr_detected: bool
    detection_confidence: float
    qr_bbox: tuple[int, int, int, int] | None
    quality: dict[str, Any]
    decoded_payload: str | None
    decoder_name: str | None
    variant_used: str | None
    variants_tried: list[str]
    elapsed_ms: float
    failure_reason: str | None = None
    original_path: str | None = None
    processed_paths: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class BurstVerificationSummary:
    """Final multi-image independent evidence verification output."""

    mission_id: str
    capture_id: str
    verification_status: str
    decoded_payload: str | None
    supporting_image_ids: tuple[str, ...]
    independent_images_captured: int
    independent_images_processed: int
    qr_detected_count: int
    decoded_image_count: int
    conflicting_payloads: tuple[str, ...]
    decoder_name: str | None
    avg_detection_confidence: float
    processing_time_ms: float
    failure_reason: str | None
    records: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def verify_burst_results(
    mission_id: str,
    capture_id: str,
    records: Sequence[FrameDecodeRecord],
    *,
    total_captured: int,
    processing_time_ms: float,
    min_verified_images: int = 2,
    timed_out: bool = False,
) -> BurstVerificationSummary:
    """Verify decoded payloads strictly across INDEPENDENT original photographs.

    Enhancement variants of the same photograph never contribute extra votes.
    Conflicting payloads always produce AMBIGUOUS_RESULT (never silently pick one).
    """
    unique_by_img: dict[str, FrameDecodeRecord] = {}
    for rec in records:
        unique_by_img[rec.image_id] = rec
    uniq = list(unique_by_img.values())

    detected_cnt = sum(1 for r in uniq if r.qr_detected)
    payload_to_ids: dict[str, list[str]] = {}
    decoders_for_payload: dict[str, list[str]] = {}
    for r in uniq:
        if r.decoded_payload:
            payload_to_ids.setdefault(r.decoded_payload, []).append(r.image_id)
            if r.decoder_name:
                decoders_for_payload.setdefault(r.decoded_payload, []).append(r.decoder_name)

    confs = [r.detection_confidence for r in uniq if r.qr_detected]
    avg_conf = round(sum(confs) / len(confs), 3) if confs else 0.0
    decoded_cnt = sum(len(v) for v in payload_to_ids.values())

    if len(payload_to_ids) > 1:
        status = STATUS_AMBIGUOUS_RESULT
        payload = None
        support: tuple[str, ...] = ()
        decoder = None
        reason: str | None = f"Conflicting payloads across independent images: {sorted(payload_to_ids.keys())}"
    elif len(payload_to_ids) == 1:
        payload = next(iter(payload_to_ids))
        support = tuple(payload_to_ids[payload])
        dec_counts = Counter(decoders_for_payload.get(payload, []))
        decoder = dec_counts.most_common(1)[0][0] if dec_counts else None
        if len(support) >= max(2, int(min_verified_images)):
            status = STATUS_SUCCESS_VERIFIED
            reason = None
        else:
            status = STATUS_SUCCESS_SINGLE_IMAGE
            reason = f"Only {len(support)} independent image(s) decoded; threshold is {min_verified_images}."
    elif timed_out:
        status = STATUS_PROCESSING_TIMEOUT
        payload = None
        support = ()
        decoder = None
        reason = "Background QR batch processing exceeded time budget."
    elif detected_cnt > 0:
        status = STATUS_QR_DETECTED_NOT_DECODED
        payload = None
        support = ()
        decoder = None
        reason = f"QR localized in {detected_cnt}/{len(uniq)} image(s) but could not be decoded."
    else:
        status = STATUS_QR_NOT_FOUND
        payload = None
        support = ()
        decoder = None
        reason = "No QR code detected in captured burst."

    return BurstVerificationSummary(
        mission_id=mission_id,
        capture_id=capture_id,
        verification_status=status,
        decoded_payload=payload,
        supporting_image_ids=support,
        independent_images_captured=int(total_captured),
        independent_images_processed=len(uniq),
        qr_detected_count=detected_cnt,
        decoded_image_count=decoded_cnt,
        conflicting_payloads=tuple(sorted(payload_to_ids.keys())) if len(payload_to_ids) > 1 else (),
        decoder_name=decoder,
        avg_detection_confidence=avg_conf,
        processing_time_ms=round(float(processing_time_ms), 2),
        failure_reason=reason,
        records=tuple(asdict(r) for r in uniq),
    )


class BurstCaptureWriter:
    """Writes structured Phase 2 evidence directories while enforcing disk-free safety reserves."""

    def __init__(self, base_dir: str | Path, reserve_bytes: int = 128 << 20) -> None:
        self._base_dir = Path(base_dir)
        self._reserve_bytes = int(reserve_bytes)

    def prepare_mission_dirs(self, mission_id: str) -> dict[str, Path]:
        root = self._base_dir / mission_id / "qr_capture"
        dirs = {
            "root": root,
            "original": root / "original",
            "processed": root / "processed",
            "model_outputs": root / "model_outputs",
            "results": root / "results",
        }
        for d in dirs.values():
            d.mkdir(parents=True, exist_ok=True)
        return dirs

    def _has_disk_space(self, target_dir: Path, needed_bytes: int) -> bool:
        try:
            free = shutil.disk_usage(target_dir).free
            return free >= (needed_bytes + self._reserve_bytes)
        except OSError:
            return False

    def save_original(
        self,
        dirs: dict[str, Path],
        item: BurstFrameItem,
        jpeg_quality: int = 95,
    ) -> str | None:
        if cv2 is None or not hasattr(item.image, "shape"):
            return None
        ok, enc = cv2.imencode(".jpg", item.image, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
        if not ok:
            return None
        data = enc.tobytes()
        if not self._has_disk_space(dirs["original"], len(data)):
            LOGGER.warning("BurstCaptureWriter skipped original %s due to low disk space.", item.image_id)
            return None
        img_path = dirs["original"] / f"{item.image_id}.jpg"
        meta_path = dirs["original"] / f"{item.image_id}.json"
        if not img_path.exists():
            img_path.write_bytes(data)
        meta_payload = {
            "image_id": item.image_id,
            "mission_id": item.mission_id,
            "timestamp_mono": item.timestamp_mono,
            "dimensions": [int(item.image.shape[1]), int(item.image.shape[0])],
            **item.metadata,
        }
        meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
        return str(img_path)

    def save_variant(
        self,
        dirs: dict[str, Path],
        image_id: str,
        variant_name: str,
        image: Any,
    ) -> str | None:
        if cv2 is None or not hasattr(image, "shape"):
            return None
        ok, enc = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if not ok:
            return None
        data = enc.tobytes()
        if not self._has_disk_space(dirs["processed"], len(data)):
            return None
        out = dirs["processed"] / f"{image_id}_{variant_name}.jpg"
        out.write_bytes(data)
        return str(out)

    def save_summary(self, dirs: dict[str, Path], summary: BurstVerificationSummary) -> str | None:
        blob = json.dumps(summary.to_dict(), indent=2).encode("utf-8")
        if not self._has_disk_space(dirs["results"], len(blob)):
            return None
        out = dirs["results"] / f"{summary.capture_id}.json"
        tmp = out.with_suffix(".tmp")
        tmp.write_bytes(blob)
        tmp.replace(out)
        return str(out)


class BackgroundQrBatchWorker:
    """Asynchronous, bounded-queue QR burst processor decoupled from flight control."""

    def __init__(
        self,
        scanner: QRScanner,
        *,
        locator_fn: Callable[[Any], list[tuple[tuple[int, int, int, int], float]]] | None = None,
        writer: BurstCaptureWriter | None = None,
        max_queue_size: int = 4,
        batch_timeout_s: float = 12.0,
        min_verified_images: int = 2,
    ) -> None:
        self._scanner = scanner
        self._locator_fn = locator_fn
        self._writer = writer
        self._queue: queue.Queue[tuple[str, str, list[BurstFrameItem]] | None] = queue.Queue(
            maxsize=max(1, int(max_queue_size))
        )
        self._batch_timeout_s = float(batch_timeout_s)
        self._min_verified_images = max(2, int(min_verified_images))
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._queue_overflows = 0
        self._last_summary: BurstVerificationSummary | None = None
        self._status: dict[str, Any] = {
            "active": False,
            "mission_id": None,
            "capture_id": None,
            "images_captured": 0,
            "images_processed": 0,
            "queue_len": 0,
            "queue_overflows": 0,
            "verification_status": "IDLE",
            "decoded_payload": None,
            "processing_time_ms": 0.0,
            "failure_reason": None,
        }

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="qr-burst-worker", daemon=True)
        self._thread.start()

    def stop(self, timeout_s: float = 2.0) -> None:
        self._stop.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout_s)
        self._thread = None

    def submit_burst(self, mission_id: str, capture_id: str, items: Sequence[BurstFrameItem]) -> bool:
        """Non-blocking handoff of 5-6 captured photographs to the background worker."""
        if not items:
            return False
        try:
            self._queue.put_nowait((mission_id, capture_id, list(items)))
        except queue.Full:
            with self._lock:
                self._queue_overflows += 1
                self._status["queue_overflows"] = self._queue_overflows
                self._status["failure_reason"] = "QR burst queue full (overflow dropped safely)."
            LOGGER.warning("BackgroundQrBatchWorker queue full; dropped burst %s/%s.", mission_id, capture_id)
            return False
        with self._lock:
            self._status.update(
                queue_len=self._queue.qsize(),
                mission_id=mission_id,
                capture_id=capture_id,
                images_captured=len(items),
                verification_status="QUEUED",
            )
        return True

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            out = dict(self._status)
            out["queue_len"] = self._queue.qsize()
            return out

    @property
    def last_summary(self) -> BurstVerificationSummary | None:
        with self._lock:
            return self._last_summary

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                job = self._queue.get(timeout=0.25)
            except queue.Empty:
                continue
            if job is None:
                break
            mission_id, capture_id, items = job
            try:
                summary = self._process_batch(mission_id, capture_id, items)
                with self._lock:
                    self._last_summary = summary
                    self._status.update(
                        active=False,
                        mission_id=mission_id,
                        capture_id=capture_id,
                        images_captured=summary.independent_images_captured,
                        images_processed=summary.independent_images_processed,
                        verification_status=summary.verification_status,
                        decoded_payload=summary.decoded_payload,
                        processing_time_ms=summary.processing_time_ms,
                        failure_reason=summary.failure_reason,
                    )
            except Exception as exc:
                LOGGER.exception("BackgroundQrBatchWorker batch failure: %s", exc)
                with self._lock:
                    self._status.update(
                        active=False,
                        verification_status=STATUS_PROCESSING_FAILED,
                        failure_reason=f"{type(exc).__name__}: {exc}",
                    )

    def _process_batch(
        self,
        mission_id: str,
        capture_id: str,
        items: list[BurstFrameItem],
    ) -> BurstVerificationSummary:
        t_batch0 = time.perf_counter()
        dirs = self._writer.prepare_mission_dirs(mission_id) if self._writer is not None else None
        with self._lock:
            self._status.update(
                active=True,
                images_captured=len(items),
                images_processed=0,
                verification_status="PROCESSING",
                failure_reason=None,
            )

        # Save all original frames first and compute initial quality score for ranking
        prepared: list[tuple[BurstFrameItem, str | None, tuple[int, int, int, int] | None, float, ImageQualityReport]] = []
        for item in items:
            orig_path = self._writer.save_original(dirs, item) if (self._writer is not None and dirs is not None) else None
            qr_bbox: tuple[int, int, int, int] | None = None
            qr_conf = 0.0
            if self._locator_fn is not None:
                try:
                    dets = self._locator_fn(item.image)
                    if dets:
                        qr_bbox, qr_conf = dets[0][0], float(dets[0][1])
                except Exception as exc:
                    LOGGER.debug("Locator failed on %s: %s", item.image_id, exc)
            q_rep = assess_qr_image_quality(item.image, qr_bbox=qr_bbox, detection_confidence=qr_conf)
            prepared.append((item, orig_path, qr_bbox, qr_conf, q_rep))

        # Process highest-quality photographs first
        prepared.sort(key=lambda tup: tup[4].quality_score, reverse=True)

        records: list[FrameDecodeRecord] = []
        payload_hits: Counter[str] = Counter()
        timed_out = False

        for item, orig_path, qr_bbox, qr_conf, q_rep in prepared:
            if self._stop.is_set() or (time.perf_counter() - t_batch0) > self._batch_timeout_s:
                timed_out = True
                break
            t_img0 = time.perf_counter()
            img = item.image
            gray = img if (hasattr(img, "ndim") and int(img.ndim) == 2) else (
                cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if (cv2 is not None and hasattr(img, "shape")) else img
            )
            crop = gray
            if qr_bbox is not None and hasattr(gray, "shape"):
                bx, by, bw, bh = qr_bbox
                pad = max(12, int(round(max(bw, bh) * 0.30)))
                ih, iw = int(gray.shape[0]), int(gray.shape[1])
                x0, y0 = max(0, bx - pad), max(0, by - pad)
                x1, y1 = min(iw, bx + bw + pad), min(ih, by + bh + pad)
                if (x1 - x0) >= 12 and (y1 - y0) >= 12:
                    crop = gray[y0:y1, x0:x1]

            tried: list[str] = ["original"]
            saved_variants: list[str] = []
            res: QRDecodeResult | None = self._scanner.scan_frame(crop, fast_preview=True)
            variant_used = "original" if res is not None else None

            if res is None:
                # For oblique captures (e.g., 62 deg pitch), sweep rectified QR representations
                # from a tight ROI around the outdoor10k bounding box, stopping on the FIRST hit.
                if qr_bbox is not None and hasattr(gray, "shape"):
                    bx, by, bw, bh = qr_bbox
                    ih, iw = int(gray.shape[0]), int(gray.shape[1])
                    tpad = 10
                    tight_crop = gray[max(0, by - tpad):min(ih, by + bh + tpad), max(0, bx - tpad):min(iw, bx + bw + tpad)]
                    if self._writer is not None and dirs is not None:
                        self._writer.save_variant(dirs, item.image_id, "tight_roi", tight_crop)
                    for r_name, r_img in build_rectified_qr_variants(tight_crop):
                        if self._stop.is_set() or (time.perf_counter() - t_batch0) > self._batch_timeout_s:
                            timed_out = True
                            break
                        tried.append(r_name)
                        if self._writer is not None and dirs is not None and r_name in ("rectify_gray", "rectify_otsu", "rectify_adaptive", "rectify_sharp_otsu"):
                            vp = self._writer.save_variant(dirs, item.image_id, r_name, r_img)
                            if vp:
                                saved_variants.append(vp)
                        r_cand = self._scanner.scan_frame(r_img, fast_preview=True)
                        if r_cand is not None:
                            res = r_cand
                            variant_used = r_name
                            if self._writer is not None and dirs is not None:
                                vp = self._writer.save_variant(dirs, item.image_id, f"WIN_{r_name}", r_img)
                                if vp:
                                    saved_variants.append(vp)
                            break
            if res is None:
                for v_name, v_img in select_enhancements(crop, q_rep):
                    if self._stop.is_set() or (time.perf_counter() - t_batch0) > self._batch_timeout_s:
                        timed_out = True
                        break
                    tried.append(v_name)
                    if self._writer is not None and dirs is not None:
                        vp = self._writer.save_variant(dirs, item.image_id, v_name, v_img)
                        if vp:
                            saved_variants.append(vp)
                    cand_res = self._scanner.scan_frame(v_img, fast_preview=True)
                    if cand_res is not None:
                        res = cand_res
                        variant_used = v_name
                        break

            rec_ms = round((time.perf_counter() - t_img0) * 1000.0, 2)
            detected = qr_bbox is not None or (res is not None)
            rec = FrameDecodeRecord(
                image_id=item.image_id,
                qr_detected=detected,
                detection_confidence=qr_conf,
                qr_bbox=qr_bbox,
                quality=q_rep.to_dict(),
                decoded_payload=res.payload if res is not None else None,
                decoder_name=res.decoder if res is not None else None,
                variant_used=variant_used,
                variants_tried=tried,
                elapsed_ms=rec_ms,
                failure_reason=None if res is not None else ("qr_detected_not_decoded" if detected else "qr_not_found"),
                original_path=orig_path,
                processed_paths=saved_variants,
            )
            records.append(rec)
            if res is not None and res.payload:
                payload_hits[res.payload] += 1
            with self._lock:
                self._status["images_processed"] = len(records)

            # Stop redundant work once we have strong agreement (>= min_verified_images + 1) and no conflict
            if len(payload_hits) == 1 and next(iter(payload_hits.values())) >= (self._min_verified_images + 1):
                break

        total_ms = (time.perf_counter() - t_batch0) * 1000.0
        summary = verify_burst_results(
            mission_id=mission_id,
            capture_id=capture_id,
            records=records,
            total_captured=len(items),
            processing_time_ms=total_ms,
            min_verified_images=self._min_verified_images,
            timed_out=timed_out,
        )
        if self._writer is not None and dirs is not None:
            self._writer.save_summary(dirs, summary)
        if summary.decoded_payload:
            LOGGER.info(
                "QR_RESULT_VERIFIED: status=%s payload=%r supporting=%s elapsed_ms=%.1f",
                summary.verification_status,
                summary.decoded_payload,
                list(summary.supporting_image_ids),
                summary.processing_time_ms,
            )
        return summary


# ---------------------------------------------------------------------------
# 30-Slot Circular Rolling QR Photo Buffer (Phase 2)
# ---------------------------------------------------------------------------
import os  # noqa: E402

QR_BUFFER_CAPACITY = 30
QR_CAPTURE_INTERVAL_MS = 250
QR_CAPTURE_ENABLED = True
QR_CAPTURE_MAX_DURATION = 15.0
QR_CAPTURE_STOP_ON_VERIFIED_RESULT = True
QR_CAPTURE_RETRY_LIMIT = 2


@dataclass(frozen=True)
class RingBufferSlotMeta:
    """Metadata stored alongside each reusable circular-buffer slot."""

    mission_id: str
    capture_session_id: str
    sequence_number: int
    slot_number: int
    filename: str
    file_path: str
    timestamp_mono: float
    timestamp_wall: float
    width: int
    height: int
    file_bytes: int
    replaced_sequence: int | None = None
    capture_status: str = "SAVED"
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CircularQrPhotoBuffer:
    """Thread-safe 30-slot rolling circular image buffer using atomic file replacement.

    - Logical slots cycle 1..capacity: ``slot_index = (sequence_number - 1) % capacity``.
    - Filenames reuse ``photo_01.jpg`` .. ``photo_30.jpg`` (never unbounded disk growth).
    - Global ``sequence_number`` increments monotonically (1, 2, ..., 30, 31, ..., 68, ...).
    - Atomic replacement writes a temp file, validates JPEG readability, writes metadata JSON,
      and swaps into place with ``os.replace()`` so readers never see partial files.
    """

    def __init__(
        self,
        buffer_dir: str | Path,
        *,
        capacity: int = QR_BUFFER_CAPACITY,
        jpeg_quality: int = 92,
    ) -> None:
        self.buffer_dir = Path(buffer_dir)
        self.capacity = max(1, int(capacity))
        self.jpeg_quality = max(50, min(100, int(jpeg_quality)))
        self._lock = threading.RLock()
        self._session_id: str = ""
        self._mission_id: str = ""
        self._sequence: int = 0
        self._latest_slot: int | None = None
        self._last_replaced_slot: int | None = None
        self._last_replaced_sequence: int | None = None
        self._last_timestamp_wall: float | None = None
        self._slots: dict[int, RingBufferSlotMeta] = {}
        self.buffer_dir.mkdir(parents=True, exist_ok=True)

    def start_session(self, mission_id: str, capture_session_id: str) -> None:
        with self._lock:
            self._mission_id = str(mission_id)
            self._session_id = str(capture_session_id)
            self._sequence = 0
            self._latest_slot = None
            self._last_replaced_slot = None
            self._last_replaced_sequence = None
            self._last_timestamp_wall = None
            self._slots.clear()
            LOGGER.info("CAPTURE_SESSION_STARTED: id=%s mission=%s capacity=%d", self._session_id, self._mission_id, self.capacity)

    def slot_filename(self, slot_number: int) -> str:
        return f"photo_{slot_number:02d}.jpg"

    def write_photo(
        self,
        image: Any,
        *,
        mission_id: str | None = None,
        timestamp_mono: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> RingBufferSlotMeta | None:
        """Atomically save one photograph into the next circular slot.

        Returns metadata on verified write, or ``None`` (preserving any existing slot) on failure.
        """
        if cv2 is None or not hasattr(image, "shape"):
            LOGGER.warning("CAMERA_CAPTURE_FAILED: invalid image or OpenCV unavailable.")
            return None

        h, w = int(image.shape[0]), int(image.shape[1])
        if h <= 0 or w <= 0:
            LOGGER.warning("CAMERA_CAPTURE_FAILED: empty frame shape %dx%d.", w, h)
            return None

        ok, enc = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if not ok or enc is None or int(enc.size) <= 0:
            LOGGER.warning("CAMERA_CAPTURE_FAILED: JPEG encoding failed for %dx%d image.", w, h)
            return None
        jpg_bytes = enc.tobytes()

        # Verify encoded JPEG readability before committing to any slot
        if np is not None:
            chk = cv2.imdecode(np.frombuffer(jpg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            if chk is None or chk.size == 0:
                LOGGER.warning("CAMERA_CAPTURE_FAILED: encoded JPEG failed readability verification.")
                return None

        with self._lock:
            self.buffer_dir.mkdir(parents=True, exist_ok=True)
            next_seq = self._sequence + 1
            slot_idx = (next_seq - 1) % self.capacity
            slot_num = slot_idx + 1
            prev_meta = self._slots.get(slot_num)
            replaced_seq = prev_meta.sequence_number if prev_meta is not None else None

            fname = self.slot_filename(slot_num)
            target_path = self.buffer_dir / fname
            tmp_path = self.buffer_dir / f".photo_{slot_num:02d}.tmp"
            meta_path = self.buffer_dir / f"photo_{slot_num:02d}.json"
            meta_tmp = self.buffer_dir / f".photo_{slot_num:02d}.json.tmp"

            now_mono = float(timestamp_mono if timestamp_mono is not None else time.monotonic())
            now_wall = time.time()
            meta = RingBufferSlotMeta(
                mission_id=str(mission_id or self._mission_id or "mission_001"),
                capture_session_id=str(self._session_id or "session_default"),
                sequence_number=next_seq,
                slot_number=slot_num,
                filename=fname,
                file_path=str(target_path),
                timestamp_mono=now_mono,
                timestamp_wall=now_wall,
                width=w,
                height=h,
                file_bytes=len(jpg_bytes),
                replaced_sequence=replaced_seq,
                capture_status="SAVED",
                extra=dict(metadata or {}),
            )

            try:
                tmp_path.write_bytes(jpg_bytes)
                if tmp_path.stat().st_size != len(jpg_bytes):
                    raise OSError("short write on temporary JPEG")
                meta_tmp.write_text(json.dumps(meta.to_dict(), indent=2), encoding="utf-8")
                os.replace(tmp_path, target_path)
                os.replace(meta_tmp, meta_path)
            except Exception as exc:
                for p in (tmp_path, meta_tmp):
                    try:
                        p.unlink(missing_ok=True)
                    except Exception:
                        pass
                LOGGER.warning("CAMERA_CAPTURE_FAILED: slot=%02d atomic write error: %s", slot_num, exc)
                return None

            self._sequence = next_seq
            self._latest_slot = slot_num
            self._last_timestamp_wall = now_wall
            self._slots[slot_num] = meta
            if replaced_seq is not None:
                self._last_replaced_slot = slot_num
                self._last_replaced_sequence = replaced_seq
                LOGGER.info(
                    "RING_BUFFER_OVERWRITE: sequence=%d slot=%02d replaced_sequence=%d file=%s",
                    next_seq,
                    slot_num,
                    replaced_seq,
                    fname,
                )
            else:
                LOGGER.info(
                    "CAMERA_CAPTURE_SUCCESS: sequence=%d slot=%02d file=%s bytes=%d",
                    next_seq,
                    slot_num,
                    fname,
                    len(jpg_bytes),
                )
            return meta

    def read_snapshot(self, slot_number: int) -> tuple[RingBufferSlotMeta, Any] | None:
        """Read a safe decoded copy of a buffer slot under lock (never sees partial writes)."""
        if cv2 is None:
            return None
        with self._lock:
            meta = self._slots.get(int(slot_number))
            if meta is None:
                return None
            path = Path(meta.file_path)
            if not path.is_file():
                return None
            img = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if img is None:
                return None
            return meta, img

    def list_slots(self) -> list[RingBufferSlotMeta]:
        """Return metadata for all active slots sorted newest-first."""
        with self._lock:
            return sorted(self._slots.values(), key=lambda m: m.sequence_number, reverse=True)

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "buffer_capacity": self.capacity,
                "buffer_count": len(self._slots),
                "global_sequence": self._sequence,
                "latest_slot": self._latest_slot,
                "replaced_slot": self._last_replaced_slot,
                "replaced_sequence": self._last_replaced_sequence,
                "latest_timestamp": self._last_timestamp_wall,
                "capture_session_id": self._session_id or None,
                "buffer_dir": str(self.buffer_dir),
            }

