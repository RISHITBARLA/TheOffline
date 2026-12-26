"""Worker-local QR recovery for a synchronized, padded main Y crop."""
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from vision.qr_locator import QRLocator
from vision.qr_scanner import _order_quad_points, zxingcpp

MODEL = Path(__file__).resolve().parents[1] / "models/qr_detector"


def checked_quad(points, shape):
    q = np.asarray(points, np.float32)
    if q.size != 8 or not np.isfinite(q).all():
        return None
    q = _order_quad_points(q.reshape(4, 2))
    sides = np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1)
    if (np.any(q < 0) or np.any(q >= shape[1::-1]) or not cv2.isContourConvex(q)
            or cv2.contourArea(q) < 100 or min(sides) < 6):
        return None
    return q


def warp(image, q):
    target = np.float32([[0, 0], [255, 0], [255, 255], [0, 255]])
    core = cv2.warpPerspective(image, cv2.getPerspectiveTransform(q, target), (256, 256))
    return cv2.copyMakeBorder(core, 52, 52, 52, 52, cv2.BORDER_CONSTANT, value=255)


def restore_motion(patch, trace):
    """Regularized inverse of short line exposures. No module prediction."""
    if max(patch.shape) > 384 or min(patch.shape) < 24:
        return
    h,w = patch.shape
    # Smooth transform sizes avoid costly prime-length FFTs on the Pi.
    rows, cols = cv2.getOptimalDFTSize(h+20), cv2.getOptimalDFTSize(w+20)
    padded = cv2.copyMakeBorder(patch,10,rows-h-10,10,cols-w-10,cv2.BORDER_REFLECT)
    spectrum = cv2.dft(padded.astype(np.float32),flags=cv2.DFT_COMPLEX_OUTPUT)
    kernel = np.zeros(padded.shape,np.float32)
    for radius in (3,4,2,6):
        slopes = [0] + [sign*i for i in range(radius,0,-1) for sign in (1,-1)]
        for dx,dy in [(radius,y) for y in slopes] + [(0,radius)]:
            if trace.stopped():
                return
            kernel.fill(0)
            cv2.line(kernel,(radius-dx,radius-dy),(radius+dx,radius+dy),1.)
            psf = cv2.dft(np.roll(kernel/kernel.sum(),(-radius,-radius),(0,1)),
                          flags=cv2.DFT_COMPLEX_OUTPUT)
            power = psf[:,:,0]**2 + psf[:,:,1]**2 + .035
            inverse = cv2.mulSpectrums(spectrum,psf,0,conjB=True)
            inverse[:,:,0] /= power
            inverse[:,:,1] /= power
            restored = cv2.idft(inverse,flags=cv2.DFT_REAL_OUTPUT | cv2.DFT_SCALE)
            yield f"line_{dx}_{dy}", np.rint(restored[10:h+10,10:w+10]*1.035).clip(0,255).astype(np.uint8)


class DroneQR:
    def __init__(self, config, scanner):
        self.config, self.scanner = config, scanner
        self.locator = None
        self.error = None

    def scan(self, image, trace, stats):
        if not isinstance(image, np.ndarray) or image.ndim != 2 or min(image.shape) < 12 or image.dtype != np.uint8:
            stats.update(stage="invalid")
            return None
        stats.update(size=list(image.shape[1::-1]), stage="raw")
        result = self.scanner.scan_frame(image, fast_preview=True)
        if result or trace.stopped():
            if result:
                self.describe(stats, checked_quad(result.polygon, image.shape))
                stats.update(bbox=result.bbox)
            return result
        start = time.perf_counter()
        boxes = []
        try:
            if self.locator is None and not self.error:
                self.locator = QRLocator(self.config, enabled=True, model=MODEL)
            if self.locator and not trace.stopped():
                stats.update(backend=self.locator.backend.name)
                boxes = self.locator.detect(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))
        except Exception as exc:
            self.locator = None
            self.error = type(exc).__name__
        stats.update(model_error=self.error, candidates=len(boxes),
                     inference_ms=round(1000*(time.perf_counter()-start), 2))
        if len(boxes) > 1:
            trace.conflict = True
        if trace.stopped():
            return None
        if boxes:
            box = boxes[0]
            x, y, w, h = map(int, box.bbox)
            stats.update(confidence=round(float(box.confidence), 3), bbox=[x, y, w, h])
            pad = round(max(w, h)*.35)
            left, top = max(0, x-pad), max(0, y-pad)
            patch = image[top:y+h+pad, left:x+w+pad]
            try:
                found, points = cv2.QRCodeDetector().detect(patch)
            except cv2.error:
                found = False
            q = checked_quad(points, patch.shape) if found else None
            if q is not None and not trace.stopped():
                original = q + np.float32([left, top])
                self.describe(stats, original)
                trace.quad = stats["corners"]
                trace.warped = warp(patch, q)
                stats.update(stage="rectified")
                result = self.scanner.scan_frame(trace.warped)
                if result and not trace.stopped():
                    return replace(result, polygon=trace.quad, bbox=cv2.boundingRect(original),
                                   variant="rectified/" + result.variant)
            # Proven oblique 62 deg path: 12-corner 3-finder homography on tight ROI
            # with paper-matched quiet zone (decoded in ~99 ms on Pi 4 via wechat_qrcode).
            if not trace.stopped():
                try:
                    from vision.qr_burst_pipeline import warp_3finder_qr
                    tpad = 12
                    tight = image[max(0, y - tpad):y + h + tpad, max(0, x - tpad):x + w + tpad]
                    w3f = warp_3finder_qr(tight, n_modules=21, cell_px=12.0)
                except Exception:
                    w3f = None
                if w3f is not None and not trace.stopped():
                    stats.update(stage="rectified_3f")
                    result = self.scanner.scan_frame(w3f, fast_preview=True)
                    if result and not trace.stopped():
                        return replace(result, polygon=[], bbox=(x, y, w, h),
                                       variant="rectified_3f/" + result.variant)
            if not trace.stopped():
                stats.update(stage="localized")
                # Top faces often compress vertically. Estimate scale from the
                # detector, then map actual decoded points back to sensor pixels.
                scale = min(4., max(1., w / max(1, h)))
                if scale > 1.25:
                    stretched = cv2.resize(patch, None, fx=1., fy=scale, interpolation=cv2.INTER_CUBIC)
                    result = self.scanner.scan_frame(stretched, fast_preview=True)
                    if result and not trace.stopped():
                        scale = stretched.shape[0] / patch.shape[0]
                        poly = [(a+left, round(b/scale)+top) for a,b in result.polygon]
                        self.describe(stats, checked_quad(poly, image.shape))
                        return replace(result, polygon=poly, bbox=(x,y,w,h),
                                       variant="aspect/" + result.variant)
                result = self.scanner.scan_frame(patch)
                if result is None and zxingcpp is not None and not trace.stopped():
                    for tag, restored in restore_motion(patch, trace):
                        result = self.scanner.scan_frame(restored, fast_preview=True, zxing_only=True)
                        if result is None and scale > 1.25 and not trace.stopped():
                            # Undo motion in the sensor plane before correcting foreshortening.
                            tall = cv2.resize(restored,None,fx=1.,fy=scale,interpolation=cv2.INTER_CUBIC)
                            result = self.scanner.scan_frame(tall,fast_preview=True,zxing_only=True)
                            if result:
                                ratio = restored.shape[0]/tall.shape[0]
                                poly = [(a,round(b*ratio)) for a,b in result.polygon]
                                result = replace(result,polygon=poly)
                                tag += "/aspect"
                        if result:
                            stats.update(stage="deblur")
                            result = replace(result, variant=tag)
                            break
                if result and not trace.stopped():
                    poly = [(a+left, b+top) for a, b in result.polygon]
                    self.describe(stats, checked_quad(poly, image.shape))
                    return replace(result, polygon=poly, bbox=(x, y, w, h))
        if not trace.stopped():
            stats.update(stage="recovery")
            result = self.scanner.scan_roi(image, (0, 0, *image.shape[1::-1]), padding_px=0)
            if result:
                self.describe(stats, checked_quad(result.polygon, image.shape))
                stats.setdefault("bbox", result.bbox)
            return result
        return None

    @staticmethod
    def describe(stats, q):
        if q is not None:
            sides = np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1)
            stats.update(corners=np.rint(q).astype(int).tolist(),
                         short_px=round(float(min(sides)), 1),
                         edge_ratio=round(float(min(sides)/max(sides)), 3))
