"""Optional offline QR detector. All detections are local to the padded box crop."""

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from vision.box_detection import YoloNcnnBoxDetector
from vision.qr_scanner import deskew_box_top_qr


def crop_box(image, bbox, padding=0.15):
    x, y, w, h = map(int, bbox)
    dx, dy = round(w * padding), round(h * padding)
    left, top = max(0, x - dx), max(0, y - dy)
    right, bottom = min(image.shape[1], x + w + dx), min(image.shape[0], y + h + dy)
    if min(w, h, right - left, bottom - top) <= 0 or padding < 0:
        raise ValueError("Invalid crop")
    return image[top:bottom, left:right]


def rectify(image):
    found, corners = cv2.QRCodeDetector().detect(image)
    if found:
        points = np.float32(corners).reshape(4, 2)
        if cv2.isContourConvex(points) and cv2.contourArea(points) > 16:
            target = np.float32([[40, 40], [250, 40], [250, 250], [40, 250]])
            return cv2.warpPerspective(
                image,
                cv2.getPerspectiveTransform(points, target),
                (290, 290),
                borderValue=(255, 255, 255),
            )
    return deskew_box_top_qr(image)


class QRLocator:
    name = "qr_locator"

    def __init__(self, config, *, enabled=False, model=None):
        self.backend = None
        if enabled:
            if model is None:
                raise ValueError("Enabled QR locator requires a model directory")
            self.backend = YoloNcnnBoxDetector(
                replace(config, box_model_path=str(Path(model)))
            )

    def detect(self, image):
        return self.backend.detect(image) if self.backend else []


def locate_decode(box, locator, scanner):
    """Return the first decoded result in rectified or local QR coordinates."""
    for candidate in locator.detect(box):
        patch = crop_box(box, candidate.bbox, 0.35)
        warped = rectify(patch)
        if warped is not None:
            result = scanner.scan_frame(warped)
            if result is not None:
                return result
        result = scanner.scan_frame(patch)
        if result is not None:
            return result
    return None


def scan_boxes(frame, detector, scanner, locator=None):
    """Run the configured box detector and optional locator on one frame."""
    for candidate in detector.detect(frame):
        patch = crop_box(frame, candidate.bbox)
        result = (
            locate_decode(patch, locator, scanner)
            if locator and locator.backend
            else scanner.scan_frame(patch)
        )
        if result is not None:
            return result
    return None
