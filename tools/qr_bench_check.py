"""Verify the packaged QR runtime offline without camera, GPIO or MAVLink."""
import hashlib
import json
from pathlib import Path

import cv2
import zxingcpp

from core.config_loader import load_settings
from mission.qr_payload_parser import extract_two_digit_code, load_qr_rule
from vision.drone_qr import DroneQR, MODEL
from vision.qr_locator import QRLocator
from vision.qr_scanner import QRScanner, trace_decode


def main():
    root = Path(__file__).resolve().parents[1]
    for path, digest in json.loads((root/"sha256.json").read_text()).items():
        if hashlib.sha256((root/path).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Packaged file changed: {path}")
    cfg = load_settings().vision
    cv2.setNumThreads(1)
    worker = DroneQR(cfg, QRScanner(cfg))
    worker.locator = QRLocator(cfg, enabled=True, model=MODEL)
    print("Detector",worker.locator.backend.name)
    for code in ("00","09","42"):
        image = cv2.imread(str(root/"fixtures"/(code+".png")),0)
        boxes = worker.locator.detect(cv2.cvtColor(image,cv2.COLOR_GRAY2BGR))
        stats = {}
        with trace_decode() as trace:
            result = worker.scan(image,trace,stats)
            if trace.stopped() or not result or result.payload != code:
                raise RuntimeError(f"Decode failed for {code} {stats}")
        if len(boxes)!=1 or extract_two_digit_code(result.payload,load_qr_rule()).two_digit_code!=code:
            raise RuntimeError(f"Expected one box and matching digits for {code}")
        print(code,result.decoder,result.variant,len(boxes),"candidate")
    if "ncnn" not in worker.locator.backend.name:
        raise RuntimeError("ONNX worked but native NCNN is unverified")
    print("Offline fixtures passed. Hardware and flight readiness remain untested.")


if __name__ == "__main__":
    main()
