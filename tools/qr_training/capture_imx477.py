"""Bench-only synchronized Y-plane collection. Never connects to a flight controller."""
import argparse
import csv
import time
from pathlib import Path

import cv2

from core.config_loader import load_settings
from vision.fast_camera import FastCamera


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("session")
    parser.add_argument("print_id")
    parser.add_argument("payload", help="Printed truth or NONE for negatives")
    parser.add_argument("--frames", type=int, default=40)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--distance-m", type=float)
    parser.add_argument("--height-m", type=float)
    parser.add_argument("--angle-deg", type=float)
    args = parser.parse_args()
    if not args.session.isidentifier() or args.frames < 1:
        parser.error("Use a session identifier and a positive frame count")
    folder = args.root / args.session
    folder.mkdir(parents=True, exist_ok=False)
    camera = FastCamera(load_settings().camera)
    seen = set()
    try:
        camera.open()
        camera.start_stream()
        camera.set_high_res_qr_mode(True)
        deadline = time.monotonic()+max(20, args.frames*2)
        with (args.root/"field.csv").open("a", newline="", encoding="utf8") as f:
            writer = csv.writer(f)
            if not f.tell():
                writer.writerow("session_id print_id payload condition frame_id stream capture_time_ns image_path width height exposure_us gain qr_label_path qr_visible distance_m height_m angle_deg blur quality corners".split())
            while len(seen) < args.frames:
                if time.monotonic() > deadline:
                    raise TimeoutError("Insufficient distinct synchronized captures")
                frame = camera.get_latest_frame()
                if frame is None or frame.main_y is None or frame.timestamp_mono != frame.main_y_timestamp_mono:
                    continue
                meta = frame.main_metadata or {}
                stamp = meta.get("SensorTimestamp")
                if not stamp or stamp in seen:
                    continue
                seen.add(stamp)
                path = folder/f"{stamp}.png"
                if not cv2.imwrite(str(path),frame.main_y):
                    raise OSError(path)
                rel = path.relative_to(args.root)
                writer.writerow([args.session,args.print_id,args.payload,args.condition,stamp,"main_y",stamp,
                                 rel.as_posix(),*frame.main_y.shape[1::-1],meta.get("ExposureTime"),
                                 meta.get("AnalogueGain"),rel.with_suffix(".txt").as_posix(),"",
                                 args.distance_m,args.height_m,args.angle_deg,"","",""])
                f.flush()
    finally:
        camera.close()


if __name__ == "__main__":
    main()
