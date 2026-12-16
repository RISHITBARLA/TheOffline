"""Replay recorded negative outdoor footage/images through detector + BoxVerifier (Task 5).

Requires zero locked false-positive targets across all frames; exits 0 iff ``locked_targets == 0``.

Usage:
  python -m tools.replay_negative_footage --input path/to/negatives --altitude 5.5
  python -m tools.replay_negative_footage --input flight_neg.mp4 --altitude 5.5 --backend yolo_ncnn
"""

from __future__ import annotations

import argparse
from collections import Counter
import dataclasses
import json
import sys
from pathlib import Path
from typing import Any

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.config_loader import load_settings  # noqa: E402
from navigation.boundary_manager import BoundaryDefinition, BoundaryManager  # noqa: E402
from navigation.geo import GeoOrigin  # noqa: E402
from vision.box_detection import BoxConfirmationTracker, create_box_detector, load_camera_calibration  # noqa: E402
from vision.box_verifier import BoxVerifier  # noqa: E402

_IMG_EXTS = frozenset({".jpg", ".jpeg", ".png", ".bmp"})


def _load_frames_from_source(source_path: Path, max_frames: int) -> list[Any]:
    if cv2 is None:
        raise RuntimeError("OpenCV (cv2) is required to load negative footage frames.")
    frames: list[Any] = []
    if source_path.is_dir():
        paths = sorted(p for p in source_path.iterdir() if p.is_file() and p.suffix.lower() in _IMG_EXTS)
        for img_path in paths[:max_frames]:
            img = cv2.imread(str(img_path))
            if img is not None:
                frames.append(img)
    elif source_path.is_file():
        if source_path.suffix.lower() in _IMG_EXTS:
            img = cv2.imread(str(source_path))
            if img is not None:
                frames.append(img)
        else:
            cap = cv2.VideoCapture(str(source_path))
            try:
                while len(frames) < max_frames:
                    ok, img = cap.read()
                    if not ok or img is None:
                        break
                    frames.append(img)
            finally:
                cap.release()
    else:
        raise FileNotFoundError(f"Negative footage path does not exist: {source_path}")
    return frames


def replay_negative_footage(
    source: Path,
    *,
    settings_path: Path = REPO_ROOT / "config" / "settings.json",
    altitude_m: float = 5.5,
    backend_override: str | None = None,
    max_frames: int = 300,
) -> dict[str, Any]:
    """Run detector + BoxVerifier + confirmation tracker over negative frames; count false locks."""
    settings = load_settings(settings_path)
    if backend_override:
        settings = dataclasses.replace(
            settings,
            vision=dataclasses.replace(settings.vision, box_detector_backend=backend_override.strip().lower()),
        )

    calib = load_camera_calibration(settings.project.camera_calib_config)
    detector = create_box_detector(settings.vision, calibration=calib)
    verifier = BoxVerifier(settings.vision, settings.camera, calibration=calib)
    tracker = BoxConfirmationTracker(
        required_hits=settings.vision.confirmation_frames,
        window_size=settings.vision.confirmation_window,
        max_center_jump_px=settings.vision.box_track_max_jump_px,
    )
    fence = BoundaryManager(
        BoundaryDefinition(shape="circle", circle_center_gps=(17.2830574, 78.5529811), circle_radius_m=40.0),
        margin_m=2.0,
        origin=GeoOrigin(17.2830574, 78.5529811),
    )

    frames = _load_frames_from_source(source, max_frames=max(1, int(max_frames)))
    raw_hits = 0
    accepted_frames = 0
    locked_targets = 0
    reject_counts: Counter[str] = Counter()

    try:
        for img in frames:
            h, w = int(img.shape[0]), int(img.shape[1])
            cands = detector.detect(img)
            if cands:
                raw_hits += 1
            vres = verifier.evaluate(
                cands,
                frame_w=w,
                frame_h=h,
                altitude_m=altitude_m,
                drone_ne=(0.0, 0.0),
                roll_rad=0.0,
                pitch_rad=0.0,
                yaw_rad=0.0,
                boundary=fence,
            )
            if vres.reject_reason:
                reject_counts[vres.reject_reason] += 1
            filtered = [vres.candidate] if (vres.accepted and vres.candidate is not None) else []
            if filtered:
                accepted_frames += 1
            bstate = tracker.update(filtered)
            if bstate.confirmed and vres.lock_approved:
                locked_targets += 1
    finally:
        close_fn = getattr(detector, "close", None)
        if callable(close_fn):
            close_fn()

    return {
        "source": str(source),
        "backend": detector.name,
        "altitude_m": float(altitude_m),
        "frames_replayed": len(frames),
        "raw_detector_hit_frames": raw_hits,
        "verifier_accepted_frames": accepted_frames,
        "locked_targets": locked_targets,
        "reject_reasons": dict(reject_counts),
        "passed": locked_targets == 0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Replay negative footage and assert zero locked false positives.")
    parser.add_argument("--input", type=Path, required=True, help="Directory of negative images or video file (.mp4/.avi).")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "config" / "settings.json")
    parser.add_argument("--altitude", type=float, default=5.5)
    parser.add_argument("--backend", type=str, default=None, help="Optional detector backend override (e.g. classical, yolo_ncnn).")
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)

    report = replay_negative_footage(
        args.input,
        settings_path=args.config,
        altitude_m=args.altitude,
        backend_override=args.backend,
        max_frames=args.max_frames,
    )
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(rendered + "\n", encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
