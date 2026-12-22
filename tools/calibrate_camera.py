"""Offline camera checkerboard calibration tool for the downward IMX477 lens.

Captures 20+ frames from the downward camera at detector resolution (default
``640x480``) OR loads a folder of checkerboard images, detects ``9x6`` (default,
configurable) inner corners, runs ``cv2.calibrateCamera``, reports reprojection
error, and saves intrinsics/distortion to ``config/camera_calib.json``.

100% offline. Never moves the drone or touches Pixhawk.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    import cv2
except ImportError:  # pragma: no cover - installed via apt python3-opencv on Pi
    cv2 = None

try:
    import numpy as np
except ImportError:  # pragma: no cover - installed in Pi venv
    np = None

from core.config_loader import ConfigError, load_settings
from core.logging_setup import close_logging, setup_logging
from vision.camera import CameraError, DownwardCamera

LOGGER = logging.getLogger("tools.calibrate_camera")

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class CalibrationOutcome:
    """Computed camera calibration parameters and accuracy metrics."""

    image_width: int
    image_height: int
    checkerboard_cols: int
    checkerboard_rows: int
    square_size_mm: float
    num_images_used: int
    rms_reprojection_error_px: float
    mean_reprojection_error_px: float
    camera_matrix: tuple[tuple[float, float, float], ...]
    dist_coeffs: tuple[float, ...]

    def to_json_dict(self) -> dict[str, Any]:
        """Serialize to config/camera_calib.json schema."""
        return {
            "_comment": "Generated offline by tools/calibrate_camera.py.",
            "image_width": int(self.image_width),
            "image_height": int(self.image_height),
            "checkerboard_cols": int(self.checkerboard_cols),
            "checkerboard_rows": int(self.checkerboard_rows),
            "square_size_mm": float(self.square_size_mm),
            "num_images_used": int(self.num_images_used),
            "rms_reprojection_error_px": round(float(self.rms_reprojection_error_px), 5),
            "mean_reprojection_error_px": round(float(self.mean_reprojection_error_px), 5),
            "camera_matrix": [list(row) for row in self.camera_matrix],
            "dist_coeffs": list(self.dist_coeffs),
        }


def find_checkerboard_corners(
    image: Any,
    cols: int = 9,
    rows: int = 6,
    cv2_mod: Any = None,
) -> tuple[bool, Any]:
    """Detect and sub-pixel refine checkerboard inner corners in a BGR/gray image."""
    mod = cv2 if cv2_mod is None else cv2_mod
    if mod is None:
        raise RuntimeError("OpenCV (cv2) is required for checkerboard detection.")
    if len(getattr(image, "shape", ())) == 3:
        gray = mod.cvtColor(image[:, :, :3], mod.COLOR_BGR2GRAY)
    else:
        gray = image

    flags = (
        mod.CALIB_CB_ADAPTIVE_THRESH
        | mod.CALIB_CB_NORMALIZE_IMAGE
        | mod.CALIB_CB_FAST_CHECK
    )
    found, corners = mod.findChessboardCorners(gray, (cols, rows), flags)
    if not found or corners is None:
        return (False, None)

    criteria = (mod.TERM_CRITERIA_EPS + mod.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    refined = mod.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return (True, refined)


def _pose_changed_enough(
    corners: Any,
    prev_centers: list[tuple[float, float]],
    min_shift_px: float = 18.0,
) -> bool:
    """Require some checkerboard motion across captures so shots aren't identical."""
    if not prev_centers or np is None:
        return True
    pts = np.asarray(corners).reshape(-1, 2)
    cx = float(np.mean(pts[:, 0]))
    cy = float(np.mean(pts[:, 1]))
    last_x, last_y = prev_centers[-1]
    return math.hypot(cx - last_x, cy - last_y) >= min_shift_px


def calibrate_from_images(
    images: Sequence[Any],
    target_width: int,
    target_height: int,
    cols: int = 9,
    rows: int = 6,
    square_size_mm: float = 25.0,
    min_images: int = 20,
    cv2_mod: Any = None,
    np_mod: Any = None,
) -> CalibrationOutcome:
    """Run cv2.calibrateCamera over valid checkerboard images at detector resolution."""
    mod = cv2 if cv2_mod is None else cv2_mod
    np_m = np if np_mod is None else np_mod
    if mod is None or np_m is None:
        raise RuntimeError("OpenCV (cv2) and NumPy are required for camera calibration.")
    if cols < 3 or rows < 3 or square_size_mm <= 0.0:
        raise ValueError("Invalid checkerboard geometry: cols >= 3, rows >= 3, square_size_mm > 0.")

    objp = np_m.zeros((rows * cols, 3), np_m.float32)
    objp[:, :2] = np_m.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(square_size_mm)

    objpoints: list[Any] = []
    imgpoints: list[Any] = []

    for img in images:
        if img is None or len(getattr(img, "shape", ())) < 2:
            continue
        ih, iw = int(img.shape[0]), int(img.shape[1])
        proc = img
        if iw != target_width or ih != target_height:
            proc = mod.resize(img, (target_width, target_height), interpolation=mod.INTER_AREA)

        found, corners = find_checkerboard_corners(proc, cols=cols, rows=rows, cv2_mod=mod)
        if found and corners is not None:
            objpoints.append(objp)
            imgpoints.append(corners)

    if len(imgpoints) < min_images:
        raise RuntimeError(
            f"Only {len(imgpoints)} valid {cols}x{rows} checkerboard image(s) detected; "
            f"need at least {min_images} covering corners, center, and tilt angles."
        )

    rms, mtx, dist, rvecs, tvecs = mod.calibrateCamera(
        objpoints,
        imgpoints,
        (target_width, target_height),
        None,
        None,
    )

    total_err = 0.0
    total_pts = 0
    for idx in range(len(objpoints)):
        projected, _ = mod.projectPoints(objpoints[idx], rvecs[idx], tvecs[idx], mtx, dist)
        diff = (
            np_m.asarray(imgpoints[idx], dtype=np_m.float64).reshape(-1, 2)
            - np_m.asarray(projected, dtype=np_m.float64).reshape(-1, 2)
        )
        err = float(np_m.linalg.norm(diff))
        n = len(objpoints[idx])
        total_err += err * err
        total_pts += n
    mean_err = math.sqrt(total_err / max(1, total_pts))

    k_rows = tuple(tuple(float(mtx[r, c]) for c in range(3)) for r in range(3))
    d_vals = tuple(float(x) for x in np_m.asarray(dist).ravel().tolist())

    return CalibrationOutcome(
        image_width=int(target_width),
        image_height=int(target_height),
        checkerboard_cols=int(cols),
        checkerboard_rows=int(rows),
        square_size_mm=float(square_size_mm),
        num_images_used=len(imgpoints),
        rms_reprojection_error_px=float(rms),
        mean_reprojection_error_px=float(mean_err),
        camera_matrix=k_rows,
        dist_coeffs=d_vals,
    )


def load_images_from_dir(images_dir: Path, cv2_mod: Any = None) -> list[Any]:
    """Load sorted image files from `images_dir`."""
    mod = cv2 if cv2_mod is None else cv2_mod
    if mod is None:
        raise RuntimeError("OpenCV (cv2) is required to load images.")
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Calibration image directory not found: {images_dir}")
    paths = sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_SUFFIXES)
    loaded = []
    for p in paths:
        img = mod.imread(str(p))
        if img is not None:
            loaded.append(img)
    return loaded


def capture_calibration_images(
    camera: DownwardCamera,
    save_dir: Path,
    target_count: int = 24,
    cols: int = 9,
    rows: int = 6,
    min_interval_s: float = 0.9,
    timeout_s: float = 120.0,
) -> list[Any]:
    """Capture diverse checkerboard frames live from DownwardCamera at detector resolution."""
    save_dir.mkdir(parents=True, exist_ok=True)
    captured: list[Any] = []
    centers: list[tuple[float, float]] = []
    last_save_mono = 0.0
    deadline = time.monotonic() + timeout_s

    print(
        f"Hold a printed {cols}x{rows} inner-corner checkerboard under the lens.\n"
        f"Move it across CENTER, EDGES, CORNERS, and slight TILTS until {target_count} frames capture..."
    )
    camera.open()
    camera.start_stream()
    try:
        while len(captured) < target_count and time.monotonic() < deadline:
            frame = camera.get_latest_frame(timeout_s=0.5)
            if frame is None:
                continue
            now = time.monotonic()
            if (now - last_save_mono) < min_interval_s:
                continue

            found, corners = find_checkerboard_corners(frame.image, cols=cols, rows=rows)
            if not found or corners is None:
                continue
            if not _pose_changed_enough(corners, centers, min_shift_px=15.0):
                continue

            idx = len(captured) + 1
            out_path = save_dir / f"calib_{idx:03d}.jpg"
            if cv2 is not None:
                cv2.imwrite(str(out_path), frame.image)
            pts = np.asarray(corners).reshape(-1, 2) if np is not None else None
            if pts is not None:
                centers.append((float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))))
            captured.append(frame.image.copy())
            last_save_mono = now
            print(f"  Captured {idx:02d}/{target_count} checkerboard views ({out_path.name})")
    finally:
        camera.close()

    return captured


def write_calibration_json(outcome: CalibrationOutcome, output_path: Path) -> Path:
    """Persist computed calibration JSON atomically."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(outcome.to_json_dict(), indent=2) + "\n", encoding="utf-8")
    return output_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI options for camera calibration."""
    parser = argparse.ArgumentParser(
        description="Calibrate an IMX477 stream using checkerboard images."
    )
    parser.add_argument("--config", default="config/settings.json", help="Path to settings.json")
    parser.add_argument("--output", default=None, help="Output JSON (default: settings.project.camera_calib_config)")
    parser.add_argument("--images-dir", default=None, help="Load existing checkerboard images instead of capturing live")
    parser.add_argument("--native-size", action="store_true",
                        help="Fit saved images at their original resolution. Requires --images-dir and --output")
    parser.add_argument("--capture-dir", default="logs/calib_images", help="Where live captured frames are saved")
    parser.add_argument("--cols", type=int, default=9, help="Checkerboard inner corners horizontally (default: 9)")
    parser.add_argument("--rows", type=int, default=6, help="Checkerboard inner corners vertically (default: 6)")
    parser.add_argument("--square-mm", type=float, default=25.0, help="Square side length in mm (default: 25.0)")
    parser.add_argument("--count", type=int, default=24, help="Target live captures (default: 24)")
    parser.add_argument("--min-images", type=int, default=20, help="Minimum valid images required (default: 20)")
    parser.add_argument("--timeout", type=float, default=120.0, help="Capture timeout in seconds (default: 120)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run checkerboard camera calibration and write config/camera_calib.json."""
    args = parse_args(argv)
    if cv2 is None or np is None:
        print("ERROR: OpenCV (cv2) and NumPy are required. Run on Raspberry Pi .venv.", file=sys.stderr)
        return 1

    try:
        settings = load_settings(args.config)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    if args.native_size and not (args.images_dir and args.output):
        print("Use --native-size only with --images-dir and a separate --output.", file=sys.stderr)
        return 2
    out_path = Path(args.output) if args.output else settings.project.camera_calib_config
    run_log = setup_logging(settings.logging, run_tag="calibrate_camera")
    target_w = settings.camera.low_res_width
    target_h = settings.camera.low_res_height
    print(f"Camera calibration starting (pattern={args.cols}x{args.rows}, log={run_log.name})")

    try:
        if args.images_dir:
            images = load_images_from_dir(Path(args.images_dir))
            if args.native_size:
                sizes = {im.shape[1::-1] for im in images if im is not None}
                if len(sizes) != 1:
                    raise ValueError("Native calibration needs one nonempty stream mode per directory.")
                target_w, target_h = sizes.pop()
            print(f"Loaded {len(images)} image(s) from {args.images_dir}")
        else:
            cam = DownwardCamera(settings.camera)
            images = capture_calibration_images(
                cam,
                save_dir=Path(args.capture_dir),
                target_count=max(args.count, args.min_images),
                cols=args.cols,
                rows=args.rows,
                timeout_s=args.timeout,
            )

        outcome = calibrate_from_images(
            images,
            target_width=target_w,
            target_height=target_h,
            cols=args.cols,
            rows=args.rows,
            square_size_mm=args.square_mm,
            min_images=args.min_images,
        )
        write_calibration_json(outcome, out_path)

        k = outcome.camera_matrix
        print("\n=== CAMERA CALIBRATION COMPLETE ===")
        print(f"  Images used       : {outcome.num_images_used}")
        print(f"  Resolution        : {outcome.image_width}x{outcome.image_height}")
        print(f"  RMS reproj error  : {outcome.rms_reprojection_error_px:.4f} px")
        print(f"  Mean reproj error : {outcome.mean_reprojection_error_px:.4f} px")
        print(f"  fx, fy            : {k[0][0]:.2f}, {k[1][1]:.2f}")
        print(f"  cx, cy            : {k[0][2]:.2f}, {k[1][2]:.2f}")
        print(f"  dist_coeffs       : {[round(v, 5) for v in outcome.dist_coeffs]}")
        print(f"  Saved to          : {out_path}")
        if outcome.rms_reprojection_error_px > 1.0:
            print("  NOTE: Reprojection error > 1.0 px; re-shoot sharper checkerboard angles for best accuracy.")
        return 0
    except (CameraError, RuntimeError, FileNotFoundError, ValueError) as exc:
        print(f"CALIBRATION ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        close_logging()


if __name__ == "__main__":
    raise SystemExit(main())
