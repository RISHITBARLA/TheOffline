"""Stage 8/Task 8 offline classical detector evaluator for labeled outdoor CSV datasets.

Runs ``ClassicalBoxDetector`` over a folder of images given a simple labels CSV
(e.g. from ``tools/field_capture.py`` -> ``labels_template.csv``) and reports:
  - Total evaluated frames, detections (TP), missed frames (FN), false positives (FP), TN
  - Precision, Recall, F1 score, Mean & P95 detection latency (ms)
  - Per-surface breakdown (e.g. ``grass`` vs ``concrete``) when a ``surface`` column exists
  - Exact filenames of missed frames and false positives for tuning thresholds
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    import cv2
except ImportError:  # pragma: no cover - installed via apt python3-opencv on Pi
    cv2 = None

from core.config_loader import ConfigError, load_settings
from vision.box_detection import (
    BoxCandidate,
    BoxDetector,
    create_box_detector,
)


@dataclass(frozen=True)
class LabelRow:
    """Single parsed row from a labels CSV."""

    filename: str
    has_box: bool
    gt_bbox: tuple[int, int, int, int] | None = None
    surface: str = "unspecified"
    distance_m: float | None = None


@dataclass
class CountsBucket:
    """Confusion counters accumulated overall or per surface."""

    tp: int = 0
    fn: int = 0
    fp: int = 0
    tn: int = 0

    @property
    def total(self) -> int:
        return self.tp + self.fn + self.fp + self.tn

    @property
    def precision(self) -> float:
        denom = self.tp + self.fp
        return float(self.tp) / float(denom) if denom > 0 else 1.0

    @property
    def recall(self) -> float:
        denom = self.tp + self.fn
        return float(self.tp) / float(denom) if denom > 0 else 1.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "tp_detections": self.tp,
            "fn_missed": self.fn,
            "fp_false_positives": self.fp,
            "tn": self.tn,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
        }


@dataclass(frozen=True)
class EvalSummary:
    """Complete evaluation report across a labeled folder of images."""

    overall: CountsBucket
    by_surface: dict[str, CountsBucket] = field(default_factory=dict)
    by_distance: dict[str, CountsBucket] = field(default_factory=dict)
    unlabeled_skipped: int = 0
    missing_images: tuple[str, ...] = ()
    missed_frames: tuple[str, ...] = ()
    false_positive_frames: tuple[str, ...] = ()
    mean_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall": self.overall.to_dict(),
            "by_surface": {k: v.to_dict() for k, v in sorted(self.by_surface.items())},
            "by_distance": {k: v.to_dict() for k, v in sorted(self.by_distance.items())},
            "unlabeled_skipped": self.unlabeled_skipped,
            "missing_images": list(self.missing_images),
            "missed_frames": list(self.missed_frames),
            "false_positive_frames": list(self.false_positive_frames),
            "mean_latency_ms": round(self.mean_latency_ms, 2),
            "p95_latency_ms": round(self.p95_latency_ms, 2),
        }


def _parse_bool_flag(raw: str | None) -> bool | None:
    if raw is None:
        return None
    cleaned = raw.strip().lower()
    if cleaned == "":
        return None
    if cleaned in {"1", "true", "yes", "y", "pos", "positive", "box"}:
        return True
    if cleaned in {"0", "false", "no", "n", "neg", "negative", "none"}:
        return False
    raise ValueError(f"Invalid has_box label value '{raw}' (expected 0/1 or true/false).")


def _parse_gt_bbox(row: dict[str, str]) -> tuple[int, int, int, int] | None:
    keys_xywh = ("x", "y", "w", "h")
    keys_prefixed = ("bbox_x", "bbox_y", "bbox_w", "bbox_h")
    keys = keys_xywh if all(k in row for k in keys_xywh) else (
        keys_prefixed if all(k in row for k in keys_prefixed) else None
    )
    if keys is None:
        return None
    vals = [str(row.get(k, "")).strip() for k in keys]
    if any(v == "" for v in vals):
        return None
    x, y, w, h = (int(float(v)) for v in vals)
    if w <= 0 or h <= 0:
        return None
    return (x, y, w, h)


def load_labels_csv(labels_path: Path) -> tuple[list[LabelRow], int]:
    """Load labeled rows from `labels_path`; returns ``(rows, unlabeled_skipped)``."""
    if not labels_path.is_file():
        raise FileNotFoundError(f"Labels CSV file not found: {labels_path}")
    rows: list[LabelRow] = []
    skipped = 0
    with labels_path.open("r", encoding="utf-8", newline="") as fp:
        reader = csv.DictReader(fp)
        if not reader.fieldnames or "filename" not in reader.fieldnames or "has_box" not in reader.fieldnames:
            raise ValueError("Labels CSV must contain at least 'filename' and 'has_box' columns.")
        for raw in reader:
            fname = str(raw.get("filename", "")).strip()
            if not fname:
                continue
            has_box = _parse_bool_flag(raw.get("has_box"))
            if has_box is None:
                skipped += 1
                continue
            surface = str(raw.get("surface", "")).strip() or "unspecified"
            gt_bbox = _parse_gt_bbox(raw) if has_box else None
            distance = float(raw["distance_m"]) if raw.get("distance_m") else None
            if distance is not None and (not math.isfinite(distance) or distance < 0):
                raise ValueError(f"Invalid distance for {fname}")
            rows.append(LabelRow(filename=fname, has_box=has_box, gt_bbox=gt_bbox,
                                 surface=surface, distance_m=distance))
    return rows, skipped


def bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """Compute Intersection-over-Union of two ``(x, y, w, h)`` bounding boxes."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix0 = max(ax, bx)
    iy0 = max(ay, by)
    ix1 = min(ax + aw, bx + bw)
    iy1 = min(ay + ah, by + bh)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = float((ix1 - ix0) * (iy1 - iy0))
    union = float(aw * ah + bw * bh) - inter
    return inter / max(1e-6, union)


def _prediction_matches_gt(
    candidates: Sequence[BoxCandidate],
    gt_bbox: tuple[int, int, int, int] | None,
    iou_thresh: float,
) -> bool:
    if not candidates:
        return False
    if gt_bbox is None:
        return True
    gx, gy, gw, gh = gt_bbox
    for cand in candidates:
        if bbox_iou(cand.bbox, gt_bbox) >= iou_thresh:
            return True
        cx, cy = cand.center_px
        if gx <= cx <= (gx + gw) and gy <= cy <= (gy + gh):
            return True
    return False


def _resolve_image_path(images_dir: Path, filename: str) -> Path | None:
    p = Path(filename)
    candidates = [images_dir / filename, images_dir / "lores" / p.name, images_dir / p.name]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def evaluate_dataset(
    images_dir: Path,
    labels: Sequence[LabelRow],
    detector: BoxDetector,
    min_confidence: float = 0.0,
    iou_thresh: float = 0.25,
    unlabeled_skipped: int = 0,
    save_annotated_dir: Path | None = None,
    image_loader: Any = None,
    cv2_mod: Any = None,
) -> EvalSummary:
    """Run ``detector`` over labeled images and return detection/miss/FP summary."""
    mod = cv2 if cv2_mod is None else cv2_mod
    loader = image_loader if image_loader is not None else (mod.imread if mod is not None else None)
    if loader is None:
        raise RuntimeError("OpenCV (cv2) or custom image_loader is required to read dataset images.")

    overall = CountsBucket()
    by_surface: dict[str, CountsBucket] = {}
    by_distance: dict[str, CountsBucket] = {}
    missing: list[str] = []
    missed: list[str] = []
    fps: list[str] = []
    latencies_ms: list[float] = []

    if save_annotated_dir is not None:
        save_annotated_dir.mkdir(parents=True, exist_ok=True)

    for row in labels:
        img_path = _resolve_image_path(images_dir, row.filename)
        if img_path is None:
            missing.append(row.filename)
            continue
        image = loader(str(img_path))
        if image is None:
            missing.append(row.filename)
            continue

        t0 = time.perf_counter()
        raw_cands = detector.detect(image)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(lat_ms)

        cands = [c for c in raw_cands if c.confidence >= min_confidence]
        surf_bucket = by_surface.setdefault(row.surface, CountsBucket())

        if row.has_box:
            if _prediction_matches_gt(cands, row.gt_bbox, iou_thresh):
                overall.tp += 1
                surf_bucket.tp += 1
                outcome_tag = "TP"
            else:
                overall.fn += 1
                surf_bucket.fn += 1
                missed.append(row.filename)
                outcome_tag = "FN_MISSED"
        else:
            if cands:
                overall.fp += 1
                surf_bucket.fp += 1
                fps.append(f"{row.filename} (conf={cands[0].confidence:.2f}, src={cands[0].source})")
                outcome_tag = "FP"
            else:
                overall.tn += 1
                surf_bucket.tn += 1
                outcome_tag = "TN"

        if row.distance_m is not None:
            low = 2 * int(row.distance_m // 2)
            bucket = by_distance.setdefault(f"[{low},{low+2}) m", CountsBucket())
            key = outcome_tag.split("_")[0].lower()
            setattr(bucket, key, getattr(bucket, key) + 1)

        if save_annotated_dir is not None and mod is not None:
            canvas = image.copy()
            color = (0, 210, 0) if outcome_tag in {"TP", "TN"} else (0, 0, 255)
            if row.gt_bbox is not None:
                gx, gy, gw, gh = row.gt_bbox
                mod.rectangle(canvas, (gx, gy), (gx + gw, gy + gh), (0, 255, 255), 2)
            for c in cands:
                bx, by, bw, bh = c.bbox
                mod.rectangle(canvas, (bx, by), (bx + bw, by + bh), color, 2)
                if c.a3_sheet_bbox is not None:
                    ax, ay, aw, ah = c.a3_sheet_bbox
                    mod.rectangle(canvas, (ax, ay), (ax + aw, ay + ah), (255, 255, 0), 2)
            mod.putText(
                canvas,
                f"{outcome_tag} | surface={row.surface} | dets={len(cands)}",
                (8, 22),
                mod.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )
            mod.imwrite(str(save_annotated_dir / f"{outcome_tag}_{Path(row.filename).name}"), canvas)

    lat_sorted = sorted(latencies_ms)
    mean_ms = sum(latencies_ms) / len(latencies_ms) if latencies_ms else 0.0
    p95_ms = lat_sorted[min(len(lat_sorted) - 1, int(round(0.95 * (len(lat_sorted) - 1))))] if lat_sorted else 0.0

    return EvalSummary(
        overall=overall,
        by_surface=by_surface,
        by_distance=by_distance,
        unlabeled_skipped=unlabeled_skipped,
        missing_images=tuple(missing),
        missed_frames=tuple(missed),
        false_positive_frames=tuple(fps),
        mean_latency_ms=mean_ms,
        p95_latency_ms=p95_ms,
    )


def format_eval_report(summary: EvalSummary) -> str:
    """Format an evaluation summary table for terminal output."""
    o = summary.overall
    lines = [
        "=" * 76,
        "OUTDOOR CLASSICAL DETECTOR EVALUATION REPORT",
        "=" * 76,
        f"  Evaluated frames : {o.total} (unlabeled skipped={summary.unlabeled_skipped}, missing={len(summary.missing_images)})",
        f"  Detections (TP)  : {o.tp}",
        f"  Missed (FN)      : {o.fn}",
        f"  False Pos (FP)   : {o.fp}",
        f"  True Neg (TN)    : {o.tn}",
        f"  Precision        : {o.precision * 100.0:5.1f}%",
        f"  Recall           : {o.recall * 100.0:5.1f}%",
        f"  F1 Score         : {o.f1 * 100.0:5.1f}%",
        f"  Latency mean/p95 : {summary.mean_latency_ms:.1f} ms / {summary.p95_latency_ms:.1f} ms",
    ]

    if summary.by_surface:
        lines.append("-" * 76)
        lines.append(f"  {'Surface':<14} | {'Total':>5} | {'TP':>4} | {'FN':>4} | {'FP':>4} | {'TN':>4} | {'Prec':>6} | {'Rec':>6}")
        for surf, bucket in sorted(summary.by_surface.items()):
            lines.append(
                f"  {surf:<14} | {bucket.total:>5} | {bucket.tp:>4} | {bucket.fn:>4} | "
                f"{bucket.fp:>4} | {bucket.tn:>4} | {bucket.precision * 100.0:5.1f}% | {bucket.recall * 100.0:5.1f}%"
            )

    if summary.missed_frames:
        lines.append("-" * 76)
        lines.append("  Missed positive frames (FN):")
        for item in summary.missed_frames[:25]:
            lines.append(f"    - {item}")
        if len(summary.missed_frames) > 25:
            lines.append(f"    ... (+{len(summary.missed_frames) - 25} more)")

    if summary.false_positive_frames:
        lines.append("-" * 76)
        lines.append("  False positive frames (FP):")
        for item in summary.false_positive_frames[:25]:
            lines.append(f"    - {item}")
        if len(summary.false_positive_frames) > 25:
            lines.append(f"    ... (+{len(summary.false_positive_frames) - 25} more)")

    lines.append("=" * 76)
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI options for outdoor detector evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate ClassicalBoxDetector over a labeled image folder & CSV."
    )
    parser.add_argument("--images-dir", required=True, help="Folder of images (e.g. session_0001/lores)")
    parser.add_argument("--labels", required=True, help="Path to labels CSV (columns: filename,has_box[,x,y,w,h,surface,distance_m])")
    parser.add_argument("--config", default="config/settings.json", help="Path to settings.json")
    parser.add_argument("--min-conf", type=float, default=0.0, help="Minimum confidence filter (default: 0.0)")
    parser.add_argument("--iou-thresh", type=float, default=0.25, help="GT bbox IoU threshold when x,y,w,h present")
    parser.add_argument("--no-calib", action="store_true", help="Ignore config/camera_calib.json undistortion")
    parser.add_argument("--save-annotated", default=None, help="Optional folder to write TP/FN/FP debug images")
    parser.add_argument("--report-json", default=None, help="Optional path to save evaluation report JSON")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run offline detector evaluation against labeled outdoor test frames."""
    args = parse_args(argv)
    if cv2 is None:
        print("ERROR: OpenCV (cv2) is required. Run inside the Pi .venv (or laptop with opencv-python).", file=sys.stderr)
        return 1

    try:
        settings = load_settings(args.config)
        rows, skipped = load_labels_csv(Path(args.labels))
    except (ConfigError, FileNotFoundError, ValueError) as exc:
        print(f"Input/config error: {exc}", file=sys.stderr)
        return 2

    calib_path = None if args.no_calib else settings.project.camera_calib_config
    detector = create_box_detector(settings.vision, calib_path=calib_path)
    summary = evaluate_dataset(
        images_dir=Path(args.images_dir),
        labels=rows,
        detector=detector,
        min_confidence=args.min_conf,
        iou_thresh=args.iou_thresh,
        unlabeled_skipped=skipped,
        save_annotated_dir=Path(args.save_annotated) if args.save_annotated else None,
    )
    print(format_eval_report(summary))

    if args.report_json:
        out = Path(args.report_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary.to_dict(), indent=2), encoding="utf-8")
        print(f"Saved JSON report -> {out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
