"""Offline run reviewer: summarize, play, or export recorded runs from logs/runs/<run_id>/.

Designed to work cleanly on BOTH your Windows laptop and the Raspberry Pi:
- ``--list`` / ``--summary`` / ``--export-html`` work with zero third-party packages
  (you can play back & scrub frames offline in any browser on your laptop).
- ``--play`` and ``--export-video`` use OpenCV (``cv2``) when installed.
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    import cv2
except ImportError:  # pragma: no cover - optional on Windows laptop; installed on Pi
    cv2 = None


def resolve_run_dir(run_arg: str | None, runs_root: Path = Path("logs/runs")) -> Path:
    """Resolve an explicit run path, run ID, or pick the latest recorded run."""
    if run_arg:
        direct = Path(run_arg)
        if direct.is_dir():
            return direct
        candidate = runs_root / run_arg
        if candidate.is_dir():
            return candidate
        raise FileNotFoundError(f"Recorded run directory not found: '{run_arg}'")

    runs = list_runs(runs_root)
    if not runs:
        raise FileNotFoundError(f"No recorded runs found under '{runs_root}'.")
    return runs[-1]


def list_runs(runs_root: Path = Path("logs/runs")) -> list[Path]:
    """Return sorted run directories under ``logs/runs/``."""
    if not runs_root.is_dir():
        return []
    dirs = [p for p in runs_root.iterdir() if p.is_dir() and ((p / "metadata.jsonl").exists() or (p / "run_info.json").exists())]
    return sorted(dirs, key=lambda p: p.name)


def load_run_info(run_dir: Path) -> dict[str, Any]:
    """Load run_info.json if present."""
    info_path = run_dir / "run_info.json"
    if not info_path.is_file():
        return {"run_id": run_dir.name}
    return dict(json.loads(info_path.read_text(encoding="utf-8")))


def load_run_records(run_dir: Path) -> list[dict[str, Any]]:
    """Load ordered per-frame records from ``metadata.jsonl``."""
    meta_path = run_dir / "metadata.jsonl"
    if not meta_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in meta_path.read_text(encoding="utf-8").splitlines():
        cleaned = line.strip()
        if cleaned:
            rows.append(dict(json.loads(cleaned)))
    return rows


def summarize_run(run_dir: Path) -> dict[str, Any]:
    """Compute human-readable mission timeline summary from a recorded run."""
    info = load_run_info(run_dir)
    records = load_run_records(run_dir)

    states_seen: list[str] = []
    alts: list[float] = []
    batts: list[float] = []
    first_box_frame: int | None = None
    qr_payload: str | None = None
    two_digit: str | None = None
    max_cov = 0.0

    for row in records:
        st = str(row.get("mission_state", ""))
        if st and (not states_seen or states_seen[-1] != st):
            states_seen.append(st)
        if row.get("altitude_m") is not None:
            alts.append(float(row["altitude_m"]))
        if row.get("battery_v") is not None:
            batts.append(float(row["battery_v"]))
        if row.get("box_confirmed") and first_box_frame is None:
            first_box_frame = int(row.get("frame_index", 0))
        if row.get("decoded_qr_text") and qr_payload is None:
            qr_payload = str(row["decoded_qr_text"])
        if row.get("two_digit_code") and two_digit is None:
            two_digit = str(row["two_digit_code"])
        if row.get("coverage_ratio") is not None:
            max_cov = max(max_cov, float(row["coverage_ratio"]))

    return {
        "run_id": info.get("run_id", run_dir.name),
        "run_dir": str(run_dir),
        "format": info.get("format", "unknown"),
        "frames_in_metadata": len(records),
        "written_frames": info.get("written_frames", len(records)),
        "dropped_frames": info.get("dropped_frames", 0),
        "states_sequence": states_seen,
        "alt_min_m": min(alts) if alts else None,
        "alt_max_m": max(alts) if alts else None,
        "batt_min_v": min(batts) if batts else None,
        "batt_max_v": max(batts) if batts else None,
        "max_coverage_pct": round(max_cov * 100.0, 1),
        "first_box_confirmed_frame": first_box_frame,
        "decoded_qr_text": qr_payload,
        "two_digit_code": two_digit,
    }


def _iter_jpeg_frames(run_dir: Path, records: list[dict[str, Any]]) -> list[tuple[Path, dict[str, Any]]]:
    pairs: list[tuple[Path, dict[str, Any]]] = []
    if records:
        for row in records:
            rel = str(row.get("file", ""))
            if rel and rel != "video.avi":
                fpath = run_dir / rel
                if fpath.is_file():
                    pairs.append((fpath, row))
    if not pairs:
        frames_dir = run_dir / "frames"
        if frames_dir.is_dir():
            for idx, fpath in enumerate(sorted(frames_dir.glob("*.jpg")), start=1):
                pairs.append((fpath, {"frame_index": idx}))
    return pairs


def export_html_player(run_dir: Path, out_html: Path, max_frames: int = 600) -> Path:
    """Create a self-contained offline HTML frame-scrubber player for any laptop browser."""
    summary = summarize_run(run_dir)
    records = load_run_records(run_dir)
    jpeg_pairs = _iter_jpeg_frames(run_dir, records)

    slides: list[dict[str, Any]] = []
    if jpeg_pairs:
        for fpath, meta in jpeg_pairs[:max_frames]:
            b64 = base64.b64encode(fpath.read_bytes()).decode("ascii")
            slides.append({"img": f"data:image/jpeg;base64,{b64}", "meta": meta})
    elif (run_dir / "video.avi").is_file() and cv2 is not None:
        cap = cv2.VideoCapture(str(run_dir / "video.avi"))
        idx = 0
        try:
            while idx < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                idx += 1
                ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if not ok_enc:
                    continue
                b64 = base64.b64encode(buf.tobytes()).decode("ascii")
                meta = records[idx - 1] if (idx - 1) < len(records) else {"frame_index": idx}
                slides.append({"img": f"data:image/jpeg;base64,{b64}", "meta": meta})
        finally:
            cap.release()
    else:
        raise RuntimeError(
            f"No JPEG frames found in '{run_dir}' and cv2 is unavailable to decode video.avi."
        )

    out_html.parent.mkdir(parents=True, exist_ok=True)
    title = html.escape(f"Run Review - {summary['run_id']}")
    slides_json = json.dumps(slides)
    summary_json = json.dumps(summary, indent=2)

    page = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{title}</title>
  <style>
    body {{ font-family: system-ui, sans-serif; background: #14161a; color: #e8ecf2; margin: 20px; }}
    .wrap {{ max-width: 960px; margin: 0 auto; }}
    img {{ width: 100%; max-width: 800px; border: 2px solid #353b45; border-radius: 6px; display: block; margin: 12px auto; }}
    .controls {{ display: flex; gap: 10px; align-items: center; justify-content: center; margin: 12px 0; flex-wrap: wrap; }}
    button {{ padding: 8px 14px; border: none; border-radius: 5px; background: #2c7be5; color: #fff; cursor: pointer; }}
    input[type="range"] {{ width: 320px; }}
    pre {{ background: #1c2026; padding: 12px; border-radius: 6px; overflow-x: auto; font-size: 13px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h2>Offline Mission Run Player — {html.escape(str(summary['run_id']))}</h2>
    <img id="viewer" alt="Recorded Frame">
    <div class="controls">
      <button onclick="step(-1)">&lt; Prev</button>
      <button id="playBtn" onclick="togglePlay()">Play</button>
      <button onclick="step(1)">Next &gt;</button>
      <input id="slider" type="range" min="0" max="{max(0, len(slides) - 1)}" value="0" oninput="show(Number(this.value))">
      <span id="counter"></span>
    </div>
    <pre id="meta"></pre>
    <h3>Run Summary</h3>
    <pre>{html.escape(summary_json)}</pre>
  </div>
  <script>
    const slides = {slides_json};
    let idx = 0;
    let timer = null;
    function show(i) {{
      if (!slides.length) return;
      idx = Math.max(0, Math.min(slides.length - 1, i));
      document.getElementById('viewer').src = slides[idx].img;
      document.getElementById('slider').value = idx;
      document.getElementById('counter').textContent = (idx + 1) + ' / ' + slides.length;
      document.getElementById('meta').textContent = JSON.stringify(slides[idx].meta, null, 2);
    }}
    function step(delta) {{ show(idx + delta); }}
    function togglePlay() {{
      const btn = document.getElementById('playBtn');
      if (timer) {{ clearInterval(timer); timer = null; btn.textContent = 'Play'; return; }}
      btn.textContent = 'Pause';
      timer = setInterval(() => {{
        if (idx >= slides.length - 1) {{ togglePlay(); return; }}
        show(idx + 1);
      }}, 200);
    }}
    show(0);
  </script>
</body>
</html>
"""
    out_html.write_text(page, encoding="utf-8")
    return out_html


def export_video(run_dir: Path, out_video: Path, fps: float = 5.0) -> Path:
    """Export a recorded JPEG sequence to a standalone .mp4 or .avi file via OpenCV."""
    if cv2 is None:
        raise RuntimeError("OpenCV (cv2) is required for --export-video (use --export-html if OpenCV is absent).")
    records = load_run_records(run_dir)
    jpeg_pairs = _iter_jpeg_frames(run_dir, records)
    if not jpeg_pairs:
        raise RuntimeError(f"No JPEG frames found in '{run_dir}' to export.")

    first = cv2.imread(str(jpeg_pairs[0][0]))
    if first is None:
        raise RuntimeError(f"Failed reading first frame: {jpeg_pairs[0][0]}")
    h, w = int(first.shape[0]), int(first.shape[1])
    out_video.parent.mkdir(parents=True, exist_ok=True)
    fourcc_str = "mp4v" if out_video.suffix.lower() == ".mp4" else "MJPG"
    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*fourcc_str), max(0.5, float(fps)), (w, h))
    try:
        for fpath, _meta in jpeg_pairs:
            frame = cv2.imread(str(fpath))
            if frame is not None:
                writer.write(frame)
    finally:
        writer.release()
    return out_video


def play_run_cv2(run_dir: Path, fps: float = 5.0) -> None:
    """Play a recorded JPEG sequence or AVI file interactively in an OpenCV window."""
    if cv2 is None:
        raise RuntimeError(
            "OpenCV (cv2) is not installed on this machine. "
            "Either install `opencv-python` or use `--export-html run_player.html` to play in your browser."
        )

    records = load_run_records(run_dir)
    jpeg_pairs = _iter_jpeg_frames(run_dir, records)
    avi_path = run_dir / "video.avi"

    if jpeg_pairs:
        idx = 0
        paused = False
        delay_ms = max(10, int(round(1000.0 / max(0.5, fps))))
        print(f"Playing {len(jpeg_pairs)} frames from {run_dir} (Space=pause, n/p=step, q=quit)...")
        while True:
            fpath, meta = jpeg_pairs[idx]
            frame = cv2.imread(str(fpath))
            if frame is not None:
                cv2.imshow(f"Drone Run Review - {run_dir.name}", frame)
            key = cv2.waitKey(0 if paused else delay_ms) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord(" "):
                paused = not paused
            elif key in (ord("n"), 83):
                idx = min(len(jpeg_pairs) - 1, idx + 1)
            elif key in (ord("p"), 81):
                idx = max(0, idx - 1)
            elif not paused:
                if idx < len(jpeg_pairs) - 1:
                    idx += 1
                else:
                    paused = True
        cv2.destroyAllWindows()
        return

    if avi_path.is_file():
        cap = cv2.VideoCapture(str(avi_path))
        delay_ms = max(10, int(round(1000.0 / max(0.5, fps))))
        try:
            while cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    break
                cv2.imshow(f"Drone Run Review - {run_dir.name}", frame)
                key = cv2.waitKey(delay_ms) & 0xFF
                if key in (ord("q"), 27):
                    break
                time.sleep(0.001)
        finally:
            cap.release()
            cv2.destroyAllWindows()
        return

    raise RuntimeError(f"No playable frames or video.avi found in '{run_dir}'.")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for reviewing or exporting recorded runs."""
    parser = argparse.ArgumentParser(description="Inspect, play, or export offline recorded drone runs.")
    parser.add_argument("--runs-dir", default="logs/runs", help="Root folder containing run_XXXX directories")
    parser.add_argument("--run", default=None, help="Run ID (e.g. run_0001) or directory path (default: latest)")
    parser.add_argument("--list", action="store_true", help="List available recorded runs and exit")
    parser.add_argument("--summary", action="store_true", help="Print JSON summary of the selected run")
    parser.add_argument("--play", action="store_true", help="Play recorded frames/video in an OpenCV window")
    parser.add_argument("--export-video", default=None, help="Export JPEG sequence to .mp4 or .avi file")
    parser.add_argument("--export-html", default=None, help="Export self-contained offline HTML player")
    parser.add_argument("--fps", type=float, default=5.0, help="Playback / video export FPS (default: 5.0)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Execute requested review/export operation on a recorded run."""
    args = parse_args(argv)
    runs_root = Path(args.runs_dir)

    if args.list:
        runs = list_runs(runs_root)
        if not runs:
            print(f"No recorded runs found in '{runs_root}'.")
            return 0
        print(f"Recorded runs in '{runs_root}':")
        for rdir in runs:
            s = summarize_run(rdir)
            print(
                f"  {s['run_id']:<10} | frames={s['written_frames']:<5} | dropped={s['dropped_frames']:<3} | "
                f"qr={s['decoded_qr_text'] or '-'} | code={s['two_digit_code'] or '-'}"
            )
        return 0

    try:
        run_dir = resolve_run_dir(args.run, runs_root)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.summary or (not args.play and not args.export_video and not args.export_html):
        print(json.dumps(summarize_run(run_dir), indent=2))

    if args.export_html:
        out_html = export_html_player(run_dir, Path(args.export_html))
        print(f"Exported offline HTML player -> {out_html}")

    if args.export_video:
        out_vid = export_video(run_dir, Path(args.export_video), fps=args.fps)
        print(f"Exported video -> {out_vid}")

    if args.play:
        play_run_cv2(run_dir, fps=args.fps)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
