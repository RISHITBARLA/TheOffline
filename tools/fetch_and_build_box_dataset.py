"""Download Google Open Images Box + hard-negative scenes and synthesize nadir aerial box frames.

Produces a leakage-free YOLO single-class (`0: box`) dataset ready for Ultralytics YOLO11n/v8n
training and NCNN export to Raspberry Pi 4 via ``tools/yolo_pipeline.py``.

Sources (100% public, no login/API key required):
- Google Open Images Validation (`Box` class ``/m/025dyy``) for real 3D cardboard/box diversity
- Google Open Images Validation negative scenes (`Chair`, `Table`, `Desk`, `Laptop`, `Backpack`,
  `Door`, `Book`, `Person`, `Shelf`) with ZERO ``/m/025dyy`` boxes for false-positive suppression
- Realistic `640x480` nadir top-down synthetic boxes across 7 plain colors, `2-12 m` scales
  (`24-210 px`), `0-360 deg` rotations, optional A3 QR sheets, and tape/label distractors on
  tile, concrete, grass, sand, and real floor backgrounds (plus standalone-paper & empty-tile
  hard negatives).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import math
from pathlib import Path
import random
import sys
import urllib.request
from typing import Any

try:
    import cv2
    import numpy as np
except ImportError:  # pragma: no cover
    cv2 = None
    np = None

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.yolo_pipeline import build_session_splits  # noqa: E402

OI_VAL_CSV_URL = "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv"
OI_S3_VAL_BASE = "https://s3.amazonaws.com/open-images-dataset/validation"
OI_TEST_CSV_URL = "https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv"
OI_S3_TEST_BASE = "https://s3.amazonaws.com/open-images-dataset/test"

BOX_MID = "/m/025dyy"
HARD_NEG_MIDS = frozenset(
    {
        "/m/01mzpv",  # Chair
        "/m/04bcr3",  # Table
        "/m/01y9k5",  # Desk
        "/m/01c648",  # Laptop
        "/m/01940j",  # Backpack
        "/m/01s55n",  # Suitcase
        "/m/02dgv",   # Door
        "/m/0bt_c3",  # Book
        "/m/01g317",  # Person
        "/m/0gjbg72", # Shelf
        "/m/0bj6r",   # Waste container
        "/m/03ssj5",  # Bed / furniture
    }
)

# Diverse plain cardboard / carton BGR colors (light/dark kraft, white, black, blue, grey, muted red)
BOX_PALETTE_BGR: tuple[tuple[str, tuple[int, int, int]], ...] = (
    ("kraft", (108, 146, 182)),
    ("darkkraft", (74, 108, 145)),
    ("white", (222, 226, 228)),
    ("grey", (135, 138, 142)),
    ("charcoal", (52, 54, 58)),
    ("blue", (158, 108, 62)),
    ("terracotta", (76, 94, 152)),
)


def download_file_cached(url: str, dst: Path, timeout: int = 30) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 1000:
        return dst
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "TheOffline-DatasetBuilder/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as fp:
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            fp.write(chunk)
    tmp.replace(dst)
    return dst


def parse_openimages_validation_csv(
    csv_path: Path,
    max_pos: int = 360,
    max_neg: int = 180,
    seed: int = 42,
) -> tuple[dict[str, list[tuple[float, float, float, float]]], list[str]]:
    """Parse Open Images validation bbox CSV into clean Box positives and zero-box hard negatives."""
    all_box_image_ids: set[str] = set()
    clean_boxes: dict[str, list[tuple[float, float, float, float]]] = defaultdict(list)
    neg_candidates: set[str] = set()

    with csv_path.open("r", encoding="utf-8", newline="") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            img_id = row["ImageID"]
            label = row["LabelName"]
            if label == BOX_MID:
                all_box_image_ids.add(img_id)
                if row.get("IsGroupOf") == "1" or row.get("IsDepiction") == "1" or row.get("IsInside") == "1":
                    continue
                x0, x1 = float(row["XMin"]), float(row["XMax"])
                y0, y1 = float(row["YMin"]), float(row["YMax"])
                w, h = x1 - x0, y1 - y0
                if 0.04 <= w <= 0.88 and 0.04 <= h <= 0.88 and (w * h) >= 0.004:
                    clean_boxes[img_id].append((0.5 * (x0 + x1), 0.5 * (y0 + y1), w, h))
            elif label in HARD_NEG_MIDS:
                neg_candidates.add(img_id)

    # Keep images with 1..4 clean box instances (matching target search scenes, avoiding 20-box piles)
    filtered_pos_ids = sorted(
        img_id for img_id, boxes in clean_boxes.items() if 1 <= len(boxes) <= 4
    )
    filtered_neg_ids = sorted(neg_candidates - all_box_image_ids)

    rng = random.Random(seed)
    rng.shuffle(filtered_pos_ids)
    rng.shuffle(filtered_neg_ids)

    chosen_pos = {img_id: clean_boxes[img_id] for img_id in filtered_pos_ids[:max_pos]}
    chosen_neg = filtered_neg_ids[:max_neg]
    return chosen_pos, chosen_neg


def _download_one_oi_image(
    img_id: str,
    out_img: Path,
    out_lbl: Path,
    boxes: list[tuple[float, float, float, float]],
    max_side: int = 640,
    s3_base: str = OI_S3_VAL_BASE,
) -> bool:
    if out_img.is_file() and out_lbl.is_file():
        return True
    url = f"{s3_base}/{img_id}.jpg"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "TheOffline-DatasetBuilder/1.0"})
        with urllib.request.urlopen(req, timeout=18) as resp:
            raw = resp.read()
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None or img.shape[0] < 64 or img.shape[1] < 64:
            return False
        h, w = img.shape[:2]
        scale = min(1.0, float(max_side) / float(max(h, w)))
        if scale < 1.0:
            img = cv2.resize(img, (max(32, int(round(w * scale))), max(32, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        out_img.parent.mkdir(parents=True, exist_ok=True)
        out_lbl.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_img), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        lbl_lines = [f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for (cx, cy, bw, bh) in boxes]
        out_lbl.write_text("\n".join(lbl_lines) + ("\n" if lbl_lines else ""), encoding="utf-8")
        return True
    except Exception:
        return False


def fetch_openimages_subset(
    cache_dir: Path,
    raw_img_dir: Path,
    raw_lbl_dir: Path,
    max_pos: int = 360,
    max_neg: int = 220,
    workers: int = 12,
    include_test_split: bool = True,
) -> dict[str, int]:
    """Download Open Images Validation (+ Test) Box positives and non-box hard negatives."""
    if cv2 is None or np is None:
        raise RuntimeError("OpenCV and NumPy are required.")

    jobs: list[tuple[str, Path, Path, list[tuple[float, float, float, float]], bool, str]] = []
    sources: list[tuple[str, str, str]] = [("val", OI_VAL_CSV_URL, OI_S3_VAL_BASE)]
    if include_test_split:
        sources.append(("test", OI_TEST_CSV_URL, OI_S3_TEST_BASE))

    pos_budget = max_pos
    neg_budget = max_neg
    pos_idx = 0
    neg_idx = 0
    for split_tag, csv_url, s3_base in sources:
        if pos_budget <= 0 and neg_budget <= 0:
            break
        csv_path = download_file_cached(csv_url, cache_dir / f"{split_tag}-annotations-bbox.csv", timeout=120)
        pos_map, neg_ids = parse_openimages_validation_csv(
            csv_path, max_pos=max(0, pos_budget), max_neg=max(0, neg_budget), seed=42 if split_tag == "val" else 99
        )
        for img_id, boxes in pos_map.items():
            sess = f"oi_{split_tag}_pos_s{pos_idx // 12:02d}"
            stem = f"{sess}_f{pos_idx:05d}"
            jobs.append((img_id, raw_img_dir / f"{stem}.jpg", raw_lbl_dir / f"{stem}.txt", boxes, True, s3_base))
            pos_idx += 1
        for img_id in neg_ids:
            sess = f"oi_{split_tag}_neg_s{neg_idx // 15:02d}"
            stem = f"{sess}_f{neg_idx:05d}"
            jobs.append((img_id, raw_img_dir / f"{stem}.jpg", raw_lbl_dir / f"{stem}.txt", [], False, s3_base))
            neg_idx += 1
        pos_budget -= len(pos_map)
        neg_budget -= len(neg_ids)

    pos_ok = 0
    neg_ok = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {
            pool.submit(_download_one_oi_image, img_id, oimg, olbl, boxes, 640, s3_base): is_pos
            for (img_id, oimg, olbl, boxes, is_pos, s3_base) in jobs
        }
        for fut in as_completed(futs):
            is_pos = futs[fut]
            if fut.result():
                if is_pos:
                    pos_ok += 1
                else:
                    neg_ok += 1

    return {"oi_positives": pos_ok, "oi_negatives": neg_ok}


def _make_surface_background(surface: str, rng: random.Random, tile_bg: Any = None) -> Any:
    """Create a realistic 640x480 nadir ground background (tile, concrete, grass, sand, carpet)."""
    h, w = 480, 640
    if surface == "real_tile" and tile_bg is not None:
        bg = cv2.resize(tile_bg, (w, h), interpolation=cv2.INTER_AREA).copy()
        if rng.random() < 0.5:
            bg = cv2.flip(bg, 1)
        if rng.random() < 0.5:
            bg = cv2.flip(bg, 0)
        # Random brightness/white-balance shift + slight crop/zoom
        crop = rng.uniform(0.65, 1.0)
        cw, ch = int(w * crop), int(h * crop)
        x0 = rng.randint(0, max(0, w - cw))
        y0 = rng.randint(0, max(0, h - ch))
        bg = cv2.resize(bg[y0 : y0 + ch, x0 : x0 + cw], (w, h), interpolation=cv2.INTER_LINEAR)
        gain = rng.uniform(0.72, 1.25)
        bg = np.clip(bg.astype(np.float32) * gain + rng.uniform(-18, 18), 0, 255).astype(np.uint8)
        return bg

    if surface == "tile":
        base = rng.randint(155, 225)
        bg = np.full((h, w, 3), (base + rng.randint(-8, 8), base + rng.randint(-6, 6), base + rng.randint(-8, 8)), dtype=np.uint8)
        step = rng.randint(65, 175)
        grout = rng.randint(60, 125)
        ox, oy = rng.randint(0, step - 1), rng.randint(0, step - 1)
        thick = rng.choice([1, 2])
        for x in range(ox, w, step):
            cv2.line(bg, (x, 0), (x, h), (grout, grout, grout), thick)
        for y in range(oy, h, step):
            cv2.line(bg, (0, y), (w, y), (grout, grout, grout), thick)
    elif surface == "grass":
        b, g, r = rng.randint(35, 75), rng.randint(85, 145), rng.randint(45, 95)
        bg = np.full((h, w, 3), (b, g, r), dtype=np.uint8)
        noise = np.random.default_rng(rng.randint(0, 1_000_000)).normal(0, 18, (h // 2, w // 2, 3))
        noise = cv2.resize(noise.astype(np.float32), (w, h))
        bg = np.clip(bg.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        # Dry grass / dirt patches
        for _ in range(rng.randint(3, 10)):
            cx, cy = rng.randint(0, w), rng.randint(0, h)
            rx, ry = rng.randint(25, 110), rng.randint(20, 90)
            cv2.ellipse(bg, (cx, cy), (rx, ry), rng.uniform(0, 180), 0, 360, (b + 10, g - 14, r + 18), -1)
        bg = cv2.GaussianBlur(bg, (5, 5), 0)
    elif surface == "sand":
        b, g, r = rng.randint(105, 145), rng.randint(135, 175), rng.randint(160, 200)
        bg = np.full((h, w, 3), (b, g, r), dtype=np.uint8)
        noise = np.random.default_rng(rng.randint(0, 1_000_000)).normal(0, 16, (h, w, 3))
        bg = np.clip(bg.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        for _ in range(rng.randint(15, 45)):
            cv2.circle(bg, (rng.randint(0, w), rng.randint(0, h)), rng.randint(1, 4), (b - 25, g - 25, r - 25), -1)
    else:  # concrete / asphalt
        base = rng.randint(95, 175)
        bg = np.full((h, w, 3), (base, base + rng.randint(-4, 4), base + rng.randint(-5, 5)), dtype=np.uint8)
        noise = np.random.default_rng(rng.randint(0, 1_000_000)).normal(0, 12, (h, w, 3))
        bg = np.clip(bg.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        if rng.random() < 0.5:
            # Expansion joint / parking line
            x1, y1 = rng.randint(0, w), 0
            x2, y2 = x1 + rng.randint(-80, 80), h
            cv2.line(bg, (x1, y1), (x2, y2), (base - 35, base - 35, base - 35), rng.randint(1, 3))

    # Add soft illumination gradient across frame
    gx = np.linspace(rng.uniform(-22, 12), rng.uniform(-12, 22), w, dtype=np.float32)[None, :, None]
    gy = np.linspace(rng.uniform(-16, 12), rng.uniform(-12, 16), h, dtype=np.float32)[:, None, None]
    bg = np.clip(bg.astype(np.float32) + gx + gy, 0, 255).astype(np.uint8)
    return bg


def _draw_qr_sheet(patch: Any, x0: int, y0: int, w: int, h: int, rng: random.Random) -> None:
    """Draw a crisp white A3 paper with synthetic QR finder patterns inside a patch."""
    if w < 10 or h < 10:
        return
    white = rng.randint(225, 250)
    cv2.rectangle(patch, (x0, y0), (x0 + w, y0 + h), (white, white, white), -1)
    qside = max(6, int(min(w, h) * rng.uniform(0.58, 0.78)))
    qx = x0 + (w - qside) // 2
    qy = y0 + (h - qside) // 2
    dark = rng.randint(18, 45)
    step = max(2, qside // 9)
    for r in range(qy, qy + qside - step, step):
        for c in range(qx, qx + qside - step, step):
            if rng.random() < 0.48:
                cv2.rectangle(patch, (c, r), (c + step - 1, r + step - 1), (dark, dark, dark), -1)
    # 3 corner finder squares
    fs = max(3, qside // 4)
    for fx, fy in ((qx, qy), (qx + qside - fs, qy), (qx, qy + qside - fs)):
        cv2.rectangle(patch, (fx, fy), (fx + fs, fy + fs), (dark, dark, dark), -1)
        if fs >= 6:
            cv2.rectangle(patch, (fx + 2, fy + 2), (fx + fs - 2, fy + fs - 2), (white, white, white), -1)
            cv2.rectangle(patch, (fx + 3, fy + 3), (fx + fs - 3, fy + fs - 3), (dark, dark, dark), -1)


def _render_nadir_box(
    bg: Any,
    cx: float,
    cy: float,
    bw: int,
    bh: int,
    angle_deg: float,
    base_bgr: tuple[int, int, int],
    rng: random.Random,
    with_a3: bool,
    with_distractors: bool,
) -> tuple[int, int, int, int]:
    """Render a rotated 3D-shaded nadir cardboard box + cast shadow and return tight outer xywh bbox."""
    h_img, w_img = bg.shape[:2]
    pad = max(bw, bh) + 40
    canvas = np.zeros((pad * 2, pad * 2, 3), dtype=np.uint8)
    mask = np.zeros((pad * 2, pad * 2), dtype=np.uint8)

    ox, oy = pad - bw // 2, pad - bh // 2
    # Slight 3D visible side face (perspective offset from drone nadir)
    side_dx = int(round(bw * rng.uniform(-0.14, 0.14)))
    side_dy = int(round(bh * rng.uniform(-0.14, 0.14)))

    # Draw side extrusion slightly darker than top face
    side_bgr = tuple(max(8, int(c * rng.uniform(0.68, 0.82))) for c in base_bgr)
    top_bgr = tuple(min(250, max(12, int(c + rng.randint(-12, 12)))) for c in base_bgr)

    sx0, sy0 = ox + side_dx, oy + side_dy
    cv2.rectangle(canvas, (sx0, sy0), (sx0 + bw, sy0 + bh), side_bgr, -1)
    cv2.rectangle(mask, (sx0, sy0), (sx0 + bw, sy0 + bh), 255, -1)

    # Top face
    cv2.rectangle(canvas, (ox, oy), (ox + bw, oy + bh), top_bgr, -1)
    cv2.rectangle(mask, (ox, oy), (ox + bw, oy + bh), 255, -1)

    # Cardboard flap center seam + subtle tape strip
    seam_bgr = tuple(max(5, int(c * 0.62)) for c in top_bgr)
    if rng.random() < 0.8:
        if bw >= bh:
            cv2.line(canvas, (ox, oy + bh // 2), (ox + bw, oy + bh // 2), seam_bgr, max(1, bh // 45))
        else:
            cv2.line(canvas, (ox + bw // 2, oy), (ox + bw // 2, oy + bh), seam_bgr, max(1, bw // 45))

    # Subtle outer cardboard rim highlight
    rim_bgr = tuple(min(255, int(c * 1.08)) for c in top_bgr)
    cv2.rectangle(canvas, (ox, oy), (ox + bw, oy + bh), rim_bgr, 1)

    if with_a3 and bw >= 26 and bh >= 22:
        # Realistic A3 sheet proportion relative to TV-sized box
        aw = max(12, int(bw * rng.uniform(0.36, 0.62)))
        ah = max(10, int(min(bh * 0.72, aw / rng.uniform(1.25, 1.50))))
        ax = ox + (bw - aw) // 2 + rng.randint(-max(1, bw // 12), max(1, bw // 12))
        ay = oy + (bh - ah) // 2 + rng.randint(-max(1, bh // 12), max(1, bh // 12))
        ax = max(ox + 2, min(ox + bw - aw - 2, ax))
        ay = max(oy + 2, min(oy + bh - ah - 2, ay))
        _draw_qr_sheet(canvas, ax, ay, aw, ah, rng)

    if with_distractors and bw >= 32 and bh >= 28:
        for _ in range(rng.randint(1, 2)):
            lw = rng.randint(max(6, bw // 8), max(10, bw // 3))
            lh = rng.randint(max(4, bh // 9), max(8, bh // 4))
            lx = rng.randint(ox + 2, max(ox + 2, ox + bw - lw - 2))
            ly = rng.randint(oy + 2, max(oy + 2, oy + bh - lh - 2))
            shade = rng.randint(215, 248) if rng.random() < 0.7 else rng.randint(25, 65)
            cv2.rectangle(canvas, (lx, ly), (lx + lw, ly + lh), (shade, shade, shade), -1)

    # Rotate patch + mask
    mat = cv2.getRotationMatrix2D((pad, pad), angle_deg, 1.0)
    rot_rgb = cv2.warpAffine(canvas, mat, (pad * 2, pad * 2), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    rot_mask = cv2.warpAffine(mask, mat, (pad * 2, pad * 2), flags=cv2.INTER_NEAREST, borderValue=0)

    ys, xs = np.where(rot_mask > 127)
    rx0, rx1 = int(xs.min()), int(xs.max()) + 1
    ry0, ry1 = int(ys.min()), int(ys.max()) + 1
    crop_rgb = rot_rgb[ry0:ry1, rx0:rx1]
    crop_m = rot_mask[ry0:ry1, rx0:rx1]
    ch, cw = crop_m.shape[:2]

    dst_x0 = int(round(cx - cw / 2.0))
    dst_y0 = int(round(cy - ch / 2.0))

    # Cast realistic dark shadow on ground (strictly outside GT bbox!)
    sh_dx = int(round(cw * rng.uniform(-0.22, 0.22)))
    sh_dy = int(round(ch * rng.uniform(0.06, 0.26)))
    shadow_alpha = rng.uniform(0.22, 0.45)
    sh_x0, sh_y0 = dst_x0 + sh_dx, dst_y0 + sh_dy
    sx_bg0, sy_bg0 = max(0, sh_x0), max(0, sh_y0)
    sx_bg1, sy_bg1 = min(w_img, sh_x0 + cw), min(h_img, sh_y0 + ch)
    if sx_bg1 > sx_bg0 and sy_bg1 > sy_bg0:
        sm = crop_m[sy_bg0 - sh_y0 : sy_bg1 - sh_y0, sx_bg0 - sh_x0 : sx_bg1 - sh_x0] > 127
        roi = bg[sy_bg0:sy_bg1, sx_bg0:sx_bg1]
        roi[sm] = np.clip(roi[sm].astype(np.float32) * (1.0 - shadow_alpha), 0, 255).astype(np.uint8)

    # Paste box onto background with feathered anti-aliased edge
    bx0, by0 = max(0, dst_x0), max(0, dst_y0)
    bx1, by1 = min(w_img, dst_x0 + cw), min(h_img, dst_y0 + ch)
    if bx1 <= bx0 or by1 <= by0:
        return (0, 0, 0, 0)
    sub_rgb = crop_rgb[by0 - dst_y0 : by1 - dst_y0, bx0 - dst_x0 : bx1 - dst_x0]
    sub_m = (crop_m[by0 - dst_y0 : by1 - dst_y0, bx0 - dst_x0 : bx1 - dst_x0].astype(np.float32) / 255.0)[..., None]
    bg[by0:by1, bx0:bx1] = np.clip(
        sub_rgb.astype(np.float32) * sub_m + bg[by0:by1, bx0:bx1].astype(np.float32) * (1.0 - sub_m),
        0,
        255,
    ).astype(np.uint8)
    return (bx0, by0, bx1 - bx0, by1 - by0)


def generate_nadir_synthetic_pack(
    raw_img_dir: Path,
    raw_lbl_dir: Path,
    num_pos: int = 480,
    num_neg: int = 160,
    tile_bg_path: Path | None = None,
    seed: int = 42,
) -> dict[str, int]:
    """Generate realistic 640x480 nadir aerial box positives + hard-negative scenes."""
    if cv2 is None or np is None:
        raise RuntimeError("OpenCV and NumPy are required.")
    raw_img_dir.mkdir(parents=True, exist_ok=True)
    raw_lbl_dir.mkdir(parents=True, exist_ok=True)

    tile_bg = cv2.imread(str(tile_bg_path)) if tile_bg_path and tile_bg_path.is_file() else None
    surfaces = ["tile", "concrete", "grass", "sand"] + (["real_tile"] if tile_bg is not None else [])
    rng = random.Random(seed)

    # 1. Positives across altitude bands (2-4m, 4-8m, 8-12m), 7 box colors, 0-360 deg rotation
    for i in range(num_pos):
        surf = surfaces[i % len(surfaces)]
        color_name, bgr = BOX_PALETTE_BGR[i % len(BOX_PALETTE_BGR)]
        sess = f"syn_{surf}_{color_name}_s{i // 20:02d}"
        stem = f"{sess}_f{i:05d}"

        bg = _make_surface_background(surf, rng, tile_bg=tile_bg)
        band = i % 3
        if band == 0:    # 2-4m altitude
            bw = rng.randint(105, 205)
        elif band == 1:  # 4-8m altitude
            bw = rng.randint(52, 110)
        else:            # 8-12m altitude
            bw = rng.randint(24, 56)
        bh = max(18, int(round(bw * rng.uniform(0.62, 1.0))))
        if rng.random() < 0.5:
            bw, bh = bh, bw

        margin = max(20, min(bw, bh) // 2)
        cx = rng.uniform(margin, 640 - margin)
        cy = rng.uniform(margin, 480 - margin)
        angle = rng.uniform(0.0, 360.0)
        with_a3 = rng.random() < 0.62
        with_dist = rng.random() < 0.45

        x0, y0, w_box, h_box = _render_nadir_box(bg, cx, cy, bw, bh, angle, bgr, rng, with_a3, with_dist)
        if w_box < 12 or h_box < 12:
            continue

        # Optional mild drone vibration blur & sensor noise
        if rng.random() < 0.30:
            k = rng.choice([3, 5])
            bg = cv2.GaussianBlur(bg, (k, k), 0)
        if rng.random() < 0.25:
            noise = np.random.default_rng(rng.randint(0, 1_000_000)).normal(0, 5.5, bg.shape)
            bg = np.clip(bg.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        cv2.imwrite(str(raw_img_dir / f"{stem}.jpg"), bg, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(78, 94)])
        ncx = (x0 + 0.5 * w_box) / 640.0
        ncy = (y0 + 0.5 * h_box) / 480.0
        nw = w_box / 640.0
        nh = h_box / 480.0
        (raw_lbl_dir / f"{stem}.txt").write_text(f"0 {ncx:.6f} {ncy:.6f} {nw:.6f} {nh:.6f}\n", encoding="utf-8")

    # 2. Pure hard negatives: empty tiles, standalone A3 sheets with NO box, flat tape, cast shadows
    for i in range(num_neg):
        surf = surfaces[i % len(surfaces)]
        sess = f"syn_neg_{surf}_s{i // 16:02d}"
        stem = f"{sess}_f{i:05d}"
        bg = _make_surface_background(surf, rng, tile_bg=tile_bg)

        mode = i % 4
        if mode == 0:
            # Standalone A3/A4 paper with QR flat on floor (NO box!)
            pw = rng.randint(25, 115)
            ph = int(round(pw / rng.uniform(1.25, 1.50)))
            px = rng.randint(15, 640 - pw - 15)
            py = rng.randint(15, 480 - ph - 15)
            _draw_qr_sheet(bg, px, py, pw, ph, rng)
        elif mode == 1:
            # Dark cast shadow rectangle / sunbeam patch on ground
            rx, ry = rng.randint(40, 480), rng.randint(40, 340)
            rw, rh = rng.randint(50, 150), rng.randint(40, 130)
            factor = rng.uniform(0.55, 0.78) if rng.random() < 0.6 else rng.uniform(1.15, 1.35)
            bg[ry : ry + rh, rx : rx + rw] = np.clip(
                bg[ry : ry + rh, rx : rx + rw].astype(np.float32) * factor, 0, 255
            ).astype(np.uint8)
            bg = cv2.GaussianBlur(bg, (7, 7), 0)
        elif mode == 2:
            # White/red shipping sticker or floor tape lines alone
            for _ in range(rng.randint(1, 3)):
                lx, ly = rng.randint(20, 560), rng.randint(20, 420)
                lw, lh = rng.randint(14, 55), rng.randint(10, 36)
                cv2.rectangle(bg, (lx, ly), (lx + lw, ly + lh), (240, 240, 240), -1)
        # mode == 3: completely clean empty surface (tile grout / grass / sand / concrete)

        cv2.imwrite(str(raw_img_dir / f"{stem}.jpg"), bg, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(78, 94)])
        (raw_lbl_dir / f"{stem}.txt").write_text("", encoding="utf-8")

    return {"syn_positives": num_pos, "syn_negatives": num_neg}


def main() -> int:
    parser = argparse.ArgumentParser(description="Build hybrid Open Images + Nadir Aerial Box YOLO dataset.")
    parser.add_argument("--work-dir", type=Path, default=REPO_ROOT / "raw_data" / "box_v1")
    parser.add_argument("--out-dataset", type=Path, default=REPO_ROOT / "dataset_yolo_v1")
    parser.add_argument("--oi-pos", type=int, default=360)
    parser.add_argument("--oi-neg", type=int, default=180)
    parser.add_argument("--syn-pos", type=int, default=480)
    parser.add_argument("--syn-neg", type=int, default=160)
    parser.add_argument("--tile-bg", type=Path, default=None)
    parser.add_argument("--skip-openimages", action="store_true")
    args = parser.parse_args()

    raw_img = args.work_dir / "images"
    raw_lbl = args.work_dir / "labels"
    cache_dir = args.work_dir / "cache"
    summary: dict[str, Any] = {}

    if not args.skip_openimages:
        summary.update(
            fetch_openimages_subset(
                cache_dir=cache_dir,
                raw_img_dir=raw_img,
                raw_lbl_dir=raw_lbl,
                max_pos=args.oi_pos,
                max_neg=args.oi_neg,
            )
        )

    summary.update(
        generate_nadir_synthetic_pack(
            raw_img_dir=raw_img,
            raw_lbl_dir=raw_lbl,
            num_pos=args.syn_pos,
            num_neg=args.syn_neg,
            tile_bg_path=args.tile_bg,
        )
    )

    if args.out_dataset.exists():
        import shutil

        shutil.rmtree(args.out_dataset)

    split_stats = build_session_splits(
        images_dir=raw_img,
        labels_dir=raw_lbl,
        output_dir=args.out_dataset,
        val_ratio=0.15,
        test_ratio=0.10,
        seed=42,
        class_names=("box",),
    )
    summary["split"] = split_stats
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
