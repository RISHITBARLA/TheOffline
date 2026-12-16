"""Pre-flight ground tool to download offline XYZ map tiles into data/map_tiles/.

Usage (run ONCE on your laptop or Pi while connected to internet BEFORE going to the field):
  python -m tools.cache_offline_tiles --lat 12.9716 --lon 77.5946 --radius-km 0.5 --source satellite
  # Then copy to the Pi if run on your Windows laptop:
  scp -r data drone@10.42.0.1:~/autonomous_drone/

During flight, the Pi and Web GCS run 100% OFFLINE and only read local files from
``data/map_tiles/{z}/{x}/{y}.{png,jpg}``.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

try:
    import requests as _requests
except ImportError:  # pragma: no cover
    _requests = None

_SOURCES = {
    "satellite": (
        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        "jpg",
    ),
    "osm": (
        "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
        "png",
    ),
}


def lat_lon_to_tile_xy(lat_deg: float, lon_deg: float, zoom: int) -> tuple[int, int]:
    """Convert WGS84 latitude/longitude into Web Mercator XYZ tile coordinates."""
    lat_clamped = max(-85.05112878, min(85.05112878, float(lat_deg)))
    lat_rad = math.radians(lat_clamped)
    n = 1 << int(zoom)
    xtile = int((float(lon_deg) + 180.0) / 360.0 * n)
    ytile = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    xtile = max(0, min(n - 1, xtile))
    ytile = max(0, min(n - 1, ytile))
    return (xtile, ytile)


def compute_tile_list(
    center_lat: float,
    center_lon: float,
    radius_km: float,
    min_zoom: int,
    max_zoom: int,
) -> list[tuple[int, int, int]]:
    """Return sorted ``(z, x, y)`` tile coordinates covering ``radius_km`` around center."""
    d_lat = float(radius_km) / 111.32
    cos_lat = max(0.1, math.cos(math.radians(center_lat)))
    d_lon = float(radius_km) / (111.32 * cos_lat)

    tiles: list[tuple[int, int, int]] = []
    for z in range(int(min_zoom), int(max_zoom) + 1):
        x0, y0 = lat_lon_to_tile_xy(center_lat + d_lat, center_lon - d_lon, z)
        x1, y1 = lat_lon_to_tile_xy(center_lat - d_lat, center_lon + d_lon, z)
        for x in range(min(x0, x1), max(x0, x1) + 1):
            for y in range(min(y0, y1), max(y0, y1) + 1):
                tiles.append((z, x, y))
    return tiles


def download_tiles(
    center_lat: float,
    center_lon: float,
    radius_km: float = 0.4,
    min_zoom: int = 16,
    max_zoom: int = 19,
    source: str = "satellite",
    out_dir: str | Path = "data/map_tiles",
    max_tiles: int = 1500,
    delay_s: float = 0.05,
    workers: int = 1,
) -> tuple[int, int]:
    """Download offline map tiles to ``out_dir``; returns ``(downloaded_or_cached, failed)``."""
    src_key = source.strip().lower()
    if src_key not in _SOURCES:
        raise ValueError(f"Unsupported source {source!r}. Expected 'satellite' or 'osm'.")
    if not (0 <= min_zoom <= max_zoom <= 20):
        raise ValueError("Zoom levels must satisfy 0 <= min_zoom <= max_zoom <= 20.")

    template, ext = _SOURCES[src_key]
    tiles = compute_tile_list(center_lat, center_lon, radius_km, min_zoom, max_zoom)
    if len(tiles) > max_tiles:
        raise ValueError(
            f"Requested {len(tiles)} tiles exceeds max_tiles={max_tiles}. "
            "Reduce --radius-km or --max-zoom."
        )

    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    ok_count = 0
    fail_count = 0
    headers = {"User-Agent": "AutonomousDroneOfflineTilePrefetcher/1.0"}
    worker_count = max(1, int(workers))
    tls = threading.local()

    def _fetch_one(tile: tuple[int, int, int]) -> bool:
        z, x, y = tile
        dest = root / str(z) / str(x) / f"{y}.{ext}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.is_file() and dest.stat().st_size > 100:
            return True
        url = template.format(z=z, x=x, y=y)
        try:
            if _requests is not None and worker_count > 1:
                sess = getattr(tls, "session", None)
                if sess is None:
                    sess = _requests.Session()
                    sess.headers.update(headers)
                    tls.session = sess
                resp = sess.get(url, timeout=10.0)
                data = resp.content if resp.status_code == 200 else b""
            else:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=8.0) as resp:
                    data = resp.read()
            if data:
                dest.write_bytes(data)
                if delay_s > 0:
                    time.sleep(delay_s)
                return True
            return False
        except Exception:
            return False

    if worker_count == 1:
        for idx, tile in enumerate(tiles, start=1):
            if _fetch_one(tile):
                ok_count += 1
            else:
                fail_count += 1
            if idx % 25 == 0 or idx == len(tiles):
                print(f"  [{idx}/{len(tiles)}] cached={ok_count} failed={fail_count}", flush=True)
    else:
        with ThreadPoolExecutor(max_workers=worker_count) as pool:
            futures = [pool.submit(_fetch_one, t) for t in tiles]
            for idx, fut in enumerate(as_completed(futures), start=1):
                if fut.result():
                    ok_count += 1
                else:
                    fail_count += 1
                if idx % 100 == 0 or idx == len(tiles):
                    print(f"  [{idx}/{len(tiles)}] cached={ok_count} failed={fail_count}", flush=True)

    meta = {
        "source": src_key,
        "center_lat": center_lat,
        "center_lon": center_lon,
        "radius_km": radius_km,
        "min_zoom": min_zoom,
        "max_zoom": max_zoom,
        "cached_tiles": ok_count,
    }
    (root / "index.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return (ok_count, fail_count)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pre-download offline map tiles for Web GCS.")
    parser.add_argument("--lat", type=float, required=True, help="Field center latitude (deg)")
    parser.add_argument("--lon", type=float, required=True, help="Field center longitude (deg)")
    parser.add_argument("--radius-km", type=float, default=0.4, help="Coverage radius in km (default: 0.4)")
    parser.add_argument("--min-zoom", type=int, default=16, help="Min XYZ zoom (default: 16)")
    parser.add_argument("--max-zoom", type=int, default=19, help="Max XYZ zoom (default: 19)")
    parser.add_argument("--source", choices=("satellite", "osm"), default="satellite", help="Tile source")
    parser.add_argument("--out", default="data/map_tiles", help="Target directory (default: data/map_tiles)")
    parser.add_argument("--max-tiles", type=int, default=1500, help="Safety limit on tile count")
    parser.add_argument("--workers", type=int, default=1, help="Parallel HTTP workers (default: 1)")
    parser.add_argument("--delay-s", type=float, default=0.05, help="Per-tile delay in seconds (default: 0.05)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    print(
        f"Caching {args.source} tiles around ({args.lat:.6f}, {args.lon:.6f}) "
        f"radius={args.radius_km}km z={args.min_zoom}..{args.max_zoom} -> {args.out}"
    )
    ok_n, fail_n = download_tiles(
        center_lat=args.lat,
        center_lon=args.lon,
        radius_km=args.radius_km,
        min_zoom=args.min_zoom,
        max_zoom=args.max_zoom,
        source=args.source,
        out_dir=args.out,
        max_tiles=args.max_tiles,
        delay_s=args.delay_s,
        workers=args.workers,
    )
    print(f"Done: cached={ok_n}, failed={fail_n}. Copy '{args.out}' to the Pi for 100% offline map viewing.")
    return 0 if ok_n > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
