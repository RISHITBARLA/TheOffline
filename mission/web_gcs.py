"""Offline low-latency Web Ground Control Station (GCS) for the Raspberry Pi.

Architecture & safety design:
- Serves a 100% offline HTML5 + Canvas + JS interface from the Pi over local Wi-Fi
  (zero internet requests, zero external scripts/CDNs/map tiles).
- Video stream uses a 1-slot "drop-oldest" preview buffer resized to a compact
  width (default 400 px, quality 55, capped at 5 fps) in its own low-priority
  daemon encoder thread. It NEVER blocks the camera capture thread, OpenCV vision
  worker, or 10 Hz MAVLink flight-control loop, and avoids TCP bufferbloat lag.
- Telemetry, mission state, coverage cells, and lawnmower plan updates use a small
  read-only JSON endpoint (``/api/status``).
- Operator actions are strictly safety-gated:
  - The optional ground launch controls require a session code and a separate
    confirmation per action. The mission loop rechecks telemetry before sending.
  - Geofence edits are rejected unless the aircraft is DISARMED (BOOT/SELF_CHECK/READY).
  - Supports Circle (Lat/Lon + Radius or Diameter), Custom Polygon (4+ Lat/Lon edges),
    and Clickable Map Grid (local North/East metres converted via ``local_ne_to_gps``).
  - Return options include Guided Return Home (``RETURN_OR_LAND`` inside geofence)
    and Pixhawk Hardware ``RTL`` (switches Pixhawk to mode 6 and permanently
    latches Pi EMERGENCY stop so software never fights Pixhawk RTL).
"""

from __future__ import annotations

import json
import logging
import math
import re
import shutil
import sys
import subprocess
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlparse

try:
    import cv2
except ImportError:  # pragma: no cover - installed via apt python3-opencv on Pi
    cv2 = None

from core.config_loader import MissionConfig
from mission.mission_manager import MissionManager
from mission.qr_payload_parser import QRPayloadParseError, QrRuleConfig, extract_two_digit_code
from mission.web_gcs_ui import _INDEX_HTML
from mission.web_launch import LAUNCH_COMMANDS
from navigation.boundary_manager import BoundaryDefinition, BoundaryError
from navigation.geo import GeoOrigin, local_ne_to_gps, validate_lat_lon
from navigation.grid_geofence import GridGeofenceError, grid_cells_to_boundary_definition
from vision.recorder import RecordedFrameData, annotate_mission_frame

LOGGER = logging.getLogger(__name__)

_THROTTLED_HEX_RE = re.compile(r"0x([0-9a-fA-F]+)")


def parse_vcgencmd_throttled(raw_text: str | None) -> dict[str, Any]:
    """Decode Raspberry Pi ``vcgencmd get_throttled`` bitmask into structured flags."""
    if not raw_text:
        return {
            "throttled_hex": None,
            "under_voltage_now": False,
            "throttled_now": False,
            "under_voltage_occurred": False,
            "throttled_occurred": False,
            "power_ok": True,
        }
    match = _THROTTLED_HEX_RE.search(str(raw_text))
    if match is None:
        return {
            "throttled_hex": None,
            "under_voltage_now": False,
            "throttled_now": False,
            "under_voltage_occurred": False,
            "throttled_occurred": False,
            "power_ok": True,
        }
    mask = int(match.group(1), 16)
    uv_now = bool(mask & 0x1)
    thr_now = bool(mask & 0x4)
    uv_past = bool(mask & 0x10000)
    thr_past = bool(mask & 0x40000)
    return {
        "throttled_hex": f"0x{mask:x}",
        "under_voltage_now": uv_now,
        "throttled_now": thr_now,
        "under_voltage_occurred": uv_past,
        "throttled_occurred": thr_past,
        "power_ok": not (uv_now or thr_now or uv_past or thr_past),
    }


def finalize_preflight_checklist(
    base_checks: list[dict[str, Any]],
    tile_inv: Mapping[str, Any],
    sys_health: Mapping[str, Any],
) -> dict[str, Any]:
    """Combine mission preflight checks with offline map tiles and Pi under-voltage checks into 11 GO/NO-GO rows."""
    t_count = int(tile_inv.get("tiles_count") or 0)
    t_zooms = tile_inv.get("tiles_zooms") or []
    t_covers = tile_inv.get("tiles_covers_drone")
    t_dist = tile_inv.get("tiles_distance_km")
    tiles_go = bool(t_count > 0 and (t_covers is not False))
    if t_count == 0:
        tiles_detail = "0 cached tiles found"
    elif t_covers is False:
        tiles_detail = f"{t_count} tiles cached, but drone is {t_dist}km outside coverage"
    else:
        tiles_detail = f"{t_count} tiles cached (z={t_zooms})"

    tiles_row = {
        "id": "tiles_present",
        "label": "Offline Map Tiles",
        "go": tiles_go,
        "detail": tiles_detail,
    }

    uv_now = bool(sys_health.get("under_voltage_now"))
    uv_past = bool(sys_health.get("under_voltage_occurred"))
    thr_now = bool(sys_health.get("throttled_now"))
    thr_past = bool(sys_health.get("throttled_occurred"))
    thr_hex = sys_health.get("throttled_hex")
    flags = []
    if uv_now or uv_past:
        flags.append("5V undervoltage now" if uv_now else "5V undervoltage since boot")
    if thr_now or thr_past:
        flags.append("throttling now" if thr_now else "throttling since boot")
    uv_go = bool(thr_hex) and not flags
    uv_detail = f"{', '.join(flags) or 'OK'} ({thr_hex})" if thr_hex else "Pi power status unavailable"
    if thr_hex and flags and not (uv_now or thr_now):
        uv_detail = "History only, no active undervoltage or throttle. " + uv_detail + ". Check supply under load before restart."
    uv_row = {
        "id": "no_under_voltage",
        "label": "Pi Power / Throttling",
        "go": uv_go,
        "detail": uv_detail,
    }

    ordered: list[dict[str, Any]] = []
    inserted_tiles = False
    for item in base_checks:
        ordered.append(dict(item))
        if item.get("id") == "drone_inside_fence":
            ordered.append(tiles_row)
            inserted_tiles = True
    if not inserted_tiles:
        ordered.append(tiles_row)
    ordered.append(uv_row)

    go_count = sum(1 for c in ordered if c.get("go"))
    total_checks = len(ordered)
    no_go_count = total_checks - go_count
    return {
        "overall_go": no_go_count == 0,
        "go_count": go_count,
        "no_go_count": no_go_count,
        "total_checks": total_checks,
        "checks": ordered,
    }


def parse_geofence_payload(
    payload: Mapping[str, Any],
    fallback_origin: GeoOrigin | None = None,
) -> tuple[BoundaryDefinition, GeoOrigin | None]:
    """Parse Circle, Polygon, or Clickable-Grid geofence JSON into a ``BoundaryDefinition``.

    Returns ``(boundary_definition, explicit_origin_if_grid)``.
    """
    if not isinstance(payload, Mapping):
        raise ValueError("Geofence request body must be a JSON object.")

    shape = str(payload.get("shape", "")).strip().lower()
    if shape == "circle":
        lat_v = payload.get("center_lat")
        lon_v = payload.get("center_lon")
        radius_m = _resolve_radius_m(payload)
        if any(v is None or isinstance(v, bool) or not isinstance(v, (int, float)) for v in (lat_v, lon_v)):
            raise ValueError("Circle geofence requires numeric center_lat and center_lon.")
        clat, clon = float(lat_v), float(lon_v)
        validate_lat_lon(clat, clon)
        return (
            BoundaryDefinition(
                shape="circle",
                circle_center_gps=(clat, clon),
                circle_radius_m=radius_m,
            ),
            None,
        )

    if shape == "polygon":
        raw_verts = payload.get("vertices")
        if not isinstance(raw_verts, list):
            raise ValueError("Polygon geofence requires a 'vertices' list of [lat, lon] pairs.")
        verts: list[tuple[float, float]] = []
        for idx, pt in enumerate(raw_verts):
            if (
                not isinstance(pt, (list, tuple))
                or len(pt) != 2
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in pt)
            ):
                raise ValueError(f"Polygon vertex {idx} must be [lat, lon].")
            lat, lon = float(pt[0]), float(pt[1])
            validate_lat_lon(lat, lon)
            verts.append((lat, lon))
        if len(verts) >= 2 and verts[0] == verts[-1]:
            verts.pop()
        if len(verts) < 3:
            raise ValueError("Polygon geofence requires at least 3 distinct corners.")
        return (BoundaryDefinition(shape="polygon", polygon_vertices_gps=tuple(verts)), None)

    if shape in {"grid_circle", "grid_polygon"}:
        origin = _extract_grid_origin(payload, fallback_origin)
        if shape == "grid_circle":
            center_ne = payload.get("center_ne")
            if (
                not isinstance(center_ne, (list, tuple))
                or len(center_ne) != 2
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in center_ne)
            ):
                raise ValueError("grid_circle requires center_ne: [north_m, east_m].")
            cn, ce = float(center_ne[0]), float(center_ne[1])
            if not (math.isfinite(cn) and math.isfinite(ce)):
                raise ValueError("center_ne values must be finite.")
            clat, clon = local_ne_to_gps(cn, ce, origin)
            radius_m = _resolve_radius_m(payload)
            return (
                BoundaryDefinition(
                    shape="circle",
                    circle_center_gps=(clat, clon),
                    circle_radius_m=radius_m,
                ),
                origin,
            )

        raw_ne = payload.get("vertices_ne")
        if not isinstance(raw_ne, list):
            raise ValueError("grid_polygon requires 'vertices_ne' list of [north_m, east_m] pairs.")
        gps_verts: list[tuple[float, float]] = []
        for idx, pt in enumerate(raw_ne):
            if (
                not isinstance(pt, (list, tuple))
                or len(pt) != 2
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in pt)
            ):
                raise ValueError(f"Grid vertex {idx} must be [north_m, east_m].")
            pn, pe = float(pt[0]), float(pt[1])
            if not (math.isfinite(pn) and math.isfinite(pe)):
                raise ValueError(f"Grid vertex {idx} must have finite coordinates.")
            gps_verts.append(local_ne_to_gps(pn, pe, origin))
        if len(gps_verts) >= 2 and gps_verts[0] == gps_verts[-1]:
            gps_verts.pop()
        if len(gps_verts) < 3:
            raise ValueError("Grid polygon geofence requires at least 3 distinct corners.")
        return (BoundaryDefinition(shape="polygon", polygon_vertices_gps=tuple(gps_verts)), origin)

    if shape == "grid_cells":
        origin = _extract_grid_origin(payload, fallback_origin, allow_zero_origin=True)
        raw_step = payload.get("cell_size_m", 5.0)
        if isinstance(raw_step, bool) or not isinstance(raw_step, (int, float)) or not math.isfinite(float(raw_step)):
            raise ValueError("Grid cell_size_m must be 5 or 10 metres.")
        cell_size_m = float(raw_step)
        if cell_size_m not in {5.0, 10.0}:
            raise ValueError("Grid cell_size_m must be 5 or 10 metres.")
        cells = payload.get("cells")
        if not isinstance(cells, list):
            raise ValueError("grid_cells requires a 'cells' list of [row, col] pairs.")
        bdef = grid_cells_to_boundary_definition(cells, cell_size_m, origin)
        return (bdef, origin)

    raise ValueError(
        f"Unsupported geofence shape {shape!r}. Expected 'grid_cells', 'circle', 'polygon', 'grid_circle', or 'grid_polygon'."
    )


def _resolve_radius_m(payload: Mapping[str, Any]) -> float:
    diam = payload.get("diameter_m")
    rad = payload.get("radius_m")
    if diam is not None and rad is None:
        if isinstance(diam, bool) or not isinstance(diam, (int, float)) or float(diam) <= 0.0:
            raise ValueError("diameter_m must be > 0.")
        return float(diam) / 2.0
    if rad is None or isinstance(rad, bool) or not isinstance(rad, (int, float)) or float(rad) <= 0.0:
        raise ValueError("radius_m (or diameter_m) must be > 0.")
    return float(rad)


def _extract_grid_origin(
    payload: Mapping[str, Any],
    fallback_origin: GeoOrigin | None,
    *,
    allow_zero_origin: bool = False,
) -> GeoOrigin:
    olat = payload.get("origin_lat")
    olon = payload.get("origin_lon")
    if olat is not None and olon is not None:
        if isinstance(olat, bool) or isinstance(olon, bool) or not isinstance(olat, (int, float)) or not isinstance(olon, (int, float)):
            raise ValueError("origin_lat and origin_lon must be numeric.")
        return GeoOrigin(float(olat), float(olon))
    if fallback_origin is not None and (fallback_origin.lat_deg != 0.0 or fallback_origin.lon_deg != 0.0):
        return fallback_origin
    if allow_zero_origin:
        return GeoOrigin(0.0, 0.0)
    raise ValueError(
        "Clickable grid requires valid reference GPS coordinates (wait for GPS lock or enter origin_lat/origin_lon)."
    )


class LatestPreviewBuffer:
    """1-slot drop-oldest JPEG encoder/buffer eliminating wireless TCP video backlog."""

    def __init__(
        self,
        fps: float = 5.0,
        jpeg_quality: int = 55,
        max_width: int = 400,
        reserve_voltage_v: float | None = None,
        cv2_mod: Any = None,
    ) -> None:
        self._min_interval_s = 1.0 / max(0.5, float(fps))
        self._jpeg_quality = max(10, min(100, int(jpeg_quality)))
        self._max_width = max(160, int(max_width))
        self._reserve_voltage_v = reserve_voltage_v
        self._cv2 = cv2 if cv2_mod is None else cv2_mod

        self._pending_lock = threading.Lock()
        self._pending_packet: RecordedFrameData | None = None
        self._wake_event = threading.Event()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._cond = threading.Condition()
        self._latest_jpeg: bytes | None = None
        self._seq: int = 0
        self._last_encode_mono: float = 0.0
        self._stream_fps: float = 0.0

    @property
    def stream_fps(self) -> float:
        """Smoothed actual MJPEG encode rate (FPS)."""
        return round(self._stream_fps, 1)

    def start(self) -> None:
        """Start background JPEG encoding thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._encode_loop, name="web-gcs-preview", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop background encoder and wake any streaming clients."""
        self._stop_event.set()
        self._wake_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None
        with self._cond:
            self._cond.notify_all()

    def submit_packet(self, packet: RecordedFrameData) -> None:
        """Overwrite single pending frame slot in ~1 microsecond; never blocks caller."""
        with self._pending_lock:
            self._pending_packet = packet
        self._wake_event.set()

    def publish_jpeg(self, jpeg_bytes: bytes) -> None:
        """Directly publish pre-encoded JPEG bytes (useful in unit tests/benchmarks)."""
        with self._cond:
            self._latest_jpeg = jpeg_bytes
            self._seq += 1
            self._cond.notify_all()

    def get_latest(self) -> tuple[int, bytes | None]:
        """Return ``(sequence_id, latest_jpeg_bytes)`` without blocking."""
        with self._cond:
            return (self._seq, self._latest_jpeg)

    def wait_next(self, last_seq: int, timeout_s: float = 1.0) -> tuple[int, bytes | None]:
        """Wait until a newer JPEG sequence arrives or timeout expires."""
        with self._cond:
            if self._seq == last_seq and not self._stop_event.is_set():
                self._cond.wait(timeout=timeout_s)
            return (self._seq, self._latest_jpeg)

    def _encode_loop(self) -> None:
        while not self._stop_event.is_set():
            if not self._wake_event.wait(timeout=0.5):
                continue
            self._wake_event.clear()
            if self._stop_event.is_set():
                break

            now = time.monotonic()
            rem = self._min_interval_s - (now - self._last_encode_mono)
            if rem > 0.002:
                self._stop_event.wait(rem)
                if self._stop_event.is_set():
                    break

            with self._pending_lock:
                pkt = self._pending_packet
                self._pending_packet = None
            if pkt is None or self._cv2 is None:
                continue

            try:
                canvas = annotate_mission_frame(
                    pkt,
                    reserve_voltage_v=self._reserve_voltage_v,
                    cv2_mod=self._cv2,
                )
                h, w = int(canvas.shape[0]), int(canvas.shape[1])
                if w > self._max_width and w > 0:
                    new_w = self._max_width
                    new_h = max(60, int(round(h * (new_w / float(w)))))
                    canvas = self._cv2.resize(canvas, (new_w, new_h), interpolation=self._cv2.INTER_AREA)

                ok, buf = self._cv2.imencode(
                    ".jpg",
                    canvas,
                    [int(self._cv2.IMWRITE_JPEG_QUALITY), self._jpeg_quality],
                )
                if ok:
                    done_m = time.monotonic()
                    if self._last_encode_mono > 0.0:
                        dt = done_m - self._last_encode_mono
                        if dt > 0.005:
                            inst_fps = min(60.0, 1.0 / dt)
                            self._stream_fps = inst_fps if self._stream_fps <= 0.0 else (0.75 * self._stream_fps + 0.25 * inst_fps)
                    self._last_encode_mono = done_m
                    self.publish_jpeg(buf.tobytes())
            except Exception:
                LOGGER.exception("Error encoding Web GCS low-latency preview frame.")


_TILE_PATH_RE = re.compile(r"^/tiles/(\d{1,2})/(\d{1,7})/(\d{1,7})(?:\.(?:png|jpg|jpeg))?$")
_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_TILES_DIR = _REPO_ROOT / "data" / "map_tiles"
_TILE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg"})


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r_km = 6371.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * (math.sin(dl / 2.0) ** 2)
    return 2.0 * r_km * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def inspect_offline_tiles(
    tiles_dir: Path,
    drone_gps: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Inspect cached offline map tiles and verify whether ``drone_gps`` falls inside coverage."""
    resolved = tiles_dir.resolve()
    meta: dict[str, Any] | None = None
    idx_path = resolved / "index.json"
    if idx_path.is_file():
        try:
            parsed = json.loads(idx_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                meta = parsed
        except Exception:
            meta = None

    tiles_count = 0
    zooms: list[int] = []
    if resolved.is_dir():
        for z_dir in sorted(resolved.iterdir(), key=lambda p: int(p.name) if p.name.isdigit() else 999):
            if not (z_dir.is_dir() and z_dir.name.isdigit()):
                continue
            z_count = 0
            for x_dir in z_dir.iterdir():
                if not x_dir.is_dir():
                    continue
                for fpath in x_dir.iterdir():
                    if fpath.is_file() and fpath.suffix.lower() in _TILE_EXTENSIONS:
                        z_count += 1
            if z_count > 0:
                zooms.append(int(z_dir.name))
                tiles_count += z_count

    covers_drone: bool | None = None
    dist_km: float | None = None
    if (
        drone_gps is not None
        and meta is not None
        and isinstance(meta.get("center_lat"), (int, float))
        and isinstance(meta.get("center_lon"), (int, float))
        and isinstance(meta.get("radius_km"), (int, float))
    ):
        d_lat, d_lon = float(drone_gps[0]), float(drone_gps[1])
        if d_lat != 0.0 or d_lon != 0.0:
            dist_km = round(
                _haversine_km(d_lat, d_lon, float(meta["center_lat"]), float(meta["center_lon"])),
                3,
            )
            covers_drone = dist_km <= float(meta["radius_km"])

    return {
        "tiles_dir": str(resolved),
        "tiles_cached": tiles_count > 0,
        "tiles_count": tiles_count,
        "tiles_zooms": zooms,
        "tiles_meta": meta,
        "tiles_distance_km": dist_km,
        "tiles_covers_drone": covers_drone,
    }


def resolve_tiles_dir(tiles_dir: str | Path | None) -> Path:
    """Resolve offline map tile directory independent of caller working directory."""
    if tiles_dir is None:
        return _DEFAULT_TILES_DIR.resolve()
    p = Path(tiles_dir)
    if p.is_absolute():
        return p.resolve()
    cwd_candidate = Path.cwd() / p
    repo_candidate = _REPO_ROOT / p
    if cwd_candidate.is_dir():
        return cwd_candidate.resolve()
    return repo_candidate.resolve()


class WebGcsServer:
    """Non-blocking offline HTTP + MJPEG Ground Control Server hosted by the Pi."""

    def __init__(
        self,
        mission_manager: MissionManager,
        config: MissionConfig,
        reserve_voltage_v: float | None = None,
        host: str | None = None,
        port: int | None = None,
        cv2_mod: Any = None,
        tiles_dir: str | Path | None = None,
    ) -> None:
        self._manager = mission_manager
        self._config = config
        self._host = host if host is not None else config.web_gcs_host
        self._port = int(port if port is not None else config.web_gcs_port)
        self._tiles_dir = resolve_tiles_dir(tiles_dir)
        self._tile_info_lock = threading.Lock()
        self._tile_info_cache: dict[str, Any] | None = None
        self._tile_info_mono: float = 0.0
        self._preview = LatestPreviewBuffer(
            fps=config.web_gcs_fps,
            jpeg_quality=config.web_gcs_jpeg_quality,
            max_width=config.web_gcs_max_width,
            reserve_voltage_v=reserve_voltage_v,
            cv2_mod=cv2_mod,
        )
        self._httpd: ThreadingHTTPServer | None = None
        self._server_thread: threading.Thread | None = None
        self._started = False
        self._pi_health_lock = threading.Lock()
        self._pi_health_cache: dict[str, Any] | None = None
        self._pi_health_mono: float = 0.0
        self._prev_proc_stat: tuple[int, int] | None = None
        # Resolve once at server creation, outside the telemetry request path.
        self._vcgencmd = shutil.which("vcgencmd") if sys.platform == "linux" else None

    @property
    def server_address(self) -> tuple[str, int] | None:
        """Bound ``(host, port)`` tuple once started."""
        if self._httpd is None:
            return None
        addr = self._httpd.server_address
        return (str(addr[0]), int(addr[1]))

    @property
    def preview_buffer(self) -> LatestPreviewBuffer:
        """Expose underlying 1-slot low-latency JPEG preview buffer."""
        return self._preview

    def submit_frame(self, packet: RecordedFrameData) -> None:
        """Non-blocking callback passed into ``MissionManager.set_preview_callback``."""
        self._preview.submit_packet(packet)

    def _refresh_tile_inventory(self, force: bool = False) -> dict[str, Any]:
        now = time.monotonic()
        with self._tile_info_lock:
            if force or self._tile_info_cache is None or (now - self._tile_info_mono) >= 5.0:
                self._tile_info_cache = inspect_offline_tiles(self._tiles_dir)
                self._tile_info_mono = now
            return dict(self._tile_info_cache)

    def _has_cached_tiles(self) -> bool:
        return bool(self._refresh_tile_inventory().get("tiles_cached", False))

    def _load_tiles_meta(self) -> dict[str, Any] | None:
        meta = self._refresh_tile_inventory().get("tiles_meta")
        return meta if isinstance(meta, dict) else None

    def _sample_pi_health(self) -> dict[str, Any]:
        cpu_pct: float | None = None
        proc_stat = Path("/proc/stat")
        if proc_stat.is_file():
            try:
                first_line = proc_stat.read_text(encoding="utf-8").splitlines()[0]
                parts = [int(x) for x in first_line.split()[1:9]]
                if len(parts) >= 4:
                    idle = parts[3] + (parts[4] if len(parts) > 4 else 0)
                    total = sum(parts)
                    if self._prev_proc_stat is not None:
                        prev_idle, prev_total = self._prev_proc_stat
                        dt_tot = total - prev_total
                        dt_idle = idle - prev_idle
                        if dt_tot > 0:
                            cpu_pct = round(max(0.0, min(100.0, 100.0 * (1.0 - dt_idle / dt_tot))), 1)
                    self._prev_proc_stat = (idle, total)
            except Exception:
                cpu_pct = None

        temp_c: float | None = None
        temp_path = Path("/sys/class/thermal/thermal_zone0/temp")
        if temp_path.is_file():
            try:
                temp_c = round(int(temp_path.read_text(encoding="utf-8").strip()) / 1000.0, 1)
            except Exception:
                temp_c = None

        raw_throttled: str | None = None
        vcgencmd = self._vcgencmd
        if vcgencmd is not None:
            try:
                res = subprocess.run(
                    [vcgencmd, "get_throttled"],
                    capture_output=True,
                    text=True,
                    timeout=0.3,
                    check=False,
                )
                if res.returncode == 0:
                    raw_throttled = res.stdout.strip()
            except Exception:
                raw_throttled = None

        thr = parse_vcgencmd_throttled(raw_throttled)
        return {
            "cpu_percent": cpu_pct,
            "temp_c": temp_c,
            **thr,
        }

    def _get_pi_health(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._pi_health_lock:
            if self._pi_health_cache is None or (now - self._pi_health_mono) >= 2.0:
                self._pi_health_cache = self._sample_pi_health()
                self._pi_health_mono = now
            return dict(self._pi_health_cache)

    def start(self) -> None:
        """Start background preview encoder and HTTP server thread."""
        if self._started:
            return
        tile_summary = self._refresh_tile_inventory(force=True)
        if tile_summary["tiles_count"] > 0:
            meta = tile_summary.get("tiles_meta") or {}
            LOGGER.info(
                "Offline map tiles self-check OK: %d tile files across zooms %s in %s (center=%s,%s radius=%skm).",
                tile_summary["tiles_count"],
                tile_summary["tiles_zooms"],
                tile_summary["tiles_dir"],
                meta.get("center_lat", "?"),
                meta.get("center_lon", "?"),
                meta.get("radius_km", "?"),
            )
        else:
            LOGGER.warning(
                "Offline map tiles self-check: 0 tiles found in %s (data/map_tiles is gitignored; "
                "run cache_offline_tiles.py on laptop and scp data/map_tiles to Pi).",
                tile_summary["tiles_dir"],
            )

        self._preview.start()
        self._manager.set_preview_callback(self.submit_frame)

        gcs = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return  # Keep terminal clean for mission logs

            def _send_json(self, code: int, obj: Mapping[str, Any]) -> None:
                body = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _read_json_body(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length", "0") or 0)
                if length <= 0 or length > 262_144:
                    raise ValueError("Invalid JSON request Content-Length.")
                raw = self.rfile.read(length)
                parsed = json.loads(raw.decode("utf-8"))
                if not isinstance(parsed, dict):
                    raise ValueError("JSON body must be an object.")
                return parsed

            def do_GET(self) -> None:  # noqa: N802
                path = urlparse(self.path).path
                if path == "/" or path == "/index.html":
                    body = _INDEX_HTML.encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("X-Frame-Options", "DENY")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if path == "/api/status":
                    snap_out = gcs._manager.get_gcs_snapshot()
                    pos_d = snap_out.get("telemetry", {}).get("position", {})
                    gps_d = snap_out.get("telemetry", {}).get("gps", {})
                    d_lat = pos_d.get("lat_deg") if isinstance(pos_d, dict) else None
                    d_lon = pos_d.get("lon_deg") if isinstance(pos_d, dict) else None
                    if (d_lat is None or d_lon is None) and isinstance(gps_d, dict):
                        d_lat = gps_d.get("lat_deg")
                        d_lon = gps_d.get("lon_deg")
                    drone_gps = (
                        (float(d_lat), float(d_lon))
                        if (isinstance(d_lat, (int, float)) and isinstance(d_lon, (int, float)))
                        else None
                    )
                    tile_inv = gcs._refresh_tile_inventory()
                    if drone_gps is not None and tile_inv.get("tiles_meta") is not None:
                        meta = tile_inv["tiles_meta"]
                        if (
                            isinstance(meta.get("center_lat"), (int, float))
                            and isinstance(meta.get("center_lon"), (int, float))
                            and isinstance(meta.get("radius_km"), (int, float))
                            and (drone_gps[0] != 0.0 or drone_gps[1] != 0.0)
                        ):
                            dist_km = round(
                                _haversine_km(
                                    drone_gps[0],
                                    drone_gps[1],
                                    float(meta["center_lat"]),
                                    float(meta["center_lon"]),
                                ),
                                3,
                            )
                            tile_inv["tiles_distance_km"] = dist_km
                            tile_inv["tiles_covers_drone"] = dist_km <= float(meta["radius_km"])
                    if isinstance(snap_out.get("map"), dict):
                        snap_out["map"]["tiles_cached"] = tile_inv["tiles_cached"]
                        snap_out["map"]["tiles_count"] = tile_inv["tiles_count"]
                        snap_out["map"]["tiles_zooms"] = tile_inv["tiles_zooms"]
                        snap_out["map"]["tiles_meta"] = tile_inv["tiles_meta"]
                        snap_out["map"]["tiles_covers_drone"] = tile_inv["tiles_covers_drone"]
                        snap_out["map"]["tiles_distance_km"] = tile_inv["tiles_distance_km"]
                    if isinstance(snap_out.get("vision"), dict):
                        snap_out["vision"]["stream_fps"] = gcs._preview.stream_fps
                    sys_health = gcs._get_pi_health()
                    snap_out["system"] = sys_health
                    base_pf = snap_out.pop("preflight_base", [])
                    snap_out["preflight"] = finalize_preflight_checklist(base_pf, tile_inv, sys_health)
                    self._send_json(HTTPStatus.OK, snap_out)
                    return

                tile_match = _TILE_PATH_RE.match(path)
                if tile_match is not None:
                    z_s, x_s, y_s = tile_match.groups()
                    z_i, x_i, y_i = int(z_s), int(x_s), int(y_s)
                    max_xy = (1 << z_i) if z_i <= 21 else 0
                    if 0 <= z_i <= 21 and 0 <= x_i < max_xy and 0 <= y_i < max_xy:
                        for ext, ctype in (("png", "image/png"), ("jpg", "image/jpeg"), ("jpeg", "image/jpeg")):
                            fpath = gcs._tiles_dir / z_s / x_s / f"{y_s}.{ext}"
                            if fpath.is_file():
                                data = fpath.read_bytes()
                                self.send_response(HTTPStatus.OK)
                                self.send_header("Content-Type", ctype)
                                self.send_header("Cache-Control", "public, max-age=3600")
                                self.send_header("Content-Length", str(len(data)))
                                self.end_headers()
                                self.wfile.write(data)
                                return
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return

                if path == "/snapshot.jpg":
                    _, jpg = gcs._preview.get_latest()
                    if jpg is None:
                        self.send_error(HTTPStatus.SERVICE_UNAVAILABLE, "No frame available yet.")
                        return
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(jpg)))
                    self.end_headers()
                    self.wfile.write(jpg)
                    return

                if path == "/stream.mjpg":
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Age", "0")
                    self.send_header("Cache-Control", "no-cache, no-store, private")
                    self.send_header("Pragma", "no-cache")
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
                    self.end_headers()
                    last_seq = -1
                    try:
                        while gcs._started:
                            seq, jpg = gcs._preview.wait_next(last_seq, timeout_s=1.0)
                            if jpg is None or seq == last_seq:
                                continue
                            last_seq = seq
                            self.wfile.write(b"--FRAME\r\n")
                            self.wfile.write(b"Content-Type: image/jpeg\r\n")
                            self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii"))
                            self.wfile.write(jpg)
                            self.wfile.write(b"\r\n")
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        return
                    return

                self.send_error(HTTPStatus.NOT_FOUND)

            def do_POST(self) -> None:  # noqa: N802
                path = urlparse(self.path).path
                if path == "/api/command":
                    try:
                        body = self._read_json_body()
                        cmd = str(body.get("command", "")).strip().lower()
                        if cmd in LAUNCH_COMMANDS:
                            if (self.headers.get_content_type() != "application/json"
                                    or set(body) != {"command", "launch_code", "confirmed", "status_time"}):
                                raise ValueError("Use the flight panel to confirm this fixed command.")
                            ok, msg = gcs._manager.enqueue_remote_command(
                                cmd, detail="web_gcs", launch_code=body["launch_code"],
                                confirmed=body["confirmed"], status_time=body["status_time"],
                            )
                        else:
                            ok, msg = gcs._manager.enqueue_remote_command(cmd, detail="web_gcs")
                        self._send_json(HTTPStatus.OK if ok else HTTPStatus.CONFLICT, {"ok": ok, "message": msg})
                    except Exception as exc:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                    return

                if path == "/api/geofence":
                    try:
                        body = self._read_json_body()
                        snap_full = gcs._manager.get_gcs_snapshot()
                        snap_map = snap_full.get("map", {})
                        orig_d = snap_map.get("origin")
                        pos_d = snap_full.get("telemetry", {}).get("position", {})
                        gps_d = snap_full.get("telemetry", {}).get("gps", {})
                        tiles_meta = gcs._load_tiles_meta() or {}
                        fallback_orig: GeoOrigin | None = None
                        for lat_c, lon_c in (
                            (orig_d.get("lat_deg"), orig_d.get("lon_deg")) if isinstance(orig_d, dict) else (None, None),
                            (pos_d.get("lat_deg"), pos_d.get("lon_deg")) if isinstance(pos_d, dict) else (None, None),
                            (gps_d.get("lat_deg"), gps_d.get("lon_deg")) if isinstance(gps_d, dict) else (None, None),
                            (tiles_meta.get("center_lat"), tiles_meta.get("center_lon")),
                        ):
                            if (
                                isinstance(lat_c, (int, float))
                                and isinstance(lon_c, (int, float))
                                and (float(lat_c) != 0.0 or float(lon_c) != 0.0)
                            ):
                                fallback_orig = GeoOrigin(float(lat_c), float(lon_c))
                                break
                        bdef, explicit_orig = parse_geofence_payload(body, fallback_origin=fallback_orig)
                        ok, msg = gcs._manager.update_boundary_disarmed(bdef, origin=explicit_orig)
                        code = HTTPStatus.OK if ok else HTTPStatus.CONFLICT
                        self._send_json(code, {"ok": ok, "message": msg})
                    except (ValueError, BoundaryError, GridGeofenceError) as exc:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                    except Exception as exc:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                    return

                if path == "/api/flight_config":
                    try:
                        body = self._read_json_body()
                        ok, msg = gcs._manager.update_flight_config_disarmed(body)
                        snap = gcs._manager.get_gcs_snapshot()
                        disarmed_editable = bool(snap.get("allowed_commands", {}).get("set_geofence", False))
                        code = HTTPStatus.OK if ok else (HTTPStatus.CONFLICT if not disarmed_editable else HTTPStatus.BAD_REQUEST)
                        self._send_json(code, {"ok": ok, "message": msg})
                    except Exception as exc:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                    return

                if path == "/api/test_qr_regex":
                    try:
                        body = self._read_json_body()
                        regex_s = str(body.get("qr_regex", "")).strip() or None
                        cap_g = int(body.get("qr_capture_group", 1))
                        case_s = bool(body.get("case_sensitive", True))
                        sample = str(body.get("sample_text", ""))
                        rule = QrRuleConfig(regex=regex_s, capture_group=cap_g, case_sensitive=case_s, example_payload=sample)
                        parsed = extract_two_digit_code(sample, rule)
                        self._send_json(HTTPStatus.OK, {"ok": True, "message": f"Matched! Extracted 2-digit code = '{parsed.two_digit_code}'"})
                    except (NotImplementedError, QRPayloadParseError, ValueError) as exc:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                    return

                self.send_error(HTTPStatus.NOT_FOUND)

        ThreadingHTTPServer.allow_reuse_address = True
        self._httpd = ThreadingHTTPServer((self._host, self._port), _Handler)
        self._started = True
        self._server_thread = threading.Thread(
            target=self._httpd.serve_forever,
            name="web-gcs-http",
            daemon=True,
        )
        self._server_thread.start()
        bound = self.server_address
        LOGGER.info(
            "Offline Web GCS started at http://%s:%d (fps=%.1f, width<=%dpx, q=%d)",
            bound[0] if bound else self._host,
            bound[1] if bound else self._port,
            self._config.web_gcs_fps,
            self._config.web_gcs_max_width,
            self._config.web_gcs_jpeg_quality,
        )

    def stop(self) -> None:
        """Stop HTTP server, detach preview callback, and close preview buffer."""
        self._started = False
        self._manager.set_preview_callback(None)
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
                self._httpd.server_close()
            except Exception:
                pass
            self._httpd = None
        if self._server_thread is not None and self._server_thread.is_alive():
            self._server_thread.join(timeout=1.5)
        self._server_thread = None
        self._preview.stop()
