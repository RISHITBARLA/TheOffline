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
  - Never arms, never takes off, never sends PWM/RC overrides, and never switches
    Pixhawk back into GUIDED mode.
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
from navigation.boundary_manager import BoundaryDefinition, BoundaryError
from navigation.geo import GeoOrigin, local_ne_to_gps, validate_lat_lon
from vision.recorder import RecordedFrameData, annotate_mission_frame

LOGGER = logging.getLogger(__name__)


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

    raise ValueError(
        f"Unsupported geofence shape {shape!r}. Expected 'circle', 'polygon', 'grid_circle', or 'grid_polygon'."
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


def _extract_grid_origin(payload: Mapping[str, Any], fallback_origin: GeoOrigin | None) -> GeoOrigin:
    olat = payload.get("origin_lat")
    olon = payload.get("origin_lon")
    if olat is not None and olon is not None:
        if isinstance(olat, bool) or isinstance(olon, bool) or not isinstance(olat, (int, float)) or not isinstance(olon, (int, float)):
            raise ValueError("origin_lat and origin_lon must be numeric.")
        return GeoOrigin(float(olat), float(olon))
    if fallback_origin is not None and (fallback_origin.lat_deg != 0.0 or fallback_origin.lon_deg != 0.0):
        return fallback_origin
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


_INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Offline Drone Ground Control Station</title>
  <style>
    :root {
      --bg: #0e1318;
      --card: #161e26;
      --border: #2a3744;
      --text: #e8eef4;
      --muted: #8fa3b8;
      --accent: #38bdf8;
      --good: #22c55e;
      --warn: #f59e0b;
      --danger: #ef4444;
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, sans-serif; background: var(--bg); color: var(--text); font-size: 14px; }
    header { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; padding: 10px 16px; background: #121820; border-bottom: 1px solid var(--border); }
    .brand { font-weight: 700; font-size: 16px; display: flex; align-items: center; gap: 10px; }
    .pill { display: inline-block; padding: 3px 10px; border-radius: 999px; font-weight: 700; font-size: 12px; background: #1e293b; border: 1px solid var(--border); }
    .pill.good { background: #123622; border-color: #22c55e; color: #86efac; }
    .pill.warn { background: #3b260c; border-color: #f59e0b; color: #fde68a; }
    .pill.danger { background: #451217; border-color: #ef4444; color: #fecaca; }
    .metrics { display: flex; flex-wrap: wrap; gap: 12px; font-family: monospace; font-size: 13px; }
    .metric { background: #0f161d; padding: 4px 9px; border-radius: 6px; border: 1px solid var(--border); }
    .grid { display: grid; grid-template-columns: 1.05fr 1.2fr; gap: 14px; padding: 14px; max-width: 1500px; margin: 0 auto; }
    @media (max-width: 980px) { .grid { grid-template-columns: 1fr; } }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px; display: flex; flex-direction: column; gap: 10px; }
    h3 { margin: 0; font-size: 14px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--accent); display: flex; justify-content: space-between; align-items: center; }
    .cam-wrap { position: relative; background: #070a0d; border: 1px solid var(--border); border-radius: 8px; min-height: 240px; display: flex; align-items: center; justify-content: center; overflow: hidden; }
    #camImg { width: 100%; height: auto; max-height: 400px; object-fit: contain; display: block; }
    .qr-banner { padding: 8px 10px; border-radius: 6px; border: 1px solid var(--border); background: #101820; font-family: monospace; }
    .qr-banner.found { background: #10331e; border-color: #22c55e; color: #bbf7d0; font-weight: 700; }
    .btn-row { display: flex; flex-wrap: wrap; gap: 8px; }
    button { border: none; border-radius: 6px; padding: 9px 14px; font-weight: 600; font-size: 13px; cursor: pointer; color: #fff; background: #2b4c6f; }
    button:hover:not(:disabled) { filter: brightness(1.12); }
    button:disabled { opacity: 0.42; cursor: not-allowed; }
    .btn-start { background: #16a34a; }
    .btn-hold { background: #d97706; }
    .btn-ret { background: #0284c7; }
    .btn-rtl { background: #dc2626; }
    .btn-land { background: #7f1d1d; }
    .btn-sec { background: #334155; }
    canvas#mapCanvas { width: 100%; max-width: 680px; height: 420px; background: #0b1015; border: 1px solid var(--border); border-radius: 8px; cursor: crosshair; align-self: center; }
    .tabs { display: flex; gap: 6px; flex-wrap: wrap; }
    .tab-btn { background: #1e293b; color: var(--muted); padding: 6px 12px; border-radius: 6px; border: 1px solid var(--border); cursor: pointer; }
    .tab-btn.active { background: #0284c7; color: #fff; border-color: #38bdf8; }
    .form-panel { display: none; flex-direction: column; gap: 8px; background: #111820; padding: 10px; border-radius: 8px; border: 1px solid var(--border); }
    .form-panel.active { display: flex; }
    .form-row { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
    label { font-size: 12px; color: var(--muted); display: flex; flex-direction: column; gap: 3px; }
    input, select { background: #0b1117; color: var(--text); border: 1px solid var(--border); border-radius: 5px; padding: 6px 8px; font-family: monospace; font-size: 13px; }
    .log-box { background: #0b1015; border: 1px solid var(--border); border-radius: 6px; padding: 8px; font-family: monospace; font-size: 12px; max-height: 150px; overflow-y: auto; line-height: 1.45; }
    .status-msg { font-size: 12px; color: var(--muted); min-height: 18px; }
    .hint { font-size: 12px; color: #fbbf24; }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <span>OFFLINE DRONE GCS</span>
      <span id="stateBadge" class="pill">CONNECTING</span>
      <span id="armBadge" class="pill">DISARMED</span>
      <span id="modeBadge" class="pill">--</span>
    </div>
    <div class="metrics">
      <div class="metric" id="mAlt">ALT: -- m</div>
      <div class="metric" id="mDist">DIST: -- m</div>
      <div class="metric" id="mTimer">TIME: 00:00</div>
      <div class="metric" id="mBatt">BATT: -- V</div>
      <div class="metric" id="mGps">GPS: --</div>
      <div class="metric" id="mRc">RC: --</div>
      <div class="metric" id="mCov">COV: --%</div>
      <div class="metric" id="mRtt">WIFI: -- ms</div>
    </div>
  </header>

  <main class="grid">
    <section class="card">
      <h3>
        <span>Downward Camera &amp; Detections (Low-Latency)</span>
        <button class="btn-sec" style="padding:4px 10px;font-size:11px;" onclick="refreshStream()">Reload Stream</button>
      </h3>
      <div class="cam-wrap">
        <img id="camImg" src="/stream.mjpg" alt="Waiting for downward camera stream...">
      </div>
      <div id="visionLine" class="status-msg">Box hits: 0 | Ground offset: --</div>
      <div id="qrBanner" class="qr-banner">QR RESULT: Hold a QR code under the camera or wait for search...</div>

      <h3>Indoor / Pre-Flight Readiness &amp; Mode Switch (Disarmed Only, RC-Only Arming)</h3>
      <div class="btn-row">
        <button id="btnModeStab" class="btn-sec" onclick="sendCmd('mode_stabilize')">STABILIZE</button>
        <button id="btnModeAltHold" class="btn-sec" onclick="sendCmd('mode_alt_hold')">ALT_HOLD</button>
        <button id="btnModeLoiter" class="btn-sec" onclick="sendCmd('mode_loiter')">LOITER</button>
      </div>
      <div id="armStatusBanner" class="qr-banner">TX ARMING: Pi NEVER blocks FlySky TX arming (switch to STABILIZE with PROPS OFF, then arm/disarm with RC stick).</div>
      <div id="readinessPanel" class="btn-row" style="margin-top:6px;gap:5px;flex-wrap:wrap;"></div>
      <div id="readinessHint" class="hint">Indoor props-off check: click STABILIZE above, confirm green checks, then arm/disarm via FlySky TX stick (Throttle down + Rudder right to arm / left to disarm).</div>

      <h3>Mission Commands (Safety-Gated)</h3>
      <div id="stateReason" class="status-msg">Status: --</div>
      <div class="btn-row">
        <button id="btnStart" class="btn-start" onclick="sendCmd('start_mission')">Start Mission</button>
        <button id="btnHold" class="btn-hold" onclick="sendCmd('hold')">Hold Position</button>
        <button id="btnResume" class="btn-start" onclick="sendCmd('resume')">Resume Search</button>
        <button id="btnReturnGuided" class="btn-ret" onclick="sendCmd('return_guided')">Fly Home &amp; Land (Guided)</button>
        <button id="btnRtl" class="btn-rtl" onclick="confirmRtl()">RTL (Pixhawk)</button>
        <button id="btnLandNow" class="btn-land" onclick="confirmLand()">Land Here</button>
      </div>
      <div class="hint">Safety: Never arms or takes off. Hardware RTL switches Pixhawk to RTL mode and stops Pi velocity control cleanly (verify RTL_ALT on Pixhawk first).</div>
      <div id="cmdStatus" class="status-msg"></div>

      <h3>Recent Transitions &amp; Pixhawk Status</h3>
      <div id="logBox" class="log-box">Waiting for updates...</div>
    </section>

    <section class="card">
      <h3>
        <span>Flight Limits &amp; QR Rule <span id="cfgLockBadge" class="pill">EDITABLE</span></span>
      </h3>
      <div id="setupPendingBanner" class="hint" style="display:none;"></div>
      <div class="form-panel active">
        <div class="form-row">
          <label>Max Side Speed (m/s) <input id="cfgMaxH" type="number" step="0.1" placeholder="2.5"></label>
          <label>Search Speed (m/s) <input id="cfgSearchSpd" type="number" step="0.1" placeholder="1.5"></label>
          <label>Max Climb/Drop Speed (m/s) <input id="cfgMaxV" type="number" step="0.1" placeholder="1.0"></label>
          <label>Fence Safety Margin (m) <input id="cfgMargin" type="number" step="0.5" placeholder="2.0"></label>
        </div>
        <div class="form-row">
          <label>Min Alt (m) <input id="cfgMinAlt" type="number" step="0.5" placeholder="1.5"></label>
          <label>Search Alt (m) <input id="cfgSearchAlt" type="number" step="0.5" placeholder="4.0"></label>
          <label>Max Alt (m) <input id="cfgMaxAlt" type="number" step="0.5" placeholder="20.0"></label>
          <label>QR Scan Alt (m) <input id="cfgQrAlt" type="number" step="0.5" placeholder="2.0"></label>
        </div>
        <div class="form-row">
          <label>Max Search Time (s) <input id="cfgMaxTime" type="number" step="10" placeholder="300"></label>
          <label>Camera Pitch (deg) <input id="cfgCamPitch" type="number" step="1" placeholder="45"></label>
          <button class="btn-sec" onclick="fillFiveMinTest()">5-Min Test (300s)</button>
        </div>
        <div class="form-row">
          <label style="flex:1;min-width:170px;">QR Pattern (Regex) <input id="cfgQrRegex" type="text" placeholder="^(\\d{2})$"></label>
          <label>Group <input id="cfgQrGroup" type="number" min="0" value="1" style="width:62px;"></label>
          <label>Case Match
            <select id="cfgQrCase">
              <option value="true" selected>Exact Case</option>
              <option value="false">Ignore Case</option>
            </select>
          </label>
          <button class="btn-sec" onclick="fillTwoDigitQr()">Plain 2-Digit QR (e.g. 12)</button>
          <button class="btn-sec" onclick="fillPrefixedQr()">Prefixed QR (COMP:12)</button>
        </div>
        <div class="form-row">
          <label style="flex:1;">Sample QR Text to Test <input id="cfgQrSample" type="text" placeholder="e.g. 12 or COMP:12"></label>
          <button class="btn-sec" onclick="testQrRegex()">Test Sample QR</button>
          <button id="btnSaveFlightCfg" class="btn-ret" onclick="submitFlightConfig()">Save Flight Limits &amp; QR Rule</button>
        </div>
        <div id="cfgStatus" class="status-msg"></div>
      </div>

      <h3>
        <span>Offline GPS Map, Coverage Grid &amp; Geofence</span>
        <span class="btn-row" style="gap:6px;">
          <label style="flex-direction:row;align-items:center;gap:4px;">View Range
            <select id="mapZoom" onchange="drawMap()">
              <option value="35">35m</option>
              <option value="60" selected>60m</option>
              <option value="100">100m</option>
              <option value="180">180m</option>
              <option value="400">400m</option>
              <option value="1000">1000m (1km)</option>
              <option value="3000">3000m (3km)</option>
            </select>
          </label>
        </span>
      </h3>
      <canvas id="mapCanvas" width="660" height="420"></canvas>
      <div id="planInfo" class="status-msg">Plan: not configured | GPS: waiting for satellite fix...</div>

      <h3>
        <span>Geofence Setup <span id="fenceLockBadge" class="pill">EDITABLE</span></span>
        <button id="btnQuickGpsFence" class="btn-start" style="padding:5px 10px;font-size:12px;" onclick="quickFenceAtGps()">Quick 40m Fence at Drone GPS</button>
      </h3>
      <div class="tabs">
        <button id="tabCircle" class="tab-btn active" onclick="selectTab('circle')">1. Circle (Lat/Lon + Radius/Dia)</button>
        <button id="tabPoly" class="tab-btn" onclick="selectTab('poly')">2. Polygon (4+ Lat/Lon Edges)</button>
        <button id="tabGrid" class="tab-btn" onclick="selectTab('grid')">3. Clickable Map Grid</button>
      </div>

      <div id="panelCircle" class="form-panel active">
        <div class="form-row">
          <label>Center Lat <input id="cLat" type="number" step="any" placeholder="12.9716000"></label>
          <label>Center Lon <input id="cLon" type="number" step="any" placeholder="77.5946000"></label>
          <label>Size Type
            <select id="cSizeMode">
              <option value="radius" selected>Radius (m)</option>
              <option value="diameter">Diameter (m)</option>
            </select>
          </label>
          <label>Metres <input id="cSizeVal" type="number" step="0.5" value="25"></label>
        </div>
        <div class="form-row">
          <button class="btn-sec" onclick="fillCurrentGpsCircle()">Use Drone Current GPS</button>
          <button id="btnSaveCircle" class="btn-ret" onclick="submitCircle()">Save Circle Geofence</button>
        </div>
      </div>

      <div id="panelPoly" class="form-panel">
        <div id="polyRows"></div>
        <div class="form-row">
          <button class="btn-sec" onclick="addPolyRow()">+ Add Edge</button>
          <button class="btn-sec" onclick="fillDefaultSquarePoly()">Make 30m Box Around GPS</button>
          <button id="btnSavePoly" class="btn-ret" onclick="submitPolygon()">Save Polygon Geofence</button>
        </div>
      </div>

      <div id="panelGrid" class="form-panel">
        <div class="form-row">
          <label>Grid Draw Mode
            <select id="gridShapeMode" onchange="drawMap()">
              <option value="grid_polygon" selected>Click 3+ Polygon Corners on Map</option>
              <option value="grid_circle">Click Center Point + Radius/Dia</option>
            </select>
          </label>
          <label>Circle Size Type
            <select id="gridSizeMode">
              <option value="radius" selected>Radius (m)</option>
              <option value="diameter">Diameter (m)</option>
            </select>
          </label>
          <label>Metres <input id="gridSizeVal" type="number" step="0.5" value="25" oninput="drawMap()"></label>
        </div>
        <div class="form-row">
          <button class="btn-sec" onclick="undoGridPoint()">Undo Point</button>
          <button class="btn-sec" onclick="clearGridDraft()">Clear Draft</button>
          <button id="btnSaveGrid" class="btn-ret" onclick="submitGridGeofence()">Save Clicked Geofence</button>
        </div>
        <div id="gridDraftInfo" class="status-msg">Click anywhere on the grid above to place points (0,0 = drone GPS/EKF origin).</div>
      </div>
      <div id="fenceStatus" class="status-msg"></div>
    </section>
  </main>

  <script>
    let latestState = null;
    let activeTab = 'circle';
    let gridDraftPoints = [];
    let hoverNE = null;
    let cfgPopulatedOnce = false;
    const tileCache = new Map();

    async function postJson(url, bodyObj) {
      const res = await fetch(url, {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(bodyObj),
      });
      const raw = await res.text();
      let data = {};
      try {
        data = raw ? JSON.parse(raw) : {};
      } catch (_) {
        data = { error: raw || ('Server returned HTTP ' + res.status) };
      }
      const text = data.message || data.error || ('Request failed (HTTP ' + res.status + ')');
      return { ok: Boolean(data.ok), text: String(text) };
    }

    function activeGpsReference() {
      const m = latestState && latestState.map;
      const p = latestState && latestState.telemetry && latestState.telemetry.position;
      const g = latestState && latestState.telemetry && latestState.telemetry.gps;
      if (p && p.lat_deg != null && p.lon_deg != null && (p.lat_deg !== 0 || p.lon_deg !== 0)) {
        return { lat: p.lat_deg, lon: p.lon_deg, source: 'Drone GPS' };
      }
      if (g && g.lat_deg != null && g.lon_deg != null && (g.lat_deg !== 0 || g.lon_deg !== 0)) {
        return { lat: g.lat_deg, lon: g.lon_deg, source: 'Raw GPS' };
      }
      if (m && m.origin && (m.origin.lat_deg !== 0 || m.origin.lon_deg !== 0)) {
        return { lat: m.origin.lat_deg, lon: m.origin.lon_deg, source: 'Geofence Origin' };
      }
      if (m && m.tiles_meta && m.tiles_meta.center_lat != null && m.tiles_meta.center_lon != null) {
        return { lat: m.tiles_meta.center_lat, lon: m.tiles_meta.center_lon, source: 'Cached Offline Map' };
      }
      const cLat = parseFloat(document.getElementById('cLat').value);
      const cLon = parseFloat(document.getElementById('cLon').value);
      if (Number.isFinite(cLat) && Number.isFinite(cLon)) {
        return { lat: cLat, lon: cLon, source: 'Entered Center' };
      }
      return null;
    }

    function latLonToWorldPx(lat, lon, zoom) {
      const clamped = Math.max(-85.05112878, Math.min(85.05112878, lat));
      const sinLat = Math.sin(clamped * Math.PI / 180.0);
      const scale = 256 * Math.pow(2, zoom);
      const x = ((lon + 180.0) / 360.0) * scale;
      const y = (0.5 - Math.log((1 + sinLat) / (1 - sinLat)) / (4 * Math.PI)) * scale;
      return [x, y];
    }

    function neToLatLon(northM, eastM, originLat, originLon) {
      const dLat = (northM / 111320.0);
      const cosLat = Math.max(0.1, Math.cos(originLat * Math.PI / 180.0));
      const dLon = eastM / (111320.0 * cosLat);
      return [originLat + dLat, originLon + dLon];
    }

    function getCachedTileImg(z, x, y) {
      const key = `${z}/${x}/${y}`;
      let entry = tileCache.get(key);
      if (!entry) {
        const img = new Image();
        entry = { img, status: 'loading' };
        img.onload = () => { entry.status = 'ready'; drawMap(); };
        img.onerror = () => { entry.status = 'missing'; };
        img.src = `/tiles/${z}/${x}/${y}.png`;
        tileCache.set(key, entry);
      }
      return entry;
    }

    function initPolyRows(count = 4) {
      const box = document.getElementById('polyRows');
      box.innerHTML = '';
      for (let i = 0; i < count; i++) addPolyRow();
    }
    function addPolyRow(lat = '', lon = '') {
      const box = document.getElementById('polyRows');
      const idx = box.children.length + 1;
      const row = document.createElement('div');
      row.className = 'form-row';
      row.style.marginBottom = '4px';
      row.innerHTML = `<span style="width:28px;color:#8fa3b8">#${idx}</span>
        <input class="p-lat" type="number" step="any" placeholder="Lat" value="${lat}">
        <input class="p-lon" type="number" step="any" placeholder="Lon" value="${lon}">
        <button class="btn-sec" style="padding:4px 8px" onclick="this.parentElement.remove()">x</button>`;
      box.appendChild(row);
    }
    initPolyRows(4);

    function selectTab(name) {
      activeTab = name;
      ['circle','poly','grid'].forEach(t => {
        document.getElementById('tab' + t.charAt(0).toUpperCase() + t.slice(1)).classList.toggle('active', t === name);
        document.getElementById('panel' + t.charAt(0).toUpperCase() + t.slice(1)).classList.toggle('active', t === name);
      });
      drawMap();
    }

    function refreshStream() {
      const img = document.getElementById('camImg');
      img.src = '/stream.mjpg?t=' + Date.now();
    }

    async function sendCmd(cmd) {
      const msg = document.getElementById('cmdStatus');
      msg.textContent = `Sending ${cmd}...`;
      msg.style.color = '#8fa3b8';
      try {
        const res = await postJson('/api/command', {command: cmd});
        msg.textContent = res.text;
        msg.style.color = res.ok ? '#86efac' : '#fca5a5';
      } catch (err) {
        msg.textContent = 'Connection error: ' + String(err);
        msg.style.color = '#fca5a5';
      }
      pollStatus();
    }

    function confirmRtl() {
      if (confirm('Trigger Pixhawk HARDWARE RTL? Pixhawk climbs to RTL_ALT, flies Home, lands, and Pi permanently stops GUIDED control.')) {
        sendCmd('rtl');
      }
    }
    function confirmLand() {
      if (confirm('Command LAND immediately at current location?')) {
        sendCmd('land_now');
      }
    }

    function fillCurrentGpsCircle() {
      const gps = latestState && latestState.telemetry && latestState.telemetry.position;
      const raw = latestState && latestState.telemetry && latestState.telemetry.gps;
      const lat = (gps && gps.lat_deg != null) ? gps.lat_deg : (raw ? raw.lat_deg : null);
      const lon = (gps && gps.lon_deg != null) ? gps.lon_deg : (raw ? raw.lon_deg : null);
      if (lat == null || lon == null) {
        document.getElementById('fenceStatus').textContent = 'No GPS fix received yet.';
        return;
      }
      document.getElementById('cLat').value = lat.toFixed(7);
      document.getElementById('cLon').value = lon.toFixed(7);
    }

    function fillDefaultSquarePoly() {
      const gps = latestState && latestState.telemetry && latestState.telemetry.position;
      const raw = latestState && latestState.telemetry && latestState.telemetry.gps;
      const lat = (gps && gps.lat_deg != null) ? gps.lat_deg : (raw ? raw.lat_deg : null);
      const lon = (gps && gps.lon_deg != null) ? gps.lon_deg : (raw ? raw.lon_deg : null);
      if (lat == null || lon == null) {
        document.getElementById('fenceStatus').textContent = 'No GPS fix received yet.';
        return;
      }
      const dLat = 15.0 / 111320.0;
      const dLon = 15.0 / (111320.0 * Math.max(0.1, Math.cos(lat * Math.PI / 180.0)));
      const pts = [
        [lat + dLat, lon - dLon],
        [lat + dLat, lon + dLon],
        [lat - dLat, lon + dLon],
        [lat - dLat, lon - dLon],
      ];
      const box = document.getElementById('polyRows');
      box.innerHTML = '';
      pts.forEach(p => addPolyRow(p[0].toFixed(7), p[1].toFixed(7)));
    }

    async function postGeofence(bodyObj) {
      const st = document.getElementById('fenceStatus');
      st.textContent = 'Applying geofence...';
      st.style.color = '#8fa3b8';
      try {
        const res = await postJson('/api/geofence', bodyObj);
        st.textContent = res.text;
        st.style.color = res.ok ? '#86efac' : '#fca5a5';
      } catch (err) {
        st.textContent = 'Connection error: ' + String(err);
        st.style.color = '#fca5a5';
      }
      pollStatus();
    }

    function fillFiveMinTest() {
      document.getElementById('cfgMaxTime').value = '300';
      document.getElementById('cfgStatus').textContent = 'Preset loaded: 5-minute (300s) autonomous search test. Click Save Flight Limits & QR Rule.';
      document.getElementById('cfgStatus').style.color = '#93c5fd';
    }

    function fillTwoDigitQr() {
      document.getElementById('cfgQrRegex').value = '^(\\\\d{2})$';
      document.getElementById('cfgQrGroup').value = '1';
      if (!document.getElementById('cfgQrSample').value) {
        document.getElementById('cfgQrSample').value = '12';
      }
      document.getElementById('cfgStatus').textContent = 'Preset loaded: plain 2-digit QR (e.g. 12). Click Save Flight Limits & QR Rule.';
      document.getElementById('cfgStatus').style.color = '#93c5fd';
    }

    function fillPrefixedQr() {
      document.getElementById('cfgQrRegex').value = '^COMP:(\\\\d{2})$';
      document.getElementById('cfgQrGroup').value = '1';
      if (!document.getElementById('cfgQrSample').value) {
        document.getElementById('cfgQrSample').value = 'COMP:12';
      }
      document.getElementById('cfgStatus').textContent = 'Preset loaded: COMP:XX format. Click Save Flight Limits & QR Rule.';
      document.getElementById('cfgStatus').style.color = '#93c5fd';
    }

    async function testQrRegex() {
      const st = document.getElementById('cfgStatus');
      const regexVal = document.getElementById('cfgQrRegex').value.trim();
      const sampleVal = document.getElementById('cfgQrSample').value;
      if (!regexVal) {
        st.textContent = 'Please click "Plain 2-Digit QR (e.g. 12)" or type a QR pattern first.';
        st.style.color = '#fbbf24';
        return;
      }
      if (!sampleVal) {
        st.textContent = 'Please type a sample QR text (for example 12) in Sample QR Text.';
        st.style.color = '#fbbf24';
        return;
      }
      try {
        const res = await postJson('/api/test_qr_regex', {
          qr_regex: regexVal,
          qr_capture_group: parseInt(document.getElementById('cfgQrGroup').value || '1', 10),
          case_sensitive: document.getElementById('cfgQrCase').value === 'true',
          sample_text: sampleVal,
        });
        st.textContent = res.text;
        st.style.color = res.ok ? '#86efac' : '#fca5a5';
      } catch (err) {
        st.textContent = 'Test failed: ' + String(err);
        st.style.color = '#fca5a5';
      }
    }

    async function submitFlightConfig() {
      const st = document.getElementById('cfgStatus');
      const maxH = parseFloat(document.getElementById('cfgMaxH').value);
      const searchSpd = parseFloat(document.getElementById('cfgSearchSpd').value);
      const maxV = parseFloat(document.getElementById('cfgMaxV').value);
      const margin = parseFloat(document.getElementById('cfgMargin').value);
      const minAlt = parseFloat(document.getElementById('cfgMinAlt').value);
      const searchAlt = parseFloat(document.getElementById('cfgSearchAlt').value);
      const maxAlt = parseFloat(document.getElementById('cfgMaxAlt').value);
      const qrRegex = document.getElementById('cfgQrRegex').value.trim();
      if ([maxH, searchSpd, maxV, margin, minAlt, searchAlt, maxAlt].some(v => !Number.isFinite(v)) || !qrRegex) {
        st.textContent = 'Please fill all Speed, Altitude, Safety Margin, and QR Pattern fields (only QR Scan Alt is optional).';
        st.style.color = '#fbbf24';
        return;
      }
      st.textContent = 'Saving limits & QR rule...';
      st.style.color = '#8fa3b8';
      const qrAltRaw = document.getElementById('cfgQrAlt').value.trim();
      const maxTimeRaw = document.getElementById('cfgMaxTime').value.trim();
      const camPitchRaw = document.getElementById('cfgCamPitch').value.trim();
      const payload = {
        max_horizontal_speed_mps: maxH,
        search_speed_mps: searchSpd,
        max_vertical_speed_mps: maxV,
        boundary_margin_m: margin,
        min_altitude_m: minAlt,
        search_altitude_m: searchAlt,
        max_altitude_m: maxAlt,
        qr_scan_altitude_m: qrAltRaw === '' ? null : parseFloat(qrAltRaw),
        max_search_time_s: maxTimeRaw === '' ? null : parseFloat(maxTimeRaw),
        camera_pitch_deg: camPitchRaw === '' ? 45.0 : parseFloat(camPitchRaw),
        qr_regex: qrRegex,
        qr_capture_group: parseInt(document.getElementById('cfgQrGroup').value || '1', 10),
        case_sensitive: document.getElementById('cfgQrCase').value === 'true',
        example_payload: document.getElementById('cfgQrSample').value.trim() || null,
      };
      try {
        const res = await postJson('/api/flight_config', payload);
        st.textContent = res.text;
        st.style.color = res.ok ? '#86efac' : '#fca5a5';
      } catch (err) {
        st.textContent = 'Save failed: ' + String(err);
        st.style.color = '#fca5a5';
      }
      pollStatus();
    }

    function submitCircle() {
      const clat = parseFloat(document.getElementById('cLat').value);
      const clon = parseFloat(document.getElementById('cLon').value);
      const val = parseFloat(document.getElementById('cSizeVal').value);
      if (!Number.isFinite(clat) || !Number.isFinite(clon)) {
        document.getElementById('fenceStatus').textContent = 'Enter Center Lat and Center Lon (or click Use Drone Current GPS once GPS locks).';
        document.getElementById('fenceStatus').style.color = '#fbbf24';
        return;
      }
      if (!Number.isFinite(val) || val <= 0) {
        document.getElementById('fenceStatus').textContent = 'Radius / Diameter must be greater than 0 metres.';
        document.getElementById('fenceStatus').style.color = '#fbbf24';
        return;
      }
      const mode = document.getElementById('cSizeMode').value;
      const payload = { shape: 'circle', center_lat: clat, center_lon: clon };
      payload[mode === 'diameter' ? 'diameter_m' : 'radius_m'] = val;
      postGeofence(payload);
    }

    function submitPolygon() {
      const rows = Array.from(document.getElementById('polyRows').children);
      const vertices = rows.map(r => [
        parseFloat(r.querySelector('.p-lat').value),
        parseFloat(r.querySelector('.p-lon').value),
      ]).filter(p => Number.isFinite(p[0]) && Number.isFinite(p[1]));
      if (vertices.length < 3) {
        document.getElementById('fenceStatus').textContent = 'Enter at least 3 valid [Lat, Lon] polygon corners.';
        document.getElementById('fenceStatus').style.color = '#fbbf24';
        return;
      }
      postGeofence({ shape: 'polygon', vertices });
    }

    function quickFenceAtGps() {
      const gps = latestState && latestState.telemetry && latestState.telemetry.position;
      const raw = latestState && latestState.telemetry && latestState.telemetry.gps;
      const lat = (gps && gps.lat_deg != null && gps.lat_deg !== 0) ? gps.lat_deg : (raw && raw.lat_deg !== 0 ? raw.lat_deg : null);
      const lon = (gps && gps.lon_deg != null && gps.lon_deg !== 0) ? gps.lon_deg : (raw && raw.lon_deg !== 0 ? raw.lon_deg : null);
      if (lat == null || lon == null) {
        const st = document.getElementById('fenceStatus');
        st.textContent = 'Waiting for outdoors GPS fix before placing 40m geofence at drone GPS (TX manual arming in STABILIZE still works right now).';
        st.style.color = '#fbbf24';
        return;
      }
      selectTab('circle');
      document.getElementById('cLat').value = lat.toFixed(7);
      document.getElementById('cLon').value = lon.toFixed(7);
      document.getElementById('cSizeMode').value = 'radius';
      document.getElementById('cSizeVal').value = '40';
      postGeofence({ shape: 'circle', center_lat: lat, center_lon: lon, radius_m: 40.0 });
    }

    function submitGridGeofence() {
      const mode = document.getElementById('gridShapeMode').value;
      const origin = (latestState && latestState.map && latestState.map.origin) || null;
      const pos = latestState && latestState.telemetry && latestState.telemetry.position;
      const gps = latestState && latestState.telemetry && latestState.telemetry.gps;
      const olat = origin ? origin.lat_deg : ((pos && pos.lat_deg != null) ? pos.lat_deg : (gps ? gps.lat_deg : null));
      const olon = origin ? origin.lon_deg : ((pos && pos.lon_deg != null) ? pos.lon_deg : (gps ? gps.lon_deg : null));
      if (mode === 'grid_circle') {
        if (gridDraftPoints.length < 1) {
          document.getElementById('fenceStatus').textContent = 'Click center point on the grid first.';
          return;
        }
        const szMode = document.getElementById('gridSizeMode').value;
        const szVal = parseFloat(document.getElementById('gridSizeVal').value);
        const body = { shape: 'grid_circle', center_ne: gridDraftPoints[gridDraftPoints.length - 1] };
        if (olat != null && olon != null) { body.origin_lat = olat; body.origin_lon = olon; }
        body[szMode === 'diameter' ? 'diameter_m' : 'radius_m'] = szVal;
        postGeofence(body);
      } else {
        const body = { shape: 'grid_polygon', vertices_ne: gridDraftPoints };
        if (olat != null && olon != null) { body.origin_lat = olat; body.origin_lon = olon; }
        postGeofence(body);
      }
    }

    function undoGridPoint() { gridDraftPoints.pop(); updateGridDraftText(); drawMap(); }
    function clearGridDraft() { gridDraftPoints = []; updateGridDraftText(); drawMap(); }
    function updateGridDraftText() {
      document.getElementById('gridDraftInfo').textContent =
        `Draft grid points (${gridDraftPoints.length}): ` +
        gridDraftPoints.map(p => `[N=${p[0].toFixed(1)}m, E=${p[1].toFixed(1)}m]`).join(' ');
    }

    const canvas = document.getElementById('mapCanvas');
    const ctx = canvas.getContext('2d');
    function canvasToNE(evt) {
      const rect = canvas.getBoundingClientRect();
      const px = (evt.clientX - rect.left) * (canvas.width / rect.width);
      const py = (evt.clientY - rect.top) * (canvas.height / rect.height);
      const halfM = parseFloat(document.getElementById('mapZoom').value) || 60;
      const scale = (Math.min(canvas.width, canvas.height) / 2 - 24) / halfM;
      const cx = canvas.width / 2;
      const cy = canvas.height / 2;
      const east = (px - cx) / scale;
      const north = (cy - py) / scale;
      return [north, east];
    }
    canvas.addEventListener('mousemove', evt => {
      hoverNE = canvasToNE(evt);
      drawMap();
    });
    canvas.addEventListener('click', evt => {
      if (activeTab !== 'grid') return;
      const canEdit = latestState && latestState.allowed_commands && latestState.allowed_commands.set_geofence;
      if (!canEdit) return;
      const pt = canvasToNE(evt);
      if (document.getElementById('gridShapeMode').value === 'grid_circle') {
        gridDraftPoints = [[Math.round(pt[0] * 10) / 10, Math.round(pt[1] * 10) / 10]];
      } else {
        gridDraftPoints.push([Math.round(pt[0] * 10) / 10, Math.round(pt[1] * 10) / 10]);
      }
      updateGridDraftText();
      drawMap();
    });

    function drawMap() {
      const w = canvas.width, h = canvas.height;
      ctx.clearRect(0, 0, w, h);
      ctx.fillStyle = '#0b1015';
      ctx.fillRect(0, 0, w, h);

      const halfM = parseFloat(document.getElementById('mapZoom').value) || 60;
      const scale = (Math.min(w, h) / 2 - 24) / halfM;
      const cx = w / 2, cy = h / 2;
      const toPx = (n, e) => [cx + e * scale, cy - n * scale];

      const mdata = latestState && latestState.map;
      const gpsRef = activeGpsReference();
      let tilesDrawn = 0;

      // Render offline pre-cached Web Mercator map tiles when GPS or geofence lat/lon is available
      if (gpsRef && mdata && mdata.tiles_cached) {
        let z = halfM <= 55 ? 19 : (halfM <= 140 ? 18 : (halfM <= 320 ? 17 : (halfM <= 800 ? 16 : (halfM <= 1800 ? 15 : 14))));
        if (mdata.tiles_meta && mdata.tiles_meta.min_zoom != null && mdata.tiles_meta.max_zoom != null) {
          z = Math.max(mdata.tiles_meta.min_zoom, Math.min(mdata.tiles_meta.max_zoom, z));
        }
        const metersPerWorldPx = (156543.03392 * Math.cos(gpsRef.lat * Math.PI / 180.0)) / Math.pow(2, z);
        const tileScreenSize = 256.0 * metersPerWorldPx * scale;
        const [refWx, refWy] = latLonToWorldPx(gpsRef.lat, gpsRef.lon, z);
        const minTx = Math.floor((refWx - (cx / (metersPerWorldPx * scale))) / 256.0);
        const maxTx = Math.floor((refWx + ((w - cx) / (metersPerWorldPx * scale))) / 256.0);
        const minTy = Math.floor((refWy - (cy / (metersPerWorldPx * scale))) / 256.0);
        const maxTy = Math.floor((refWy + ((h - cy) / (metersPerWorldPx * scale))) / 256.0);
        const maxIdx = Math.pow(2, z) - 1;
        for (let tx = Math.max(0, minTx); tx <= Math.min(maxIdx, maxTx); tx++) {
          for (let ty = Math.max(0, minTy); ty <= Math.min(maxIdx, maxTy); ty++) {
            const ent = getCachedTileImg(z, tx, ty);
            if (ent.status === 'ready') {
              const sx = cx + ((tx * 256.0) - refWx) * metersPerWorldPx * scale;
              const sy = cy + ((ty * 256.0) - refWy) * metersPerWorldPx * scale;
              ctx.drawImage(ent.img, sx, sy, tileScreenSize + 0.5, tileScreenSize + 0.5);
              tilesDrawn++;
            }
          }
        }
        if (tilesDrawn > 0) {
          ctx.fillStyle = 'rgba(8, 12, 18, 0.25)';
          ctx.fillRect(0, 0, w, h);
        }
      }

      // Grid lines every 5m..500m depending on view range
      const step = halfM <= 50 ? 5 : (halfM <= 150 ? 10 : (halfM <= 450 ? 50 : (halfM <= 1200 ? 100 : 500)));
      ctx.strokeStyle = tilesDrawn > 0 ? 'rgba(255,255,255,0.18)' : '#1b2632';
      ctx.lineWidth = 1;
      for (let m = -Math.floor(halfM / step) * step; m <= halfM; m += step) {
        const [px] = toPx(0, m);
        const [, py] = toPx(m, 0);
        ctx.beginPath(); ctx.moveTo(px, 0); ctx.lineTo(px, h); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(0, py); ctx.lineTo(w, py); ctx.stroke();
      }
      // Axes N/E + compass + scale bar
      ctx.strokeStyle = tilesDrawn > 0 ? 'rgba(255,255,255,0.35)' : '#334155';
      ctx.beginPath(); ctx.moveTo(cx, 0); ctx.lineTo(cx, h); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(0, cy); ctx.lineTo(w, cy); ctx.stroke();
      ctx.fillStyle = '#e2e8f0';
      ctx.font = '12px monospace';
      ctx.fillText('N (+)', cx + 6, 14);
      ctx.fillText('E (+)', w - 42, cy - 6);

      // Metric scale bar bottom-left
      const barM = halfM <= 50 ? 10 : (halfM <= 150 ? 20 : (halfM <= 450 ? 100 : (halfM <= 1200 ? 250 : 500)));
      const barPx = barM * scale;
      ctx.fillStyle = 'rgba(14,19,24,0.8)';
      ctx.fillRect(10, h - 28, barPx + 46, 20);
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(16, h - 14); ctx.lineTo(16 + barPx, h - 14); ctx.stroke();
      ctx.fillStyle = '#e2e8f0';
      ctx.fillText(`${barM} m`, 22 + barPx, h - 10);

      // Clear center status badge when GPS or tiles missing outdoors
      if (!gpsRef) {
        ctx.fillStyle = 'rgba(15,23,42,0.85)';
        ctx.fillRect(12, 10, 420, 24);
        ctx.fillStyle = '#fbbf24';
        ctx.fillText('Indoors / No GPS 3D Fix yet - Grid active for click preview', 20, 26);
      } else {
        ctx.fillStyle = 'rgba(15,23,42,0.85)';
        ctx.fillRect(12, 10, 470, 24);
        ctx.fillStyle = tilesDrawn > 0 ? '#86efac' : '#93c5fd';
        const tileNote = tilesDrawn > 0 ? 'Offline Map Loaded' : (mdata && mdata.tiles_cached ? 'No tile at this zoom' : 'GPS Locked (no offline tiles cached yet)');
        ctx.fillText(`${gpsRef.source}: ${gpsRef.lat.toFixed(6)}, ${gpsRef.lon.toFixed(6)} | ${tileNote}`, 20, 26);
      }
      if (mdata) {
        // Coverage grid cells
        const cellPx = Math.max(2, (mdata.cell_size_m || 1.0) * scale);
        for (const [cn, ce, vis] of (mdata.coverage_cells || [])) {
          const [px, py] = toPx(cn, ce);
          ctx.fillStyle = vis ? 'rgba(34,197,94,0.35)' : 'rgba(100,116,139,0.18)';
          ctx.fillRect(px - cellPx / 2, py - cellPx / 2, cellPx, cellPx);
        }
        // Saved boundary
        const b = mdata.boundary;
        if (b && b.shape === 'circle' && b.center_ne) {
          const [bx, by] = toPx(b.center_ne[0], b.center_ne[1]);
          ctx.strokeStyle = '#38bdf8';
          ctx.lineWidth = 2;
          ctx.beginPath(); ctx.arc(bx, by, b.radius_m * scale, 0, Math.PI * 2); ctx.stroke();
          if (b.safe_radius_m > 0) {
            ctx.setLineDash([5, 5]);
            ctx.strokeStyle = '#f59e0b';
            ctx.beginPath(); ctx.arc(bx, by, b.safe_radius_m * scale, 0, Math.PI * 2); ctx.stroke();
            ctx.setLineDash([]);
          }
        } else if (b && b.shape === 'polygon' && b.vertices_ne && b.vertices_ne.length >= 3) {
          ctx.strokeStyle = '#38bdf8';
          ctx.lineWidth = 2;
          ctx.beginPath();
          b.vertices_ne.forEach((v, i) => {
            const [vx, vy] = toPx(v[0], v[1]);
            if (i === 0) ctx.moveTo(vx, vy); else ctx.lineTo(vx, vy);
          });
          ctx.closePath(); ctx.stroke();
        }
        // Lawnmower waypoints
        const wps = mdata.waypoints || [];
        if (wps.length > 0) {
          ctx.strokeStyle = '#e879f9';
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          wps.forEach((wp, i) => {
            const [wx, wy] = toPx(wp[0], wp[1]);
            if (i === 0) ctx.moveTo(wx, wy); else ctx.lineTo(wx, wy);
          });
          ctx.stroke();
          const curIdx = mdata.current_waypoint_index || 0;
          if (curIdx < wps.length) {
            const [tx, ty] = toPx(wps[curIdx][0], wps[curIdx][1]);
            ctx.fillStyle = '#f0abfc';
            ctx.beginPath(); ctx.arc(tx, ty, 5, 0, Math.PI * 2); ctx.fill();
          }
        }
        // Home
        if (mdata.home_ne) {
          const [hx, hy] = toPx(mdata.home_ne[0], mdata.home_ne[1]);
          ctx.fillStyle = '#38bdf8';
          ctx.fillText('H', hx - 4, hy + 4);
        }
        // Target Box + 45-deg QR viewing standoff point
        if (mdata.target_box_ne) {
          const [tx, ty] = toPx(mdata.target_box_ne[0], mdata.target_box_ne[1]);
          if (mdata.target_approach_ne) {
            const [ax, ay] = toPx(mdata.target_approach_ne[0], mdata.target_approach_ne[1]);
            ctx.setLineDash([4, 3]);
            ctx.strokeStyle = '#38bdf8';
            ctx.lineWidth = 1.5;
            ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(tx, ty); ctx.stroke();
            ctx.setLineDash([]);
            ctx.fillStyle = '#38bdf8';
            ctx.beginPath(); ctx.arc(ax, ay, 4, 0, Math.PI * 2); ctx.fill();
            ctx.fillText('QR PT', ax + 6, ay - 4);
          }
          ctx.fillStyle = '#22c55e';
          ctx.fillRect(tx - 6, ty - 6, 12, 12);
          ctx.fillText('LOCKED BOX', tx + 8, ty + 4);
        }
        // Drone arrow
        if (mdata.drone_ne) {
          const [dn, de, yawDeg] = mdata.drone_ne;
          const [dx, dy] = toPx(dn, de);
          ctx.save();
          ctx.translate(dx, dy);
          ctx.rotate((yawDeg || 0) * Math.PI / 180.0);
          ctx.fillStyle = '#fbbf24';
          ctx.beginPath(); ctx.moveTo(0, -10); ctx.lineTo(7, 8); ctx.lineTo(0, 4); ctx.lineTo(-7, 8); ctx.closePath(); ctx.fill();
          ctx.restore();
        }
      }

      // Clickable Grid draft overlay
      if (activeTab === 'grid' && gridDraftPoints.length > 0) {
        ctx.strokeStyle = '#a3e635';
        ctx.lineWidth = 2;
        if (document.getElementById('gridShapeMode').value === 'grid_circle') {
          const cpt = gridDraftPoints[gridDraftPoints.length - 1];
          const [gx, gy] = toPx(cpt[0], cpt[1]);
          const val = parseFloat(document.getElementById('gridSizeVal').value) || 20;
          const rM = document.getElementById('gridSizeMode').value === 'diameter' ? val / 2.0 : val;
          ctx.setLineDash([4, 4]);
          ctx.beginPath(); ctx.arc(gx, gy, Math.max(1, rM * scale), 0, Math.PI * 2); ctx.stroke();
          ctx.setLineDash([]);
        } else {
          ctx.beginPath();
          gridDraftPoints.forEach((pt, idx) => {
            const [gx, gy] = toPx(pt[0], pt[1]);
            if (idx === 0) ctx.moveTo(gx, gy); else ctx.lineTo(gx, gy);
          });
          if (gridDraftPoints.length >= 3) ctx.closePath();
          ctx.stroke();
          gridDraftPoints.forEach((pt, idx) => {
            const [gx, gy] = toPx(pt[0], pt[1]);
            ctx.fillStyle = '#a3e635';
            ctx.beginPath(); ctx.arc(gx, gy, 4, 0, Math.PI * 2); ctx.fill();
            ctx.fillText(String(idx + 1), gx + 6, gy - 4);
          });
        }
      }

      if (hoverNE) {
        let gpsCur = '';
        if (gpsRef) {
          const [glat, glon] = neToLatLon(hoverNE[0], hoverNE[1], gpsRef.lat, gpsRef.lon);
          gpsCur = ` (${glat.toFixed(6)}, ${glon.toFixed(6)})`;
        }
        const curText = `Cursor: N=${hoverNE[0].toFixed(1)}m, E=${hoverNE[1].toFixed(1)}m${gpsCur}`;
        const pl = (latestState && latestState.map && latestState.map.planner);
        const planStr = pl ? `Plan: ${pl.waypoints_completed}/${pl.total_waypoints} wps | spacing ${pl.strip_spacing_m}m | ${pl.coverage_pct}%` : 'Plan: waiting for geofence';
        document.getElementById('planInfo').textContent = `${planStr} | ${curText}`;
      }
    }

    async function pollStatus() {
      const t0 = performance.now();
      try {
        const res = await fetch('/api/status', {cache: 'no-store'});
        const d = await res.json();
        const rtt = Math.round(performance.now() - t0);
        latestState = d;

        const sb = document.getElementById('stateBadge');
        sb.textContent = d.mission_state + (d.remote_hold_active ? ' (HOLD)' : '');
        sb.className = 'pill ' + (['FAILSAFE','EMERGENCY'].includes(d.mission_state) ? 'danger' : (['MISSION_COMPLETE','SEARCHING','QR_SCANNING','READY'].includes(d.mission_state) ? 'good' : 'warn'));

        const ab = document.getElementById('armBadge');
        ab.textContent = d.telemetry.armed ? 'ARMED' : 'DISARMED';
        ab.className = 'pill ' + (d.telemetry.armed ? 'danger' : 'good');
        document.getElementById('modeBadge').textContent = d.telemetry.mode;

        const rc = d.telemetry.rc;
        const ch3 = rc ? rc.ch3_thr_us : null;
        const ch5 = rc ? rc.ch5_mode_us : null;
        document.getElementById('mRc').textContent = rc ? `RC CH3:${ch3 ?? '--'} CH5:${ch5 ?? '--'}` : 'RC: --';

        const armBanner = document.getElementById('armStatusBanner');
        if (d.telemetry.armed) {
          armBanner.className = 'qr-banner found';
          armBanner.style.borderColor = '';
          armBanner.style.color = '';
          armBanner.textContent = `ARMED in ${d.telemetry.mode} mode via RC TX (Keep clear of motors/props!).`;
        } else if (rc && (ch3 === 0 || ch3 === 65535)) {
          armBanner.className = 'qr-banner';
          armBanner.style.borderColor = '#ef4444';
          armBanner.style.color = '#fca5a5';
          armBanner.textContent = `RC FAILSAFE CAUSE: Pixhawk sees CH3=${ch3} (no RC link on RCIN! Check FlySky RX bind, PPM/iBUS/SBUS port & RX power).`;
        } else if (rc && ch3 != null && ch3 > 0 && ch3 < 975) {
          armBanner.className = 'qr-banner';
          armBanner.style.borderColor = '#ef4444';
          armBanner.style.color = '#fca5a5';
          armBanner.textContent = `RC FAILSAFE CAUSE: Throttle CH3=${ch3}us < 975us! Raise FlySky Ch3 min/trim above 985us or lower FS_THR_VALUE.`;
        } else if (d.telemetry.prearm_warning) {
          armBanner.className = 'qr-banner';
          armBanner.style.borderColor = '#ef4444';
          armBanner.style.color = '#fca5a5';
          armBanner.textContent = `PIXHAWK PRE-ARM BLOCKER: ${d.telemetry.prearm_warning}`;
        } else {
          armBanner.className = 'qr-banner';
          armBanner.style.borderColor = '';
          armBanner.style.color = '';
          const rcNote = rc ? `CH3=${ch3}us CH5=${ch5}us` : 'RC waiting';
          armBanner.textContent = `TX ARMING: Pi NEVER blocks FlySky TX arming (Mode=${d.telemetry.mode}, ${rcNote}; switch to STABILIZE indoors props-off).`;
        }

        const alt = d.telemetry.position.relative_alt_m;
        document.getElementById('mAlt').textContent = `ALT: ${alt == null ? '--' : alt.toFixed(1)} m`;
        const fm = d.flight_metrics || {};
        const dHome = fm.distance_from_home_m;
        const dMax = fm.max_distance_from_home_m;
        const dTot = fm.total_distance_flown_m;
        document.getElementById('mDist').textContent =
          `DIST: ${dHome == null ? '--' : dHome.toFixed(1)}m (max ${dMax == null ? '0.0' : dMax.toFixed(1)}m | path ${dTot == null ? '0.0' : dTot.toFixed(1)}m)`;
        const fmtSec = s => {
          const v = Math.max(0, Math.round(s || 0));
          return String(Math.floor(v / 60)).padStart(2, '0') + ':' + String(v % 60).padStart(2, '0');
        };
        const tStr = fm.max_search_time_s != null ? `${fmtSec(fm.search_elapsed_s)}/${fmtSec(fm.max_search_time_s)}` : fmtSec(fm.search_elapsed_s);
        document.getElementById('mTimer').textContent = `TIME: ${tStr}`;
        const bv = d.telemetry.battery.voltage_v;
        const bp = d.telemetry.battery.remaining_pct;
        document.getElementById('mBatt').textContent = `BATT: ${bv == null ? '--' : bv.toFixed(2)}V${bp == null ? '' : ' ('+bp+'%)'}`;
        const g = d.telemetry.gps;
        document.getElementById('mGps').textContent = `GPS: ${g.fix_type_name} (${g.satellites_visible ?? '--'} sat)`;
        const pl = d.map.planner;
        document.getElementById('mCov').textContent = `COV: ${pl ? pl.coverage_pct : '--'}%`;
        document.getElementById('mRtt').textContent = `WIFI: ${rtt} ms`;

        const rd = d.readiness;
        if (rd) {
          const mkPill = (label, ok, warnOnly = false) =>
            `<span class="pill ${ok ? 'good' : (warnOnly ? 'warn' : 'danger')}">${ok ? 'OK' : (warnOnly ? 'WAIT' : 'CHECK')}: ${label}</span>`;
          document.getElementById('readinessPanel').innerHTML = [
            mkPill('Pixhawk', rd.heartbeat_ok),
            mkPill(`Mode ${rd.mode}`, rd.indoor_mode_ok || rd.mode === 'GUIDED', true),
            mkPill('RC TX', rd.rc_ok),
            mkPill('PreArm', rd.prearm_ok),
            mkPill('Battery', rd.battery_ok),
            mkPill(`Cam/${rd.detector_backend} ${rd.camera_pitch_deg}°`, rd.camera_ok),
            mkPill('GPS/EKF (Outdoors)', rd.gps_ok && rd.ekf_ok, true),
            mkPill('Geofence+QR', rd.geofence_ok && rd.qr_rule_ok, true),
          ].join('');
          const rh = document.getElementById('readinessHint');
          if (rd.outdoor_ready) {
            rh.style.color = '#86efac';
            rh.textContent = 'OUTDOOR AUTONOMOUS READY: Arm via FlySky TX inside geofence, climb to GUIDED hover, then press Start Mission.';
          } else if (rd.indoor_ready) {
            rh.style.color = '#93c5fd';
            rh.textContent = 'INDOOR BENCH READY (PROPS OFF): Click STABILIZE above and arm/disarm using FlySky TX sticks (GPS/Geofence only needed outdoors).';
          } else {
            rh.style.color = '#fbbf24';
            rh.textContent = 'INDOOR CHECKLIST INCOMPLETE: Resolve red items above before arming with FlySky TX (props off).';
          }
        }

        document.getElementById('stateReason').textContent = 'Status: ' + d.status_reason;
        const off = d.vision.ground_offset_m;
        const lockTag = d.vision.box_coord_locked ? ' | COORD LOCKED' : '';
        const cFps = d.vision.camera_fps != null ? d.vision.camera_fps.toFixed(1) : '--';
        const sFps = d.vision.stream_fps != null ? d.vision.stream_fps.toFixed(1) : '--';
        const yFps = d.vision.yolo_fps != null ? d.vision.yolo_fps.toFixed(1) : '--';
        const camInfo = d.camera || {};
        const expTag = camInfo.exposure_us != null ? ` | Exp: ${camInfo.exposure_us}us G${camInfo.analogue_gain ?? '--'}` : '';
        document.getElementById('visionLine').textContent =
          `FPS: cam ${cFps} / stream ${sFps} / yolo ${yFps}${expTag} | Box hits: ${d.vision.box_hits}/${d.vision.box_window} | Conf: ${d.vision.box_confidence ?? '--'} | Pitch: ${d.vision.camera_pitch_deg ?? 0}°${lockTag} | ` +
          `Offset: ${off ? `fwd=${off.forward_m}m right=${off.right_m}m` : 'none'}`;

        const qb = document.getElementById('qrBanner');
        if (d.qr.two_digit_code) {
          qb.className = 'qr-banner found';
          qb.textContent = `MISSION QR SAVED: CODE=${d.qr.two_digit_code} (raw=${d.qr.decoded_text}, result #${d.qr.saved_result_id})`;
        } else if (d.qr.live_qr_text) {
          qb.className = 'qr-banner found';
          const codeTag = d.qr.live_qr_code ? ` -> CODE=${d.qr.live_qr_code}` : '';
          const noteTag = d.qr.live_qr_note ? ` | ${d.qr.live_qr_note}` : '';
          qb.textContent = `LIVE QR SEEN: "${d.qr.live_qr_text}" (${d.qr.live_qr_decoder || 'qr'})${codeTag}${noteTag}`;
        } else {
          qb.className = 'qr-banner';
          qb.textContent = `QR RESULT: scanning camera preview... (mission attempts=${d.qr.qr_attempts})`;
        }

        const ac = d.allowed_commands;
        document.getElementById('btnModeStab').disabled = !ac.set_manual_mode;
        document.getElementById('btnModeAltHold').disabled = !ac.set_manual_mode;
        document.getElementById('btnModeLoiter').disabled = !ac.set_manual_mode;
        document.getElementById('btnStart').disabled = !ac.start_mission;
        document.getElementById('btnHold').disabled = !ac.hold;
        document.getElementById('btnResume').disabled = !ac.resume;
        document.getElementById('btnReturnGuided').disabled = !ac.return_guided;
        document.getElementById('btnRtl').disabled = !ac.rtl;
        document.getElementById('btnLandNow').disabled = !ac.land_now;

        const lockB = document.getElementById('fenceLockBadge');
        lockB.textContent = ac.set_geofence ? 'EDITABLE (DISARMED)' : 'LOCKED IN FLIGHT';
        lockB.className = 'pill ' + (ac.set_geofence ? 'good' : 'danger');
        ['btnSaveCircle','btnSavePoly','btnSaveGrid','btnSaveFlightCfg','btnQuickGpsFence'].forEach(id => {
          document.getElementById(id).disabled = !ac.set_geofence;
        });

        const cfgLock = document.getElementById('cfgLockBadge');
        cfgLock.textContent = ac.set_geofence ? 'EDITABLE (DISARMED)' : 'LOCKED IN FLIGHT';
        cfgLock.className = 'pill ' + (ac.set_geofence ? 'good' : 'danger');

        const fc = d.flight_config;
        if (fc) {
          if (!cfgPopulatedOnce) {
            cfgPopulatedOnce = true;
            if (fc.max_horizontal_speed_mps != null) document.getElementById('cfgMaxH').value = fc.max_horizontal_speed_mps;
            if (fc.search_speed_mps != null) document.getElementById('cfgSearchSpd').value = fc.search_speed_mps;
            if (fc.max_vertical_speed_mps != null) document.getElementById('cfgMaxV').value = fc.max_vertical_speed_mps;
            if (fc.boundary_margin_m != null) document.getElementById('cfgMargin').value = fc.boundary_margin_m;
            if (fc.min_altitude_m != null) document.getElementById('cfgMinAlt').value = fc.min_altitude_m;
            if (fc.search_altitude_m != null) document.getElementById('cfgSearchAlt').value = fc.search_altitude_m;
            if (fc.max_altitude_m != null) document.getElementById('cfgMaxAlt').value = fc.max_altitude_m;
            if (fc.qr_scan_altitude_m != null) document.getElementById('cfgQrAlt').value = fc.qr_scan_altitude_m;
            if (fc.max_search_time_s != null) document.getElementById('cfgMaxTime').value = fc.max_search_time_s;
            if (fc.camera_pitch_deg != null) document.getElementById('cfgCamPitch').value = fc.camera_pitch_deg;
            if (fc.qr_regex != null) document.getElementById('cfgQrRegex').value = fc.qr_regex;
            if (fc.qr_capture_group != null) document.getElementById('cfgQrGroup').value = fc.qr_capture_group;
            document.getElementById('cfgQrCase').value = fc.qr_case_sensitive === false ? 'false' : 'true';
            if (fc.example_payload != null) document.getElementById('cfgQrSample').value = fc.example_payload;
          }
          const pend = document.getElementById('setupPendingBanner');
          const items = fc.pending_items || [];
          if (items.length === 1 && items[0] === 'geofence boundary is not configured') {
            pend.style.display = 'block';
            pend.style.color = '#93c5fd';
            pend.textContent = 'Autonomous Standby: Field geofence not set yet (manual FlySky TX arming & STABILIZE/ALT_HOLD work right now). Outdoors, click "Quick 40m Fence at Drone GPS" to unlock Autonomous Mission.';
          } else if (items.length > 0) {
            pend.style.display = 'block';
            pend.style.color = '#fbbf24';
            pend.textContent = 'Still needed before READY: ' + items.join(' | ');
          } else {
            pend.style.display = 'none';
          }
        }

        const lines = [];
        for (const t of (d.transitions || []).slice().reverse()) {
          lines.push(`[t=+${t.t_mono}s] ${t.from} -> ${t.to}: ${t.reason}`);
        }
        for (const s of (d.telemetry.statustext_recent || []).slice().reverse()) {
          lines.push(`[PIXHAWK] ${s}`);
        }
        document.getElementById('logBox').innerHTML = lines.map(x => x.replace(/</g,'&lt;')).join('<br>') || 'No events yet.';
        drawMap();
      } catch (err) {
        document.getElementById('mRtt').textContent = 'WIFI: OFFLINE';
      }
    }

    setInterval(pollStatus, 250);
    pollStatus();
  </script>
</body>
</html>
"""


_TILE_PATH_RE = re.compile(r"^/tiles/(\d{1,2})/(\d{1,7})/(\d{1,7})(?:\.(?:png|jpg|jpeg))?$")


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
        tiles_dir: str | Path = "data/map_tiles",
    ) -> None:
        self._manager = mission_manager
        self._config = config
        self._host = host if host is not None else config.web_gcs_host
        self._port = int(port if port is not None else config.web_gcs_port)
        self._tiles_dir = Path(tiles_dir)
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

    def _has_cached_tiles(self) -> bool:
        if not self._tiles_dir.is_dir():
            return False
        if (self._tiles_dir / "index.json").is_file():
            return True
        return any(p.is_dir() and p.name.isdigit() for p in self._tiles_dir.iterdir())

    def _load_tiles_meta(self) -> dict[str, Any] | None:
        idx_path = self._tiles_dir / "index.json"
        if not idx_path.is_file():
            return None
        try:
            parsed = json.loads(idx_path.read_text(encoding="utf-8"))
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None

    def start(self) -> None:
        """Start background preview encoder and HTTP server thread."""
        if self._started:
            return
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
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if path == "/api/status":
                    snap_out = gcs._manager.get_gcs_snapshot()
                    tiles_ok = gcs._has_cached_tiles()
                    tiles_meta = gcs._load_tiles_meta()
                    if isinstance(snap_out.get("map"), dict):
                        snap_out["map"]["tiles_cached"] = tiles_ok
                        snap_out["map"]["tiles_meta"] = tiles_meta
                    if isinstance(snap_out.get("vision"), dict):
                        snap_out["vision"]["stream_fps"] = gcs._preview.stream_fps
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
                        cmd = str(body.get("command", ""))
                        ok, msg = gcs._manager.enqueue_remote_command(cmd, detail="web_gcs")
                        self._send_json(HTTPStatus.OK if ok else HTTPStatus.CONFLICT, {"ok": ok, "message": msg})
                    except Exception as exc:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                    return

                if path == "/api/geofence":
                    try:
                        body = self._read_json_body()
                        snap_map = gcs._manager.get_gcs_snapshot().get("map", {})
                        orig_d = snap_map.get("origin")
                        fallback_orig = (
                            GeoOrigin(float(orig_d["lat_deg"]), float(orig_d["lon_deg"]))
                            if isinstance(orig_d, dict) and orig_d.get("lat_deg") is not None
                            else None
                        )
                        bdef, explicit_orig = parse_geofence_payload(body, fallback_origin=fallback_orig)
                        ok, msg = gcs._manager.update_boundary_disarmed(bdef, origin=explicit_orig)
                        code = HTTPStatus.OK if ok else HTTPStatus.CONFLICT
                        self._send_json(code, {"ok": ok, "message": msg})
                    except (ValueError, BoundaryError) as exc:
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
