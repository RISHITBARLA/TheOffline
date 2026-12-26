"""Comprehensive read-only + props-off Pi preflight verification script (Parts B, C, D, E, F).

SAFETY:
- ZERO MAVLink imports, ZERO serial port writes, ZERO arming, ZERO flight commands.
- Verifies:
  1. Deployed file SHA-256 against FINAL_PREFLIGHT_SHA256.txt
  2. Standalone QR decode on ~/syn_047.png ('047' as str) and session_006 qr_004.jpg ('12')
  3. Integrated 6-image replay of session_006 (expects SUCCESS_VERIFIED + evidence saved)
  4. Code integration checks: DroneQR.scan() + warp_3finder_qr + wechat_qrcode, _qr_scan_worker ring buffer, _handoff_rtl duplicate guard
  5. Fresh live IMX477 burst capture + decode (when --live is passed; props off, disarmed)
  6. config/camera_calib.json inspection + Pi CPU/RAM/temp/throttled + running main.py check
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest import mock

import cv2

from core.config_loader import load_settings
from mission.mission_manager import MissionManager
from mission.qr_payload_parser import QrRuleConfig, extract_two_digit_code
from tools.qr_bench_test import run_qr_bench_test
from tools.qr_decode_test import decode_qr_image
from vision.drone_qr import DroneQR
from vision.qr_scanner import QRScanner, trace_decode


def _check_manifest() -> bool:
    mf = Path("FINAL_PREFLIGHT_SHA256.txt")
    if not mf.is_file():
        print("[A] MANIFEST MISSING: FINAL_PREFLIGHT_SHA256.txt")
        return False
    ok_all = True
    for line in mf.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        exp_sha, rel = line.split(None, 1)
        p = Path(rel.strip())
        if not p.is_file():
            print(f"[A] MISSING: {rel}")
            ok_all = False
            continue
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        match = got == exp_sha
        print(f"[A] {'OK  ' if match else 'FAIL'} {rel}")
        ok_all = ok_all and match
    return ok_all


def _check_standalone() -> bool:
    ok = True
    for label, path, expect in (
        ("syn_047", Path.home() / "syn_047.png", "047"),
        ("real_qr004", Path("results/qr_bench_test/session_006/qr_capture/original/qr_004.jpg"), "12"),
    ):
        if not path.is_file():
            print(f"[B] {label}: MISSING ({path})")
            ok = False
            continue
        im = cv2.imread(str(path), cv2.IMREAD_COLOR)
        t0 = time.perf_counter()
        payload, dec = decode_qr_image(im)
        ms = (time.perf_counter() - t0) * 1000.0
        is_str = isinstance(payload, str)
        passed = is_str and payload == expect
        print(f"[B] {label:10s} -> payload={payload!r} (type={type(payload).__name__}) decoder={dec} ({ms:.1f} ms) -> {'PASS' if passed else 'FAIL'}")
        ok = ok and passed
    return ok


def _check_replay() -> bool:
    src_dir = Path("results/qr_bench_test/session_006/qr_capture/original")
    if not src_dir.is_dir():
        print(f"[B] replay: MISSING {src_dir}")
        return False
    imgs = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in sorted(src_dir.glob("qr_*.jpg"))[:6]]
    imgs = [i for i in imgs if i is not None]
    rep = run_qr_bench_test(
        output_root="results/qr_bench_test",
        count=len(imgs),
        interval_ms=50,
        expected_payload="12",
        frames_override=imgs,
    )
    ok = (
        rep.get("verification_status") == "SUCCESS_VERIFIED"
        and rep.get("decoded_payload") == "12"
        and rep.get("expected_match") is True
        and Path(rep["session_dir"], "results", "report.json").is_file()
    )
    print(
        f"[B] replay_006 -> status={rep.get('verification_status')} payload={rep.get('decoded_payload')!r} "
        f"supporting={rep.get('summary', {}).get('supporting_image_ids')} wall_ms={rep.get('processing_wall_ms')} -> {'PASS' if ok else 'FAIL'}"
    )
    return ok


def _check_integrations() -> bool:
    s = load_settings("config/settings.json")
    sc = QRScanner(s.vision)
    print("[C] QRScanner active decoders:", sc.runtime_info.get("active_decoders"))

    # 1. DroneQR.scan() with real session_006 qr_004.jpg
    dq = DroneQR(s.vision, sc)
    g = cv2.imread("results/qr_bench_test/session_006/qr_capture/original/qr_004.jpg", 0)
    stats: dict = {}
    t0 = time.perf_counter()
    with trace_decode(2000) as tr:
        res = dq.scan(g, tr, stats)
    ms = (time.perf_counter() - t0) * 1000.0
    c1 = res is not None and res.payload == "12"
    print(f"[C1] DroneQR.scan(real qr_004.jpg) -> payload={res.payload if res else None!r} decoder={res.decoder if res else None} stage={stats.get('stage')} ({ms:.1f} ms) -> {'PASS' if c1 else 'FAIL'}")

    # 2. Verify _qr_scan_worker writes to _qr_ring_buffer
    src_worker = inspect.getsource(MissionManager._qr_scan_worker)
    c2 = "_qr_ring_buffer.write_photo(" in src_worker
    print(f"[C2] _qr_scan_worker -> CircularQrPhotoBuffer hook present: {'PASS' if c2 else 'FAIL'}")

    # 3. Verify _handoff_rtl duplicate-request guard + leading-zero validation
    src_rtl = inspect.getsource(MissionManager._handoff_rtl)
    c3a = "if self._rtl_sent is not None:" in src_rtl
    p07 = extract_two_digit_code("07", QrRuleConfig(r"^(\d{2})$", 1, True, "07"))
    c3b = p07.two_digit_code == "07" and isinstance(p07.two_digit_code, str)
    c3 = c3a and c3b
    print(f"[C3] _handoff_rtl duplicate guard={c3a} | leading-zero '07' preserved={c3b} -> {'PASS' if c3 else 'FAIL'}")
    return c1 and c2 and c3


def _check_live_camera(expected: str | None) -> bool:
    print("[D] Starting fresh LIVE IMX477 burst capture (props off, disarmed, zero MAVLink)...")
    rep = run_qr_bench_test(
        output_root="results/qr_bench_test",
        count=6,
        interval_ms=350,
        expected_payload=expected,
    )
    ok = rep.get("captured_count", 0) >= 5 and rep.get("decoded_payload") is not None
    print(
        f"[D] LIVE IMX477 -> captured={rep.get('captured_count')}/6 status={rep.get('verification_status')} "
        f"payload={rep.get('decoded_payload')!r} wall_ms={rep.get('processing_wall_ms')} "
        f"report={Path(rep['session_dir']) / 'results' / 'report.json'} -> {'PASS' if ok else 'FAIL'}"
    )
    return ok


def _check_calib_and_health() -> tuple[bool, bool]:
    cal_path = Path("config/camera_calib.json")
    cal = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path.is_file() else {}
    has_cal = bool(cal.get("camera_matrix")) and bool(cal.get("dist_coeffs"))
    print(f"[E] camera_calib.json calibrated={has_cal} rms={cal.get('rms_reprojection_error_px')}")

    def _cmd(args: list[str]) -> str:
        try:
            return subprocess.check_output(args, stderr=subprocess.DEVNULL, text=True, timeout=2.0).strip()
        except Exception as exc:
            return f"N/A ({exc})"

    temp = _cmd(["vcgencmd", "measure_temp"])
    throt = _cmd(["vcgencmd", "get_throttled"])
    load = Path("/proc/loadavg").read_text().strip() if Path("/proc/loadavg").is_file() else "N/A"
    procs = _cmd(["pgrep", "-af", "main.py"])
    print(f"[F] Pi health: {temp} | {throt} | load={load}")
    print(f"[F] Running main.py processes: {procs or 'NONE'}")
    health_ok = ("throttled=0x0" in throt)
    return has_cal, health_ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="Also run fresh live IMX477 burst capture (stop main.py first)")
    ap.add_argument("--expected", default="12", help="Expected payload for live/replay report check only")
    args = ap.parse_args()

    a_ok = _check_manifest()
    b1_ok = _check_standalone()
    b2_ok = _check_replay()
    c_ok = _check_integrations()
    d_ok = _check_live_camera(args.expected) if args.live else None
    cal_ok, health_ok = _check_calib_and_health()

    print("\n=== SUMMARY ===")
    print(f"A_MANIFEST={a_ok} B_STANDALONE={b1_ok} B_REPLAY={b2_ok} C_INTEGRATION={c_ok} D_LIVE={d_ok} E_CALIB={cal_ok} F_HEALTH={health_ok}")
    return 0 if (a_ok and b1_ok and b2_ok and c_ok and (d_ok is not False)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
