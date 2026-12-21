"""Synthetic regression checks with no flight or camera interfaces."""
import csv
import json
from pathlib import Path
import tempfile
import threading

import cv2
import numpy as np
import pytest

from core.config_loader import load_settings
from mission.qr_evidence import Burst, TraceWriter
from mission.qr_payload_parser import load_qr_rule
from navigation.geo import GeoOrigin, LocalPointNE
from tools.qr_replay import burst_summary, evaluate, replay_payloads, recorded
from tools.qr_training.field_dataset import build, labels, split_sessions
from tools.sim_only.competition import fixture, simulate
from vision.box_detection import CameraCalibration
from vision.qr_geometry import Stream, short_edge, top_projection
from vision.qr_scanner import QRDecodeResult, QRScanner, estimate_slant_range_m, trace_decode


SETTINGS = load_settings("config/settings.json")
RULE = load_qr_rule()


def test_timestamp_alignment_and_real_sheet_preference(monkeypatch):
    from vision import camera
    from vision.box_detection import BoxCandidate

    monkeypatch.setattr(camera.time, "CLOCK_BOOTTIME", 7, raising=False)
    monkeypatch.setattr(camera.time, "monotonic", lambda: 42)
    monkeypatch.setattr(camera.time, "clock_gettime_ns", lambda _: 52_000_000_000, raising=False)
    assert camera.capture_time_mono({"SensorTimestamp": 51_900_000_000}) == pytest.approx(41.9)
    assert camera.capture_time_mono({}) == 42
    box = BoxCandidate((10, 10, 80, 80), (50, 50), .95, "fixture", (25, 10, 50, 40))
    assert box.top_center_px == (50, 30)


def test_replay_votes_and_freshness():
    data = Path("tests/fixtures/qr_votes.jsonl").read_text().splitlines()
    votes = list(replay_payloads(map(json.loads, data), RULE))
    assert [v["reason"] for v in votes[:4]] == ["PREVIEW_ONLY", "NO_CONSENSUS", "STALE_FRAME", "SUCCESS"]
    assert [r["code"] for r in burst_summary(votes)] == ["00", "07", None, None, None]
    assert votes[8]["reason"] == "INVALID_PAYLOAD"
    assert votes[-1]["reason"] == "STALE_FRAME"
    burst = Burst(RULE)
    result = QRDecodeResult("07", "x", "gray", None)
    assert burst.admit(1, 1, 1)
    assert not burst.vote(result).consensus_reached
    assert not burst.admit(2, 1, 1.1)
    assert not burst.admit(2, 1.3, 1.2)
    assert burst.admit(3, 4, 4.05)
    assert not burst.vote(result).consensus_reached


def test_decoder_conflict_and_budget_stop_before_fallback():
    scanner = QRScanner(SETTINGS.vision, zxing_decoder=lambda _: [("07", None, []), ("08", None, [])])
    img = np.zeros((80, 100), np.uint8)
    with trace_decode() as trace:
        assert scanner.scan_roi(img, (0, 0, 100, 80)) is None
    assert trace.conflict and len(trace.attempts) == 1
    with trace_decode(0) as trace:
        assert scanner.scan_frame(img) is None
    assert trace.expired and not trace.attempts


def test_mapping_crop_stride_letterbox_and_slant():
    src = Stream((640, 480), (0, 0, 4056, 3040), stride=672)
    for w, h in [(2028, 1520), (4056, 3040)]:
        dst = Stream((w, h), src.crop)
        assert src.map_point(dst, 320, 240) == (w/2, h/2)
        assert src.map_box(dst, (0, 0, 640, 480)) == (0, 0, w, h)
        assert src.map_box(dst, (-8, 0, 328, 240)) == (0, 0, w//2, h//2)
        assert src.map_box(dst, (650, 0, 8, 8)) is None
    letter = Stream((640, 640), src.crop, (0, 80, 640, 480))
    assert letter.map_box(src, (0, 80, 640, 480)) == (0, 0, 640, 480)
    assert Stream((640, 480), (1014, 760, 2028, 1520)).map_point(src, 0, 0) == (160, 120)
    assert estimate_slant_range_m(2.07-.25, 45, 1.60) == pytest.approx(2.42, abs=.01)
    assert short_edge([(0, 0), (100, 0), (90, 50), (0, 50)]) == 50


def test_calibrated_top_pose_and_offset():
    src = Stream((640, 480), (0, 0, 4056, 3040))
    calib = CameraCalibration(640, 480, ((600, 0, 320), (0, 600, 240), (0, 0, 1)), (.01, 0, 0, 0, 0))
    options = dict(height_agl=2.07, box_height=.25, tilt_deg=45, yaw_offset_deg=0,
                   attitude=(0, 0, np.pi/2), offset_frd=(.2, .1, 0), capture_s=1, pose_s=1)

    def project(mode, **changes):
        return top_projection((320, 240), src, calib, mode, SETTINGS.camera, **(options | changes))

    assert project(src)["east_m"] == pytest.approx(2.02)
    assert project(src)["north_m"] == pytest.approx(-.1)
    with pytest.raises(ValueError):
        project(src, pose_s=1.5)
    with pytest.raises(ValueError):
        project(Stream((640, 480), (1, 0, 4055, 3040)))


def test_replay_rejection_reasons_and_shifted_box():
    scanner = QRScanner(SETTINGS.vision)

    def run(image, **options):
        meta = dict(source="recorded", frame_id="frame", age_s=.03) | options
        return evaluate(scanner, RULE, meta, image, 500, 40)[0]

    img = np.full((300, 300), 255, np.uint8)
    assert run(None)[0]["reason"] == "NO_FRAME"
    assert run(img, age_s=1)[0]["reason"] == "STALE_FRAME"
    assert run(img)[1]["reason"] == "NO_BOX"
    assert run(img, box=(400, 400, 12, 12))[1]["reason"] == "ROI_CLIPPED"
    assert run(img)[0]["reason"] == "LOW_SHARPNESS"
    if hasattr(cv2, "QRCodeEncoder_create"):
        img[75:225, 75:225] = cv2.resize(cv2.QRCodeEncoder_create().encode("07"), (150, 150),
                                         interpolation=cv2.INTER_NEAREST)
        results = run(img, box=(5, 5, 45, 45))
        assert results[0]["code"] == "07"
        assert results[1]["diagnosis"] == "inspect_crop_mapping"
        assert results[3]["reason"] == "NO_QR_CORNERS"


@pytest.fixture
def scratch():
    with tempfile.TemporaryDirectory() as folder:
        yield Path(folder)


def test_writer_saturation_and_lossless_recording(scratch):
    tmp_path = scratch
    frame = np.arange(64*64, dtype=np.uint8).reshape(64, 64)
    path = tmp_path / "session"
    writer = TraceWriter(path, capacity=1, reserve_bytes=0)
    entered, release = threading.Event(), threading.Event()
    write = writer._write

    def slow(*a):
        entered.set()
        release.wait(timeout=3)
        write(*a)

    writer._write = slow
    writer.submit(dict(frame_id=1), original=frame)
    assert entered.wait(timeout=2)
    writer.submit(dict(frame_id=2), original=frame)
    writer.submit(dict(frame_id=3), original=frame)
    release.set()
    writer.close()
    assert writer.stats()["queue_full"] == 1
    assert np.array_equal(next(recorded(path))[1], frame)
    writer = TraceWriter(tmp_path / "small", max_bytes=1)
    writer.submit(dict(frame_id=4), original=frame)
    writer.close()
    assert writer.stats()["disk_limit"] == 1


def test_session_splits_and_labels(scratch):
    tmp_path = scratch
    for invalid in ["0 0 0 .5 .5", "0 nan 0 .5 .5", "1 .5 .5 .2 .2"]:
        with pytest.raises(ValueError):
            labels(invalid)
    rows = [dict(frame_id=str(i), session_id=str(i), capture_time_ns=i, stream="main", width=16,
                 height=16, qr_visible=1, qr_label_path="label.txt", image_path=f"{i}.png") for i in range(10)]
    assert split_sessions(rows) == split_sessions(rows[::-1])
    with pytest.raises(ValueError):
        split_sessions([dict(r, split="train") for r in rows]+[dict(rows[0], split="val")])
    for i in range(10):
        cv2.imwrite(str(tmp_path/f"{i}.png"), np.full((16, 16), i, np.uint8))
    index = tmp_path/"field.csv"
    with index.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (tmp_path/"label.txt").write_text("0 .5 .5 .5 .5")
    assert sum(build(index, tmp_path/"set", "qr").values()) == 10
    (tmp_path/"8.png").write_bytes((tmp_path/"0.png").read_bytes())
    with pytest.raises(ValueError, match="Duplicate"):
        build(index, tmp_path/"duplicate", "qr")


def test_competition_signal_recovery_and_shared_deadline():
    r = fixture()
    checks = dict(marshal=True, disarmed=True, origin=r.boundary.origin, autonomous=True)
    assert not r.signal(119, **checks)
    for k, v in dict(marshal=False, disarmed=False, origin=GeoOrigin(0, 0), autonomous=False).items():
        assert not r.signal(120, **(checks | {k: v}))
    r.start = LocalPointNE(13.4, 0)
    assert not r.signal(120, **checks)
    r.start = LocalPointNE(0, 0)
    assert r.signal(120, **checks)
    assert not r.signal(130, **checks)
    r.handoff(140, "00")
    r.touchdown(180, LocalPointNE(4, 0))
    assert r.touchdown_s is None
    r.touchdown(185, r.start)
    assert not r.completed
    r.operative_return(420)
    assert not r.completed
    assert r.remaining(425) == 0
    r = fixture()
    assert r.signal(120, **checks)
    r.handoff(140, "07")
    r.operative_return(200)
    r.touchdown(201, r.start)
    assert r.completed


def test_prediction_no_fly_and_latched_override():
    r = fixture()
    assert r.signal(120, marshal=True, disarmed=True, origin=r.boundary.origin, autonomous=True)
    r.exclusions = ((3, 0, .1),)

    def action(t=150, n=6, **kw):
        return r.action(t, r.start, LocalPointNE(n, 0), **(dict(capture_s=t, pose_s=t) | kw))

    assert action() == "HOLD"
    assert action(n=.1, same_target=False) == "HOLD"
    assert action(n=.1, capture_s=148) == "HOLD"
    assert action(n=.1, pose_s=148) == "HOLD"
    assert action(n=.1) == "APPROACH"
    assert action(n=.1, energy_ok=False) == "RETURN"
    assert action(n=.1) == "RETURN"
    assert action(t=360) == "RETURN"
    assert action(override=True) == action(n=.1) == "ABORT"
    rows = list(simulate())
    assert rows[-1]["action"] == "RETURN"
    assert all(row["inner_m"] > 0 for row in rows)
    assert all(row["request_down"] == row["request_forward"] == 0 for row in rows[20:25])
