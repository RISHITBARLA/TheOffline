"""Pure geometry, recorded frames, synthetic controls and guarded recovery."""
from dataclasses import replace
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pytest

from core.camera_geometry import axis_range, depression_from_tilt, effective_depression, tilt_from_depression
from core.config_loader import ConfigError, load_settings
from mission.mission_states import MissionState, is_transition_allowed
from mission.qr_evidence import Burst, pixel_fingerprint
from mission.qr_payload_parser import load_qr_rule
from mission.qr_trial import guide, grid_scan_levels
from tools.camera_review import geometry, review, sources
from tools.sim_only.competition import fixture
from tools.sim_only.visual import Servo
from tools.sim_only.visual_scenarios import capture, fault_suite, synthetic_lens, trajectory
from vision.box_detection import CameraCalibration, estimate_ground_offset_m
from vision.camera import CapturedFrame
from vision.fast_camera import crop_main_y
from vision.qr_geometry import Lens, Pose, Stream, synchronized_pose
from vision.qr_readability import diagnose, measure
from vision.qr_scanner import QRDecodeResult, QRScanner, estimate_slant_range_m

CFG = load_settings()
RULE = load_qr_rule()
POSE = Pose(20., 0., 0., 4.5, (0., 0., 0.))
LENS = synthetic_lens(CFG)
FRAME = capture(CFG, LENS, POSE, (8., 0.), 0)[0]


@pytest.fixture
def work_dir():
    with TemporaryDirectory() as root:
        yield Path(root)


def test_mount_config_and_migration(work_dir):
    assert CFG.vision.camera_pitch_deg == 62
    assert CFG.vision.camera_depression_deg == 28
    assert CFG.camera.vfov_deg == 45
    assert (CFG.safety.min_altitude_m, CFG.mission.qr_scan_altitude_m) == (1.5, 2)
    data = json.loads(Path("config/settings.json").read_text())
    path = work_dir/"settings.json"
    data["vision"]["camera_pitch_deg"] = 45
    path.write_text(json.dumps(data))
    with pytest.raises(ConfigError):
        load_settings(path)
    del data["vision"]["camera_depression_deg"]
    for legacy in (-15., 0., 45., 62.):
        data["vision"]["camera_pitch_deg"] = legacy
        path.write_text(json.dumps(data))
        assert load_settings(path).vision.camera_pitch_deg == legacy
    for bad in (False, 0, -20, 100, math.nan):
        with pytest.raises(ValueError):
            tilt_from_depression(bad)


@pytest.mark.parametrize("dep", [28, 45, 80])
def test_level_axis_and_slant(dep):
    h = 2.07-.25
    tilt = tilt_from_depression(dep)
    assert depression_from_tilt(tilt) == dep
    distance = h/math.tan(math.radians(dep))
    assert axis_range(h, tilt) == pytest.approx(distance)
    assert estimate_ground_offset_m(320, 240, h, CFG.camera, camera_pitch_deg=tilt).forward_m == pytest.approx(distance)
    assert estimate_slant_range_m(h, tilt) == pytest.approx(math.hypot(distance, h))
    assert effective_depression(tilt, 0, (0, math.radians(3), 1)) == pytest.approx(dep-3)
    assert estimate_slant_range_m(h, 90) is None


def test_corrected_standoff_preserves_floor_and_legacy_schedule():
    assert grid_scan_levels(CFG, 4.05, box_range_m=3.8) == [2.]
    cmd = guide(CFG, 5.5, 2.5, 3.2, 0, 1)
    assert cmd.forward_mps == 0 and cmd.down_mps > 0
    assert guide(CFG, 1.41, 2, 3., 0, 1).phase == "stop"
    assert guide(CFG, 2.07, 2, 3.42, 0, 1).phase == "scan"


@pytest.mark.parametrize("size", [(640,480), (2028,1520), (4056,3040)])
def test_distorted_offset_roundtrip(size):
    base = Stream((640,480), (0,0,4056,3040))
    calibration = CameraCalibration(640,480, ((615,0,315), (0,605,238), (0,0,1)), (.09,-.03,.01,.004,0.))
    mode = Stream(size, (160,120,3600,2700), (0,30,size[0],size[1]-60))
    lens = Lens(calibration, base, mode, 62, 6, 3, (.2,.1,.04))
    pose = Pose(1., 4., -2., 4., (.08, -.05, 1.3))
    point = (size[0]*.61, size[1]*.53)
    hit = lens.intersect(point, pose, .25, 1.01)
    assert lens.pixel((hit["north_m"], hit["east_m"]), pose, .25) == pytest.approx(point, abs=.001)
    for px, ts, h in [((10, 5), 1., .25), (point, 1.2, .25), (point, 1., 4.1)]:
        with pytest.raises(ValueError):
            lens.intersect(px, pose, h, ts)


def test_pose_wrap_horizon_and_sensor_remapping():
    samples = [replace(POSE, time_s=t, attitude=(0.,0.,math.radians(y))) for t, y in [(1,179),(1.1,-179)]]
    assert synchronized_pose(samples, 1.05).attitude[2] == pytest.approx(math.pi)
    with pytest.raises(ValueError):
        synchronized_pose(samples, 1.5)
    with pytest.raises(ValueError):
        LENS.intersect((1014, 10), replace(POSE, attitude=(0., .35, 0.)), .25, 20.)
    assert crop_main_y(CapturedFrame(None, 1., 640, 480, "fast", main_y=np.zeros((1520,2028)),
        main_size=(2028,1520), metadata={"ScalerCrop": (1014,760,2028,1520)},
        main_metadata={"ScalerCrop": (0,0,4056,3040)}), (0,0,640,480), 0)[1] == (507,380,1014,760)


def test_error_comparison_requires_measured_height():
    row = dict(capture_s=20., pose_s=20., north_m=0., east_m=0., attitude_rad=[0.,0.,0.],
               calibration_crop=LENS.stream.crop, sensor_crop=LENS.stream.crop, offset_frd=(0.,0.,0.),
               target_ne=(8.,0.), captured_alt_m=1.41)
    assert geometry(row, FRAME.metrics, CFG, LENS.calibration, [])["status"] == "INVALID_GEOMETRY"
    result = geometry(row | dict(height_agl=4.5), FRAME.metrics, CFG, LENS.calibration, [])
    assert result["configured"]["position_error_m"] < .001
    assert result["legacy"]["range_error_m"] < -3.
    assert result["legacy"]["projection_error_px"] > 100


def test_fault_matrix_and_trajectory(work_dir):
    cases = list(fault_suite(CFG, fixture().boundary, POSE))
    assert len(cases) >= 28
    assert [c for c in cases if not c["passed"]] == []
    run = trajectory(CFG, work_dir, False)
    assert run["terminal"]["reason"] == "DECODE_FAILED"
    assert run["overshoot_samples"] == run["clearance_violations"] == 0
    history = json.loads((work_dir/"kinematic.json").read_text())
    assert any(s["forward"] > 0 and s["down"] > 0 for s in history)
    assert all(s["margin_m"] > 0 for s in history if s["forward"] > 0)


@pytest.mark.parametrize("changes,reason", [
    (dict(camera_ok=False), "CAMERA_FAILURE"), (dict(pilot_override=True), "PILOT_OVERRIDE"),
    (dict(telemetry_ok=False), "TELEMETRY_LOSS"), (dict(mode="RTL"), "RTL"),
    (dict(battery_ok=False), "BATTERY_RESERVE"), (dict(now=301.), "MISSION_TIMEOUT"),
    (dict(emergency=True), "EMERGENCY"), (dict(relative_alt=1.41), "ALTITUDE"),
    (dict(angle_error_deg=math.nan), "INVALID_GEOMETRY")])
def test_stop_latches_even_with_valid_read(changes, reason):
    servo = Servo(CFG, RULE, fixture().boundary, 1.)
    assert servo.step(FRAME).forward > 0
    o = capture(CFG, LENS, replace(POSE, time_s=20.1), (8.,0.), 1)[0]
    stop = servo.step(replace(o, reading=QRDecodeResult("00","test","gray",None), **changes))
    assert stop.reason == reason and stop.forward == stop.down == stop.yaw_rate == 0
    assert servo.step(o) == stop


@pytest.mark.parametrize("state", list(MissionState))
def test_transition_contract_every_existing_state(state):
    allowed = {
        "BOOT": "SELF_CHECK", "SELF_CHECK": "READY", "READY": "ARMED",
        "ARMED": "AWAIT_START READY", "AWAIT_START": "SEARCHING READY",
        "SEARCHING": "BOX_DETECTED RETURN_OR_LAND",
        "BOX_DETECTED": "TARGET_ALIGNMENT SEARCHING RETURN_OR_LAND",
        "TARGET_ALIGNMENT": "QR_SCANNING SEARCHING RETURN_OR_LAND",
        "QR_SCANNING": "RESULT_VALIDATION TARGET_ALIGNMENT SEARCHING RETURN_OR_LAND",
        "RESULT_VALIDATION": "MISSION_COMPLETE SEARCHING RETURN_OR_LAND",
        "MISSION_COMPLETE": "RETURN_OR_LAND", "RETURN_OR_LAND": "",
        "FAILSAFE": "RETURN_OR_LAND", "EMERGENCY": "",
    }
    expected = set(allowed[state.name].split()) | {state.name}
    if state != MissionState.EMERGENCY:
        expected.update({"EMERGENCY", "FAILSAFE"})
    assert {s.name for s in MissionState if is_transition_allowed(state, s)} == expected


def test_padded_crop_neighbour_cannot_vote():
    servo = Servo(CFG, RULE, fixture().boundary, 0.)
    outlying = [(x+150, y) for x, y in FRAME.metrics["qr"]]
    observation = replace(FRAME, metrics=FRAME.metrics | dict(qr=outlying),
                          reading=QRDecodeResult("07", "test", "gray", None), digest="neighbor")
    assert servo.step(observation).reason == "TARGET_LOST"
    assert servo.burst.outcome is None


def test_no_preview_or_duplicate_votes():
    result = QRDecodeResult("00", "test", "gray", None)
    sample = np.zeros((48,64), np.uint8)
    burst = Burst(RULE)
    assert burst.admit("a", 1., 1.1)
    assert not burst.vote(result, fingerprint=pixel_fingerprint(sample)).consensus_reached
    with pytest.raises(ValueError):
        burst.vote(result)
    assert burst.admit("b", 1.2, 1.3)
    assert not burst.vote(result, fingerprint=pixel_fingerprint(sample.copy())).consensus_reached
    assert burst.reason == "STALE_FRAME"
    servo = Servo(CFG, RULE, fixture().boundary, 0.)
    for index, (preview, digest, reason) in enumerate([
            (True,"a","PREVIEW_ONLY"), (False,"a","NO_CONSENSUS"), (False,"a","STALE_FRAME"),
            (False,"b","SUCCESS")]):
        obs = capture(CFG,LENS,replace(POSE,time_s=20.+index*.1),(8.,0.),index)[0]
        decision = servo.step(replace(obs, preview=preview, reading=result, digest=digest))
        assert decision.reason == reason and not decision.forward
    assert decision.code == "00"


def test_diagnostics_independent_of_scale():
    rng = np.random.default_rng(42)
    image = rng.integers(0,255,(240,320),dtype=np.uint8)
    image[65:175,100:210] = 255
    image[90:150,125:185] = 80
    qr = [(125,90),(184,90),(184,149),(125,149)]
    metrics = measure(image, qr=qr, box=(80,50,150,140), modules=21, motion_px_s=2000, exposure_us=1500)
    assert metrics["sharpness"] > metrics["qr_sharpness"] == 0
    assert metrics["motion_blur_px"] == 3
    assert metrics["quiet_zone_complete"]
    def reasons(**overrides):
        return diagnose(metrics | overrides, stable=True, age_s=.1)
    assert {"QR_TOO_SMALL","MOTION_BLUR","LOW_SHARPNESS"} <= set(reasons())
    assert "QR_CROP_CLIPPED" in reasons(crop_complete=False)
    assert "EXCESSIVE_PERSPECTIVE" in reasons(perspective_ratio=5.)
    assert "NO_QR_CANDIDATE" in reasons(qr=None)
    assert "QR_OUT_OF_FRAME" in reasons(margins_px=[-1,0,5,9])
    assert "EXPOSURE_CLIPPED" in reasons(white_fraction=1.)


def test_local_reference_review_and_video(work_dir):
    image = cv2.resize(cv2.QRCodeEncoder_create().encode("07"), (250,250), interpolation=cv2.INTER_NEAREST)
    image = cv2.copyMakeBorder(image,50,50,50,50,cv2.BORDER_CONSTANT,value=255)
    path = work_dir/"handheld.png"
    cv2.imwrite(str(path),image)
    info = dict(top=[[40,40],[310,40],[310,310],[40,310]], modules=21,
                manual_crop=[30,30,290,290], valid=True, expected="07")
    Path(str(path)+".json").write_text(json.dumps(info))
    row, frame = next(sources(path))
    r = review(row,frame,CFG,QRScanner(CFG.vision),RULE,None,[],[])
    assert r["eligible_reference"] and r["single_frame_code"] == "07"
    assert len(r["views"]) == 6 and r["views"][-1]["view"] == "manual"
    assert r["measurements"]["ppm"] == pytest.approx(10, abs=.15)
    assert "UNKNOWN_AGE" in r["reasons"] and r["geometry"]["status"] == "MISSING_CALIBRATION"
    video = work_dir/"clip.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 5., (350,350))
    if not writer.isOpened():
        pytest.skip("No local MJPEG encoder")
    writer.write(cv2.cvtColor(image,cv2.COLOR_GRAY2BGR))
    writer.release()
    assert len(list(sources(video))) == 1
