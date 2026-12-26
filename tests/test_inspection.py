"""Recording transport, deterministic positions, real burst voter and atomic file writes."""
from dataclasses import replace
import json
import math
import tempfile
from unittest.mock import MagicMock

import pytest

from core.config_loader import ConfigError, load_settings
from flight.failsafe import FailsafeWatchdog
from flight.movement_controller import MovementController
from mission import inspection as geo
from mission.mission_states import MissionState as S, VisionDetectionEvent
from mission.qr_payload_parser import load_qr_rule
from navigation.geo import LocalPointNE as NE, distance_ne_m
from tests import test_autonomous_flow_e2e as fixture
from tests.test_pixhawk_and_telemetry import FakeMavMsg
from vision.box_detection import ConfirmedBoxResult
from vision.camera import CapturedFrame
from vision.qr_scanner import QRDecodeResult

RAW_SETTINGS = load_settings()
SETTINGS = replace(
    RAW_SETTINGS,
    vision=replace(RAW_SETTINGS.vision, camera_pitch_deg=90.0),
    inspection=replace(RAW_SETTINGS.inspection, orbit_count=2),
)
CFG = SETTINGS.inspection
ZERO = NE(0, 0)


def test_calibrated_28_degree_downward_camera_orientation():
    assert RAW_SETTINGS.vision.camera_pitch_deg == pytest.approx(62.0)
    assert 90.0 - RAW_SETTINGS.vision.camera_pitch_deg == pytest.approx(28.0)
    fence = MagicMock()
    fence.signed_margin_distance_m.return_value = 15.0
    fence.is_segment_safe.return_value = True
    goal = geo.approach(RAW_SETTINGS, fence, NE(-8, 0), ZERO)
    views = geo.viewpoints(RAW_SETTINGS, fence, ZERO, goal)
    assert len(views) >= 50
    assert views[0].pixels > 115.0


def test_approach_radius_yaw_and_clearance():
    fence = MagicMock()
    fence.signed_margin_distance_m.return_value = 10
    here = NE(3, 4)
    assert distance_ne_m(ZERO, here) == 5
    assert geo.approach(SETTINGS, fence, here, ZERO).north_m == pytest.approx(.6 * CFG.standoff_m)
    assert geo.circle(ZERO, 4, math.pi/2).east_m == 4
    assert geo.bearing(NE(0,-4), ZERO) == pytest.approx(math.pi/2)
    assert not geo.safe_leg(fence, NE(5,0), NE(-5,0), ZERO, 2)
    with pytest.raises(ValueError):
        geo.approach(SETTINGS, fence, NE(.2,0), ZERO)
    fence.signed_margin_distance_m.return_value = CFG.orbit_radius_m
    with pytest.raises(ValueError):
        geo.approach(SETTINGS, fence, here, ZERO)


def test_signed_orbit_progress_stationary_backtrack_and_discontinuities():
    def pos(degrees):
        return geo.circle(ZERO, CFG.orbit_radius_m, math.radians(degrees))
    track = geo.Orbit(ZERO, pos(175), 0, 0)
    for t in range(1, 10):
        track.update(pos(175), t, SETTINGS)
    assert track.radians == 0
    track.update(pos(-175), 10, SETTINGS)
    assert math.degrees(track.radians) == pytest.approx(10)
    track.update(pos(175), 11, SETTINGS)
    for i in range(1, 73):
        track.update(pos(175 + 10*i), 11+i, SETTINGS)
        assert track.complete(1, CFG) == (i >= 36)
        assert track.complete(2, CFG) == (i == 72)
    with pytest.raises(ValueError, match="radial"):
        track.update(ZERO, 84, SETTINGS)
    with pytest.raises(ValueError, match="Discontinuous"):
        track.update(pos(0), 84, SETTINGS)


def test_robust_center_rejects_unrelated_points():
    center, rms, n = geo.refine(ZERO, [ZERO, NE(.2,0), NE(.1,0), NE(50,0), NE(math.nan,0)], CFG)
    assert n == 3 and center.north_m == pytest.approx(.1)
    assert 0 < rms < .1
    with pytest.raises(ValueError):
        geo.refine(ZERO, [ZERO, NE(1,0)], CFG)
    with pytest.raises(ValueError):
        geo.refine(ZERO, [NE(.6,0), NE(-.6,0), ZERO], CFG)


def test_top_face_projection_attitude_and_frame_limits():
    p = NE(-4,0)
    view = geo.project(SETTINGS, ZERO, p, 1.65)
    assert SETTINGS.vision.camera_pitch_deg == 90
    assert view.yaw == 0
    assert view.depression_deg == pytest.approx(math.degrees(math.atan2(1.4,4)))
    assert view.slant_m == pytest.approx(math.hypot(4,1.4))
    assert 40 < view.pixels < 50
    assert view.roi[0] + view.roi[2]/2 == pytest.approx(320, abs=1)
    assert view.roi[1] > 400
    assert geo.project(SETTINGS, ZERO, NE(-2,0), 1.65) is None
    assert geo.project(SETTINGS, ZERO, NE(-9,0), 1.65) is None
    for roll, pitch, yaw in ((0,.3,0), (0,0,math.pi)):
        assert geo.project(SETTINGS, ZERO, p, 1.65,
                           MagicMock(roll_rad=roll, pitch_rad=pitch, yaw_rad=yaw)) is None
    rolled = geo.project(SETTINGS, ZERO, p, 1.65, MagicMock(roll_rad=.15, pitch_rad=0, yaw_rad=0))
    assert rolled.roi[0] != view.roi[0]
    assert geo.project(replace(SETTINGS, inspection=replace(CFG, min_projected_px=100)), ZERO, p, 1.65) is None
    side = replace(SETTINGS, inspection=replace(CFG, qr_surface="vertical"),
                   vision=replace(SETTINGS.vision, box_height_m=.45))
    assert geo.project(side, ZERO, NE(5,0), 1.65).pixels > view.pixels
    assert geo.project(side, ZERO, NE(-5,0), 1.65) is None


@pytest.mark.parametrize("field,value", [("orbit_count", 1), ("orbit_radius_m", 1),
                                        ("orbit_speed_mps", 4), ("edge_margin_ratio", .5),
                                        ("orbit_tolerance_deg", 90), ("orbit_altitude_m", float("nan"))])
def test_bad_configuration(field, value):
    with pytest.raises(ConfigError):
        replace(CFG, **{field:value}).validate(SETTINGS.safety, SETTINGS.vision, SETTINGS.camera,
                                              SETTINGS.control, SETTINGS.mission)


@pytest.fixture
def rig(monkeypatch):
    tmp = tempfile.TemporaryDirectory()
    tmp_path = tmp.name
    f = fixture.AutonomousFlowE2ETest()
    f.setUp()
    f.settings = SETTINGS
    f.movement = MovementController(f.conn, f.store, SETTINGS.safety, SETTINGS.control, SETTINGS.mavlink, f.boundary)
    f.now = 1000.
    monkeypatch.setattr("time.monotonic", lambda: f.now)
    f.codes = ["42", None, "42", None, None]
    f.frames = 0

    def capture():
        f.now += .03
        f.frames += 1
        return CapturedFrame(str(f.frames), f.now, 4056, 3040, "still", {"SensorTimestamp": f.frames})

    def decode(*args, **kwargs):
        val = f.codes.pop(0)
        return QRDecodeResult(val, "fixture", "gray", None) if val else None

    m, button = f._make_mgr(tmp_path, decode, status_indicator=MagicMock())
    m._failsafe_check = FailsafeWatchdog(SETTINGS.safety, SETTINGS.mavlink)
    m._camera.capture_full_res_still.side_effect = capture
    m._result_logger._encoder = lambda image, quality: image.encode()
    m._qr_rule = load_qr_rule()
    f.m = m

    def tick(here=ZERO, alt=5.5, yaw=0., observe=False, home=True, mode="GUIDED", dt=.2):
        f.now += dt
        f._push_telem(mode=mode, armed=True, north_m=here.north_m, east_m=here.east_m, alt_m=alt)
        f.store._attitude = replace(f.store._attitude, yaw_rad=yaw)
        if home:
            f.store.handle_message(FakeMavMsg("HOME_POSITION", latitude=172830574, longitude=785529811, altitude=500000))
        if observe:
            m._vision_queue.put_nowait(VisionDetectionEvent(
                f.now, ConfirmedBoxResult(True, 3, 5, True, None), None, 640, 480, box_ne=(7.,0.)))
        return m.step()

    f.tick = tick
    for _ in range(5):
        tick()
    for key, val in dict(RTL_ALT=500, RTL_ALT_TYPE=0, RTL_CLIMB_MIN=0, RTL_ALT_FINAL=0, RTL_SPEED=200,
                         WPNAV_SPEED_UP=125, WPNAV_SPEED_DN=125, RALLY_TOTAL=0).items():
        f.store.handle_message(FakeMavMsg("PARAM_VALUE", param_id=key, param_value=val))
    button.trigger_simulated_hold()
    assert tick() == S.SEARCHING
    yield f
    f.tearDown()
    tmp.cleanup()


def to_scan(f):
    tick, m = f.tick, f.m
    assert tick(observe=True) == S.BOX_DETECTED
    assert tick(dt=.6) == S.TARGET_LOCK
    assert tick() == S.TARGET_APPROACH
    assert tick(NE(1,0), CFG.orbit_altitude_m) == S.TARGET_APPROACH
    assert tick(NE(1.5,0), CFG.orbit_altitude_m) == S.ORBIT_1
    for i in range(1, 145):
        p = geo.circle(NE(7,0), CFG.orbit_radius_m, math.pi + math.radians(5*i))
        state = tick(p, CFG.orbit_altitude_m, geo.bearing(p, NE(7,0)), True, dt=.4)
        assert state == (S.ORBIT_1 if i < 72 else S.ORBIT_2 if i < 144 else S.CENTER_REFINEMENT)
    assert tick(p, CFG.orbit_altitude_m) == S.QR_VIEWPOINT_CALCULATION
    assert tick(p, CFG.orbit_altitude_m) == S.QR_SCANNING
    assert m._scatter == 0 and m._inliers >= 46


def burst(f):
    m = f.m
    v = m._view
    args = v.position, v.altitude, v.yaw
    f.tick(*args)
    f.tick(*args, dt=.6)
    m._qr_thread.join(1.)
    return f.tick(*args)


def save(f):
    assert burst(f) == S.RESULT_VALIDATION
    assert f.tick() == S.RESULT_VALIDATION
    m = f.m
    m._status_indicator.notify_qr_decoded.assert_not_called()
    assert not f.master.all_commands_long
    saved = m.wait_for_evidence()
    assert saved.image_path.read_bytes() == str(f.frames-2).encode()
    data = json.loads(saved.json_path.read_text())
    assert data["vision"]["votes"] == 2
    assert data["inspection"]["refined_box_ne"]["north_m"] == 7
    assert len(data["inspection"]["captures"]) == 5
    assert f.tick() == S.MISSION_COMPLETE
    m._status_indicator.notify_qr_decoded.assert_called_once()
    assert not f.master.all_commands_long


def test_two_orbits_to_confirmed_rtl_and_pilot_takeover(rig):
    f, m = rig, rig.m
    to_scan(f)
    save(f)
    assert f.tick() == S.RTL
    assert f.master.all_commands_long == [(176, 1.)]
    assert f.master.mav.commands[-1][-1] == 6
    count = len(f.master.velocity_targets)
    assert f.tick() == S.RTL
    f.store.handle_message(FakeMavMsg("HEARTBEAT", type=2, autopilot=3, base_mode=128, custom_mode=6, system_status=4))
    assert m.step() == S.RTL and m._rtl_confirmed and not f.movement.emergency_latched
    assert not f.movement.hold_position().sent
    assert f.tick(mode="LOITER") == S.EMERGENCY
    assert f.tick() == S.EMERGENCY and f.movement.emergency_latched
    assert len(f.master.velocity_targets) == count


@pytest.mark.parametrize("bad", ["99", "BAD", None])
def test_late_conflict_decoy_and_no_read_retry(rig, bad):
    f = rig
    to_scan(f)
    v = f.m._view
    f.codes = (["42","42",None,None,bad] if bad else [None]*5) + f.codes
    assert burst(f) == S.QR_SCANNING
    assert f.m._view != v and f.m._mission_bursts == 1
    assert not f.master.all_commands_long and f.m.saved_result is None
    save(f)


def test_home_stale_and_foreign_component_rejected(rig):
    f = rig
    to_scan(f)
    save(f)
    f.now += 4
    f.store.handle_message(FakeMavMsg("HOME_POSITION", src_comp=42, latitude=1, longitude=1, altitude=0))
    assert f.tick(home=False) == S.FAILSAFE
    assert not f.master.all_commands_long


def test_rtl_timeout_no_setpoints(rig):
    f = rig
    to_scan(f)
    save(f)
    assert f.tick() == S.RTL
    count = len(f.master.velocity_targets)
    assert f.tick(dt=6) == S.EMERGENCY
    assert len(f.master.velocity_targets) == count


def test_failed_disk_write_no_success(rig):
    f = rig
    to_scan(f)
    assert burst(f) == S.RESULT_VALIDATION
    f.m._result_logger.save_result = MagicMock(side_effect=OSError("disk full"))
    f.tick()
    f.m.wait_for_evidence()
    assert f.tick() == S.FAILSAFE
    f.m._status_indicator.notify_qr_decoded.assert_not_called()
    assert not f.master.all_commands_long


def test_unexpected_rtl_before_validation_is_emergency(rig):
    rig.store.handle_message(FakeMavMsg("HEARTBEAT", type=2, autopilot=3, base_mode=128, custom_mode=6, system_status=4))
    assert rig.m.step() == S.EMERGENCY
    assert rig.movement.emergency_latched


@pytest.mark.parametrize("param,val", [("RTL_ALT",1500), ("RALLY_TOTAL",1), ("RTL_ALT_FINAL",100),
                                      ("WPNAV_SPEED_UP",200), ("RTL_SPEED",500)])
def test_unsafe_rtl_parameters(rig, param, val):
    rig.store.handle_message(FakeMavMsg("PARAM_VALUE", param_id=param, param_value=val))
    assert rig.store.get_snapshot().rtl_blocker(SETTINGS.safety)


def test_preview_duplicate_missing_and_future_frames_cannot_prove_success(rig):
    f = rig
    to_scan(f)
    f.m._live_preview_qr = QRDecodeResult("42", "preview", "gray", None)
    f.codes = ["42"] * 5
    frames = iter([(1,0.), (1,0.), (None,0.), (2,1.), (3,-1.)])

    def bad_capture():
        ident, delta = next(frames)
        f.now += .02
        return CapturedFrame("bad", f.now+delta, 4056, 3040, "still", {"SensorTimestamp":ident})

    f.m._camera.capture_full_res_still.side_effect = bad_capture
    assert burst(f) == S.QR_SCANNING
    assert len(f.codes) == 4 and f.m.saved_result is None


def test_main_stream_real_decoder(rig):
    from vision.fast_camera import FastCamera
    from vision.qr_scanner import QRScanner, cv2, np
    if not hasattr(cv2, "QRCodeEncoder_create"):
        pytest.skip("OpenCV encoder unavailable")
    f = rig
    to_scan(f)
    m = f.m
    camera = m._camera = MagicMock(spec=FastCamera)
    camera.get_recent_frames.return_value = []
    m._qr_scanner = QRScanner(SETTINGS.vision)
    # Synthetic main Y plane, with the code at the predicted ROI, away from image center.
    x, y, w, h = m._view.roi
    cx, cy = round((x+w/2)*2028/640), round((y+h/2)*1520/480)
    symbol = cv2.QRCodeEncoder_create().encode("42")[2:-2,2:-2]
    image = np.full((1520,2028),255,dtype=np.uint8)
    image[cy-21:cy+21,cx-63:cx+63] = cv2.resize(symbol,(126,42),interpolation=cv2.INTER_NEAREST)

    def capture(**_):
        f.now += .03
        f.frames += 1
        return CapturedFrame(None, f.now,640,480,"fast",main_y=image,main_size=(2028,1520),
                             main_y_timestamp_mono=f.now,main_metadata={"SensorTimestamp": f.frames})

    camera.get_latest_frame.side_effect = capture
    assert burst(f) == S.RESULT_VALIDATION
    assert m._pending_qr_event.votes == 5
    camera.capture_full_res_still.assert_not_called()
    assert m._qr_vision["candidate"]
    m._result_logger._encoder = lambda frame, quality: cv2.imencode(".jpg", frame)[1].tobytes()
    assert f.tick() == S.RESULT_VALIDATION
    saved = m.wait_for_evidence()
    assert saved.image_path.stat().st_size > 0 and saved.raw_payload == "42"
    assert f.tick() == S.MISSION_COMPLETE
    assert f.tick() == S.RTL

def test_manual_ready_oblique_preview(rig):
    from vision.qr_scanner import QRScanner, cv2, np
    if not hasattr(cv2, "QRCodeEncoder_create"):
        pytest.skip("OpenCV encoder unavailable")
    f, m = rig, rig.m
    m._state = S.READY
    m._qr_scanner = QRScanner(SETTINGS.vision)
    image = np.full((990,1332),255,np.uint8)
    symbol = cv2.QRCodeEncoder_create().encode("42")[2:-2,2:-2]
    image[474:516,603:729] = cv2.resize(symbol,(126,42),interpolation=cv2.INTER_NEAREST)
    m._last_box_state = MagicMock()
    m._last_box_state.candidate.a3_sheet_bbox = (268,196,104,88)
    m._qr_preview_pending_frame = CapturedFrame(cv2.resize(image,(640,480)),f.now,640,480,"fast",
        main_y=image, main_size=(1332,990), main_y_timestamp_mono=f.now)
    m._qr_preview_event.set()
    original = m._stop_event
    try:
        m._stop_event = MagicMock()
        m._stop_event.is_set.side_effect = [False,False,True]
        m._qr_preview_worker_loop()
    finally:
        m._stop_event = original
    assert "ms" in m._preview_diagnostics
    assert m._live_preview_qr_code == "42"
    assert m.saved_result is None
