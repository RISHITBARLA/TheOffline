
"""Offline simulation validation for Strategy C (Direct Inspection) and state/UI synchronization."""

from __future__ import annotations

from dataclasses import replace
import json
import tempfile
from unittest.mock import MagicMock

import pytest

from core.config_loader import ConfigError, load_settings
from flight.failsafe import FailsafeWatchdog
from flight.movement_controller import MovementController
from mission import inspection as geo
from mission.mission_states import MissionState as S, RemoteCommandEvent, VisionDetectionEvent
from mission.qr_payload_parser import load_qr_rule
from navigation.boundary_manager import BoundaryDefinition, BoundaryManager
from navigation.geo import LocalPointNE as NE, local_ne_to_gps
from tests import test_autonomous_flow_e2e as fixture
from tests.test_pixhawk_and_telemetry import FakeMavMsg
from vision.box_detection import ConfirmedBoxResult
from vision.camera import CapturedFrame
from vision.qr_scanner import QRDecodeResult


def _build_direct_rig(
    monkeypatch,
    fence_half_m: float = 12.0,
    box_ne: NE = NE(5.56, 0.0),
    qr_codes: list[str | None] | None = None,
):
    """Create an isolated offline MissionManager rig using Strategy C (orbit_count=0)."""
    settings = load_settings("config/settings.json")
    assert settings.inspection.orbit_count == 0
    assert settings.navigation.boundary_margin_m == pytest.approx(2.0)

    tmp = tempfile.TemporaryDirectory()
    f = fixture.AutonomousFlowE2ETest()
    f.setUp()
    f.settings = settings

    # Square geofence [-fence_half_m, +fence_half_m] around origin.
    # With boundary_margin_m = 2.0, inner fence is [-(fence_half_m - 2.0), +(fence_half_m - 2.0)].
    # For fence_half_m = 12.0, inner half-width is 10.0 m; a box at N=5.56 m has inner clearance = 4.44 m!
    origin = f.boundary.origin
    corners_ne = [
        NE(-fence_half_m, -fence_half_m),
        NE(-fence_half_m, fence_half_m),
        NE(fence_half_m, fence_half_m),
        NE(fence_half_m, -fence_half_m),
    ]
    poly_gps = [local_ne_to_gps(p.north_m, p.east_m, origin) for p in corners_ne]
    f.boundary = BoundaryManager(
        definition=BoundaryDefinition(shape="polygon", polygon_vertices_gps=tuple(poly_gps)),
        margin_m=settings.navigation.boundary_margin_m,
        origin=origin,
    )
    f.movement = MovementController(
        f.conn,
        f.store,
        settings.safety,
        settings.control,
        settings.mavlink,
        f.boundary,
    )
    f.now = 1000.0
    monkeypatch.setattr("time.monotonic", lambda: f.now)
    f.codes = list(qr_codes) if qr_codes is not None else ["12", None, "12", None, None]
    f.frames = 0

    def capture():
        f.now += 0.03
        f.frames += 1
        return CapturedFrame(str(f.frames), f.now, 4056, 3040, "still", {"SensorTimestamp": f.frames})

    def decode(*_args, **_kwargs):
        val = f.codes.pop(0) if f.codes else None
        return QRDecodeResult(val, "wechat_qrcode", "rectified_3f", None) if val else None

    m, button = f._make_mgr(tmp.name, decode, status_indicator=MagicMock())
    m._failsafe_check = FailsafeWatchdog(settings.safety, settings.mavlink)
    m._camera.capture_full_res_still.side_effect = capture
    m._result_logger._encoder = lambda image, quality: image.encode()
    m._qr_rule = load_qr_rule()
    f.m = m

    def tick(
        here: NE = NE(0.0, 0.0),
        alt: float = 5.5,
        yaw: float = 0.0,
        observe: bool = False,
        home: bool = True,
        mode: str = "GUIDED",
        dt: float = 0.2,
        voltage_v: float = 11.4,
    ):
        f.now += dt
        f._push_telem(
            mode=mode,
            armed=True,
            north_m=here.north_m,
            east_m=here.east_m,
            alt_m=alt,
        )
        if voltage_v != 11.4:
            f.store.handle_message(
                FakeMavMsg(
                    "SYS_STATUS",
                    voltage_battery=int(round(voltage_v * 1000)),
                    current_battery=500,
                    battery_remaining=20,
                    load=100,
                    drop_rate_comm=0,
                    errors_comm=0,
                )
            )
        f.store._attitude = replace(f.store._attitude, yaw_rad=yaw)
        if home:
            f.store.handle_message(
                FakeMavMsg(
                    "HOME_POSITION",
                    latitude=int(round(origin.lat_deg * 1e7)),
                    longitude=int(round(origin.lon_deg * 1e7)),
                    altitude=500000,
                )
            )
        if observe:
            m._vision_queue.put_nowait(
                VisionDetectionEvent(
                    f.now,
                    ConfirmedBoxResult(True, 5, 5, True, None),
                    None,
                    640,
                    480,
                    box_ne=(box_ne.north_m, box_ne.east_m),
                )
            )
        return m.step()

    f.tick = tick
    for _ in range(5):
        tick()
    for key, val in dict(
        RTL_ALT=500,
        RTL_ALT_TYPE=0,
        RTL_CLIMB_MIN=0,
        RTL_ALT_FINAL=0,
        RTL_SPEED=200,
        WPNAV_SPEED_UP=125,
        WPNAV_SPEED_DN=125,
        RALLY_TOTAL=0,
    ).items():
        f.store.handle_message(FakeMavMsg("PARAM_VALUE", param_id=key, param_value=val))
    button.trigger_simulated_hold()
    assert tick() == S.SEARCHING
    return f, tmp


def test_strategy_c_config_allows_0_and_2_rejects_1():
    s = load_settings("config/settings.json")
    assert s.inspection.orbit_count == 0
    s2 = replace(s, inspection=replace(s.inspection, orbit_count=2))
    s2.inspection.validate(s2.safety, s2.vision, s2.camera, s2.control, s2.mission)
    s1 = replace(s, inspection=replace(s.inspection, orbit_count=1))
    with pytest.raises(ConfigError):
        s1.inspection.validate(s1.safety, s1.vision, s1.camera, s1.control, s1.mission)


def test_strategy_c_obj001_444m_clearance_succeeds_without_orbits(monkeypatch):
    """Reproduce real outdoor scenario: inner_clearance=4.44 m (< 6.25 m orbit) succeeds via direct inspection."""
    f, tmp = _build_direct_rig(monkeypatch, fence_half_m=12.0, box_ne=NE(5.56, 0.0))
    try:
        m = f.m
        inner_clr = f.boundary.signed_margin_distance_m(5.56, 0.0)
        assert inner_clr == pytest.approx(4.44, abs=0.05)

        # 1. Confirm box during SEARCHING -> BOX_DETECTED
        assert f.tick(observe=True) == S.BOX_DETECTED
        assert m.get_gcs_snapshot()["inspection_mode"] == "direct_inspection"
        assert m.get_gcs_snapshot()["inspection_rejected"] is None

        # 2. Settle -> TARGET_LOCK -> directly to QR_VIEWPOINT_CALCULATION (NO ORBIT_1 / ORBIT_2!)
        assert f.tick(dt=0.6) == S.TARGET_LOCK
        assert f.tick() == S.QR_VIEWPOINT_CALCULATION
        assert f.tick() == S.QR_SCANNING

        # Verify no orbit states were ever entered
        visited = [t.to_state for t in m.transitions]
        assert S.ORBIT_1 not in visited
        assert S.ORBIT_2 not in visited
        assert S.TARGET_APPROACH not in visited
        assert S.CENTER_REFINEMENT not in visited

        # Verify selected direct viewpoint is strictly inside inner geofence and >= box clearance
        v = m._view
        assert v is not None
        assert f.boundary.is_inside_safe(v.position.north_m, v.position.east_m)
        assert geo.safe_leg(
            f.boundary, NE(0.0, 0.0), v.position, NE(5.56, 0.0), m._inspect.clearance(m._settings.vision)
        )

        # 3. Fly to viewpoint, settle, capture burst, decode '12', validate, save evidence, RTL
        f.tick(v.position, v.altitude, v.yaw)
        f.tick(v.position, v.altitude, v.yaw, dt=0.6)
        m._qr_thread.join(2.0)
        assert f.tick(v.position, v.altitude, v.yaw) == S.RESULT_VALIDATION
        assert f.tick(v.position, v.altitude, v.yaw) == S.RESULT_VALIDATION
        saved = m.wait_for_evidence()
        assert saved is not None
        data = json.loads(saved.json_path.read_text())
        assert saved.two_digit_code == "12"
        assert data["vision"]["votes"] == 2
        assert data["inspection"]["mode"] == "direct_inspection"
        assert data["inspection"]["orbit_deg"] == 0.0

        assert f.tick(v.position, v.altitude, v.yaw) == S.MISSION_COMPLETE
        assert f.tick(v.position, v.altitude, v.yaw) == S.RTL
    finally:
        f.tearDown()
        tmp.cleanup()


def test_unsafe_target_rejected_cleanly_distinct_from_operator_hold_and_synced_in_gcs(monkeypatch):
    """Target outside safe direct viewpoint envelope -> INSPECTION_REJECTED, NOT operator HOLD, NOT LAND."""
    # Tiny fence (half=4.0 m -> inner half=2.0 m) with box at N=1.5 m -> no safe >=2.0m standoff fits inside!
    f, tmp = _build_direct_rig(monkeypatch, fence_half_m=4.0, box_ne=NE(1.5, 0.0))
    try:
        m = f.m
        state = f.tick(here=NE(0.0, 0.0), observe=True)
        assert state == S.SEARCHING
        snap = m.get_gcs_snapshot()

        # Distinct from operator HOLD
        assert snap["remote_hold_active"] is False
        assert snap["inspection_rejected"] is not None
        assert snap["internal_pause_reason"] == "No safe direct inspection viewpoint inside geofence"

        # Synchronized QR status (never WAITING_FOR_BOX when rejected!)
        assert snap["qr_batch_status"]["capture_trigger_state"] == "INSPECTION_REJECTED"
        assert snap["qr_batch_status"]["inspection_rejected"]["target_id"] != ""

        # Zero LAND / FAILSAFE / MISSION_COMPLETE
        assert m.state == S.SEARCHING
        assert not f.master.all_commands_long
        assert snap["allowed_commands"]["resume"] is True

        # Operator RESUME clears internal rejection cleanly
        m._remote_cmd_queue.put(RemoteCommandEvent(f.now, "resume"))
        f.tick(here=NE(0.0, 0.0))
        snap2 = m.get_gcs_snapshot()
        assert snap2["inspection_rejected"] is None
        assert snap2["remote_hold_active"] is False
    finally:
        f.tearDown()
        tmp.cleanup()


def test_operator_hold_is_distinct_from_inspection_rejection(monkeypatch):
    f, tmp = _build_direct_rig(monkeypatch, fence_half_m=12.0, box_ne=NE(5.56, 0.0))
    try:
        m = f.m
        m._remote_cmd_queue.put(RemoteCommandEvent(f.now, "hold"))
        f.tick()
        snap = m.get_gcs_snapshot()
        assert snap["remote_hold_active"] is True
        assert snap["inspection_rejected"] is None
        assert snap["internal_pause_reason"] is None

        m._remote_cmd_queue.put(RemoteCommandEvent(f.now, "resume"))
        f.tick()
        assert m.get_gcs_snapshot()["remote_hold_active"] is False
    finally:
        f.tearDown()
        tmp.cleanup()


def test_safety_protections_preserved_under_strategy_c(monkeypatch):
    """Pilot override and low-battery failsafe remain fully active under Strategy C."""
    f, tmp = _build_direct_rig(monkeypatch, fence_half_m=12.0, box_ne=NE(5.56, 0.0))
    try:
        assert f.tick(observe=True) == S.BOX_DETECTED
        assert f.tick(dt=0.6) == S.TARGET_LOCK
        # Pilot switches out of GUIDED -> immediate EMERGENCY latch
        assert f.tick(mode="LOITER") == S.EMERGENCY
        assert f.movement.emergency_latched is True
    finally:
        f.tearDown()
        tmp.cleanup()

    # Low battery triggers FAILSAFE after grace window
    f2, tmp2 = _build_direct_rig(monkeypatch, fence_half_m=12.0, box_ne=NE(5.56, 0.0))
    try:
        for _ in range(15):
            st = f2.tick(voltage_v=10.2, dt=0.5)
            if st == S.FAILSAFE:
                break
        assert f2.m.state == S.FAILSAFE
    finally:
        f2.tearDown()
        tmp2.cleanup()


def test_outdoor_hover_jitter_triggers_burst_and_exposes_capture_diag(monkeypatch):
    """Realistic outdoor hover jitter (0.35m, 0.25m alt, 8deg yaw, 5deg pitch tilt) must still trigger burst."""
    import math
    f, tmp = _build_direct_rig(monkeypatch, fence_half_m=12.0, box_ne=NE(5.56, 0.0))
    try:
        m = f.m
        assert f.tick(observe=True) == S.BOX_DETECTED
        assert f.tick(dt=0.6) == S.TARGET_LOCK
        assert f.tick() == S.QR_VIEWPOINT_CALCULATION
        assert f.tick() == S.QR_SCANNING

        # While still far from viewpoint, capture_diag must report exact unsatisfied condition
        f.tick(here=NE(0.0, 0.0), alt=5.5)
        diag = m.get_qr_batch_status()["capture_diag"]
        assert diag["capture_ready"] is False
        assert any("dist=" in c for c in diag["unsatisfied_conditions"])

        # Hover near viewpoint with realistic outdoor jitter (0.32m horiz away from box, 0.22m alt, 8deg yaw, 5deg pitch)
        v = m._view
        jitter_pos = NE(v.position.north_m - 0.32, v.position.east_m)
        jitter_alt = v.altitude + 0.22
        jitter_yaw = v.yaw + math.radians(8.0)

        f.tick(jitter_pos, jitter_alt, jitter_yaw)
        # Inject 5-degree pitch tilt & 0.28 m/s wind-hold drift during settle
        f.store._attitude = replace(f.store._attitude, pitch_rad=math.radians(5.0))
        f.store._position = replace(f.store._position, vn_mps=0.28, ve_mps=0.0, vd_mps=0.10)
        f.tick(jitter_pos, jitter_alt, jitter_yaw, dt=0.6)
        assert m._qr_thread is not None
        m._qr_thread.join(2.0)
        assert m._mission_bursts >= 1
        assert f.tick(jitter_pos, jitter_alt, jitter_yaw) == S.RESULT_VALIDATION
    finally:
        f.tearDown()
        tmp.cleanup()
