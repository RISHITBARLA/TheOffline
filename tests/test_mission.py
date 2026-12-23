"""Unit tests for Stage 8 mission state machine, GPIO17 start button, and atomic result logger."""

from __future__ import annotations

import dataclasses
import json
import math
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from tests import legacy_settings as load_settings
from core.logging_setup import DroneClock
from flight.movement_controller import MovementController
from flight.pixhawk_connection import MAV_CMD_NAV_LAND, PixhawkConnection
from flight.telemetry import TelemetryStore
from mission.mission_manager import MissionManager
from mission.mission_states import MissionState, VisionDetectionEvent
from mission.qr_payload_parser import QrRuleConfig
from mission.result_logger import ResultLogger
from mission.start_button import StartButtonListener
from navigation.boundary_manager import BoundaryDefinition, BoundaryManager
from navigation.geo import GeoOrigin
from navigation.search_planner import SearchPlanner
from tests.test_movement_controller import RecordingSenderMaster
from tests.test_pixhawk_and_telemetry import FakeMavMsg
from vision.box_detection import (
    BoxCandidate,
    BoxConfirmationTracker,
    ConfirmedBoxResult,
    GroundOffsetEstimate,
)
from vision.camera import CapturedFrame
from vision.qr_scanner import QRDecodeResult


class FakeGpioButton:
    """Mock gpiozero.Button capturing configuration and when_held callback."""

    def __init__(self, pin: int, pull_up: bool, bounce_time: float, hold_time: float) -> None:
        self.pin = pin
        self.pull_up = pull_up
        self.bounce_time = bounce_time
        self.hold_time = hold_time
        self.when_held = None
        self.closed = False

    def close(self) -> None:
        self.closed = True


class StartButtonAndResultLoggerTest(unittest.TestCase):
    """Verify GPIO17 button queue posting and atomic fsync result persistence."""

    def setUp(self) -> None:
        self.settings = load_settings("config/settings.json")

    def test_start_button_gpio17_hold_posts_queue_event(self) -> None:
        created: list[FakeGpioButton] = []

        def factory(pin: int, pull_up: bool, bounce_time: float, hold_time: float) -> FakeGpioButton:
            btn = FakeGpioButton(pin, pull_up, bounce_time, hold_time)
            created.append(btn)
            return btn

        listener = StartButtonListener(self.settings.mission, button_factory=factory)
        listener.start()
        self.assertEqual(len(created), 1)
        self.assertEqual(created[0].pin, 17)
        self.assertEqual(created[0].hold_time, 1.0)
        self.assertIsNotNone(created[0].when_held)

        # Simulate gpiozero calling when_held after 1s
        created[0].when_held()  # type: ignore[misc]
        evt = listener.pop_event()
        self.assertIsNotNone(evt)
        assert evt is not None
        self.assertEqual(evt.gpio_pin, 17)
        self.assertEqual(evt.hold_duration_s, 1.0)
        self.assertIsNone(listener.pop_event())

        listener.close()
        self.assertTrue(created[0].closed)

    def test_result_logger_atomic_write_flush_and_fsync(self) -> None:
        clock = DroneClock()
        clock.update_pixhawk_boot_ms(9876)
        clock.update_gps_unix_usec(1_780_315_200_000_000)

        store = TelemetryStore(clock=clock, target_system=1)
        store.handle_message(
            FakeMavMsg(
                "GLOBAL_POSITION_INT",
                time_boot_ms=9876,
                lat=129716000,
                lon=775946000,
                alt=920000,
                relative_alt=4500,
                vx=0,
                vy=0,
                vz=0,
                hdg=9000,
            )
        )
        store.handle_message(FakeMavMsg("LOCAL_POSITION_NED", time_boot_ms=9876, x=3.5, y=-1.2, z=-4.5, vx=0, vy=0, vz=0))

        with tempfile.TemporaryDirectory() as tmp:
            res_dir = Path(tmp) / "results"
            logger = ResultLogger(
                results_dir=res_dir,
                clock=clock,
                image_encoder=lambda img, _q: b"FAKEJPEG:" + bytes(str(img).encode("ascii")),
            )

            with mock.patch("mission.result_logger.os.fsync", wraps=lambda fd: None) as fsync_spy:
                saved = logger.save_result(
                    raw_payload="BOX:07:VALID",
                    two_digit_code="07",
                    telemetry_snapshot=store.get_snapshot(),
                    image="still_img",
                    decoder="pyzbar",
                    variant="gray",
                    votes=2,
                    total_frames=2,
                    target_offset_m=(0.12, -0.05),
                )
                self.assertGreaterEqual(fsync_spy.call_count, 3)

            self.assertEqual(saved.result_id, 1)
            self.assertTrue(saved.json_path.exists())
            self.assertIsNotNone(saved.image_path)
            assert saved.image_path is not None
            self.assertTrue(saved.image_path.exists())
            # No leftover .tmp files
            self.assertEqual(list(res_dir.glob("*.tmp")), [])

            data = json.loads(saved.json_path.read_text(encoding="utf-8"))
            self.assertEqual(data["raw_payload"], "BOX:07:VALID")
            self.assertEqual(data["two_digit_code"], "07")
            self.assertEqual(data["position"]["north_m"], 3.5)
            self.assertEqual(data["vision"]["image_file"], saved.image_path.name)


class MissionManagerStateMachineTest(unittest.TestCase):
    """Verify full 14-state mission progression, rejection guards, and EMERGENCY latch."""

    def setUp(self) -> None:
        self.settings = load_settings("config/settings.json")
        self.mav_cfg = dataclasses.replace(self.settings.mavlink, port="udp:127.0.0.1:14550", heartbeat_timeout_s=2.0)
        self.safety_cfg = dataclasses.replace(
            self.settings.safety,
            max_horizontal_speed_mps=3.0,
            max_vertical_speed_mps=1.0,
            min_altitude_m=2.0,
            max_altitude_m=15.0,
            min_battery_remaining_pct=20,
        )
        assert self.safety_cfg.battery_full_voltage_v is not None
        self.healthy_volt_mv = int(round((self.safety_cfg.battery_full_voltage_v - 0.2) * 1000))
        self.ctrl_cfg = dataclasses.replace(
            self.settings.control,
            command_hz=10.0,
            max_horizontal_accel_mps2=50.0,
            max_vertical_accel_mps2=50.0,
        )
        self.nav_cfg = dataclasses.replace(
            self.settings.navigation,
            boundary_margin_m=2.0,
            search_altitude_m=5.0,
            search_speed_mps=2.0,
        )
        self.mis_cfg = dataclasses.replace(
            self.settings.mission,
            box_settle_s=0.05,
            align_tolerance_m=0.4,
            qr_scan_altitude_m=None,
        )
        self.vis_cfg = dataclasses.replace(
            self.settings.vision,
            qr_burst_frames=2,
            qr_burst_min_votes=2,
            camera_pitch_deg=0.0,
        )
        self.settings = dataclasses.replace(
            self.settings,
            mavlink=self.mav_cfg,
            safety=self.safety_cfg,
            control=self.ctrl_cfg,
            navigation=self.nav_cfg,
            mission=self.mis_cfg,
            vision=self.vis_cfg,
        )

        self.origin = GeoOrigin(12.9716, 77.5946)
        bdef = BoundaryDefinition(shape="circle", circle_center_gps=(12.9716, 77.5946), circle_radius_m=30.0)
        self.boundary = BoundaryManager(bdef, margin_m=2.0, origin=self.origin)
        self.planner = SearchPlanner(self.boundary, self.settings.camera, self.nav_cfg, self.safety_cfg)

        self.master = RecordingSenderMaster()
        self.master.enqueue(
            FakeMavMsg("HEARTBEAT", src_sys=1, src_comp=1, type=2, autopilot=3, base_mode=0, custom_mode=0, system_status=3)
        )
        self.conn = PixhawkConnection(self.mav_cfg, connection_factory=lambda *_: self.master)
        self.conn.connect()
        self.conn.wait_for_heartbeat(timeout_s=0.5)
        self.store = TelemetryStore(target_system=1)
        self.movement = MovementController(self.conn, self.store, self.safety_cfg, self.ctrl_cfg, self.mav_cfg, self.boundary)

        self.fake_cam = mock.MagicMock()
        self.fake_cam.is_open = True
        self.fake_cam.is_streaming = False
        def capture():
            time.sleep(0.02)  # Each exposure advances even a 15.6 ms Windows monotonic clock.
            return CapturedFrame("fake_still_image", time.monotonic(), 4056, 3040, "full_still")

        self.fake_cam.capture_full_res_still.side_effect = capture
        self.fake_qr_scanner = mock.MagicMock()
        self.fake_qr_scanner.scan_roi.return_value = QRDecodeResult(
            payload="COMP:42",
            decoder="pyzbar",
            variant="gray",
            bbox=(100, 100, 120, 120),
            decode_time_ms=12.0,
        )
        self.qr_rule = QrRuleConfig(regex=r"^COMP:(\d{2})$", capture_group=1, case_sensitive=True, example_payload="COMP:42")

    def tearDown(self) -> None:
        self.conn.close()

    def _push_telem(
        self,
        mode: str = "STABILIZE",
        armed: bool = False,
        north_m: float = 0.0,
        east_m: float = 0.0,
        alt_m: float = 0.0,
        sats: int = 10,
        hdop: float = 1.0,
    ) -> None:
        mode_map = {"STABILIZE": 0, "GUIDED": 4, "LOITER": 5, "LAND": 9}
        self.store.handle_message(
            FakeMavMsg("HEARTBEAT", src_sys=1, type=2, autopilot=3, base_mode=0x80 if armed else 0, custom_mode=mode_map[mode], system_status=4)
        )
        self.store.handle_message(FakeMavMsg("GPS_RAW_INT", fix_type=3, lat=129716000, lon=775946000, alt=900000, eph=int(hdop * 100), epv=150, satellites_visible=sats))
        self.store.handle_message(FakeMavMsg("LOCAL_POSITION_NED", time_boot_ms=2000, x=north_m, y=east_m, z=-alt_m, vx=0, vy=0, vz=0))
        self.store.handle_message(FakeMavMsg("GLOBAL_POSITION_INT", time_boot_ms=2000, lat=129716000, lon=775946000, alt=900000, relative_alt=int(alt_m * 1000), vx=0, vy=0, vz=0, hdg=0))
        self.store.handle_message(FakeMavMsg("ATTITUDE", time_boot_ms=2000, roll=0.0, pitch=0.0, yaw=0.0, rollspeed=0.0, pitchspeed=0.0, yawspeed=0.0))
        self.store.handle_message(FakeMavMsg("EKF_STATUS_REPORT", flags=1 | 2 | 4 | 8 | 16 | 32, velocity_variance=0.01, pos_horiz_variance=0.01, pos_vert_variance=0.01, compass_variance=0.01, terrain_alt_variance=0.0))
        self.store.handle_message(FakeMavMsg("SYS_STATUS", voltage_battery=self.healthy_volt_mv, current_battery=500, battery_remaining=85, load=200, drop_rate_comm=0, errors_comm=0))

    def _build_manager(self, tmp_dir: str, qr_rule: QrRuleConfig | None = None) -> tuple[MissionManager, StartButtonListener]:
        btn = StartButtonListener(self.mis_cfg, simulate_only=True)
        res_logger = ResultLogger(
            results_dir=Path(tmp_dir) / "results",
            image_encoder=lambda _img, _q: b"FAKEJPG",
        )
        mgr = MissionManager(
            settings=self.settings,
            telemetry=self.store,
            movement=self.movement,
            boundary=self.boundary,
            search_planner=self.planner,
            camera=self.fake_cam,
            box_detector=mock.MagicMock(),
            box_tracker=BoxConfirmationTracker(3, 5, 90.0),
            qr_scanner=self.fake_qr_scanner,
            qr_rule=qr_rule or self.qr_rule,
            start_button=btn,
            result_logger=res_logger,
        )
        return mgr, btn

    def test_full_happy_path_from_boot_to_return_or_land(self) -> None:
        self._push_telem(mode="STABILIZE", armed=False, alt_m=0.0)
        with tempfile.TemporaryDirectory() as tmp:
            mgr, btn = self._build_manager(tmp)
            self.assertEqual(mgr.state, MissionState.BOOT)
            self.assertEqual(mgr.step(), MissionState.SELF_CHECK)
            self.assertEqual(mgr.step(), MissionState.READY)

            # Premature button press in READY must be ignored
            btn.trigger_simulated_hold()
            self.assertEqual(mgr.step(), MissionState.READY)

            # Pilot arms and climbs in GUIDED -> ARMED -> AWAIT_START
            self._push_telem(mode="STABILIZE", armed=True, alt_m=0.5)
            self.assertEqual(mgr.step(), MissionState.ARMED)
            self._push_telem(mode="GUIDED", armed=True, alt_m=5.0)
            self.assertEqual(mgr.step(), MissionState.AWAIT_START)

            # Pilot presses 1s start button -> SEARCHING
            btn.trigger_simulated_hold()
            self.assertEqual(mgr.step(), MissionState.SEARCHING)

            # Inject confirmed box detection into vision queue -> BOX_DETECTED
            cand = BoxCandidate(bbox=(280, 200, 80, 80), center_px=(320.0, 240.0), confidence=0.95, source="classical_a3_box", a3_sheet_bbox=(300, 220, 40, 30))
            mgr._vision_queue.put(
                VisionDetectionEvent(
                    timestamp_mono=time.monotonic(),
                    box_state=ConfirmedBoxResult(True, 3, 5, True, cand),
                    ground_offset=GroundOffsetEstimate(forward_m=1.2, right_m=0.0, horizontal_distance_m=1.2, altitude_m=5.0),
                    frame_width=640,
                    frame_height=480,
                )
            )
            self.assertEqual(mgr.step(), MissionState.BOX_DETECTED)

            # Wait box_settle_s -> TARGET_ALIGNMENT
            time.sleep(0.08)
            self.assertEqual(mgr.step(), MissionState.TARGET_ALIGNMENT)

            # Centered box detection within align_tolerance_m -> QR_SCANNING
            mgr._vision_queue.put(
                VisionDetectionEvent(
                    timestamp_mono=time.monotonic(),
                    box_state=ConfirmedBoxResult(True, 3, 5, True, cand),
                    ground_offset=GroundOffsetEstimate(forward_m=0.1, right_m=-0.05, horizontal_distance_m=0.11, altitude_m=5.0),
                    frame_width=640,
                    frame_height=480,
                )
            )
            self.assertEqual(mgr.step(), MissionState.QR_SCANNING)

            # Async QR burst worker runs and posts QrScanCompletedEvent -> RESULT_VALIDATION
            for _ in range(30):
                if mgr.step() == MissionState.RESULT_VALIDATION:
                    break
                time.sleep(0.02)
            self.assertEqual(mgr.state, MissionState.RESULT_VALIDATION)

            self.assertEqual(mgr.step(), MissionState.MISSION_COMPLETE)
            mgr.wait_for_evidence()
            self.assertIsNotNone(mgr.saved_result)
            assert mgr.saved_result is not None
            self.assertEqual(mgr.saved_result.two_digit_code, "42")

            self.assertEqual(mgr.step(), MissionState.RETURN_OR_LAND)
            self.assertEqual(mgr.step(), MissionState.RETURN_OR_LAND)
            self.assertIn(MAV_CMD_NAV_LAND, [cmd for cmd, _ in self.master.all_commands_long])

    def test_gps_fix_without_ekf_position_blocks_start(self) -> None:
        self._push_telem(mode="GUIDED", armed=True, alt_m=5, sats=9, hdop=0.88)
        with tempfile.TemporaryDirectory() as tmp:
            mgr, btn = self._build_manager(tmp)
            for _ in range(4):
                mgr.step()
            self.store._ekf = dataclasses.replace(self.store._ekf, flags=1, pos_horiz_abs_ok=False)
            snap = mgr.get_gcs_snapshot()
            self.assertTrue(snap["readiness"]["gps_ok"])
            self.assertFalse(snap["allowed_commands"]["start_mission"])
            self.assertIn("no absolute horizontal position", snap["telemetry"]["ekf_detail"])
            btn.trigger_simulated_hold()
            self.assertEqual(mgr.step(), MissionState.AWAIT_START)

    def test_pilot_mode_override_triggers_permanent_emergency(self) -> None:
        self._push_telem(mode="GUIDED", armed=True, alt_m=5.0)
        with tempfile.TemporaryDirectory() as tmp:
            mgr, btn = self._build_manager(tmp)
            mgr.step()  # BOOT -> SELF_CHECK
            mgr.step()  # SELF_CHECK -> READY
            mgr.step()  # READY -> ARMED
            mgr.step()  # ARMED -> AWAIT_START
            btn.trigger_simulated_hold()
            self.assertEqual(mgr.step(), MissionState.SEARCHING)

            # Pilot flips mode to LOITER -> immediate EMERGENCY latch
            self._push_telem(mode="LOITER", armed=True, alt_m=5.0)
            self.assertEqual(mgr.step(), MissionState.EMERGENCY)

            self.assertEqual(mgr.get_gcs_snapshot()["flight_metrics"]["stop_source"], "MODE_CHANGE_OR_PILOT_TAKEOVER")
            # Switching back to GUIDED must NOT resume autonomous flight
            self._push_telem(mode="GUIDED", armed=True, alt_m=5.0)
            self.assertEqual(mgr.step(), MissionState.EMERGENCY)

    def test_unset_qr_rule_fails_self_check_into_failsafe(self) -> None:
        self._push_telem(mode="STABILIZE", armed=False, alt_m=0.0)
        unset_rule = QrRuleConfig(regex=None, capture_group=1, case_sensitive=True, example_payload=None)
        with tempfile.TemporaryDirectory() as tmp:
            mgr, _ = self._build_manager(tmp, qr_rule=unset_rule)
            mgr.step()  # BOOT -> SELF_CHECK
            self.assertEqual(mgr.step(), MissionState.FAILSAFE)

    def test_decoy_qr_rejected_and_resumes_searching(self) -> None:
        self._push_telem(mode="GUIDED", armed=True, alt_m=5.0)
        self.fake_qr_scanner.scan_roi.return_value = QRDecodeResult(
            payload="NOT_OUR_COMPETITION_FORMAT",
            decoder="pyzbar",
            variant="gray",
            bbox=(10, 10, 50, 50),
        )
        with tempfile.TemporaryDirectory() as tmp:
            mgr, btn = self._build_manager(tmp)
            for _ in range(4):
                mgr.step()
            btn.trigger_simulated_hold()
            self.assertEqual(mgr.step(), MissionState.SEARCHING)

            cand = BoxCandidate(bbox=(300, 220, 40, 40), center_px=(320.0, 240.0), confidence=0.9, source="classical_a3")
            mgr._vision_queue.put(
                VisionDetectionEvent(
                    timestamp_mono=time.monotonic(),
                    box_state=ConfirmedBoxResult(True, 3, 5, True, cand),
                    ground_offset=GroundOffsetEstimate(0.05, 0.05, 0.07, 5.0),
                    frame_width=640,
                    frame_height=480,
                )
            )
            mgr.step()  # BOX_DETECTED
            time.sleep(0.08)
            mgr.step()  # TARGET_ALIGNMENT
            mgr._vision_queue.put(
                VisionDetectionEvent(
                    timestamp_mono=time.monotonic(),
                    box_state=ConfirmedBoxResult(True, 3, 5, True, cand),
                    ground_offset=GroundOffsetEstimate(0.05, 0.05, 0.07, 5.0),
                    frame_width=640,
                    frame_height=480,
                )
            )
            mgr.step()  # QR_SCANNING
            for _ in range(30):
                if mgr.step() == MissionState.RESULT_VALIDATION:
                    break
                time.sleep(0.02)
            self.assertEqual(mgr.state, MissionState.RESULT_VALIDATION)
            self.assertEqual(mgr.step(), MissionState.SEARCHING)
            self.assertIsNone(mgr.saved_result)

    def test_box_coord_lock_approaches_45deg_standoff_without_redetecting(self) -> None:
        self._push_telem(mode="GUIDED", armed=True, alt_m=4.0, north_m=0.0, east_m=0.0)
        with tempfile.TemporaryDirectory() as tmp:
            mgr, btn = self._build_manager(tmp)
            # Configure 45-deg forward camera + 2.0m close QR scan altitude + short box_lost_timeout
            mgr._settings = dataclasses.replace(
                mgr._settings,
                vision=dataclasses.replace(mgr._settings.vision, camera_pitch_deg=45.0, qr_step_down_altitudes_m=(2.0,)),
                mission=dataclasses.replace(
                    mgr._settings.mission,
                    qr_scan_altitude_m=2.0,
                    box_lost_timeout_s=0.05,
                ),
            )
            for _ in range(4):
                mgr.step()
            btn.trigger_simulated_hold()
            self.assertEqual(mgr.step(), MissionState.SEARCHING)

            # Confirm box 6.0m ahead (North=+6.0, East=0.0) from (0,0)
            cand = BoxCandidate(bbox=(290, 210, 60, 60), center_px=(320.0, 240.0), confidence=0.92, source="yolo_ncnn")
            mgr._vision_queue.put(
                VisionDetectionEvent(
                    timestamp_mono=time.monotonic(),
                    box_state=ConfirmedBoxResult(True, 3, 5, True, cand),
                    ground_offset=GroundOffsetEstimate(6.0, 0.0, 6.0, 4.0, north_m=6.0, east_m=0.0),
                    frame_width=640,
                    frame_height=480,
                )
            )
            self.assertEqual(mgr.step(), MissionState.BOX_DETECTED)
            # Locked box is at (6.0, 0.0); 45-deg viewing standoff at 2.0m alt is (4.0, 0.0)
            snap_gcs = mgr.get_gcs_snapshot()
            self.assertTrue(snap_gcs["vision"]["box_coord_locked"])
            self.assertEqual(snap_gcs["map"]["target_box_ne"], [6.0, 0.0])
            self.assertEqual(snap_gcs["map"]["target_approach_ne"], [4.0, 0.0])

            # Box leaves FOV (> box_lost_timeout_s), yet drone stays locked and transitions to TARGET_ALIGNMENT
            time.sleep(0.08)
            self.assertEqual(mgr.step(), MissionState.TARGET_ALIGNMENT)
            # Still no box detection, still flying by coordinates -> must NOT abort back to SEARCHING
            self.assertEqual(mgr.step(), MissionState.TARGET_ALIGNMENT)

            # Simulate drone arriving at locked 45-deg viewing coordinate (N=4.0, E=0.0, alt=2.0) with NO box detection
            self._push_telem(mode="GUIDED", armed=True, alt_m=2.0, north_m=4.0, east_m=0.0)
            self.assertEqual(mgr.step(), MissionState.QR_SCANNING)

    def test_early_live_qr_decode_during_approach_and_readiness_snapshot(self) -> None:
        self._push_telem(mode="GUIDED", armed=True, alt_m=4.0, north_m=0.0, east_m=0.0)
        with tempfile.TemporaryDirectory() as tmp:
            mgr, btn = self._build_manager(tmp)
            snap_gcs = mgr.get_gcs_snapshot()
            self.assertIn("readiness", snap_gcs)
            self.assertIn("flight_metrics", snap_gcs)
            self.assertTrue(snap_gcs["readiness"]["heartbeat_ok"])

            for _ in range(4):
                mgr.step()
            btn.trigger_simulated_hold()
            self.assertEqual(mgr.step(), MissionState.SEARCHING)

            cand = BoxCandidate(bbox=(290, 210, 60, 60), center_px=(320.0, 240.0), confidence=0.92, source="yolo_ncnn")
            mgr._vision_queue.put(
                VisionDetectionEvent(
                    timestamp_mono=time.monotonic(),
                    box_state=ConfirmedBoxResult(True, 3, 5, True, cand),
                    ground_offset=GroundOffsetEstimate(5.0, 0.0, 5.0, 4.0, north_m=5.0, east_m=0.0),
                    frame_width=640,
                    frame_height=480,
                )
            )
            self.assertEqual(mgr.step(), MissionState.BOX_DETECTED)
            time.sleep(0.08)
            self.assertEqual(mgr.step(), MissionState.TARGET_ALIGNMENT)

            # A different preview hint starts a scan, but mission captures alone decide the code.
            mgr._live_preview_qr = QRDecodeResult(payload="COMP:07", decoder="pyzbar", variant="gray", bbox=(10, 10, 40, 40))
            mgr._live_preview_qr_code = "07"
            mgr._live_preview_qr_mono = time.monotonic()
            self.assertEqual(mgr.step(), MissionState.QR_SCANNING)
            self.assertTrue(mgr._qr_queue.empty())
            self.assertEqual(mgr.step(), MissionState.QR_SCANNING)
            mgr._qr_thread.join(timeout=2)
            self.assertEqual(self.fake_cam.capture_full_res_still.call_count, 2)
            self.assertEqual(mgr.step(), MissionState.RESULT_VALIDATION)
            self.assertEqual(mgr.step(), MissionState.MISSION_COMPLETE)
            mgr.wait_for_evidence()
            self.assertEqual(mgr.saved_result.two_digit_code, "42")

    def test_stale_telemetry_blocks_start_mission(self) -> None:
        self._push_telem(mode="GUIDED", armed=True, alt_m=4.0, north_m=0.0, east_m=0.0)
        with tempfile.TemporaryDirectory() as tmp:
            mgr, btn = self._build_manager(tmp)
            for _ in range(4):
                mgr.step()
            self.assertEqual(mgr.state, MissionState.AWAIT_START)

            # Age battery telemetry past telemetry_stale_timeout_s
            stale_ts = time.monotonic() - (self.safety_cfg.telemetry_stale_timeout_s + 2.0)
            self.store._battery = dataclasses.replace(self.store._battery, timestamp_mono=stale_ts)  # type: ignore[arg-type]

            gcs_snap = mgr.get_gcs_snapshot()
            self.assertFalse(gcs_snap["telemetry"]["required_fresh_ok"])
            self.assertTrue(gcs_snap["telemetry"]["stale"]["battery"])
            self.assertFalse(gcs_snap["allowed_commands"]["start_mission"])

            btn.trigger_simulated_hold()
            self.assertEqual(mgr.step(), MissionState.AWAIT_START)
            self.assertIn("Start Mission blocked", mgr.status_reason)

    def test_step_down_qr_scan_reduces_standoff_and_stops_at_first_valid_consensus(self) -> None:
        self._push_telem(mode="GUIDED", armed=True, alt_m=5.5, north_m=0.0, east_m=0.0)
        with tempfile.TemporaryDirectory() as tmp:
            mgr, btn = self._build_manager(tmp)
            mgr._settings = dataclasses.replace(
                mgr._settings,
                vision=dataclasses.replace(
                    mgr._settings.vision,
                    camera_pitch_deg=45.0,
                    qr_step_down_altitudes_m=(9.0, 7.0, 5.0, 4.0, 3.0, 2.0),
                    qr_burst_frames=2,
                    qr_burst_min_votes=2,
                ),
                mission=dataclasses.replace(mgr._settings.mission, qr_scan_altitude_m=None),
            )
            # First two step hovers (5.0m & 4.0m) are unreadable (None), 3.0m decodes COMP:42
            # Each capture is scoped to the box, so two misses per hover.
            scan_calls = {"n": 0}

            def _step_decode(*_args, **_kwargs):
                scan_calls["n"] += 1
                if scan_calls["n"] <= 4:
                    return None
                return QRDecodeResult(
                    payload="COMP:42",
                    decoder="zxingcpp",
                    variant="gray",
                    bbox=(100, 100, 120, 120),
                    decode_time_ms=8.0,
                )

            self.fake_qr_scanner.scan_roi.side_effect = _step_decode
            self.fake_qr_scanner.scan_frame.side_effect = _step_decode

            for _ in range(4):
                mgr.step()
            btn.trigger_simulated_hold()
            self.assertEqual(mgr.step(), MissionState.SEARCHING)

            # Box at (10.0, 0.0)
            cand = BoxCandidate(bbox=(290, 210, 60, 60), center_px=(320.0, 240.0), confidence=0.95, source="yolo_ncnn")
            mgr._vision_queue.put(
                VisionDetectionEvent(
                    timestamp_mono=time.monotonic(),
                    box_state=ConfirmedBoxResult(True, 3, 5, True, cand),
                    ground_offset=GroundOffsetEstimate(10.0, 0.0, 10.0, 5.5, north_m=10.0, east_m=0.0),
                    frame_width=640,
                    frame_height=480,
                )
            )
            self.assertEqual(mgr.step(), MissionState.BOX_DETECTED)
            # Search at 5.5m clamps step-down schedule to <= 5.5m -> [5.0, 4.0, 3.0, 2.0]
            self.assertEqual(mgr._qr_step_altitudes, [5.0, 4.0, 3.0, 2.0])
            time.sleep(0.08)
            self.assertEqual(mgr.step(), MissionState.TARGET_ALIGNMENT)

            # Arrive at 5.0m step -> standoff = 5.0m -> N=5.0, alt=5.0
            self._push_telem(mode="GUIDED", armed=True, alt_m=5.0, north_m=5.0, east_m=0.0)
            self.assertEqual(mgr.step(), MissionState.QR_SCANNING)
            for _ in range(25):
                if mgr.step() == MissionState.TARGET_ALIGNMENT:
                    break
                time.sleep(0.02)
            # Unreadable is NOT a decoy -> stepped down to 4.0m with closer standoff N=6.0
            self.assertEqual(mgr.state, MissionState.TARGET_ALIGNMENT)
            self.assertEqual(mgr._qr_step_index, 1)
            self.assertEqual(mgr.get_gcs_snapshot()["map"]["target_approach_ne"], [6.0, 0.0])

            # Arrive at 4.0m step -> unreadable again -> steps down to 3.0m with standoff N=7.0
            self._push_telem(mode="GUIDED", armed=True, alt_m=4.0, north_m=6.0, east_m=0.0)
            self.assertEqual(mgr.step(), MissionState.QR_SCANNING)
            for _ in range(25):
                if mgr.step() == MissionState.TARGET_ALIGNMENT:
                    break
                time.sleep(0.02)
            self.assertEqual(mgr.state, MissionState.TARGET_ALIGNMENT)
            self.assertEqual(mgr._qr_step_index, 2)
            self.assertEqual(mgr.get_gcs_snapshot()["map"]["target_approach_ne"], [7.0, 0.0])

            # Arrive at 3.0m step -> decodes COMP:42 -> RESULT_VALIDATION -> MISSION_COMPLETE
            self._push_telem(mode="GUIDED", armed=True, alt_m=3.0, north_m=7.0, east_m=0.0)
            self.assertEqual(mgr.step(), MissionState.QR_SCANNING)
            for _ in range(25):
                if mgr.step() == MissionState.RESULT_VALIDATION:
                    break
                time.sleep(0.02)
            self.assertEqual(mgr.state, MissionState.RESULT_VALIDATION)
            self.assertEqual(mgr.step(), MissionState.MISSION_COMPLETE)
            mgr.wait_for_evidence()
            assert mgr.saved_result is not None
            self.assertEqual(mgr.saved_result.two_digit_code, "42")
            self.assertGreaterEqual(len(mgr.get_gcs_snapshot()["qr"]["attempt_log"]), 6)


if __name__ == "__main__":
    unittest.main()
