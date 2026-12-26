"""Unit tests for Task 5 BoxVerifier false-positive gate, 1 m/s tentative slowdown, and negative replay."""

from __future__ import annotations

import dataclasses
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

from core.config_loader import load_settings
from flight.movement_controller import MovementController
from flight.pixhawk_connection import PixhawkConnection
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
from tools.replay_negative_footage import main as replay_main
from vision.box_detection import BoxCandidate, BoxConfirmationTracker, ConfirmedBoxResult
from vision.box_verifier import BoxVerifier


class BoxVerifierUnitTest(unittest.TestCase):
    """Verify slant pixel floor, physical size gate, inside-fence gate, and 1m agreement."""

    def setUp(self) -> None:
        base = load_settings("config/settings.json")
        self.cam = base.camera
        self.vis = dataclasses.replace(
            base.vision,
            camera_pitch_deg=45.0,
            box_length_m=0.40,
            box_width_m=0.30,
            box_height_m=0.25,
            confirmation_frames=3,
            confirmation_window=5,
        )
        self.origin = GeoOrigin(17.2830574, 78.5529811)
        self.fence = BoundaryManager(
            BoundaryDefinition(shape="circle", circle_center_gps=(17.2830574, 78.5529811), circle_radius_m=20.0),
            margin_m=2.0,
            origin=self.origin,
        )

    def test_rejects_oversized_tiny_outside_fence_and_unstable_targets(self) -> None:
        verifier = BoxVerifier(self.vis, self.cam)

        # 1. Oversized floor mat (400x300 px at 5.5m covers > 2.5m) -> size_out_of_range
        oversized = BoxCandidate(bbox=(120, 90, 400, 300), center_px=(320.0, 240.0), confidence=0.95, source="yolo")
        r_big = verifier.evaluate([oversized], 640, 480, 5.5, (0.0, 0.0), yaw_rad=0.0, boundary=self.fence)
        self.assertFalse(r_big.accepted)
        self.assertEqual(r_big.reject_reason, "size_out_of_range")

        # 2. Tiny far-away pixel noise (4x4 px) -> slant_too_small_px
        tiny = BoxCandidate(bbox=(318, 238, 4, 4), center_px=(320.0, 240.0), confidence=0.9, source="yolo")
        r_tiny = verifier.evaluate([tiny], 640, 480, 5.5, (0.0, 0.0), yaw_rad=0.0, boundary=self.fence)
        self.assertFalse(r_tiny.accepted)
        self.assertEqual(r_tiny.reject_reason, "slant_too_small_px")

        # 3. Valid-sized box positioned near boundary looking outward (projected world > 20m radius) -> outside_geofence
        real_sized = BoxCandidate(bbox=(300, 220, 40, 34), center_px=(320.0, 237.0), confidence=0.92, source="yolo")
        r_out = verifier.evaluate([real_sized], 640, 480, 5.5, (18.0, 0.0), yaw_rad=0.0, boundary=self.fence)
        self.assertFalse(r_out.accepted)
        self.assertEqual(r_out.reject_reason, "outside_geofence")

        # 4. Unstable jumping world coordinates (> 1m apart across frames) never approve lock
        verifier.reset()
        verifier.evaluate([real_sized], 640, 480, 5.5, (0.0, 0.0), yaw_rad=0.0, boundary=self.fence)
        verifier.evaluate([real_sized], 640, 480, 5.5, (4.0, 0.0), yaw_rad=0.0, boundary=self.fence)
        r_jump = verifier.evaluate([real_sized], 640, 480, 5.5, (8.0, 0.0), yaw_rad=0.0, boundary=self.fence)
        self.assertTrue(r_jump.accepted)
        self.assertFalse(r_jump.lock_approved)
        self.assertTrue(r_jump.tentative)
        self.assertEqual(r_jump.agreed_hits, 1)

    def test_approves_consistent_in_fence_box_across_3_frames(self) -> None:
        verifier = BoxVerifier(self.vis, self.cam)
        real_sized = BoxCandidate(bbox=(300, 220, 40, 34), center_px=(320.0, 237.0), confidence=0.92, source="yolo")
        r1 = verifier.evaluate([real_sized], 640, 480, 5.5, (0.0, 0.0), yaw_rad=0.0, boundary=self.fence)
        self.assertTrue(r1.accepted)
        self.assertTrue(r1.tentative)
        self.assertFalse(r1.lock_approved)
        self.assertFalse(r1.strong_confirmed)

        # 2/5 spatially consistent detections -> early lock enabled, strong_confirmed still False
        r2 = verifier.evaluate([real_sized], 640, 480, 5.5, (0.2, 0.1), yaw_rad=0.0, boundary=self.fence)
        self.assertTrue(r2.accepted)
        self.assertTrue(r2.lock_approved)
        self.assertTrue(r2.early_locked)
        self.assertFalse(r2.strong_confirmed)

        # 3/5 spatially consistent detections -> strong confirmation
        r3 = verifier.evaluate([real_sized], 640, 480, 5.5, (0.1, -0.1), yaw_rad=0.0, boundary=self.fence)
        self.assertTrue(r3.accepted)
        self.assertTrue(r3.lock_approved)
        self.assertFalse(r3.early_locked)
        self.assertTrue(r3.strong_confirmed)
        self.assertFalse(r3.tentative)
        self.assertGreaterEqual(r3.agreed_hits, 3)

    def test_tentative_hit_slows_search_velocity_to_1_mps(self) -> None:
        base = load_settings("config/settings.json")
        mav_cfg = dataclasses.replace(base.mavlink, port="udp:127.0.0.1:14550", heartbeat_timeout_s=2.0)
        safe_cfg = dataclasses.replace(base.safety, max_horizontal_speed_mps=4.0, min_battery_remaining_pct=20)
        ctrl_cfg = dataclasses.replace(base.control, command_hz=10.0, max_horizontal_accel_mps2=50.0)
        nav_cfg = dataclasses.replace(base.navigation, search_altitude_m=5.5, search_speed_mps=2.5, boundary_margin_m=2.0)
        settings = dataclasses.replace(base, mavlink=mav_cfg, safety=safe_cfg, control=ctrl_cfg, navigation=nav_cfg)

        master = RecordingSenderMaster()
        master.enqueue(FakeMavMsg("HEARTBEAT", src_sys=1, src_comp=1, type=2, autopilot=3, base_mode=0, custom_mode=0, system_status=3))
        conn = PixhawkConnection(mav_cfg, connection_factory=lambda *_: master)
        conn.connect()
        conn.wait_for_heartbeat(0.5)
        try:
            store = TelemetryStore(target_system=1)
            origin = GeoOrigin(17.2830574, 78.5529811)
            bm = BoundaryManager(BoundaryDefinition(shape="circle", circle_center_gps=(17.2830574, 78.5529811), circle_radius_m=30.0), 2.0, origin)
            planner = SearchPlanner(bm, settings.camera, nav_cfg, safe_cfg)
            mv = MovementController(conn, store, safe_cfg, ctrl_cfg, mav_cfg, bm)
            btn = StartButtonListener(settings.mission, simulate_only=True)
            fake_cam = mock.MagicMock()
            fake_cam.is_open = True

            with tempfile.TemporaryDirectory() as tmp:
                mgr = MissionManager(
                    settings=settings,
                    telemetry=store,
                    movement=mv,
                    boundary=bm,
                    search_planner=planner,
                    camera=fake_cam,
                    box_detector=mock.MagicMock(),
                    box_tracker=BoxConfirmationTracker(3, 5, 90.0),
                    qr_scanner=mock.MagicMock(),
                    qr_rule=QrRuleConfig(r"^(\d{2})$", 1, True, "12"),
                    start_button=btn,
                    result_logger=ResultLogger(Path(tmp) / "results", image_encoder=lambda *_: b"JPG"),
                    lock_path=Path(tmp) / "m.lock",
                )
                store.handle_message(FakeMavMsg("HEARTBEAT", src_sys=1, type=2, autopilot=3, base_mode=0x80, custom_mode=4, system_status=4))
                store.handle_message(FakeMavMsg("GPS_RAW_INT", fix_type=3, lat=172830574, lon=785529811, alt=500000, eph=100, epv=150, satellites_visible=10))
                store.handle_message(FakeMavMsg("LOCAL_POSITION_NED", time_boot_ms=2000, x=0.0, y=0.0, z=-5.5, vx=0, vy=0, vz=0))
                store.handle_message(FakeMavMsg("GLOBAL_POSITION_INT", time_boot_ms=2000, lat=172830574, lon=785529811,
                                                alt=500000, relative_alt=5500, vx=0, vy=0, vz=0, hdg=0))
                store.handle_message(FakeMavMsg("ATTITUDE", time_boot_ms=2000, roll=0.0, pitch=0.0, yaw=0.0, rollspeed=0.0, pitchspeed=0.0, yawspeed=0.0))
                store.handle_message(FakeMavMsg("EKF_STATUS_REPORT", flags=1 | 2 | 4 | 8 | 16 | 32, velocity_variance=0.01, pos_horiz_variance=0.01, pos_vert_variance=0.01, compass_variance=0.01, terrain_alt_variance=0.0))
                store.handle_message(FakeMavMsg("SYS_STATUS", voltage_battery=12000, current_battery=100, battery_remaining=90, load=200, drop_rate_comm=0, errors_comm=0))

                for _ in range(4):
                    mgr.step()
                btn.trigger_simulated_hold()
                self.assertEqual(mgr.step(), MissionState.SEARCHING)

                # Clear rate limiter interval and push tentative hit -> search velocity must slow down to <= 1.0 m/s
                mv._last_send_mono = None
                time.sleep(0.02)  # Post-Start detector frame, including on coarse monotonic clocks.
                cand = BoxCandidate(bbox=(300, 220, 40, 34), center_px=(320.0, 237.0), confidence=0.85, source="yolo")
                mgr._vision_queue.put(
                    VisionDetectionEvent(
                        timestamp_mono=time.monotonic(),
                        box_state=ConfirmedBoxResult(False, 1, 5, True, cand),
                        ground_offset=None,
                        frame_width=640,
                        frame_height=480,
                        tentative=True,
                    )
                )
                mgr.step()
                snap_vis = mgr.get_gcs_snapshot()["vision"]
                self.assertTrue(snap_vis["tentative_slowdown_active"])
                self.assertGreater(len(master.velocity_targets), 0)
                _, _, vx_cmd, vy_cmd, _, _ = master.velocity_targets[-1]
                horiz_cmd = (vx_cmd ** 2 + vy_cmd ** 2) ** 0.5
                self.assertGreater(horiz_cmd, 0.1)
                self.assertLessEqual(horiz_cmd, 1.05)
        finally:
            conn.close()

    @unittest.skipIf(cv2 is None or np is None, "OpenCV/NumPy required for negative replay test")
    def test_negative_footage_replay_yields_zero_locked_targets(self) -> None:
        assert np is not None and cv2 is not None
        with tempfile.TemporaryDirectory() as tmp:
            neg_dir = Path(tmp) / "negatives"
            neg_dir.mkdir(parents=True, exist_ok=True)
            # Generate floor tiles, shadows, blank grass, and white paper strip frames (zero real boxes)
            for idx in range(6):
                img = np.full((480, 640, 3), 90 + idx * 5, dtype=np.uint8)
                for gx in range(0, 640, 80):
                    cv2.line(img, (gx, 0), (gx, 480), (65, 65, 65), 2)
                for gy in range(0, 480, 80):
                    cv2.line(img, (0, gy), (640, gy), (65, 65, 65), 2)
                if idx % 2 == 0:
                    cv2.rectangle(img, (180, 140), (380, 340), (240, 240, 240), -1)  # large white floor sheet
                cv2.imwrite(str(neg_dir / f"neg_{idx:02d}.jpg"), img)

            report_path = Path(tmp) / "neg_report.json"
            rc = replay_main(["--input", str(neg_dir), "--altitude", "5.5", "--backend", "classical", "--json", str(report_path)])
            self.assertEqual(rc, 0)
            self.assertTrue(report_path.is_file())


if __name__ == "__main__":
    unittest.main()
