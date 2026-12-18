"""Unit & HTTP integration tests for 5m/10m grid-cell geofence selection (Task 3)."""

from __future__ import annotations

import dataclasses
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core.config_loader import load_settings
from flight.movement_controller import MovementController
from flight.pixhawk_connection import PixhawkConnection
from flight.telemetry import TelemetryStore
from mission.mission_manager import MissionManager
from mission.mission_states import MissionState
from mission.qr_payload_parser import QrRuleConfig
from mission.result_logger import ResultLogger
from mission.start_button import StartButtonListener
from mission.web_gcs import WebGcsServer, parse_geofence_payload
from navigation.boundary_manager import BoundaryManager, load_boundary_definition
from navigation.geo import GeoOrigin
from navigation.grid_geofence import (
    GridGeofenceError,
    cells_to_outer_polygon_ne,
    grid_cells_to_boundary_definition,
    validate_grid_cells,
)
from tests.test_movement_controller import RecordingSenderMaster
from tests.test_pixhawk_and_telemetry import FakeMavMsg
from tests.test_web_gcs import _http_get_bytes, _http_json
from vision.box_detection import BoxConfirmationTracker


class GridGeofenceUnitTest(unittest.TestCase):
    """Verify topology rules, polygon tracing, 2m safe inward margin, and GPS round-trip."""

    def test_5m_and_10m_rectangles_and_l_u_shapes_convert_cleanly(self) -> None:
        # 5m 4x4 square centered at origin: rows -2..1, cols -2..1 -> 20m x 20m
        cells_5m = [[r, c] for r in range(-2, 2) for c in range(-2, 2)]
        bdef_5 = grid_cells_to_boundary_definition(cells_5m, 5.0, GeoOrigin(17.2830574, 78.5529811))
        self.assertEqual(bdef_5.shape, "polygon")
        self.assertEqual(len(bdef_5.polygon_vertices_gps), 4)
        self.assertIsNotNone(bdef_5.grid_meta)
        bm_5 = BoundaryManager(bdef_5, margin_m=2.0, origin=GeoOrigin(17.2830574, 78.5529811))
        self.assertTrue(bm_5.is_inside_safe(0.0, 0.0))
        self.assertFalse(bm_5.is_inside_safe(9.0, 0.0))  # within 2m of N=10m edge

        # 10m U-shape: bottom row r=0 c=0..3, left leg r=1..2 c=0, right leg r=1..2 c=3
        u_cells = [[0, 0], [0, 1], [0, 2], [0, 3], [1, 0], [2, 0], [1, 3], [2, 3]]
        cset = validate_grid_cells(u_cells, 10.0)
        poly_ne = cells_to_outer_polygon_ne(cset, 10.0)
        self.assertEqual(len(poly_ne), 8)
        bdef_u = grid_cells_to_boundary_definition(u_cells, 10.0, GeoOrigin(17.2830574, 78.5529811))
        bm_u = BoundaryManager(bdef_u, margin_m=2.0, origin=GeoOrigin(17.2830574, 78.5529811))
        self.assertTrue(bm_u.is_inside_safe(5.0, 5.0))
        self.assertFalse(bm_u.is_inside_safe(20.0, 20.0))  # inside bay of U, outside polygon
        step_prev, pts_prev = bm_u.safe_preview_grid()
        self.assertGreater(step_prev, 0.0)
        self.assertGreater(len(pts_prev), 0)

    def test_rejects_disconnected_holes_and_pinch_corners(self) -> None:
        # Disconnected islands
        with self.assertRaises(GridGeofenceError) as ctx1:
            validate_grid_cells([[0, 0], [0, 1], [2, 2], [2, 3]], 5.0)
        self.assertIn("disconnected", str(ctx1.exception).lower())

        # 3x3 ring with center [1,1] missing (interior hole)
        ring = [[r, c] for r in range(3) for c in range(3) if not (r == 1 and c == 1)]
        with self.assertRaises(GridGeofenceError) as ctx2:
            validate_grid_cells(ring, 5.0)
        self.assertIn("hole", str(ctx2.exception).lower())

        # Diagonal corner pinch (cannot form a single hole-free 4-connected polygon)
        with self.assertRaises(GridGeofenceError):
            validate_grid_cells([[0, 0], [1, 1]], 5.0)

    def test_parse_payload_works_without_tiles_or_gps(self) -> None:
        cells = [[r, c] for r in range(-2, 2) for c in range(-2, 2)]
        bdef, orig = parse_geofence_payload({"shape": "grid_cells", "cell_size_m": 5, "cells": cells})
        self.assertEqual(bdef.shape, "polygon")
        self.assertEqual(orig, GeoOrigin(0.0, 0.0))
        assert bdef.grid_meta is not None
        self.assertEqual(bdef.grid_meta["cell_size_m"], 5.0)


class GridGeofenceIntegrationTest(unittest.TestCase):
    """Verify persistence, no-tile workflow, armed lock, and Start Mission outside-fence block."""

    def setUp(self) -> None:
        base = load_settings("config/settings.json")
        self.mav_cfg = dataclasses.replace(base.mavlink, port="udp:127.0.0.1:14550", heartbeat_timeout_s=2.0)
        self.safety_cfg = dataclasses.replace(
            base.safety,
            max_horizontal_speed_mps=4.0,
            max_vertical_speed_mps=1.5,
            min_altitude_m=2.0,
            max_altitude_m=20.0,
            min_battery_remaining_pct=20,
        )
        self.ctrl_cfg = dataclasses.replace(base.control, command_hz=10.0)
        self.nav_cfg = dataclasses.replace(
            base.navigation,
            boundary_margin_m=2.0,
            search_altitude_m=5.0,
            search_speed_mps=2.0,
        )
        self.settings = dataclasses.replace(
            base,
            mavlink=self.mav_cfg,
            safety=self.safety_cfg,
            control=self.ctrl_cfg,
            navigation=self.nav_cfg,
        )
        self.master = RecordingSenderMaster()
        self.master.enqueue(
            FakeMavMsg("HEARTBEAT", src_sys=1, src_comp=1, type=2, autopilot=3, base_mode=0, custom_mode=0, system_status=3)
        )
        self.conn = PixhawkConnection(self.mav_cfg, connection_factory=lambda *_: self.master)
        self.conn.connect()
        self.conn.wait_for_heartbeat(timeout_s=0.5)
        self.store = TelemetryStore(target_system=1)

    def tearDown(self) -> None:
        self.conn.close()

    def _push_telem(
        self,
        *,
        mode: str = "STABILIZE",
        armed: bool = False,
        alt_m: float = 0.0,
        north_m: float = 0.0,
        east_m: float = 0.0,
        with_gps_fix: bool = True,
    ) -> None:
        modes = {"STABILIZE": 0, "GUIDED": 4, "LOITER": 5}
        self.store.handle_message(
            FakeMavMsg("HEARTBEAT", src_sys=1, type=2, autopilot=3, base_mode=0x80 if armed else 0, custom_mode=modes[mode], system_status=4)
        )
        self.store.handle_message(
            FakeMavMsg(
                "GPS_RAW_INT",
                fix_type=3 if with_gps_fix else 0,
                lat=172830574 if with_gps_fix else 0,
                lon=785529811 if with_gps_fix else 0,
                alt=500000,
                eph=100,
                epv=150,
                satellites_visible=10 if with_gps_fix else 0,
            )
        )
        self.store.handle_message(
            FakeMavMsg("LOCAL_POSITION_NED", time_boot_ms=2000, x=north_m, y=east_m, z=-alt_m, vx=0, vy=0, vz=0)
        )
        self.store.handle_message(
            FakeMavMsg(
                "GLOBAL_POSITION_INT",
                time_boot_ms=2000,
                lat=172830574 if with_gps_fix else 0,
                lon=785529811 if with_gps_fix else 0,
                alt=500000,
                relative_alt=int(alt_m * 1000),
                vx=0,
                vy=0,
                vz=0,
                hdg=0,
            )
        )
        self.store.handle_message(
            FakeMavMsg("ATTITUDE", time_boot_ms=2000, roll=0.0, pitch=0.0, yaw=0.0, rollspeed=0.0, pitchspeed=0.0, yawspeed=0.0)
        )
        self.store.handle_message(
            FakeMavMsg("EKF_STATUS_REPORT", flags=1 | 2 | 4 | 8 | 16 | 32, velocity_variance=0.01, pos_horiz_variance=0.01, pos_vert_variance=0.01, compass_variance=0.01, terrain_alt_variance=0.0)
        )
        self.store.handle_message(
            FakeMavMsg("SYS_STATUS", voltage_battery=12000, current_battery=100, battery_remaining=90, load=200, drop_rate_comm=0, errors_comm=0)
        )

    def test_grid_cells_default_ui_persistence_no_tiles_and_outside_fence_start_refusal(self) -> None:
        # Initially no GPS fix & zero tiles directory
        self._push_telem(mode="STABILIZE", armed=False, alt_m=0.0, with_gps_fix=False)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            boundary_path = root / "boundary.json"
            proj = dataclasses.replace(
                self.settings.project,
                boundary_config=boundary_path,
                qr_rule_config=root / "qr_rule.json",
            )
            mis = dataclasses.replace(self.settings.mission, results_dir=root / "results", recorder_enabled=False)
            log_cfg = dataclasses.replace(self.settings.logging, log_dir=root / "logs")
            settings = dataclasses.replace(self.settings, project=proj, mission=mis, logging=log_cfg)

            movement = MovementController(
                self.conn,
                self.store,
                self.safety_cfg,
                self.ctrl_cfg,
                self.mav_cfg,
                boundary=None,
                allow_pending_boundary=True,
            )
            fake_cam = mock.MagicMock()
            fake_cam.is_open = True
            btn = StartButtonListener(mis, simulate_only=True)
            mgr = MissionManager(
                settings=settings,
                telemetry=self.store,
                movement=movement,
                boundary=None,
                search_planner=None,
                camera=fake_cam,
                box_detector=mock.MagicMock(),
                box_tracker=BoxConfirmationTracker(3, 5, 90.0),
                qr_scanner=mock.MagicMock(),
                qr_rule=QrRuleConfig(r"^(\d{2})$", 1, True, "12"),
                start_button=btn,
                result_logger=ResultLogger(root / "results", image_encoder=lambda *_: b"JPG"),
                lock_path=root / "mission.lock",
                allow_pending_boundary=True,
            )
            self.assertEqual(mgr.step(), MissionState.SELF_CHECK)

            gcs = WebGcsServer(mgr, mis, host="127.0.0.1", port=0, tiles_dir=root / "no_tiles")
            gcs.start()
            try:
                addr = gcs.server_address
                assert addr is not None
                base_url = f"http://127.0.0.1:{addr[1]}"

                h_code, h_bytes = _http_get_bytes(f"{base_url}/")
                self.assertEqual(h_code, 200)
                html = h_bytes.decode("utf-8")
                self.assertIn('id="tabGridCells" class="tab-btn active"', html)
                self.assertIn("activeTab = 'grid_cells'", html)
                self.assertNotIn("http://", html)
                self.assertNotIn("https://", html)

                # Invalid disconnected grid rejected cleanly with 400
                bad_code, bad_res = _http_json(
                    f"{base_url}/api/geofence",
                    {"shape": "grid_cells", "cell_size_m": 5, "cells": [[0, 0], [3, 3]]},
                )
                self.assertEqual(bad_code, 400)
                self.assertFalse(bad_res["ok"])
                self.assertIn("disconnected", bad_res["error"].lower())

                # Valid 5m cells saved cleanly even with ZERO tiles & NO GPS
                cells = [[r, c] for r in range(-2, 3) for c in range(-2, 3)]  # N in [-10,15], E in [-10,15]
                ok_code, ok_res = _http_json(
                    f"{base_url}/api/geofence",
                    {"shape": "grid_cells", "cell_size_m": 5, "cells": cells},
                )
                self.assertEqual(ok_code, 200, ok_res)
                self.assertTrue(ok_res["ok"])

                # Reload saved fence from disk & verify grid_meta persisted
                reloaded = load_boundary_definition(boundary_path)
                self.assertEqual(reloaded.shape, "polygon")
                self.assertIsNotNone(reloaded.grid_meta)
                assert reloaded.grid_meta is not None
                self.assertEqual(reloaded.grid_meta["cell_size_m"], 5.0)
                self.assertEqual(len(reloaded.grid_meta["cells"]), len(cells))

                # GPS locks -> EKF realigns on SELF_CHECK -> READY
                self._push_telem(mode="STABILIZE", armed=False, alt_m=0.0, north_m=40.0, east_m=0.0, with_gps_fix=True)
                self.assertEqual(mgr.step(), MissionState.READY)

                # Arm & climb OUTSIDE the geofence (north_m=40.0) -> AWAIT_START, Start Mission MUST BE REFUSED
                self._push_telem(mode="GUIDED", armed=True, alt_m=5.0, north_m=40.0, east_m=0.0, with_gps_fix=True)
                mgr.step()  # READY -> ARMED
                mgr.step()  # ARMED -> AWAIT_START
                self.assertEqual(mgr.state, MissionState.AWAIT_START)

                _, snap_out = _http_json(f"{base_url}/api/status")
                self.assertFalse(snap_out["map"]["drone_inside_safe"])
                self.assertFalse(snap_out["allowed_commands"]["start_mission"])
                self.assertIsNotNone(snap_out["map"]["safe_preview"])

                # Armed geofence edits MUST fail with 409
                arm_code, _ = _http_json(
                    f"{base_url}/api/geofence",
                    {"shape": "grid_cells", "cell_size_m": 5, "cells": cells},
                )
                self.assertEqual(arm_code, 409)

                # Clicking Start Mission / holding start button outside safe fence MUST refuse
                command_url = f"{base_url}/api/command"
                code, rejection = _http_json(command_url, {"command": "start_mission"})
                self.assertEqual(code, 409)
                self.assertIn("outside safe geofence", rejection["message"])
                btn.trigger_simulated_hold()
                self.assertEqual(mgr.step(), MissionState.AWAIT_START)
                self.assertIn("outside safe geofence", mgr.status_reason.lower())

                # Fly drone inside safe fence (north_m=2.0, east_m=2.0) -> Start Mission allowed & succeeds!
                self._push_telem(mode="GUIDED", armed=True, alt_m=5.0, north_m=2.0, east_m=2.0, with_gps_fix=True)
                _, snap_in = _http_json(f"{base_url}/api/status")
                self.assertTrue(snap_in["map"]["drone_inside_safe"])
                self.assertTrue(snap_in["allowed_commands"]["start_mission"])

                self.assertEqual(_http_json(command_url, {"command": "start_mission"})[0], 200)
                self.assertTrue(_http_json(f"{base_url}/api/status")[1]["start_pending"])
                self.assertEqual(mgr.step(), MissionState.SEARCHING)
                _, started = _http_json(f"{base_url}/api/status")
                self.assertFalse(started["start_pending"])
                self.assertIn("accepted", started["start_result"])
                self.assertTrue(started["flight_metrics"]["timer_active"])
            finally:
                gcs.stop()


if __name__ == "__main__":
    unittest.main()
