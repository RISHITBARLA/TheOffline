"""Automated tests for Phase 3 multi-object survey, geolocation, evidence retention & revisit planner."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from mission.object_registry import (
    CAT_FLIGHT_HAZARD,
    CAT_INSPECTION_TARGET,
    CAT_UNKNOWN_OBJECT,
    EvidenceArchive,
    INSP_COMPLETE,
    INSP_MANUAL_REVIEW,
    INSP_NEEDS_REVISIT,
    INSP_SKIPPED_HAZARD,
    MultiObjectRegistry,
    QR_NEEDS_REVISIT,
    QR_NOT_FOUND,
    QR_VERIFIED,
    RevisitPlanner,
    estimate_object_ground_position,
)
from vision.qr_burst_pipeline import CircularQrPhotoBuffer, QR_BUFFER_CAPACITY


def test_camera_to_ground_geolocation_and_uncertainty() -> None:
    g_calib = estimate_object_ground_position(
        drone_north_m=10.0,
        drone_east_m=20.0,
        drone_alt_agl_m=4.0,
        body_forward_m=3.0,
        body_right_m=0.0,
        drone_yaw_deg=0.0,
        drone_lat=17.2830574,
        drone_lon=78.5529811,
        gps_hdop=1.0,
        camera_pitch_deg=62.0,
        calibration_is_nominal=False,
    )
    g_nom = estimate_object_ground_position(
        drone_north_m=10.0,
        drone_east_m=20.0,
        drone_alt_agl_m=4.0,
        body_forward_m=3.0,
        body_right_m=0.0,
        drone_yaw_deg=0.0,
        gps_hdop=1.0,
        camera_pitch_deg=62.0,
        calibration_is_nominal=True,
    )
    assert abs(g_calib.local_north_m - 13.0) < 0.01
    assert abs(g_calib.local_east_m - 20.0) < 0.01
    assert g_calib.latitude is not None and g_calib.latitude > 17.2830574
    assert g_nom.uncertainty_m > g_calib.uncertainty_m


def test_multi_object_deduplication_and_persistence_across_ring_buffer_overwrite() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        buf = CircularQrPhotoBuffer(root / "ring", capacity=QR_BUFFER_CAPACITY)
        buf.start_session("mission_001", "survey_001")
        archive = EvidenceArchive(root / "evidence")
        reg = MultiObjectRegistry(root / "registry.json", match_radius_m=1.2, evidence_archive=archive)

        # Register 3 distinct objects
        m1 = buf.write_photo(np.full((48, 48, 3), 20, np.uint8))
        assert m1 is not None
        g1 = estimate_object_ground_position(
            drone_north_m=0, drone_east_m=0, drone_alt_agl_m=4, body_forward_m=2, body_right_m=0, drone_yaw_deg=0
        )
        r1 = reg.register_detection(object_class="box", category=CAT_INSPECTION_TARGET, confidence=0.82, ground=g1, image_path=m1.file_path)
        # Repeat detection near obj_001 -> must deduplicate to same ID
        g1_repeat = estimate_object_ground_position(
            drone_north_m=0, drone_east_m=0, drone_alt_agl_m=4, body_forward_m=2.3, body_right_m=0.2, drone_yaw_deg=0
        )
        r1_again = reg.register_detection(object_class="box", category=CAT_INSPECTION_TARGET, confidence=0.88, ground=g1_repeat)
        assert r1_again.object_id == r1.object_id
        assert r1_again.detection_count == 2

        # Separate box requiring revisit (must preserve evidence outside rolling buffer!)
        m4 = buf.write_photo(np.full((48, 48, 3), 80, np.uint8))
        assert m4 is not None
        g2 = estimate_object_ground_position(
            drone_north_m=0, drone_east_m=0, drone_alt_agl_m=4, body_forward_m=8, body_right_m=5, drone_yaw_deg=0
        )
        r2 = reg.register_detection(object_class="box", category=CAT_INSPECTION_TARGET, confidence=0.75, ground=g2, image_path=m4.file_path)
        assert r2.object_id != r1.object_id

        reg.update_qr_result(r1.object_id, qr_status=QR_VERIFIED, decoded_payload="12", evidence_source_path=m1.file_path)
        reg.update_qr_result(r2.object_id, qr_status=QR_NEEDS_REVISIT, qr_candidate_confidence=0.68, evidence_source_path=m4.file_path)

        # Flight hazard must never become an inspection target
        g_haz = estimate_object_ground_position(
            drone_north_m=0, drone_east_m=0, drone_alt_agl_m=4, body_forward_m=-6, body_right_m=-4, drone_yaw_deg=0
        )
        r_haz = reg.register_detection(object_class="tree", category=CAT_FLIGHT_HAZARD, confidence=0.90, ground=g_haz)
        assert r_haz.inspection_status == INSP_SKIPPED_HAZARD

        # Overwrite entire 30-slot ring buffer with 40 new photos (slots 1..10 overwritten)
        for i in range(40):
            assert buf.write_photo(np.full((48, 48, 3), (120 + i) % 255, np.uint8)) is not None

        # Reload registry from disk -> identities & archived evidence must survive completely
        reg_reloaded = MultiObjectRegistry(root / "registry.json", evidence_archive=archive)
        assert reg_reloaded.get(r1.object_id).qr_status == QR_VERIFIED
        assert reg_reloaded.get(r1.object_id).inspection_status == INSP_COMPLETE
        r2_rel = reg_reloaded.get(r2.object_id)
        assert r2_rel.qr_status == QR_NEEDS_REVISIT
        assert r2_rel.evidence_reference is not None
        assert Path(r2_rel.evidence_reference).is_file()


def test_revisit_planner_respects_safety_battery_uncertainty_hazards_and_retries() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        reg = MultiObjectRegistry(Path(tmp) / "reg.json")
        g_good = estimate_object_ground_position(
            drone_north_m=0, drone_east_m=0, drone_alt_agl_m=3, body_forward_m=2, body_right_m=0,
            drone_yaw_deg=0, gps_hdop=0.8, calibration_is_nominal=False,
        )
        r_target = reg.register_detection(object_class="box", category=CAT_INSPECTION_TARGET, confidence=0.8, ground=g_good)
        reg.update_qr_result(r_target.object_id, qr_status=QR_NEEDS_REVISIT, qr_candidate_confidence=0.72)

        r_haz = reg.register_detection(object_class="pole", category=CAT_FLIGHT_HAZARD, confidence=0.95, ground=g_good)
        assert r_haz.inspection_status == INSP_SKIPPED_HAZARD

        r_no_qr = reg.register_detection(object_class="unknown", category=CAT_UNKNOWN_OBJECT, confidence=0.5, ground=g_good)
        reg.update_qr_result(r_no_qr.object_id, qr_status=QR_NOT_FOUND)
        assert r_no_qr.inspection_status == INSP_COMPLETE

        planner = RevisitPlanner(max_retries=2, max_uncertainty_m=3.0, min_battery_pct=35.0)
        assert planner.select_next(reg, navigation_ready=False, battery_pct=80.0).revisit_requested is False
        assert planner.select_next(reg, navigation_ready=True, battery_pct=20.0).revisit_requested is False

        dec = planner.select_next(reg, navigation_ready=True, battery_pct=80.0)
        assert dec.revisit_requested is True
        assert dec.object_id == r_target.object_id

        # Exhaust retry bound -> transitions cleanly to MANUAL_REVIEW
        reg.update_qr_result(r_target.object_id, qr_status=QR_NEEDS_REVISIT, increment_retry=True)
        reg.update_qr_result(r_target.object_id, qr_status=QR_NEEDS_REVISIT, increment_retry=True)
        assert planner.select_next(reg, navigation_ready=True, battery_pct=80.0).revisit_requested is False
        assert reg.get(r_target.object_id).inspection_status == INSP_MANUAL_REVIEW
