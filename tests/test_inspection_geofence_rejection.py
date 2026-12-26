"""Regression tests for Proposed Correction #1 (infeasible inspection orbit != FAILSAFE/LAND)."""

from __future__ import annotations

from unittest import mock

import pytest

from core.config_loader import load_settings
from mission import inspection
from navigation.geo import LocalPointNE


def test_case_a_063m_clearance_raises_geometry_error_not_generic_error() -> None:
    settings = load_settings("config/settings.json")
    fence = mock.MagicMock()
    fence.signed_margin_distance_m.return_value = 0.63
    here = LocalPointNE(0.0, 0.0)
    center = LocalPointNE(1.0, 0.0)

    with pytest.raises(inspection.InspectionGeometryError) as exc_info:
        inspection.approach(settings, fence, here, center)

    assert exc_info.value.inner_clearance_m == pytest.approx(0.63)
    assert exc_info.value.required_clearance_m == pytest.approx(6.25)
    assert "0.63m" in str(exc_info.value)
    assert "6.25m" in str(exc_info.value)


def test_case_b_exact_625m_boundary_is_accepted_by_clearance_check() -> None:
    settings = load_settings("config/settings.json")
    fence = mock.MagicMock()
    fence.signed_margin_distance_m.return_value = 6.25
    fence.is_segment_safe.return_value = True
    here = LocalPointNE(-8.0, 0.0)
    center = LocalPointNE(0.0, 0.0)

    goal = inspection.approach(settings, fence, here, center)
    assert goal is not None


def test_case_c_sufficient_clearance_proceeds_normally() -> None:
    settings = load_settings("config/settings.json")
    fence = mock.MagicMock()
    fence.signed_margin_distance_m.return_value = 9.0
    fence.is_segment_safe.return_value = True
    here = LocalPointNE(-8.0, 0.0)
    center = LocalPointNE(0.0, 0.0)

    goal = inspection.approach(settings, fence, here, center)
    assert abs(goal.north_m - (-settings.inspection.standoff_m)) < 0.05


def test_case_d_mission_manager_rejects_063m_without_land_or_failsafe() -> None:
    import inspect
    from mission.mission_manager import MissionManager

    src_rej = inspect.getsource(MissionManager._reject_infeasible_inspection)
    assert "request_land" not in src_rej
    assert "_enter_failsafe" not in src_rej
    assert "INSPECTION_REJECTED" in src_rej
    assert "INSP_MANUAL_REVIEW" in src_rej
    assert "self._inspection_rejected_info =" in src_rej
    assert "self._remote_hold_active = True" not in src_rej

    # Verify blanket handler in step() still routes unexpected exceptions to _enter_failsafe
    src_step = inspect.getsource(MissionManager.step)
    assert "self._enter_failsafe(str(exc))" in src_step


def test_case_e_unexpected_exception_is_not_inspection_geometry_error() -> None:
    err = RuntimeError("unexpected programming bug")
    assert not isinstance(err, inspection.InspectionGeometryError)
    val_err = ValueError("other value error")
    assert not isinstance(val_err, inspection.InspectionGeometryError)
