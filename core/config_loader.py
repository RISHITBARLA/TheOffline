"""Configuration loading and validation utilities.

All configuration files live in ``config/`` and use standard JSON. Paths in config
are resolved relative to the project root so the same codebase works cleanly on
the Raspberry Pi without any OS-specific path assumptions.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class ConfigError(Exception):
    """Raised when a configuration file is missing, malformed, or invalid."""


def get_project_root() -> Path:
    """Return the root directory of the autonomous_drone repository."""
    return Path(__file__).resolve().parent.parent


def resolve_project_path(raw_path: str | Path, project_root: Path | None = None) -> Path:
    """Resolve a relative path against the project root using POSIX-safe Path ops."""
    root = project_root if project_root is not None else get_project_root()
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    return (root / candidate).resolve()


def load_json_file(path: Path) -> dict[str, Any]:
    """Load and parse a JSON object from ``path`` with explicit error context."""
    if not path.exists():
        raise ConfigError(f"Configuration file not found: {path}")
    try:
        raw_text = path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except OSError as exc:
        raise ConfigError(f"Unable to read configuration file {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Invalid JSON in {path} (line {exc.lineno}, col {exc.colno}): {exc.msg}") from exc

    if not isinstance(data, dict):
        raise ConfigError(f"Configuration root in {path} must be a JSON object.")
    return data


def _require_section(data: dict[str, Any], name: str, path: Path) -> dict[str, Any]:
    section = data.get(name)
    if not isinstance(section, dict):
        raise ConfigError(f"Missing or invalid '{name}' object in {path}.")
    return section


def _require_non_empty_str(section: dict[str, Any], key: str, context: str) -> str:
    value = section.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"'{context}.{key}' must be a non-empty string.")
    return value.strip()


def _require_positive_number(section: dict[str, Any], key: str, context: str) -> float:
    value = section.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ConfigError(f"'{context}.{key}' must be a positive number.")
    return float(value)


def _require_positive_int(section: dict[str, Any], key: str, context: str) -> int:
    value = section.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigError(f"'{context}.{key}' must be a positive integer.")
    return value


def _optional_float(section: dict[str, Any], key: str, context: str) -> float | None:
    value = section.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"'{context}.{key}' must be a number or null.")
    return float(value)


def _optional_int(section: dict[str, Any], key: str, context: str) -> int | None:
    value = section.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"'{context}.{key}' must be an integer or null.")
    return value


@dataclass(frozen=True)
class ProjectConfig:
    """Top-level project metadata and secondary config paths."""

    name: str
    offline_only: bool
    boundary_config: Path
    qr_rule_config: Path
    camera_calib_config: Path


@dataclass(frozen=True)
class LoggingConfig:
    """Logging configuration for offline Raspberry Pi operation."""

    log_dir: Path
    level: str
    console_level: str
    max_bytes: int
    backup_count: int


@dataclass(frozen=True)
class MavlinkConfig:
    """Pixhawk UART/MAVLink connection and telemetry rate configuration."""

    port: str
    baud: int
    source_system: int
    source_component: int
    expected_target_system: int | None
    connect_timeout_s: float
    heartbeat_timeout_s: float
    gcs_heartbeat_hz: float
    read_timeout_s: float
    request_interval_retries: int
    command_ack_timeout_s: float
    telemetry_rates_hz: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class SafetyConfig:
    """Safety limits and mode-guard thresholds (TODO fields may be null until confirmed)."""

    require_guided_mode: bool
    guided_mode_name: str
    max_horizontal_speed_mps: float | None
    max_vertical_speed_mps: float | None
    min_altitude_m: float | None
    max_altitude_m: float | None
    min_battery_voltage_v: float | None
    min_battery_remaining_pct: int | None
    min_gps_fix_type: int
    min_satellites: int
    max_hdop: float


@dataclass(frozen=True)
class CameraConfig:
    """Downward Sony IMX477 camera stream settings."""

    low_res_width: int
    low_res_height: int
    still_width: int
    still_height: int
    sensor_output_size: tuple[int, int] | None
    pixel_format: str
    fps: int
    hfov_deg: float
    vfov_deg: float
    manual_exposure: bool
    exposure_time_us: int | None
    analogue_gain: float | None
    buffer_count: int
    still_buffer_count: int
    frame_queue_size: int
    flip_horizontal: bool
    flip_vertical: bool
    jpeg_quality: int


@dataclass(frozen=True)
class VisionConfig:
    """Vision confirmation, QR decoding, and physical target geometry parameters."""

    qr_size_m: float
    qr_default_modules: int
    qr_min_pixels_per_module: float
    qr_clahe_clip_limit: float
    qr_clahe_tile_grid_size: tuple[int, int]
    qr_upscale_factor: float
    qr_max_upscale_dim: int
    qr_burst_frames: int
    qr_burst_min_votes: int
    confirmation_frames: int
    confirmation_window: int


@dataclass(frozen=True)
class NavigationConfig:
    """Search planning and boundary safety margin parameters."""

    boundary_margin_m: float | None
    search_altitude_m: float | None
    search_speed_mps: float | None
    strip_overlap_ratio: float


@dataclass(frozen=True)
class MissionConfig:
    """Mission loop timing, GPIO button, and local result storage settings."""

    control_loop_hz: float
    start_button_gpio: int
    start_button_hold_s: float
    results_dir: Path
    save_debug_images: bool


@dataclass(frozen=True)
class AppSettings:
    """Complete validated configuration tree loaded from ``config/settings.json``."""

    project_root: Path
    settings_path: Path
    project: ProjectConfig
    logging: LoggingConfig
    mavlink: MavlinkConfig
    safety: SafetyConfig
    camera: CameraConfig
    vision: VisionConfig
    navigation: NavigationConfig
    mission: MissionConfig


def load_settings(
    config_path: str | Path = "config/settings.json",
    project_root: Path | None = None,
) -> AppSettings:
    """Load and validate ``config/settings.json``.

    Args:
        config_path: Path to settings JSON, absolute or relative to ``project_root``.
        project_root: Optional project root override (primarily for tests).

    Returns:
        Validated ``AppSettings`` dataclass.

    Raises:
        ConfigError: If the file cannot be read or contains invalid settings.
    """
    root = (project_root if project_root is not None else get_project_root()).resolve()
    resolved_path = resolve_project_path(config_path, project_root=root)
    raw = load_json_file(resolved_path)

    proj_raw = _require_section(raw, "project", resolved_path)
    log_raw = _require_section(raw, "logging", resolved_path)
    mav_raw = _require_section(raw, "mavlink", resolved_path)
    safe_raw = _require_section(raw, "safety", resolved_path)
    cam_raw = _require_section(raw, "camera", resolved_path)
    vis_raw = _require_section(raw, "vision", resolved_path)
    nav_raw = _require_section(raw, "navigation", resolved_path)
    mis_raw = _require_section(raw, "mission", resolved_path)

    rates_raw = mav_raw.get("telemetry_rates_hz")
    if not isinstance(rates_raw, dict) or not rates_raw:
        raise ConfigError("'mavlink.telemetry_rates_hz' must be a non-empty JSON object.")
    telemetry_rates: dict[str, float] = {}
    for msg_name, rate in rates_raw.items():
        if not isinstance(msg_name, str) or not msg_name.strip():
            raise ConfigError("Keys in 'mavlink.telemetry_rates_hz' must be non-empty message names.")
        if isinstance(rate, bool) or not isinstance(rate, (int, float)) or rate < 0:
            raise ConfigError(f"'mavlink.telemetry_rates_hz.{msg_name}' must be a number >= 0.")
        telemetry_rates[msg_name.strip()] = float(rate)

    offline_only = proj_raw.get("offline_only")
    if not isinstance(offline_only, bool) or not offline_only:
        raise ConfigError("'project.offline_only' must be true (network/cloud calls are prohibited).")

    require_guided = safe_raw.get("require_guided_mode")
    if not isinstance(require_guided, bool) or not require_guided:
        raise ConfigError("'safety.require_guided_mode' must be true per non-negotiable safety rules.")

    manual_exp = cam_raw.get("manual_exposure")
    if not isinstance(manual_exp, bool):
        raise ConfigError("'camera.manual_exposure' must be a boolean.")

    flip_h = cam_raw.get("flip_horizontal", False)
    flip_v = cam_raw.get("flip_vertical", False)
    if not isinstance(flip_h, bool) or not isinstance(flip_v, bool):
        raise ConfigError("'camera.flip_horizontal' and 'camera.flip_vertical' must be booleans.")

    raw_sensor_size = cam_raw.get("sensor_output_size")
    sensor_output_size: tuple[int, int] | None = None
    if raw_sensor_size is not None:
        if (
            not isinstance(raw_sensor_size, list)
            or len(raw_sensor_size) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in raw_sensor_size)
        ):
            raise ConfigError("'camera.sensor_output_size' must be [width, height] of positive integers or null.")
        sensor_output_size = (raw_sensor_size[0], raw_sensor_size[1])

    if manual_exp:
        exp_us = _optional_int(cam_raw, "exposure_time_us", "camera")
        gain = _optional_float(cam_raw, "analogue_gain", "camera")
        if exp_us is None or exp_us <= 0:
            raise ConfigError("'camera.exposure_time_us' must be > 0 when 'camera.manual_exposure' is true.")
        if gain is None or gain <= 0:
            raise ConfigError("'camera.analogue_gain' must be > 0 when 'camera.manual_exposure' is true.")

    save_debug = mis_raw.get("save_debug_images")
    if not isinstance(save_debug, bool):
        raise ConfigError("'mission.save_debug_images' must be a boolean.")

    project_cfg = ProjectConfig(
        name=_require_non_empty_str(proj_raw, "name", "project"),
        offline_only=offline_only,
        boundary_config=resolve_project_path(
            _require_non_empty_str(proj_raw, "boundary_config", "project"), root
        ),
        qr_rule_config=resolve_project_path(
            _require_non_empty_str(proj_raw, "qr_rule_config", "project"), root
        ),
        camera_calib_config=resolve_project_path(
            _require_non_empty_str(proj_raw, "camera_calib_config", "project"), root
        ),
    )

    logging_cfg = LoggingConfig(
        log_dir=resolve_project_path(_require_non_empty_str(log_raw, "log_dir", "logging"), root),
        level=_require_non_empty_str(log_raw, "level", "logging").upper(),
        console_level=_require_non_empty_str(log_raw, "console_level", "logging").upper(),
        max_bytes=_require_positive_int(log_raw, "max_bytes", "logging"),
        backup_count=_require_positive_int(log_raw, "backup_count", "logging"),
    )

    mavlink_cfg = MavlinkConfig(
        port=_require_non_empty_str(mav_raw, "port", "mavlink"),
        baud=_require_positive_int(mav_raw, "baud", "mavlink"),
        source_system=_require_positive_int(mav_raw, "source_system", "mavlink"),
        source_component=_require_positive_int(mav_raw, "source_component", "mavlink"),
        expected_target_system=_optional_int(mav_raw, "expected_target_system", "mavlink"),
        connect_timeout_s=_require_positive_number(mav_raw, "connect_timeout_s", "mavlink"),
        heartbeat_timeout_s=_require_positive_number(mav_raw, "heartbeat_timeout_s", "mavlink"),
        gcs_heartbeat_hz=_require_positive_number(mav_raw, "gcs_heartbeat_hz", "mavlink"),
        read_timeout_s=_require_positive_number(mav_raw, "read_timeout_s", "mavlink"),
        request_interval_retries=_require_positive_int(mav_raw, "request_interval_retries", "mavlink"),
        command_ack_timeout_s=_require_positive_number(mav_raw, "command_ack_timeout_s", "mavlink"),
        telemetry_rates_hz=telemetry_rates,
    )

    safety_cfg = SafetyConfig(
        require_guided_mode=require_guided,
        guided_mode_name=_require_non_empty_str(safe_raw, "guided_mode_name", "safety"),
        max_horizontal_speed_mps=_optional_float(safe_raw, "max_horizontal_speed_mps", "safety"),
        max_vertical_speed_mps=_optional_float(safe_raw, "max_vertical_speed_mps", "safety"),
        min_altitude_m=_optional_float(safe_raw, "min_altitude_m", "safety"),
        max_altitude_m=_optional_float(safe_raw, "max_altitude_m", "safety"),
        min_battery_voltage_v=_optional_float(safe_raw, "min_battery_voltage_v", "safety"),
        min_battery_remaining_pct=_optional_int(safe_raw, "min_battery_remaining_pct", "safety"),
        min_gps_fix_type=_require_positive_int(safe_raw, "min_gps_fix_type", "safety"),
        min_satellites=_require_positive_int(safe_raw, "min_satellites", "safety"),
        max_hdop=_require_positive_number(safe_raw, "max_hdop", "safety"),
    )

    camera_cfg = CameraConfig(
        low_res_width=_require_positive_int(cam_raw, "low_res_width", "camera"),
        low_res_height=_require_positive_int(cam_raw, "low_res_height", "camera"),
        still_width=_require_positive_int(cam_raw, "still_width", "camera"),
        still_height=_require_positive_int(cam_raw, "still_height", "camera"),
        sensor_output_size=sensor_output_size,
        pixel_format=_require_non_empty_str(cam_raw, "pixel_format", "camera"),
        fps=_require_positive_int(cam_raw, "fps", "camera"),
        hfov_deg=_require_positive_number(cam_raw, "hfov_deg", "camera"),
        vfov_deg=_require_positive_number(cam_raw, "vfov_deg", "camera"),
        manual_exposure=manual_exp,
        exposure_time_us=_optional_int(cam_raw, "exposure_time_us", "camera"),
        analogue_gain=_optional_float(cam_raw, "analogue_gain", "camera"),
        buffer_count=_require_positive_int(cam_raw, "buffer_count", "camera"),
        still_buffer_count=_require_positive_int(cam_raw, "still_buffer_count", "camera"),
        frame_queue_size=_require_positive_int(cam_raw, "frame_queue_size", "camera"),
        flip_horizontal=flip_h,
        flip_vertical=flip_v,
        jpeg_quality=_require_positive_int(cam_raw, "jpeg_quality", "camera"),
    )

    raw_tile_grid = vis_raw.get("qr_clahe_tile_grid_size", [8, 8])
    if (
        not isinstance(raw_tile_grid, list)
        or len(raw_tile_grid) != 2
        or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in raw_tile_grid)
    ):
        raise ConfigError("'vision.qr_clahe_tile_grid_size' must be [cols, rows] of positive integers.")

    vision_cfg = VisionConfig(
        qr_size_m=_require_positive_number(vis_raw, "qr_size_m", "vision"),
        qr_default_modules=_require_positive_int(vis_raw, "qr_default_modules", "vision"),
        qr_min_pixels_per_module=_require_positive_number(vis_raw, "qr_min_pixels_per_module", "vision"),
        qr_clahe_clip_limit=_require_positive_number(vis_raw, "qr_clahe_clip_limit", "vision"),
        qr_clahe_tile_grid_size=(raw_tile_grid[0], raw_tile_grid[1]),
        qr_upscale_factor=_require_positive_number(vis_raw, "qr_upscale_factor", "vision"),
        qr_max_upscale_dim=_require_positive_int(vis_raw, "qr_max_upscale_dim", "vision"),
        qr_burst_frames=_require_positive_int(vis_raw, "qr_burst_frames", "vision"),
        qr_burst_min_votes=_require_positive_int(vis_raw, "qr_burst_min_votes", "vision"),
        confirmation_frames=_require_positive_int(vis_raw, "confirmation_frames", "vision"),
        confirmation_window=_require_positive_int(vis_raw, "confirmation_window", "vision"),
    )

    navigation_cfg = NavigationConfig(
        boundary_margin_m=_optional_float(nav_raw, "boundary_margin_m", "navigation"),
        search_altitude_m=_optional_float(nav_raw, "search_altitude_m", "navigation"),
        search_speed_mps=_optional_float(nav_raw, "search_speed_mps", "navigation"),
        strip_overlap_ratio=_require_positive_number(nav_raw, "strip_overlap_ratio", "navigation"),
    )

    mission_cfg = MissionConfig(
        control_loop_hz=_require_positive_number(mis_raw, "control_loop_hz", "mission"),
        start_button_gpio=_require_positive_int(mis_raw, "start_button_gpio", "mission"),
        start_button_hold_s=_require_positive_number(mis_raw, "start_button_hold_s", "mission"),
        results_dir=resolve_project_path(
            _require_non_empty_str(mis_raw, "results_dir", "mission"), root
        ),
        save_debug_images=save_debug,
    )

    return AppSettings(
        project_root=root,
        settings_path=resolved_path,
        project=project_cfg,
        logging=logging_cfg,
        mavlink=mavlink_cfg,
        safety=safety_cfg,
        camera=camera_cfg,
        vision=vision_cfg,
        navigation=navigation_cfg,
        mission=mission_cfg,
    )


def load_secondary_configs(settings: AppSettings) -> dict[str, dict[str, Any]]:
    """Load boundary, QR rule, and camera calibration JSON files without requiring TODOs to be filled yet."""
    return {
        "boundary": load_json_file(settings.project.boundary_config),
        "qr_rule": load_json_file(settings.project.qr_rule_config),
        "camera_calib": load_json_file(settings.project.camera_calib_config),
    }
