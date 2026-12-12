"""Local tangent-plane geodesy converting WGS84 GPS coordinates to North/East metres.

Uses WGS84 ellipsoid meridional and prime-vertical radii of curvature at the
reference origin so local ``(north_m, east_m)`` coordinates align cleanly with
ArduPilot ``LOCAL_POSITION_NED`` over any competition flight area.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# WGS84 ellipsoid parameters & IUGG mean Earth radius
_WGS84_A_M = 6378137.0
_WGS84_F = 1.0 / 298.257223563
_WGS84_E2 = _WGS84_F * (2.0 - _WGS84_F)
_MEAN_EARTH_RADIUS_M = 6371008.8


@dataclass(frozen=True)
class GeoOrigin:
    """Reference GPS origin where local (north_m, east_m) = (0.0, 0.0)."""

    lat_deg: float
    lon_deg: float
    alt_m: float = 0.0

    def __post_init__(self) -> None:
        validate_lat_lon(self.lat_deg, self.lon_deg)
        if abs(self.lat_deg) >= 89.9:
            raise ValueError("GeoOrigin latitude must be between -89.9 and +89.9 degrees.")


@dataclass(frozen=True)
class LocalPointNE:
    """2D local horizontal coordinate in metres (North, East)."""

    north_m: float
    east_m: float


def validate_lat_lon(lat_deg: float, lon_deg: float) -> None:
    """Validate finite WGS84 latitude and longitude degrees."""
    if not (math.isfinite(lat_deg) and math.isfinite(lon_deg)):
        raise ValueError(f"Coordinates must be finite numbers, got ({lat_deg}, {lon_deg}).")
    if not (-90.0 <= lat_deg <= 90.0):
        raise ValueError(f"Latitude {lat_deg} out of valid range [-90, 90].")
    if not (-180.0 <= lon_deg <= 180.0):
        raise ValueError(f"Longitude {lon_deg} out of valid range [-180, 180].")


def _wgs84_radii_m(lat_deg: float) -> tuple[float, float]:
    """Return (meridional_M, prime_vertical_N) radii in metres at ``lat_deg``."""
    lat_rad = math.radians(lat_deg)
    sin_lat = math.sin(lat_rad)
    w = math.sqrt(1.0 - _WGS84_E2 * sin_lat * sin_lat)
    m_radius = _WGS84_A_M * (1.0 - _WGS84_E2) / (w ** 3)
    n_radius = _WGS84_A_M / w
    return m_radius, n_radius


def gps_to_local_ne(lat_deg: float, lon_deg: float, origin: GeoOrigin) -> LocalPointNE:
    """Convert WGS84 ``(lat_deg, lon_deg)`` to local ``(north_m, east_m)`` from ``origin``."""
    validate_lat_lon(lat_deg, lon_deg)
    m_rad, n_rad = _wgs84_radii_m(origin.lat_deg)
    dlat_rad = math.radians(lat_deg - origin.lat_deg)
    # Shortest angular longitude wrap in [-180, 180]
    dlon_deg = ((lon_deg - origin.lon_deg + 180.0) % 360.0) - 180.0
    dlon_rad = math.radians(dlon_deg)

    north_m = dlat_rad * m_rad
    east_m = dlon_rad * n_rad * math.cos(math.radians(origin.lat_deg))
    return LocalPointNE(north_m=north_m, east_m=east_m)


def local_ne_to_gps(north_m: float, east_m: float, origin: GeoOrigin) -> tuple[float, float]:
    """Convert local ``(north_m, east_m)`` back to WGS84 ``(lat_deg, lon_deg)``."""
    if not (math.isfinite(north_m) and math.isfinite(east_m)):
        raise ValueError("Local coordinates must be finite numbers.")
    m_rad, n_rad = _wgs84_radii_m(origin.lat_deg)
    cos_lat = math.cos(math.radians(origin.lat_deg))
    lat_deg = origin.lat_deg + math.degrees(north_m / m_rad)
    lon_deg = origin.lon_deg + math.degrees(east_m / (n_rad * cos_lat))
    # Normalize longitude into [-180, 180]
    lon_deg = ((lon_deg + 180.0) % 360.0) - 180.0
    return (lat_deg, lon_deg)


def distance_ne_m(p1: LocalPointNE, p2: LocalPointNE) -> float:
    """Euclidean horizontal distance in metres between two local NE points."""
    return math.hypot(p2.north_m - p1.north_m, p2.east_m - p1.east_m)


def bearing_rad(p1: LocalPointNE, p2: LocalPointNE) -> float:
    """Clockwise bearing from North in radians [0, 2*pi) from ``p1`` to ``p2``."""
    angle = math.atan2(p2.east_m - p1.east_m, p2.north_m - p1.north_m)
    return angle % (2.0 * math.pi)


def haversine_distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle surface distance in metres between two WGS84 points."""
    validate_lat_lon(lat1, lon1)
    validate_lat_lon(lat2, lon2)
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(((lon2 - lon1 + 180.0) % 360.0) - 180.0)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * (math.sin(dl / 2.0) ** 2)
    return 2.0 * _MEAN_EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(a)))


def estimate_ekf_origin(
    lat_deg: float,
    lon_deg: float,
    north_m: float,
    east_m: float,
) -> GeoOrigin:
    """Recover ArduPilot EKF (0, 0) GeoOrigin given current GPS and LOCAL_POSITION_NED."""
    validate_lat_lon(lat_deg, lon_deg)
    origin_lat, origin_lon = local_ne_to_gps(-north_m, -east_m, GeoOrigin(lat_deg, lon_deg))
    return GeoOrigin(origin_lat, origin_lon)
