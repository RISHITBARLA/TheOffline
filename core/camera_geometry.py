"""Pinhole ray rotations shared by the detector, planner and offline experiments.

Signed mount tilt from nadir in degrees, vehicle Euler angles in radians.
Camera vectors are (image right, image down, optical forward). Body vectors
are FRD. Local world vectors are NED. Height is positive *above* a plane.
"""
import math


def tilt_from_depression(degrees):
    """Forward-facing mounts only. A horizontal optical axis is unusable."""
    if isinstance(degrees, bool) or not isinstance(degrees, (int, float)) or not 0 < degrees <= 90:
        raise ValueError("Forward camera depression must be in (0, 90] degrees")
    return 90.0 - degrees


def depression_from_tilt(tilt_deg):
    if not -90 < tilt_deg < 90:
        raise ValueError("Invalid tilt from nadir")
    return 90.0 - abs(tilt_deg)


def axis_range(height_above_target_m, tilt_deg):
    if not math.isfinite(height_above_target_m) or height_above_target_m <= 0:
        raise ValueError("Positive height above the target plane required")
    depression_from_tilt(tilt_deg)
    return height_above_target_m * math.tan(math.radians(tilt_deg))


def top_scale(width, height, hfov_deg, vfov_deg, tilt_deg):
    """Nominal shorter image axis px/m at one metre over a horizontal target.

    First-order pinhole approximation at the principal point for an axis-aligned
    square. Divide by height over the top. Prefer observed edges in a real crop.
    """
    depression_from_tilt(tilt_deg)
    cosine = math.cos(math.radians(tilt_deg))
    fx = width / (2*math.tan(math.radians(hfov_deg/2)))
    fy = height / (2*math.tan(math.radians(vfov_deg/2)))
    return min(fx*cosine, fy*cosine**2)


def _rotate(x, y, a):
    c, s = math.cos(a), math.sin(a)
    return c*x - s*y, s*x + c*y


def body_to_world(vector, attitude):
    """Intrinsic yaw, pitch, roll of FRD body relative to NED."""
    x, y, z = vector
    roll, pitch, yaw = attitude
    y, z = _rotate(y, z, roll)
    z, x = _rotate(z, x, pitch)
    x, y = _rotate(x, y, yaw)
    return x, y, z


def world_to_body(vector, attitude):
    x, y, z = vector
    roll, pitch, yaw = attitude
    x, y = _rotate(x, y, -yaw)
    z, x = _rotate(z, x, -pitch)
    y, z = _rotate(y, z, -roll)
    return x, y, z


def camera_to_body(vector, tilt_deg, yaw_deg=0., roll_deg=0.):
    """Mount roll about optical axis, tilt about body right, then yaw about down."""
    u, v, depth = vector
    u, v = _rotate(u, v, math.radians(roll_deg))
    return body_to_world((-v, u, depth), (0., math.radians(tilt_deg), math.radians(yaw_deg)))


def body_to_camera(vector, tilt_deg, yaw_deg=0., roll_deg=0.):
    f, r, d = world_to_body(vector, (0., math.radians(tilt_deg), math.radians(yaw_deg)))
    u, v = _rotate(r, -f, -math.radians(roll_deg))
    return u, v, d


def effective_depression(tilt_deg, yaw_deg, attitude):
    n, e, down = body_to_world(camera_to_body((0, 0, 1), tilt_deg, yaw_deg), attitude)
    return math.degrees(math.atan2(down, math.hypot(n, e)))
