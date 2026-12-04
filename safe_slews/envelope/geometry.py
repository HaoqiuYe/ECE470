"""
Pointing (keep-out cone) geometry.

A cone j is given by a unit world direction s_j and a half-angle gamma_j.
With a body-fixed unit sensor axis b, the sensor points along d = R b in the
world frame.  The pointing constraint is

    s_j^T R b <= cos(gamma_j)        (sensor stays outside cone j).

The clearance of cone j is  angle(R b, s_j) - gamma_j  (radians); it is
positive when the constraint holds.
"""
import numpy as np


def sensor_direction(R, b):
    """World-frame sensor direction d = R b."""
    return R @ b


def cone_clearances(R, b, cone_axes, cone_cos, cone_half_angles):
    """Clearance (rad) for every cone at attitude R.

    cone_axes: (m, 3) unit vectors; cone_cos: (m,) cos(half angles);
    cone_half_angles: (m,) half angles.
    """
    if len(cone_axes) == 0:
        return np.zeros(0)
    d = R @ b
    c = np.clip(cone_axes @ d, -1.0, 1.0)
    return np.arccos(c) - cone_half_angles


def violates(R, b, cone_axes, cone_cos):
    """True if the sensor is strictly inside any cone."""
    if len(cone_axes) == 0:
        return False
    d = R @ b
    return bool(np.any(cone_axes @ d > cone_cos))


def cone_boundary(axis, half_angle, n=181):
    """Points on the boundary circle of a cone, as unit vectors (n, 3)."""
    s = np.asarray(axis, float)
    s = s / np.linalg.norm(s)
    a = np.array([1.0, 0.0, 0.0]) if abs(s[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(s, a)
    u /= np.linalg.norm(u)
    v = np.cross(s, u)
    phi = np.linspace(0.0, 2.0 * np.pi, n)
    return (np.cos(half_angle) * s[None, :]
            + np.sin(half_angle) * (np.cos(phi)[:, None] * u[None, :]
                                    + np.sin(phi)[:, None] * v[None, :]))
