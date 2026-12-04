"""
Rotation utilities on SO(3) used by the envelope (and available to students).

Conventions (same as lecture and Modern Robotics):
  * R maps body coordinates to world coordinates:  v_world = R @ v_body.
  * omega is the body angular velocity:  dR/dt = R @ hat(omega).
  * exp_so3(w) = exp([w]) with w = theta * axis  (Rodrigues' formula).
  * log_so3(R) returns w with exp_so3(w) = R and ||w|| = theta in [0, pi].
"""
import numpy as np

_EPS = 1e-12


def hat(w):
    """3-vector -> 3x3 skew-symmetric matrix [w]."""
    w = np.asarray(w, dtype=float)
    return np.array([[0.0, -w[2], w[1]],
                     [w[2], 0.0, -w[0]],
                     [-w[1], w[0], 0.0]])


def vee(W):
    """3x3 skew-symmetric matrix -> 3-vector."""
    return np.array([W[2, 1], W[0, 2], W[1, 0]])


def exp_so3(w):
    """Rodrigues' formula: exp([w]) for a rotation vector w = theta * axis."""
    w = np.asarray(w, dtype=float)
    th = np.linalg.norm(w)
    W = hat(w)
    if th < 1e-8:
        # second-order Taylor expansion
        return np.eye(3) + W + 0.5 * W @ W
    return (np.eye(3) + (np.sin(th) / th) * W
            + ((1.0 - np.cos(th)) / th ** 2) * (W @ W))


def log_so3(R):
    """Matrix logarithm.  Returns w = theta * axis with theta in [0, pi].

    Handles the special cases of Lecture 4 (sin theta = 0):
      theta = 0  -> w = 0
      theta = pi -> axis recovered from (R + I)/2 = axis axis^T
    At theta = pi the axis sign is not unique; either sign is returned.
    """
    R = np.asarray(R, dtype=float)
    c = 0.5 * (np.trace(R) - 1.0)
    c = min(1.0, max(-1.0, c))
    th = np.arccos(c)
    if th < 1e-7:
        # R ~ I + [w]
        return vee(0.5 * (R - R.T))
    if np.pi - th < 1e-4:
        # near pi: use the symmetric part, which is accurate there
        B = 0.5 * (R + np.eye(3))
        k = int(np.argmax(np.diag(B)))
        axis = B[:, k] / np.sqrt(max(B[k, k], _EPS))
        axis /= np.linalg.norm(axis)
        # fix the sign with the (small) antisymmetric part when available
        s = vee(0.5 * (R - R.T))
        if np.dot(s, axis) < 0.0:
            axis = -axis
        return th * axis
    return (th / (2.0 * np.sin(th))) * vee(R - R.T)


def rotation_angle(R):
    """Angle theta in [0, pi] of the rotation R."""
    c = 0.5 * (np.trace(R) - 1.0)
    return float(np.arccos(min(1.0, max(-1.0, c))))


def attitude_error_angle(R, Rd):
    """Angle of the rotation taking R to Rd (rad)."""
    return rotation_angle(R.T @ Rd)


def Rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)


def Ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)


def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)


def orthonormalize(R):
    """Closest rotation matrix to R (polar decomposition via SVD)."""
    U, _, Vt = np.linalg.svd(R)
    Q = U @ Vt
    if np.linalg.det(Q) < 0:
        U[:, -1] *= -1
        Q = U @ Vt
    return Q


def random_rotation(rng):
    """Uniformly distributed random rotation (via a random unit quaternion)."""
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    return quat_to_R(q)


def quat_to_R(q):
    """Unit quaternion (w, x, y, z) -> rotation matrix."""
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def rotation_between(u, v):
    """A rotation R with R @ u = v (u, v unit vectors), minimal angle."""
    u = np.asarray(u, float) / np.linalg.norm(u)
    v = np.asarray(v, float) / np.linalg.norm(v)
    axis = np.cross(u, v)
    s = np.linalg.norm(axis)
    c = float(np.dot(u, v))
    if s < 1e-12:
        if c > 0:
            return np.eye(3)
        # 180 deg: any axis orthogonal to u
        a = np.cross(u, [1.0, 0.0, 0.0])
        if np.linalg.norm(a) < 1e-6:
            a = np.cross(u, [0.0, 1.0, 0.0])
        a /= np.linalg.norm(a)
        return exp_so3(np.pi * a)
    return exp_so3(np.arctan2(s, c) * axis / s)
