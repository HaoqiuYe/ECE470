"""
Rotational rigid-body dynamics (one body, torques expressed in the body frame).

    dR/dt     = R [omega]
    I domega/dt + omega x (I omega) = tau

This is the rotational part of the single-body equation of Lecture 15:
    F_b = G_b dV_b/dt - ad_{V_b}^T G_b V_b.

The integrator holds tau constant over one substep h (zero-order hold),
advances omega with classical RK4, and advances R by the exponential of the
average body rotation over the substep,
    R_new = R exp( [omega + omega_new] h / 2 ),
which keeps R a rotation matrix to round-off and is second-order accurate.
"""
import math

import numpy as np


def _cross(a, b):
    return np.array([a[1] * b[2] - a[2] * b[1],
                     a[2] * b[0] - a[0] * b[2],
                     a[0] * b[1] - a[1] * b[0]])


def omega_dot(I, I_inv, omega, tau):
    """Euler's equation solved for d(omega)/dt."""
    return I_inv @ (tau - _cross(omega, I @ omega))


def _exp_small(w):
    """Rodrigues' formula (fast path used by the integrator)."""
    th2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2]
    W = np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])
    if th2 < 1e-16:
        return np.eye(3) + W + 0.5 * (W @ W)
    th = math.sqrt(th2)
    return np.eye(3) + (math.sin(th) / th) * W + ((1.0 - math.cos(th)) / th2) * (W @ W)


def step(R, omega, tau, I, I_inv, h):
    """Advance (R, omega) by h seconds under constant body torque tau."""
    k1 = omega_dot(I, I_inv, omega, tau)
    k2 = omega_dot(I, I_inv, omega + 0.5 * h * k1, tau)
    k3 = omega_dot(I, I_inv, omega + 0.5 * h * k2, tau)
    k4 = omega_dot(I, I_inv, omega + h * k3, tau)
    omega_new = omega + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    R_new = R @ _exp_small((0.5 * h) * (omega + omega_new))
    return R_new, omega_new


def kinetic_energy(I, omega):
    return 0.5 * float(omega @ (I @ omega))


def world_angular_momentum(R, I, omega):
    return R @ (I @ omega)
