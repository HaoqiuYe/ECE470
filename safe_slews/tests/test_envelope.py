"""
Envelope self-tests.  Run with   python3 tests/test_envelope.py
(or python3 -m pytest tests/).
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from envelope.so3 import (exp_so3, log_so3, hat, vee, random_rotation,  # noqa: E402
                          rotation_angle, Rx, Ry, Rz, rotation_between)
from envelope.dynamics import step, kinetic_energy, world_angular_momentum  # noqa: E402
from envelope.simulate import run_mission                              # noqa: E402
from envelope.missions import rotate_world                             # noqa: E402

DEG = np.pi / 180.0
RNG = np.random.default_rng(0)


def test_hat_vee():
    w = RNG.normal(size=3)
    v = RNG.normal(size=3)
    assert np.allclose(hat(w) @ v, np.cross(w, v))
    assert np.allclose(vee(hat(w)), w)


def test_exp_log_roundtrip():
    for _ in range(200):
        R = random_rotation(RNG)
        assert np.allclose(exp_so3(log_so3(R)), R, atol=1e-9)
    for th in [0.0, 1e-9, 1e-5, 0.3, np.pi - 1e-3, np.pi - 1e-6, np.pi]:
        a = RNG.normal(size=3)
        a /= np.linalg.norm(a)
        R = exp_so3(th * a)
        w = log_so3(R)
        assert abs(np.linalg.norm(w) - th) < 1e-6
        assert np.allclose(exp_so3(w), R, atol=1e-8)


def test_elementary_rotations():
    assert np.allclose(Rz(np.pi / 2) @ [1, 0, 0], [0, 1, 0])
    assert np.allclose(Ry(np.pi / 2) @ [0, 0, 1], [1, 0, 0])
    assert np.allclose(Rx(np.pi / 2) @ [0, 1, 0], [0, 0, 1])
    u, v = RNG.normal(size=3), RNG.normal(size=3)
    u, v = u / np.linalg.norm(u), v / np.linalg.norm(v)
    assert np.allclose(rotation_between(u, v) @ u, v)


def test_torque_free_invariants():
    I = np.array([[12.0, 1.0, 0.5], [1.0, 20.0, -0.8], [0.5, -0.8, 25.0]])
    I_inv = np.linalg.inv(I)
    R, w = np.eye(3), np.array([0.02, -0.03, 0.04])
    E0, H0 = kinetic_energy(I, w), world_angular_momentum(R, I, w)
    for _ in range(20000):           # 400 s at h = 0.02 s
        R, w = step(R, w, np.zeros(3), I, I_inv, 0.02)
    assert abs(kinetic_energy(I, w) - E0) / E0 < 1e-8
    assert np.linalg.norm(world_angular_momentum(R, I, w) - H0) / np.linalg.norm(H0) < 1e-6
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-10)


def test_constant_torque_principal_axis():
    # spinning up about a principal axis: omega = (tau/J) t, angle = tau t^2 / (2J)
    I = np.diag([10.0, 20.0, 30.0])
    tau = np.array([0.0, 0.0, 0.03])
    R, w = np.eye(3), np.zeros(3)
    for _ in range(1000):
        R, w = step(R, w, tau, I, np.linalg.inv(I), 0.02)
    T = 20.0
    assert np.allclose(w, [0, 0, 0.03 * T / 30.0], atol=1e-12)
    assert abs(rotation_angle(R) - 0.03 * T ** 2 / 60.0) < 1e-9


def _mission(**kw):
    m = dict(name="t", family="direct", inertia=np.diag([15.0, 20.0, 25.0]),
             tau_max=np.array([0.03, 0.03, 0.03]), omega_max=3 * DEG,
             sensor_axis=np.array([0.0, 0.0, 1.0]),
             cones=[dict(name="sun", axis=np.array([1.0, 0.0, 0.0]), half_angle=40 * DEG)],
             R0=np.eye(3), targets=[np.eye(3)], tol_angle=0.5 * DEG, tol_rate=0.05 * DEG,
             dwell_time=5.0, T_max=100.0, T_ref=None)
    m.update(kw)
    return m


def test_acquisition_and_dwell():
    res, tr = run_mission(lambda s, m, mem: (np.zeros(3), mem), _mission())
    assert res["success"] and abs(res["completion_time"] - 5.0) < 1e-6


def test_cone_violation_detected():
    # spin about body y: the sensor (body z) sweeps toward world x, the sun
    res, _ = run_mission(lambda s, m, mem: (np.array([0.0, 0.03, 0.0]), mem), _mission())
    assert not res["success"] and res["reason"] == "cone_violation"
    # time to sweep 50 deg at alpha = 0.03/20: t = sqrt(2 * 50 deg / alpha)
    t_exp = np.sqrt(2 * 50 * DEG / (0.03 / 20.0))
    assert abs(res["fail_time"] - t_exp) < 0.05


def test_rate_limit_detected():
    m = _mission(cones=[], T_max=1000.0)
    res, _ = run_mission(lambda s, mm, mem: (np.array([0.03, 0.0, 0.0]), mem), m)
    assert not res["success"] and res["reason"] == "rate_limit"


def test_torque_is_clipped():
    m = _mission(cones=[], T_max=1.0)
    res, tr = run_mission(lambda s, mm, mem: (np.array([5.0, -5.0, 0.0]), mem), m)
    assert np.allclose(tr["tau"][0], [0.03, -0.03, 0.0])


def test_hidden_torque_limit():
    # the wheels deliver 0.6 tau_max; the controller only sees tau_max
    m = _mission(cones=[], T_max=1.0, tau_max_actual=np.array([0.018, 0.018, 0.018]))
    seen = []

    def ctrl(s, mm, mem):
        seen.append("tau_max_actual" in mm)
        return np.array([5.0, -0.01, 0.0])
    res, tr = run_mission(ctrl, m)
    assert not any(seen)
    assert np.allclose(tr["tau"][0], [0.018, -0.01, 0.0])


def test_bad_output():
    res, _ = run_mission(lambda s, m, mem: (np.array([np.nan, 0, 0]), mem), _mission())
    assert res["reason"] == "bad_output"


def test_world_rotation_invariance():
    def pd(state, mission, memory):
        e = log_so3(state["R"].T @ mission["targets"][state["target_index"]])
        return mission["inertia"] @ (0.0016 * e - 0.08 * state["omega"]), memory
    m = _mission(targets=[Ry(-50 * DEG) @ Rz(40 * DEG)], T_max=400.0,
                 cones=[dict(name="sun", axis=np.array([0.0, 1.0, 0.0]), half_angle=40 * DEG)])
    Q = random_rotation(RNG)
    r1, t1 = run_mission(pd, m)
    r2, t2 = run_mission(pd, rotate_world(m, Q))
    assert r1["success"] == r2["success"]
    assert np.max(np.abs(t1["tau"] - t2["tau"])) < 1e-9


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for f in tests:
        f()
        print("ok  ", f.__name__)
    print("all %d tests passed" % len(tests))
