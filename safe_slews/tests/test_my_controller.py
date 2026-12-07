"""
Tests of student_code/my_controller.py.  Run with   python3 tests/test_my_controller.py
(or python3 -m pytest tests/).
"""
import copy
import importlib.util
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from envelope.so3 import exp_so3, log_so3, random_rotation   # noqa: E402
from envelope.simulate import run_mission                    # noqa: E402
from envelope.missions import load_missions, rotate_world    # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "my_controller", os.path.join(ROOT, "student_code", "my_controller.py"))
mc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mc)

DEG = np.pi / 180.0
RNG = np.random.default_rng(0)
MISSIONS = {m["name"]: m for m in load_missions(os.path.join(ROOT, "missions", "public_missions.json"))}


def _sampled_max_dot(Ra, Rb, b, s, n=4000):
    e = log_so3(Ra.T @ Rb)
    return max(float(s @ (Ra @ exp_so3(e * x) @ b)) for x in np.linspace(0.0, 1.0, n))


def test_log_batch_matches_log_so3():
    Rs = [random_rotation(RNG) for _ in range(300)]
    for th in [0.0, 1e-9, 1e-4, 1.0, np.pi - 1e-2, np.pi - 1e-5]:
        a = RNG.normal(size=3)
        Rs.append(exp_so3(th * a / np.linalg.norm(a)))
    W = mc._log_batch(np.array(Rs))
    for R, w in zip(Rs, W):
        assert np.allclose(exp_so3(w), R, atol=1e-8)
        assert np.linalg.norm(w) <= np.pi + 1e-12


def test_geodesic_cone_test_matches_sampling():
    """The analytic A5(c) test agrees with dense sampling of the geodesic."""
    n_clear = n_blocked = 0
    for _ in range(150):
        b = RNG.normal(size=3)
        b /= np.linalg.norm(b)
        s = RNG.normal(size=3)
        s /= np.linalg.norm(s)
        gam = RNG.uniform(20, 45) * DEG
        ctx = {"b": b, "cone_axes": [s], "cone_half": [gam]}
        Ra, Rb = random_rotation(RNG), random_rotation(RNG)
        margin = 2.0 * DEG
        _, _, ok = mc._geodesics(Ra, Rb, ctx, margin)
        mx = _sampled_max_dot(Ra, Rb, b, s)
        if ok[0]:
            n_clear += 1
            assert mx <= np.cos(gam + margin) + 1e-9
        else:
            n_blocked += 1
            assert mx > np.cos(gam + margin) - 1e-5
    assert n_clear > 10 and n_blocked > 10


def test_axis_profile_respects_limits():
    """Profiles reach theta, respect the per-axis torque bound (A3a) and the rate cap."""
    for trial in range(20):
        Q = random_rotation(RNG)
        I = Q @ np.diag(RNG.uniform(8, 35, size=3)) @ Q.T
        ctx = {"I": I, "Tq": RNG.uniform(0.015, 0.03, size=3), "vmax": RNG.uniform(2, 3) * DEG}
        u = RNG.normal(size=3)
        u /= np.linalg.norm(u)
        th = RNG.uniform(5, 175) * DEG
        v0 = 0.0 if trial % 2 == 0 else RNG.uniform(0, 1) * ctx["vmax"]
        p = mc._axis_profile(u, th, ctx, v0=v0)
        t = np.linspace(0.0, p["T"], 20001)
        ang = np.array([mc._profile_eval(p, x)[0] for x in t])
        rate = np.array([mc._profile_eval(p, x)[1] for x in t])
        assert abs(ang[-1] - th) < 1e-9 and rate[-1] == 0.0
        assert np.max(rate) <= ctx["vmax"] + 1e-12
        assert np.all(np.diff(ang) >= -1e-12)
        acc = np.gradient(rate, t)
        a, g = I @ u, np.cross(u, I @ u)
        tau = np.outer(acc, a) + np.outer(rate ** 2, g)
        inner = slice(50, -50)          # skip the kinks where gradient() is inaccurate
        assert np.all(np.abs(tau[inner]) <= ctx["Tq"] * 1.03), trial
        assert np.allclose(np.gradient(ang, t)[inner], rate[inner], atol=2e-4)


def test_planned_paths_are_clear():
    """Every planned geodesic stays >= the last margin outside every cone (dense sampling)."""
    margin = min(mc.CONE_MARGIN_DEG) * DEG
    for name in ["detour_01", "detour_08", "demanding_01", "demanding_03", "demanding_09"]:
        m = MISSIONS[name]
        b = m["sensor_axis"]
        for leg in mc.plan_mission(m):
            for P0, P1 in zip(leg["path"][:-1], leg["path"][1:]):
                for c in m["cones"]:
                    mx = _sampled_max_dot(P0, P1, b, c["axis"], n=1500)
                    assert mx <= np.cos(c["half_angle"] + margin) + 1e-9, name


def test_one_mission_per_family_succeeds():
    for name in ["direct_01", "detour_08", "demanding_03"]:
        res, _ = run_mission(mc.compute_torque, MISSIONS[name], record=False)
        assert res["success"], (name, res["reason"])
        assert res["completion_time"] < MISSIONS[name]["T_ref"], name


def test_world_rotation_invariance():
    m = MISSIONS["demanding_01"]
    r1, t1 = run_mission(mc.compute_torque, m)
    r2, t2 = run_mission(mc.compute_torque, rotate_world(m, random_rotation(RNG)))
    assert r1["success"] and r2["success"]
    n = min(len(t1["tau"]), len(t2["tau"]))
    assert np.max(np.abs(t1["tau"][:n] - t2["tau"][:n])) < 1e-6
    assert abs(r1["completion_time"] - r2["completion_time"]) < 0.11


def test_torque_loss_is_detected():
    m = copy.deepcopy(MISSIONS["detour_08"])
    m["tau_max_actual"] = 0.6 * m["tau_max"]
    m["T_max"] = 3.0
    mems = []

    def ctrl(state, mission, memory):
        mems.append(memory)
        return mc.compute_torque(state, mission, memory)

    run_mission(ctrl, m, record=False)
    lim = mems[-1]["tau_lim"]
    assert np.all(lim >= 0.6 * m["tau_max"] - 1e-6)
    assert np.min(lim / m["tau_max"]) < 0.61       # the saturated axis was found


def test_no_false_torque_loss_detection():
    m = copy.deepcopy(MISSIONS["demanding_05"])
    mems = []

    def ctrl(state, mission, memory):
        mems.append(memory)
        return mc.compute_torque(state, mission, memory)

    res, _ = run_mission(ctrl, m, record=False)
    assert res["success"]
    assert np.allclose(mems[-1]["tau_lim"], m["tau_max"])


def test_hidden_torque_loss_mission_succeeds():
    m = copy.deepcopy(MISSIONS["demanding_07"])
    m["tau_max_actual"] = 0.4 * m["tau_max"]
    m["T_max"] /= np.sqrt(0.4)
    res, _ = run_mission(mc.compute_torque, m, record=False)
    assert res["success"], res["reason"]


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for f in tests:
        f()
        print("ok  ", f.__name__)
    print("all %d tests passed" % len(tests))
