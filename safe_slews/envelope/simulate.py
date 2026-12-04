"""
Mission simulator ("envelope").

For each control period DT the simulator
  1. calls   tau = compute_torque(state, mission, memory)
     (memory is a dict the controller may modify in place; it is kept between
     calls and emptied at the start of every mission.  For compatibility, a
     returned pair (tau, memory) is also accepted),
  2. clips each torque component to [-tau_max[i], tau_max[i]] (or to the
     actual limits tau_max_actual, if the mission has them: see below),
  3. integrates the rigid-body equations over SUBSTEPS substeps,
     checking the pointing constraints and the angular-speed limit at
     every substep,
  4. updates the acquisition logic for the current target.

A mission may contain the field "tau_max_actual" (made by
tools/make_variants.py --hidden-torque-scale): the torque limits the wheels
actually deliver.  The simulator clips to these, and the field is removed from
the mission seen by the controller, which only knows tau_max.

A run fails at the first violated rule.  Rules (see the handout):
  * cone_violation   s_j^T R b > cos(gamma_j) for some cone j
  * rate_limit       ||omega|| > omega_max (1 + RATE_LIMIT_SLACK)
  * bad_output       torque is not a finite length-3 vector
  * controller_error compute_torque raised an exception
  * compute_budget   controller wall-clock time exceeded the budget
  * timeout          mission not completed within T_max
"""
import copy
import math
import time
import traceback

import numpy as np

from . import config as cfg
from .dynamics import step
from .so3 import attitude_error_angle, orthonormalize


def _state_view(t, R, omega, k, dwell, n_targets, step_idx):
    return {
        "t": float(t),
        "R": R.copy(),
        "omega": omega.copy(),
        "target_index": int(k),          # index of the target being acquired
        "dwell": float(dwell),           # time the tolerances have held (s)
        "n_targets": int(n_targets),
        "step": int(step_idx),
    }


def _mission_view(m, dt):
    mv = copy.deepcopy(m)
    mv.pop("tau_max_actual", None)      # hidden from the controller
    mv["dt"] = float(dt)
    return mv


def run_mission(controller, mission, dt=None, substeps=None,
                enforce_budget=None, budget=None, record=True):
    """Simulate one mission.  Returns (result dict, trace dict or None)."""
    dt = cfg.DT if dt is None else dt
    substeps = cfg.SUBSTEPS if substeps is None else substeps
    enforce_budget = cfg.ENFORCE_COMPUTE_BUDGET if enforce_budget is None else enforce_budget
    budget = cfg.COMPUTE_BUDGET_S if budget is None else budget
    h = dt / substeps

    m = mission
    I = m["inertia"]
    I_inv = np.linalg.inv(I)
    tau_max = np.asarray(m.get("tau_max_actual", m["tau_max"]), dtype=float)   # limits applied
    b = m["sensor_axis"]
    w_max = m["omega_max"]
    w_lim = w_max * (1.0 + cfg.RATE_LIMIT_SLACK)
    cone_axes = np.array([c["axis"] for c in m["cones"]]).reshape(-1, 3)
    cone_half = np.array([c["half_angle"] for c in m["cones"]])
    cone_cos = np.cos(cone_half)
    n_cones = len(cone_half)
    max_dot = np.full(n_cones, -1.0)   # closest approach to each cone axis
    targets = m["targets"]
    n_targets = len(targets)
    T_max = m["T_max"]

    R = m["R0"].copy()
    omega = np.zeros(3)
    t = 0.0
    k = 0
    dwell = 0.0
    memory = {}
    acquire_times = []
    ctrl_time = 0.0
    n_clipped = 0
    min_clear = np.inf
    max_rate = 0.0
    reason = None
    message = ""
    fail_time = None
    mission_view = _mission_view(m, dt)

    # trace buffers
    tr_t, tr_R, tr_w, tr_tau, tr_cmd, tr_k, tr_err, tr_clr = ([] for _ in range(8))

    def clearances(Rm):
        if len(cone_axes) == 0:
            return np.zeros(0)
        d = Rm @ b
        return np.arccos(np.clip(cone_axes @ d, -1.0, 1.0)) - cone_half

    step_idx = 0
    n_steps_max = int(np.ceil(T_max / dt)) + 1
    while True:
        # ---- record the state at the start of this control period
        err = attitude_error_angle(R, targets[k]) if k < n_targets else 0.0
        clr = clearances(R)
        if record:
            tr_t.append(t)
            tr_R.append(R.reshape(-1).copy())
            tr_w.append(omega.copy())
            tr_k.append(k)
            tr_err.append(err)
            tr_clr.append(clr.copy())

        if k >= n_targets:
            break
        if step_idx >= n_steps_max or t > T_max + 1e-9:
            reason = "timeout"
            fail_time = t
            break

        # ---- controller call
        state = _state_view(t, R, omega, k, dwell, n_targets, step_idx)
        t0 = time.perf_counter()
        try:
            out = controller(state, mission_view, memory)
        except Exception:
            reason = "controller_error"
            message = traceback.format_exc(limit=3)
            fail_time = t
            if record:
                tr_tau.append(np.zeros(3)); tr_cmd.append(np.full(3, np.nan))
            break
        ctrl_time += time.perf_counter() - t0
        if isinstance(out, tuple) and len(out) == 2:
            tau_cmd, memory = out
            if memory is None:
                memory = {}
        else:
            tau_cmd = out
        tau_cmd = np.asarray(tau_cmd, dtype=float).reshape(-1)
        if tau_cmd.shape != (3,) or not np.all(np.isfinite(tau_cmd)):
            reason = "bad_output"
            message = "torque must be a finite length-3 vector, got %r" % (tau_cmd,)
            fail_time = t
            if record:
                tr_tau.append(np.zeros(3)); tr_cmd.append(np.full(3, np.nan))
            break
        if enforce_budget and ctrl_time > budget:
            reason = "compute_budget"
            message = "controller time %.1f s exceeds budget %.1f s" % (ctrl_time, budget)
            fail_time = t
            if record:
                tr_tau.append(np.zeros(3)); tr_cmd.append(tau_cmd.copy())
            break
        tau = np.clip(tau_cmd, -tau_max, tau_max)
        if np.any(np.abs(tau_cmd) > tau_max * (1 + 1e-9)):
            n_clipped += 1
        if record:
            tr_tau.append(tau.copy())
            tr_cmd.append(tau_cmd.copy())

        # ---- integrate with constraint checks at every substep
        for _ in range(substeps):
            R, omega = step(R, omega, tau, I, I_inv, h)
            t += h
            if n_cones:
                dots = cone_axes @ (R @ b)
                np.maximum(max_dot, dots, out=max_dot)
                if np.any(dots > cone_cos):
                    j = int(np.argmax(dots - cone_cos))
                    reason = "cone_violation"
                    message = "sensor entered cone '%s'" % m["cones"][j]["name"]
                    fail_time = t
                    break
            rate = math.sqrt(float(omega @ omega))
            if rate > max_rate:
                max_rate = rate
            if rate > w_lim:
                reason = "rate_limit"
                message = "|omega| = %.4f rad/s exceeds %.4f rad/s" % (rate, w_max)
                fail_time = t
                break
            if not np.all(np.isfinite(omega)):
                reason = "bad_output"
                message = "state became non-finite"
                fail_time = t
                break
        if reason is not None:
            if record:  # record the failing state
                tr_t.append(t); tr_R.append(R.reshape(-1).copy()); tr_w.append(omega.copy())
                tr_k.append(k); tr_err.append(attitude_error_angle(R, targets[k]))
                tr_clr.append(clearances(R).copy()); tr_tau.append(tau.copy()); tr_cmd.append(tau_cmd.copy())
            break
        step_idx += 1
        if step_idx % 200 == 0:
            R = orthonormalize(R)

        # ---- acquisition logic for the current target
        err = attitude_error_angle(R, targets[k])
        if err <= m["tol_angle"] and np.linalg.norm(omega) <= m["tol_rate"]:
            dwell += dt
        else:
            dwell = 0.0
        if dwell >= m["dwell_time"] - 1e-9:
            acquire_times.append(t)
            k += 1
            dwell = 0.0

    if n_cones:
        min_clear = float(np.min(np.arccos(np.clip(max_dot, -1.0, 1.0)) - cone_half))
    success = reason is None
    T_done = acquire_times[-1] if success else np.nan
    T_ref = m.get("T_ref")
    speed_ratio = (T_ref / T_done) if (success and T_ref) else 0.0
    n_ctrl = max(1, len(tr_tau)) if record else max(1, step_idx)
    result = {
        "name": m["name"],
        "family": m.get("family", ""),
        "success": bool(success),
        "reason": "ok" if success else reason,
        "message": message,
        "completion_time": float(T_done) if success else float("nan"),
        "acquire_times": [float(a) for a in acquire_times],
        "targets_acquired": len(acquire_times),
        "n_targets": n_targets,
        "fail_time": None if fail_time is None else float(fail_time),
        "min_clearance_deg": float(np.degrees(min_clear)) if np.isfinite(min_clear) else float("nan"),
        "max_rate_dps": float(np.degrees(max_rate)),
        "omega_max_dps": float(np.degrees(w_max)),
        "clip_fraction": n_clipped / n_ctrl,
        "controller_time_s": float(ctrl_time),
        "T_ref": T_ref,
        "T_max": T_max,
        "speed_ratio": float(speed_ratio),
    }
    trace = None
    if record:
        while len(tr_tau) < len(tr_t):   # final state has no torque of its own
            tr_tau.append(np.zeros(3))
            tr_cmd.append(np.zeros(3))
        nc = len(m["cones"])
        trace = {
            "t": np.array(tr_t),
            "R": np.array(tr_R).reshape(-1, 9),
            "omega": np.array(tr_w).reshape(-1, 3),
            "tau": np.array(tr_tau).reshape(-1, 3),
            "tau_cmd": np.array(tr_cmd).reshape(-1, 3),
            "target_index": np.array(tr_k),
            "err": np.array(tr_err),
            "clearance": np.array(tr_clr).reshape(-1, nc) if nc else np.zeros((len(tr_t), 0)),
        }
    return result, trace
