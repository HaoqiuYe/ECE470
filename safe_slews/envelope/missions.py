"""
Mission files: loading, saving, and a few helpers.

A mission is a dict with the fields below (all SI units, radians).  Inside
the simulator every array field is a numpy array.

  name          str      unique mission name, e.g. "detour_03"
  family        str      "direct", "detour" or "demanding"
  inertia       (3, 3)   inertia matrix about the center of mass, body frame
                         (symmetric positive definite; NOT necessarily diagonal)
  tau_max       (3,)     per-axis torque limit: |tau_i| <= tau_max[i]  (N m)
  omega_max     float    angular-speed limit: ||omega|| <= omega_max  (rad/s)
  sensor_axis   (3,)     body-fixed unit sensor direction b
  cones         list     [{"name", "axis" (3,) world unit vector, "half_angle"}]
  R0            (3, 3)   initial attitude (the spacecraft starts at rest)
  targets       list     target attitudes, visited in the given order
  tol_angle     float    attitude-error tolerance for acquisition (rad)
  tol_rate      float    angular-speed tolerance for acquisition (rad/s)
  dwell_time    float    time the tolerances must hold continuously (s)
  T_max         float    mission time limit (s)
  T_ref         float    completion time of the staff reference (s), or null

Optional (experiments only, never in the graded missions):
  tau_max_actual (3,)    torque limits the wheels actually deliver; the
                         simulator clips to these and does not show them to
                         the controller (tools/make_variants.py)
"""
import copy
import json

import numpy as np

ARRAY_FIELDS = ("inertia", "tau_max", "sensor_axis", "R0")


def _to_arrays(m):
    m = copy.deepcopy(m)
    for k in ARRAY_FIELDS:
        m[k] = np.asarray(m[k], dtype=float)
    m["targets"] = [np.asarray(T, dtype=float) for T in m["targets"]]
    m["cones"] = [{"name": c.get("name", "cone%d" % i),
                   "axis": np.asarray(c["axis"], dtype=float),
                   "half_angle": float(c["half_angle"])}
                  for i, c in enumerate(m["cones"])]
    for k in ("omega_max", "tol_angle", "tol_rate", "dwell_time", "T_max"):
        m[k] = float(m[k])
    if m.get("T_ref") is not None:
        m["T_ref"] = float(m["T_ref"])
    return m


def _to_lists(m):
    out = {}
    for k, v in m.items():
        if isinstance(v, np.ndarray):
            out[k] = v.tolist()
        elif k == "targets":
            out[k] = [np.asarray(T).tolist() for T in v]
        elif k == "cones":
            out[k] = [{"name": c["name"],
                       "axis": np.asarray(c["axis"]).tolist(),
                       "half_angle": float(c["half_angle"])} for c in v]
        elif isinstance(v, (np.floating, np.integer)):
            out[k] = v.item()
        else:
            out[k] = v
    return out


def load_missions(path):
    with open(path, "r") as f:
        data = json.load(f)
    missions = data["missions"] if isinstance(data, dict) else data
    return [_to_arrays(m) for m in missions]


def save_missions(missions, path, meta=None):
    data = {"meta": meta or {}, "missions": [_to_lists(m) for m in missions]}
    with open(path, "w") as f:
        json.dump(data, f, indent=1)


def check_mission(m):
    """Basic sanity checks; raises ValueError on a malformed mission."""
    I = m["inertia"]
    if I.shape != (3, 3) or not np.allclose(I, I.T):
        raise ValueError("%s: inertia must be symmetric 3x3" % m["name"])
    if np.min(np.linalg.eigvalsh(I)) <= 0:
        raise ValueError("%s: inertia must be positive definite" % m["name"])
    for R in [m["R0"]] + list(m["targets"]):
        if not np.allclose(R.T @ R, np.eye(3), atol=1e-9) or np.linalg.det(R) < 0:
            raise ValueError("%s: attitude is not a rotation" % m["name"])
    if abs(np.linalg.norm(m["sensor_axis"]) - 1.0) > 1e-9:
        raise ValueError("%s: sensor_axis must be a unit vector" % m["name"])
    for c in m["cones"]:
        if abs(np.linalg.norm(c["axis"]) - 1.0) > 1e-9:
            raise ValueError("%s: cone axis must be a unit vector" % m["name"])


def rotate_world(m, Q, suffix="_rot"):
    """The same mission expressed in a rotated world frame.

    World-frame quantities (attitudes, cone axes) are premultiplied by Q;
    body-frame quantities (inertia, sensor axis, torque limits) are unchanged.
    A correctly written controller produces exactly the same body torques.
    """
    m2 = copy.deepcopy(m)
    m2["name"] = m["name"] + suffix
    m2["R0"] = Q @ m["R0"]
    m2["targets"] = [Q @ T for T in m["targets"]]
    m2["cones"] = [{"name": c["name"], "axis": Q @ c["axis"],
                    "half_angle": c["half_angle"]} for c in m["cones"]]
    return m2
