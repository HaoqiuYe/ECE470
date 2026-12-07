#!/usr/bin/env python3
"""
Draw random missions from the three families of Table 1.1 (stress tests).

    python3 tools/make_random_missions.py --n 50 --seed 1 --out missions/random.json
    python3 run_all.py --missions missions/random.json --out results_random --jobs 8
    python3 visualize.py --missions missions/random.json --results results_random --failed

The missions follow the ranges and conditions of Table 1.1, but there is no
staff reference controller to confirm feasibility, so T_ref = null and T_max
is a generous fixed value.
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from envelope.missions import save_missions, check_mission   # noqa: E402
from envelope.so3 import exp_so3, log_so3, random_rotation   # noqa: E402

D = np.radians
FAMILIES = {
    "direct":    dict(cones=[(35, 45)], inertia=(12, 28), nondiag=False, tau=(0.03, 0.03),
                      wmax=(3, 3), free_b=False, leg=(60, 165)),
    "detour":    dict(cones=[(35, 45)], inertia=(12, 28), nondiag=False, tau=(0.03, 0.03),
                      wmax=(3, 3), free_b=False, leg=(70, 170)),
    "demanding": dict(cones=[(35, 45), (20, 30)], inertia=(8, 35), nondiag=True, tau=(0.015, 0.03),
                      wmax=(2, 3), free_b=True, leg=(90, 170)),
}


def unit(v):
    return v / np.linalg.norm(v)


def clearance(R, b, cones):
    d = R @ b
    return min(np.arccos(np.clip(a @ d, -1, 1)) - g for a, g in cones)


def geodesic_clearance(Ra, Rb, b, cones, n=400):
    e = log_so3(Ra.T @ Rb)
    return min(clearance(Ra @ exp_so3(e * s), b, cones) for s in np.linspace(0, 1, n))


def draw(rng, family, name):
    F = FAMILIES[family]
    while True:
        cones = []
        for lo, hi in F["cones"]:
            for _ in range(100):
                a = unit(rng.normal(size=3))
                g = D(rng.uniform(lo, hi))
                if all(np.degrees(np.arccos(np.clip(a @ a2, -1, 1))) > np.degrees(g + g2) + 30
                       for a2, g2 in cones):
                    break
            cones.append((a, g))
        J = np.diag(rng.uniform(*F["inertia"], size=3))
        if F["nondiag"] and rng.random() < 0.5:
            Q = random_rotation(rng)
            J = Q @ J @ Q.T
            J = 0.5 * (J + J.T)
        tau = rng.uniform(*F["tau"], size=3)
        wmax = D(rng.uniform(*F["wmax"]))
        b = unit(rng.normal(size=3)) if (F["free_b"] and rng.random() < 0.5) else np.array([0., 0., 1.])

        atts = []
        for _ in range(200):
            R = random_rotation(rng)
            if clearance(R, b, cones) >= D(15):
                atts = [R]
                break
        tries = 0
        while len(atts) < 4 and tries < 2000:
            tries += 1
            ang = D(rng.uniform(*F["leg"]))
            Rn = atts[-1] @ exp_so3(unit(rng.normal(size=3)) * ang)
            if clearance(Rn, b, cones) >= D(15):
                atts.append(Rn)
        if len(atts) < 4:
            continue
        gc = [geodesic_clearance(atts[k], atts[k + 1], b, cones) for k in range(3)]
        if family == "direct" and min(gc) < D(12):
            continue
        if family != "direct" and sum(g < 0 for g in gc) < 2:
            continue
        m = dict(name=name, family=family, inertia=J, tau_max=tau, omega_max=wmax,
                 sensor_axis=b, cones=[dict(name="sun" if i == 0 else "moon", axis=a, half_angle=g)
                                       for i, (a, g) in enumerate(cones)],
                 R0=atts[0], targets=atts[1:], tol_angle=D(0.5), tol_rate=D(0.05),
                 dwell_time=5.0, T_max=3000.0, T_ref=None)
        check_mission(m)
        return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=30, help="missions per family")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(ROOT, "missions", "random.json"))
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    out = [draw(rng, fam, "rand_%s_%02d" % (fam, i + 1)) for fam in FAMILIES for i in range(args.n)]
    save_missions(out, args.out, meta=dict(generator="make_random_missions", seed=args.seed))
    print("wrote %d missions to %s" % (len(out), args.out))


if __name__ == "__main__":
    main()
