#!/usr/bin/env python3
"""
Make variants of a mission file for your own experiments.

    python3 tools/make_variants.py --rotate 1                # world-rotated copies
    python3 tools/make_variants.py --torque-scale 0.7        # weaker actuators
    python3 tools/make_variants.py --hidden-torque-scale 0.8 # torque loss the
                                                             # controller is not told about
    python3 tools/make_variants.py --rate-scale 0.8          # lower speed limit
    python3 tools/make_variants.py --torque-scale 0.7 --out missions/my_test.json

Then run them with
    python3 run_all.py --missions missions/variants.json

--torque-scale and --rate-scale change the limits given in the mission: the
controller sees the new values.  These variants have T_ref = null (no staff
reference time), so summary.csv reports completion times but speed_ratio = 0.

--hidden-torque-scale s leaves the mission unchanged as the controller sees
it, but the wheels deliver only s * tau_max (field tau_max_actual, which the
simulator applies and removes from the mission passed to compute_torque).
T_ref is kept (the nominal reference time), so speed_ratio = T_ref / T shows
the slowdown.

The time limit T_max is divided by sqrt(scale) when the torque is reduced
(by A4, a motion slowed down by this factor needs scale times less torque)
and by the scale when the speed limit is reduced.  Variants are NOT checked
for feasibility.
"""
import argparse
import copy
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from envelope.missions import load_missions, save_missions, rotate_world  # noqa: E402
from envelope.so3 import random_rotation                                 # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--missions", default=os.path.join(ROOT, "missions", "public_missions.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "missions", "variants.json"))
    ap.add_argument("--rotate", type=int, default=0, help="number of world-rotated copies per mission")
    ap.add_argument("--torque-scale", type=float, default=1.0)
    ap.add_argument("--rate-scale", type=float, default=1.0)
    ap.add_argument("--hidden-torque-scale", type=float, default=1.0,
                    help="fraction of tau_max the wheels actually deliver (not told to the controller)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    out = []
    for m in load_missions(args.missions):
        base = copy.deepcopy(m)
        tag = ""
        if args.torque_scale != 1.0:
            base["tau_max"] = base["tau_max"] * args.torque_scale
            base["T_max"] = base["T_max"] / min(1.0, np.sqrt(args.torque_scale))
            tag += "_tq%.2f" % args.torque_scale
        if args.rate_scale != 1.0:
            base["omega_max"] = base["omega_max"] * args.rate_scale
            base["T_max"] = base["T_max"] / min(1.0, args.rate_scale)
            tag += "_w%.2f" % args.rate_scale
        if tag:
            base["T_ref"] = None
        if args.hidden_torque_scale != 1.0:
            base["tau_max_actual"] = base["tau_max"] * args.hidden_torque_scale
            base["T_max"] = base["T_max"] / min(1.0, np.sqrt(args.hidden_torque_scale))
            tag += "_loss%.2f" % args.hidden_torque_scale
        if tag:
            base["name"] += tag
        if args.rotate:
            for i in range(args.rotate):
                out.append(rotate_world(base, random_rotation(rng), suffix="_rot%d" % (i + 1)))
        else:
            out.append(base)
    save_missions(out, args.out, meta=dict(source=os.path.basename(args.missions), variants=vars(args)))
    print("wrote %d missions to %s" % (len(out), args.out))


if __name__ == "__main__":
    main()
