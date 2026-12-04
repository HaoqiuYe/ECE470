#!/usr/bin/env python3
"""
Run a controller on every mission of a mission file.

    python3 run_all.py                       # student_code/my_controller.py on the public missions
    python3 run_all.py --only detour_03      # a single mission
    python3 run_all.py --family detour       # one family
    python3 run_all.py --jobs 4              # run missions in parallel
    python3 run_all.py --dt 0.05 --substeps 10   # timestep-refinement experiment

Outputs (in results/ unless --out is given):
    summary.csv          one row per mission
    runs/<name>.json     per-mission result
    traces/<name>.npz    full time histories (used by visualize.py)
"""
import argparse
import csv
import importlib.util
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from envelope import config as cfg                      # noqa: E402
from envelope.missions import load_missions, check_mission  # noqa: E402
from envelope.simulate import run_mission               # noqa: E402

SUMMARY_FIELDS = ["name", "family", "success", "reason", "completion_time", "T_ref",
                  "speed_ratio", "targets_acquired", "n_targets", "fail_time",
                  "min_clearance_deg", "max_rate_dps", "omega_max_dps",
                  "clip_fraction", "controller_time_s", "message"]


def load_controller(path):
    path = os.path.abspath(path)
    spec = importlib.util.spec_from_file_location("controller_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "compute_torque"):
        raise AttributeError("%s does not define compute_torque" % path)
    return mod.compute_torque


_WORKER = {}


def _init_worker(controller_path):
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    _WORKER["ctrl"] = load_controller(controller_path)


def _run_one(args):
    mission, dt, substeps, enforce, out_dir, save_trace = args
    res, trace = run_mission(_WORKER["ctrl"], mission, dt=dt, substeps=substeps,
                             enforce_budget=enforce, record=save_trace)
    if save_trace and trace is not None:
        np.savez_compressed(os.path.join(out_dir, "traces", mission["name"] + ".npz"), **trace)
    with open(os.path.join(out_dir, "runs", mission["name"] + ".json"), "w") as f:
        json.dump(res, f, indent=1)
    return res


def run(controller_path, missions, out_dir, dt=None, substeps=None, enforce=None,
        jobs=1, save_traces=True, quiet=False):
    os.makedirs(os.path.join(out_dir, "runs"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "traces"), exist_ok=True)
    tasks = [(m, dt, substeps, enforce, out_dir, save_traces) for m in missions]
    results = []
    t0 = time.time()
    if jobs > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=jobs, initializer=_init_worker,
                                 initargs=(controller_path,)) as ex:
            for res in ex.map(_run_one, tasks):
                results.append(res)
                if not quiet:
                    _print_row(res)
    else:
        _init_worker(controller_path)
        for task in tasks:
            res = _run_one(task)
            results.append(res)
            if not quiet:
                _print_row(res)
    write_summary(results, os.path.join(out_dir, "summary.csv"))
    if not quiet:
        print_report(results)
        print("wall time %.1f s" % (time.time() - t0))
    return results


def _print_row(r):
    if r["success"]:
        extra = "T = %7.1f s  (T_ref/T = %.2f)" % (r["completion_time"], r["speed_ratio"])
    else:
        ft = r["fail_time"]
        extra = "%-16s at t = %s" % (r["reason"], "%.1f s" % ft if ft is not None else "-")
    print("%-16s %-10s %s  min clearance %6.1f deg  max rate %4.2f/%4.2f deg/s" % (
        r["name"], r["family"], "OK  " if r["success"] else "FAIL", r["min_clearance_deg"],
        r["max_rate_dps"], r["omega_max_dps"]) + "  " + extra)


def write_summary(results, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in results:
            row = dict(r)
            row["message"] = (row.get("message") or "").replace("\n", " | ")[:200]
            w.writerow(row)


def print_report(results):
    fams = []
    for r in results:
        if r["family"] not in fams:
            fams.append(r["family"])
    print("\n%-10s %8s %10s %14s" % ("family", "success", "rate", "mean T_ref/T"))
    for fam in fams + ["ALL"]:
        rs = [r for r in results if fam == "ALL" or r["family"] == fam]
        ok = sum(r["success"] for r in rs)
        print("%-10s %4d/%-3d %9.0f%% %14.3f" % (
            fam, ok, len(rs), 100.0 * ok / max(1, len(rs)),
            np.mean([r["speed_ratio"] for r in rs]) if rs else 0.0))
    reasons = {}
    for r in results:
        if not r["success"]:
            reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
    if reasons:
        print("failures by reason:", ", ".join("%s: %d" % kv for kv in sorted(reasons.items())))
    print("competition score estimate (mean of T_ref/T, failures count 0): %.3f"
          % np.mean([r["speed_ratio"] for r in results]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--controller", default=os.path.join(HERE, "student_code", "my_controller.py"))
    ap.add_argument("--missions", default=os.path.join(HERE, cfg.DEFAULT_MISSIONS))
    ap.add_argument("--out", default=os.path.join(HERE, cfg.RESULTS_DIR))
    ap.add_argument("--only", default=None, help="comma-separated mission names")
    ap.add_argument("--family", default=None, help="direct, detour or demanding")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--dt", type=float, default=None)
    ap.add_argument("--substeps", type=int, default=None)
    ap.add_argument("--enforce-budget", action="store_true")
    ap.add_argument("--no-traces", action="store_true")
    args = ap.parse_args()

    missions = load_missions(args.missions)
    for m in missions:
        check_mission(m)
    if args.only:
        names = set(args.only.split(","))
        missions = [m for m in missions if m["name"] in names]
    if args.family:
        missions = [m for m in missions if m["family"] == args.family]
    if not missions:
        sys.exit("no missions selected")
    run(args.controller, missions, args.out, dt=args.dt, substeps=args.substeps,
        enforce=True if args.enforce_budget else None, jobs=args.jobs,
        save_traces=not args.no_traces)


if __name__ == "__main__":
    main()
