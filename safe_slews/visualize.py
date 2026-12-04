#!/usr/bin/env python3
"""
Plot saved runs: a sky map of the sensor direction and time histories.

    python3 visualize.py                    # every run in results/
    python3 visualize.py --only detour_03   # selected runs
    python3 visualize.py --failed           # failed runs only

Figures are written to results/figures/<name>.png.

Sky map: Mollweide projection of the world-frame sensor direction d = R b
(longitude atan2(d_y, d_x), shifted so the first cone is at the center;
latitude asin(d_z)).  Grey regions are the
forbidden cones.  The track is colored by the target being acquired; stars
mark the sensor direction at each target attitude.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import matplotlib                         # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt           # noqa: E402

from envelope import config as cfg                    # noqa: E402
from envelope.missions import load_missions           # noqa: E402
from envelope.geometry import cone_boundary           # noqa: E402

LEG_COLORS = ["#1f77b4", "#2ca02c", "#9467bd", "#8c564b", "#17becf", "#bcbd22"]


_LON0 = [0.0]   # display longitude offset (map centered on the first cone)


def lonlat(d):
    d = np.atleast_2d(d)
    lon = np.arctan2(d[:, 1], d[:, 0]) - _LON0[0]
    lon = (lon + np.pi) % (2.0 * np.pi) - np.pi
    return lon, np.arcsin(np.clip(d[:, 2], -1, 1))


def _plot_broken(ax, lon, lat, **kw):
    """Plot a polyline on a Mollweide axis, breaking it at the +-180 deg seam."""
    jumps = np.where(np.abs(np.diff(lon)) > np.pi)[0]
    start = 0
    first = True
    for j in list(jumps) + [len(lon) - 1]:
        seg = slice(start, j + 1)
        if j + 1 - start >= 1:
            ax.plot(lon[seg], lat[seg], **kw)
            if first and "label" in kw:
                kw = dict(kw)
                kw.pop("label")
                first = False
        start = j + 1


def draw_sky(ax, mission, trace, result=None):
    """Sky map centered (in longitude) on the first cone."""
    b = np.asarray(mission["sensor_axis"])
    _LON0[0] = 0.0
    if mission["cones"]:
        a = np.asarray(mission["cones"][0]["axis"])
        _LON0[0] = float(np.arctan2(a[1], a[0]))
    # forbidden regions (filled on a grid, robust to the seam)
    lon_g, lat_g = np.meshgrid(np.linspace(-np.pi, np.pi, 361), np.linspace(-np.pi / 2, np.pi / 2, 181))
    lw = lon_g + _LON0[0]
    D = np.stack([np.cos(lat_g) * np.cos(lw), np.cos(lat_g) * np.sin(lw), np.sin(lat_g)], axis=-1)
    for c in mission["cones"]:
        inside = (D @ np.asarray(c["axis"]) > np.cos(c["half_angle"])).astype(float)
        ax.contourf(lon_g, lat_g, inside, levels=[0.5, 1.5], colors=["0.75"], alpha=0.8)
        lo, la = lonlat(cone_boundary(c["axis"], c["half_angle"], 361))
        _plot_broken(ax, lo, la, color="0.35", lw=1.0)
        lo0, la0 = lonlat(np.asarray(c["axis"]))
        ax.text(lo0[0], la0[0], c["name"], ha="center", va="center", fontsize=8, color="0.2")

    # targets and start
    lo, la = lonlat(np.asarray(mission["R0"]) @ b)
    ax.plot(lo, la, "o", color="k", ms=6, label="start")
    for i, T in enumerate(mission["targets"]):
        lo, la = lonlat(np.asarray(T) @ b)
        ax.plot(lo, la, "*", color=LEG_COLORS[i % len(LEG_COLORS)], ms=13, mec="k", mew=0.6)
        ax.text(lo[0] + 0.07, la[0] + 0.07, "T%d" % (i + 1), fontsize=8)

    if trace is not None:
        R = trace["R"].reshape(-1, 3, 3)
        d = R @ b
        lo, la = lonlat(d)
        k = trace["target_index"]
        for leg in range(len(mission["targets"]) + 1):
            idx = np.where(k == leg)[0]
            if idx.size == 0:
                continue
            idx = np.r_[max(idx[0] - 1, 0), idx]
            _plot_broken(ax, lo[idx], la[idx], color=LEG_COLORS[leg % len(LEG_COLORS)], lw=1.6)
        if result is not None and not result["success"]:
            ax.plot(lo[-1], la[-1], "x", color="red", ms=12, mew=2.5, label="failure")
    ax.grid(True, alpha=0.3)
    ax.set_xticklabels([])
    ax.legend(loc="lower right", fontsize=7)


def draw_histories(axs, mission, trace):
    t = trace["t"]
    k = trace["target_index"]
    ax = axs[0]
    ax.semilogy(t, np.maximum(np.degrees(trace["err"]), 1e-3), color="k", lw=1)
    ax.axhline(np.degrees(mission["tol_angle"]), color="g", ls="--", lw=0.8)
    for tk in t[np.where(np.diff(k) > 0)[0] + 1]:
        ax.axvline(tk, color="0.6", ls=":", lw=0.8)
    ax.set_ylabel("attitude error to\ncurrent target (deg)")

    ax = axs[1]
    rate = np.degrees(np.linalg.norm(trace["omega"], axis=1))
    ax.plot(t, rate, color="k", lw=1)
    ax.axhline(np.degrees(mission["omega_max"]), color="r", ls="--", lw=0.8)
    ax.set_ylabel("|omega| (deg/s)")

    ax = axs[2]
    tau_max = np.asarray(mission["tau_max"])
    for i, c in enumerate(["#d62728", "#2ca02c", "#1f77b4"]):
        ax.step(t, trace["tau"][:, i] / tau_max[i], where="post", color=c, lw=0.8, label="xyz"[i])
    ax.set_ylim(-1.1, 1.1)
    ax.set_ylabel("tau_i / tau_max,i")
    ax.legend(fontsize=7, ncol=3, loc="upper right")
    ax.set_xlabel("t (s)")

    ax = axs[3]
    clr = trace["clearance"]
    for j, c in enumerate(mission["cones"]):
        ax.plot(t, np.degrees(clr[:, j]), lw=1, label=c["name"])
    ax.axhline(0.0, color="r", ls="--", lw=0.8)
    ax.set_ylabel("cone clearance (deg)")
    ax.set_xlabel("t (s)")
    if mission["cones"]:
        ax.legend(fontsize=7)


def plot_run(mission, trace, result, path):
    fig = plt.figure(figsize=(11, 8.5))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.6, 1, 1])
    ax0 = fig.add_subplot(gs[0, :], projection="mollweide")
    draw_sky(ax0, mission, trace, result)
    status = ("OK, T = %.1f s" % result["completion_time"]) if result["success"] else \
        "FAILED (%s at t = %.1f s)" % (result["reason"], result["fail_time"] or 0.0)
    ax0.set_title("%s [%s]: %s" % (mission["name"], mission["family"], status), fontsize=11)
    axs = [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]),
           fig.add_subplot(gs[2, 0]), fig.add_subplot(gs[2, 1])]
    draw_histories(axs, mission, trace)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=os.path.join(HERE, cfg.RESULTS_DIR))
    ap.add_argument("--missions", default=os.path.join(HERE, cfg.DEFAULT_MISSIONS))
    ap.add_argument("--only", default=None)
    ap.add_argument("--failed", action="store_true")
    args = ap.parse_args()

    missions = {m["name"]: m for m in load_missions(args.missions)}
    fig_dir = os.path.join(args.results, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    runs = sorted(glob.glob(os.path.join(args.results, "runs", "*.json")))
    only = set(args.only.split(",")) if args.only else None
    n = 0
    for rp in runs:
        with open(rp) as f:
            res = json.load(f)
        name = res["name"]
        if only and name not in only:
            continue
        if args.failed and res["success"]:
            continue
        tp = os.path.join(args.results, "traces", name + ".npz")
        if name not in missions or not os.path.exists(tp):
            print("skipping %s (mission or trace missing)" % name)
            continue
        trace = dict(np.load(tp))
        plot_run(missions[name], trace, res, os.path.join(fig_dir, name + ".png"))
        n += 1
    print("wrote %d figure(s) to %s" % (n, fig_dir))


if __name__ == "__main__":
    main()
