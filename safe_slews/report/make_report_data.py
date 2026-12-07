#!/usr/bin/env python3
"""
Regenerate every number and figure used in report/report.tex.

    python report/make_report_data.py          # about 5 minutes with 16 cores

Writes report/figures/*.png and report/data/numbers.json.
"""
import copy
import importlib.util
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import matplotlib                                  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                    # noqa: E402

import run_all                                     # noqa: E402
import visualize                                   # noqa: E402
from envelope.missions import load_missions        # noqa: E402
from envelope.simulate import run_mission          # noqa: E402
from envelope.so3 import log_so3, exp_so3          # noqa: E402

CTRL = os.path.join(ROOT, "student_code", "my_controller.py")
CTRL_NA = os.path.join(ROOT, "tools", "controller_no_adapt.py")
FIG = os.path.join(HERE, "figures")
DATA = os.path.join(HERE, "data")
JOBS = min(16, os.cpu_count() or 1)
S_ADAPT = [1.0, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.02]
S_NOADAPT = [1.0, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5]
FAMS = ["direct", "detour", "demanding"]


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def loss_variants(missions, s):
    if s == 1.0:
        return copy.deepcopy(missions)
    out = []
    for m in missions:
        m2 = copy.deepcopy(m)
        m2["tau_max_actual"] = m2["tau_max"] * s
        m2["T_max"] = m2["T_max"] / np.sqrt(s)
        m2["name"] += "_loss%.2f" % s
        out.append(m2)
    return out


def family_stats(results):
    st = {}
    for fam in FAMS + ["ALL"]:
        rs = [r for r in results if fam == "ALL" or r["family"] == fam]
        st[fam] = {"ok": int(sum(r["success"] for r in rs)), "n": len(rs),
                   "ratio": float(np.mean([r["speed_ratio"] for r in rs]))}
    return st


def stopping_analysis(mission, trace, cone_j):
    """Figure-1.3 quantities: clearance and stopping angle v^2/(2 alpha) of the approach."""
    I_inv = np.linalg.inv(mission["inertia"])
    tau = np.asarray(mission.get("tau_max_actual", mission["tau_max"]))
    b = mission["sensor_axis"]
    s = mission["cones"][cone_j]["axis"]
    t = trace["t"]
    clr = trace["clearance"][:, cone_j]
    R = trace["R"].reshape(-1, 3, 3)
    stop = np.zeros(len(t))
    for i in range(len(t)):
        g = np.cross(b, R[i].T @ s)              # c_dot = omega . g   (A2)
        n = g / max(np.linalg.norm(g), 1e-12)
        v = float(trace["omega"][i] @ n)         # rate at which the clearance shrinks
        alpha = float(np.sum(np.abs(I_inv @ n) * tau))
        stop[i] = v * v / (2 * alpha) if v > 0 else 0.0
    safe = stop <= clr
    i_nr = int(np.where(safe)[0][-1]) + 1 if np.any(safe) else 0
    return t, clr, stop, i_nr


def instrumented_run(ctrl_mod, mission):
    """Run and log, per step, the segment, the reference progress and the tracking error."""
    log = []

    def ctrl(state, m, memory):
        tau = ctrl_mod.compute_torque(state, m, memory)
        legs = memory["legs"]
        k = memory["leg"]
        segs = legs[k]["segs"]
        if segs:
            p = segs[memory["seg"]]
            ts = state["t"] - memory["seg_t0"]
            th, _ = ctrl_mod._profile_eval(p, ts)
            Rref = p["R0"] @ exp_so3(p["u"] * th)
            err = float(np.linalg.norm(log_so3(state["R"].T @ Rref)))
            log.append((state["t"], k, memory["seg"], ts, p["T"], err))
        return tau
    res, tr = run_mission(ctrl, mission)
    return res, tr, np.array(log)


def main():
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(DATA, exist_ok=True)
    public = load_missions(os.path.join(ROOT, "missions", "public_missions.json"))
    byname = {m["name"]: m for m in public}
    num = {}

    # ---------------------------------------------------------- public missions
    out_pub = os.path.join(DATA, "public")
    res_pub = run_all.run(CTRL, public, out_pub, jobs=JOBS, quiet=True)
    num["public"] = family_stats(res_pub)
    num["public_rows"] = [{k: r[k] for k in ("name", "family", "completion_time", "T_ref", "speed_ratio",
                                              "min_clearance_deg", "max_rate_dps", "omega_max_dps",
                                              "controller_time_s")} for r in res_pub]
    worst = min(res_pub, key=lambda r: r["min_clearance_deg"])
    num["min_clearance_mission"] = worst["name"]
    for name in ["detour_08", worst["name"]]:
        tr = dict(np.load(os.path.join(out_pub, "traces", name + ".npz")))
        with open(os.path.join(out_pub, "runs", name + ".json")) as f:
            r = json.load(f)
        visualize.plot_run(byname[name], tr, r, os.path.join(FIG, name + ".png"))

    # planner statistics
    mc = load_module(CTRL, "mc_report")
    wp = {f: [] for f in FAMS}
    for m in public:
        for leg in mc.plan_mission(m):
            wp[m["family"]].append(len(leg["path"]) - 2)
    num["waypoints"] = {f: {str(n): wp[f].count(n) for n in sorted(set(wp[f]))} for f in FAMS}

    # -------------------------------------------------------- torque-loss sweep
    num["loss_adapt"], num["loss_noadapt"], first_fail = {}, {}, None
    for s in S_ADAPT:
        rs = run_all.run(CTRL, loss_variants(public, s), os.path.join(DATA, "adapt_%.2f" % s),
                         jobs=JOBS, save_traces=False, quiet=True)
        num["loss_adapt"]["%.2f" % s] = family_stats(rs)
        print("adaptive  s=%.2f" % s, num["loss_adapt"]["%.2f" % s]["ALL"])
    for s in S_NOADAPT:
        rs = run_all.run(CTRL_NA, loss_variants(public, s), os.path.join(DATA, "noadapt_%.2f" % s),
                         jobs=JOBS, save_traces=False, quiet=True)
        num["loss_noadapt"]["%.2f" % s] = family_stats(rs)
        num["loss_noadapt"]["%.2f" % s]["failures"] = [
            {"name": r["name"], "reason": r["reason"], "t": r["fail_time"], "message": r["message"]}
            for r in rs if not r["success"]]
        print("no-adapt  s=%.2f" % s, num["loss_noadapt"]["%.2f" % s]["ALL"])
        if first_fail is None and num["loss_noadapt"]["%.2f" % s]["failures"]:
            first_fail = s
    num["first_noadapt_failure_s"] = first_fail

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.0))
    sa = np.array(S_ADAPT)
    sn = np.array(S_NOADAPT)
    succ_a = [num["loss_adapt"]["%.2f" % s]["ALL"]["ok"] / 30 * 100 for s in sa]
    succ_n = [num["loss_noadapt"]["%.2f" % s]["ALL"]["ok"] / 30 * 100 for s in sn]
    rat_a = [num["loss_adapt"]["%.2f" % s]["ALL"]["ratio"] for s in sa]
    rat_n = [num["loss_noadapt"]["%.2f" % s]["ALL"]["ratio"] for s in sn]
    ax[0].plot(sa, succ_a, "o-", label="adaptive (submitted)")
    ax[0].plot(sn, succ_n, "s--", label="adaptation off")
    ax[0].set_xlabel("torque scale s")
    ax[0].set_ylabel("success rate (%)")
    ax[0].invert_xaxis()
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)
    ss = np.linspace(0.02, 1, 200)
    ax[1].plot(sa, rat_a, "o-", label="adaptive (submitted)")
    ax[1].plot(sn, rat_n, "s--", label="adaptation off")
    ax[1].plot(ss, rat_a[0] * np.sqrt(ss), "k:", lw=1, label=r"prediction $C(1)\sqrt{s}$")
    ax[1].set_xlabel("torque scale s")
    ax[1].set_ylabel(r"mean $T_{ref}/T$")
    ax[1].invert_xaxis()
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "torque_loss.png"), dpi=150)
    plt.close(fig)

    # --------------------------------------------------------- failure analysis
    na = load_module(CTRL_NA, "na_report")._mod
    fails = num["loss_noadapt"]["%.2f" % first_fail]["failures"][:3]
    variants = {m["name"]: m for m in loss_variants(public, first_fail)}
    num["failure_analysis"] = []
    fig, axs = plt.subplots(1, len(fails), figsize=(4.0 * len(fails), 2.8), squeeze=False)
    for ax, f in zip(axs[0], fails):
        m = variants[f["name"]]
        res, tr, log = instrumented_run(na, m)
        j = int(np.argmin(tr["clearance"][-1]))
        t, clr, stop, i_nr = stopping_analysis(m, tr, j)
        t_nr = float(t[min(i_nr, len(t) - 1)])
        leg = int(tr["target_index"][-1])
        leg_start = float(t[np.argmax(tr["target_index"] == leg)])
        lg = log[log[:, 1] == leg]
        ref_done = lg[lg[:, 3] >= lg[:, 4]]
        seg_switch = lg[np.r_[False, np.diff(lg[:, 2]) != 0]]
        entry = {
            "name": f["name"], "fail_t": res["fail_time"], "cone": m["cones"][j]["name"],
            "leg": leg + 1, "leg_start": leg_start, "t_no_return": t_nr,
            "lead_time": res["fail_time"] - t_nr,
            "max_track_err_deg_leg": float(np.degrees(lg[:, 5].max())),
            "first_seg_ref_done_t": float(ref_done[0, 0]) if len(ref_done) else None,
            "track_err_at_ref_done_deg": float(np.degrees(ref_done[0, 5])) if len(ref_done) else None,
            "seg_switch_t": [float(x) for x in seg_switch[:, 0]],
            "n_segments_leg": int(lg[:, 2].max()) + 1,
            "clr_at_no_return_deg": float(np.degrees(clr[min(i_nr, len(t) - 1)])),
        }
        num["failure_analysis"].append(entry)
        w = (t >= leg_start - 5)
        ax.plot(t[w], np.degrees(clr[w]), "k", lw=1.2, label="clearance")
        ax.plot(t[w], np.degrees(np.minimum(stop[w], 1.0)), "r", lw=1.0, label=r"stopping angle $v^2/2\alpha$")
        ax.axvline(t_nr, color="k", ls="--", lw=0.8)
        ax.axhline(0, color="r", ls=":", lw=0.8)
        ax.set_ylim(-1, max(5.0, min(40.0, np.degrees(clr[w]).max() + 2)))
        ax.set_title("%s (leg %d)" % (f["name"], leg + 1), fontsize=9)
        ax.set_xlabel("t (s)")
        ax.set_ylabel("deg")
        ax.legend(fontsize=7, loc="upper right")
        ax.grid(alpha=0.3)
        if f is fails[1] or len(fails) == 1:
            visualize.plot_run(m, tr, res, os.path.join(FIG, f["name"] + "_skymap.png"))
        print("failure", entry)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "failure_analysis.png"), dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------- A3 numbers
    a3 = []
    for name in ["direct_01", "detour_01", "demanding_01", "demanding_03"]:
        m = byname[name]
        I, T, w = m["inertia"], m["tau_max"], m["omega_max"]
        lam, V = np.linalg.eigh(I)
        axes = {"principal (min $I$)": V[:, 0], "principal (max $I$)": V[:, 2],
                "halfway (min, max)": (V[:, 0] + V[:, 2]) / np.sqrt(2)}
        for lab, u in axes.items():
            Iu = I @ u
            g = np.cross(u, Iu)
            nz = np.abs(Iu) > 1e-12
            a = float(np.min((T[nz] - w ** 2 * np.abs(g[nz])) / np.abs(Iu[nz])))
            a3.append({"mission": name, "axis": lab, "alpha": a, "t_stop": w / a,
                       "th_stop_deg": float(np.degrees(w ** 2 / (2 * a)))})
        Iinv = np.linalg.inv(I)
        best = max((np.linalg.norm(Iinv @ (np.array(sg) * T)), sg)
                   for sg in [(1, 1, 1), (1, 1, -1), (1, -1, 1), (-1, 1, 1)])
        principal = max(float(np.min(T / np.maximum(np.abs(I @ V[:, k]), 1e-12))) for k in range(3))
        a3.append({"mission": name, "axis": "A3(d) best (box vertex)", "alpha": float(best[0]),
                   "alpha_principal_best": principal})
    num["A3"] = a3

    with open(os.path.join(DATA, "numbers.json"), "w") as f:
        json.dump(num, f, indent=1, default=float)
    print(json.dumps({k: num[k] for k in ("public", "min_clearance_mission", "waypoints",
                                          "first_noadapt_failure_s")}, indent=1))
    print(json.dumps(num["A3"], indent=1))


if __name__ == "__main__":
    main()
