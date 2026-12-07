"""
ECE 470 Final Project -- Safe Slews
Student controller.  THIS IS THE ONLY FILE YOU SUBMIT.

You may import numpy, the Python standard library, envelope.so3, and the
Modern Robotics library (modern_robotics).  Put any helper functions you
need in this file.

Design: plan, time, track.

  1. Path planning (first call, whole mission).  Each leg is a chain of
     geodesics (rotations about a fixed axis, A5) through waypoint attitudes.
     A geodesic is accepted only if the analytic test of A5(c) shows that the
     sensor stays at least CONE_MARGIN outside every cone.  The direct
     geodesic is used when it is clear; otherwise a single waypoint is found
     by sampling + local refinement, and if none exists, a roadmap of sampled
     attitudes is searched with Dijkstra.  The cost of a path is its
     estimated rest-to-rest execution time (A3), so the planner prefers fast
     body axes, not only short rotations.
  2. Time allocation.  Every geodesic is executed rest-to-rest about its
     fixed body axis u with the time-optimal profile under the exact per-axis
     torque constraint |I u thdd + thd^2 (u x I u)| <= TORQUE_FRACTION tau_max
     (A3a) and thd <= RATE_FRACTION omega_max.
  3. Tracking.  Computed torque: feedforward I wdot_ref + w x I w plus PD
     feedback on the attitude error log(R^T R_ref).  The feedback is scaled
     down so that the total never leaves the torque box, and a rate guard
     keeps ||w|| below omega_max.  The next geodesic starts only once the
     spacecraft has settled on the waypoint.
  4. Torque-loss adaptation.  The torque actually applied over the last
     period is recovered from the measured rates (I dw/dt + w x I w).  If it
     is smaller than the command, the torque limits are lowered to what was
     delivered and the rest of the mission is re-timed on the same safe
     paths (A4); the current segment restarts from the measured state.

Everything is computed from body-frame quantities and from attitudes relative
to R0 / the targets, so a rotated world frame gives identical torques.
"""
import heapq

import numpy as np

from envelope.so3 import exp_so3, log_so3

GROUP = ["netid1", "netid2"]      # NetIDs of the members of your group

# ---------------------------------------------------------------- parameters
TORQUE_FRACTION = 0.95            # fraction of tau_max used by the plan
RATE_FRACTION = 0.96              # fraction of omega_max used by the plan
CONE_MARGIN_DEG = (3.0, 1.5, 0.5)  # planning margins, tried in this order
WN, ZETA = 0.5, 1.0               # tracking feedback: natural freq (rad/s), damping
RATE_GUARD = 0.99                 # rate guard engages at this fraction of omega_max
SETTLE_ANGLE = np.radians(0.5)    # waypoint reached: attitude error below this ...
SETTLE_RATE = np.radians(0.1)     # ... and speed below this
ADAPT_TORQUE = True               # estimate the delivered torque online and re-time
RETIME_ERROR = np.radians(1.0)    # re-time the segment if the tracking error exceeds this
N_SAMPLES = 3000                  # single-waypoint candidates per leg
N_ROADMAP = 300                   # roadmap nodes per leg (fallback)
N_REFINE = 60                     # local refinement iterations
SEED = 0


# ======================================================= batched SO(3) tools
def _hat_batch(w):
    W = np.zeros(w.shape[:-1] + (3, 3))
    W[..., 0, 1] = -w[..., 2]
    W[..., 0, 2] = w[..., 1]
    W[..., 1, 0] = w[..., 2]
    W[..., 1, 2] = -w[..., 0]
    W[..., 2, 0] = -w[..., 1]
    W[..., 2, 1] = w[..., 0]
    return W


def _exp_batch(w):
    """Rodrigues' formula for an (N, 3) array of rotation vectors."""
    th = np.linalg.norm(w, axis=-1)
    W = _hat_batch(w)
    small = th < 1e-8
    ths = np.where(small, 1.0, th)
    A = np.where(small, 1.0, np.sin(ths) / ths)
    B = np.where(small, 0.5, (1.0 - np.cos(ths)) / ths ** 2)
    return np.eye(3) + A[..., None, None] * W + B[..., None, None] * (W @ W)


def _log_batch(M):
    """Rotation vectors (N, 3) of rotation matrices (N, 3, 3).

    Goes through the unit quaternion (Shepperd's method), which is accurate
    for every angle, including angles close to pi.
    """
    m00, m11, m22 = M[:, 0, 0], M[:, 1, 1], M[:, 2, 2]
    tr = m00 + m11 + m22
    case = np.argmax(np.stack([tr, m00, m11, m22], axis=1), axis=1)
    q = np.empty((len(M), 4))
    with np.errstate(divide="ignore", invalid="ignore"):
        r0 = np.sqrt(np.maximum(1.0 + tr, 0.0))
        r1 = np.sqrt(np.maximum(1.0 + m00 - m11 - m22, 0.0))
        r2 = np.sqrt(np.maximum(1.0 - m00 + m11 - m22, 0.0))
        r3 = np.sqrt(np.maximum(1.0 - m00 - m11 + m22, 0.0))
        d21, d02, d10 = M[:, 2, 1] - M[:, 1, 2], M[:, 0, 2] - M[:, 2, 0], M[:, 1, 0] - M[:, 0, 1]
        s01, s02, s12 = M[:, 0, 1] + M[:, 1, 0], M[:, 0, 2] + M[:, 2, 0], M[:, 1, 2] + M[:, 2, 1]
        cands = [
            np.stack([r0 / 2, d21 / (2 * r0), d02 / (2 * r0), d10 / (2 * r0)], 1),
            np.stack([d21 / (2 * r1), r1 / 2, s01 / (2 * r1), s02 / (2 * r1)], 1),
            np.stack([d02 / (2 * r2), s01 / (2 * r2), r2 / 2, s12 / (2 * r2)], 1),
            np.stack([d10 / (2 * r3), s02 / (2 * r3), s12 / (2 * r3), r3 / 2], 1),
        ]
    for c in range(4):
        sel = case == c
        q[sel] = cands[c][sel]
    q[q[:, 0] < 0] *= -1.0
    v = q[:, 1:]
    s = np.linalg.norm(v, axis=1)
    th = 2.0 * np.arctan2(s, q[:, 0])
    scale = np.where(s > 1e-12, th / np.where(s > 1e-12, s, 1.0), 2.0)
    return v * scale[:, None]


def _random_rotations(rng, n):
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    R = np.empty((n, 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - z * w)
    R[:, 0, 2] = 2 * (x * z + y * w)
    R[:, 1, 0] = 2 * (x * y + z * w)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - x * w)
    R[:, 2, 0] = 2 * (x * z - y * w)
    R[:, 2, 1] = 2 * (y * z + x * w)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def _random_rotvecs(rng, n, max_angle):
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return d * (max_angle * rng.random(n))[:, None]


# ========================================================== geodesic checks
def _geodesics(R_from, R_to, ctx, margin):
    """Geodesics R_from -> R_to (batched, broadcasting over the leading axis).

    Returns (u, theta, clear): the body-frame unit axis, the angle, and
    whether the sensor stays outside every cone enlarged by `margin` (A5c).
    Along the geodesic the sensor direction d0 = R_from b is rotated about
    the fixed world axis k = R_from u, so for a cone axis s
        s . d(phi) = A + B cos(phi) + C sin(phi),   0 <= phi <= theta,
    with A = (s.k)(k.d0), B = s.d0 - A, C = s.(k x d0).  Its maximum is at
    phi* = atan2(C, B) if phi* <= theta, otherwise at an endpoint.
    """
    R_from = np.asarray(R_from)
    R_to = np.asarray(R_to)
    M = np.swapaxes(R_from, -1, -2) @ R_to
    M = M.reshape(-1, 3, 3)
    E = _log_batch(M)
    th = np.linalg.norm(E, axis=1)
    u = E / np.where(th > 1e-12, th, 1.0)[:, None]
    u[th <= 1e-12] = np.array([1.0, 0.0, 0.0])
    Rf = np.broadcast_to(R_from, M.shape) if R_from.ndim == 2 else R_from.reshape(-1, 3, 3)
    k = np.einsum("nij,nj->ni", Rf, u)
    d0 = Rf @ ctx["b"]
    kxd0 = np.cross(k, d0)
    kd0 = np.einsum("ni,ni->n", k, d0)
    clear = np.ones(len(th), dtype=bool)
    for s, gam in zip(ctx["cone_axes"], ctx["cone_half"]):
        A = (k @ s) * kd0
        B = d0 @ s - A
        C = kxd0 @ s
        phi = np.mod(np.arctan2(C, B), 2.0 * np.pi)
        f_end = np.maximum(d0 @ s, A + B * np.cos(th) + C * np.sin(th))
        fmax = np.where(phi <= th, A + np.hypot(B, C), f_end)
        clear &= fmax <= np.cos(gam + margin)
    return u, th, clear


def _seg_time_estimate(u, th, ctx):
    """Rough rest-to-rest time (s) of turns by th about body axes u (A3)."""
    I, Tq, vc = ctx["I"], ctx["Tq"], ctx["vmax"]
    Iu = u @ I.T
    g = np.abs(np.cross(u, Iu))
    aIu = np.maximum(np.abs(Iu), 1e-12)
    a0 = np.min(Tq / aIu, axis=1)
    ac = np.min((Tq - vc ** 2 * g) / aIu, axis=1)
    alpha = np.maximum(0.5 * (a0 + ac), 0.2 * a0)
    trap = th >= vc ** 2 / alpha
    t = np.where(trap, th / vc + vc / alpha, 2.0 * np.sqrt(th / alpha))
    return t + 1.0           # stop/restart overhead at the end of the segment


def _path_cost(Rs, ctx, margin):
    """Total time estimate of the chain of geodesics through Rs (inf if unsafe)."""
    Rs = np.asarray(Rs)
    u, th, ok = _geodesics(Rs[:-1], Rs[1:], ctx, margin)
    if not np.all(ok):
        return np.inf
    return float(np.sum(_seg_time_estimate(u, th, ctx)))


# ============================================================ path planning
def _refine(path, ctx, margin, rng):
    """Local random search on the interior waypoints of a safe path."""
    path = [np.array(P) for P in path]
    best = _path_cost(path, ctx, margin)
    n_pert = 40
    for it in range(N_REFINE):
        step = np.radians(10.0) * (0.02 ** (it / max(1, N_REFINE - 1)))
        for j in range(1, len(path) - 1):
            Rw = path[j] @ _exp_batch(_random_rotvecs(rng, n_pert, step))
            u1, t1, ok1 = _geodesics(path[j - 1], Rw, ctx, margin)
            u2, t2, ok2 = _geodesics(Rw, path[j + 1], ctx, margin)
            c = _seg_time_estimate(u1, t1, ctx) + _seg_time_estimate(u2, t2, ctx)
            c[~(ok1 & ok2)] = np.inf
            i = int(np.argmin(c))
            if np.isfinite(c[i]):
                trial = path[:j] + [Rw[i]] + path[j + 1:]
                ct = _path_cost(trial, ctx, margin)
                if ct < best:
                    best, path = ct, trial
    return path, best


def _single_waypoint(Ra, Rb, ctx, margin, rng):
    e = log_so3(Ra.T @ Rb)
    n1 = N_SAMPLES // 2
    n2 = N_SAMPLES - n1
    sig = rng.random(n1)
    G = Ra @ _exp_batch(sig[:, None] * e[None, :])
    near = G @ _exp_batch(_random_rotvecs(rng, n1, np.radians(120.0)))
    far = Ra @ _random_rotations(rng, n2)
    Rw = np.concatenate([near, far], axis=0)
    u1, t1, ok1 = _geodesics(Ra, Rw, ctx, margin)
    u2, t2, ok2 = _geodesics(Rw, Rb, ctx, margin)
    c = _seg_time_estimate(u1, t1, ctx) + _seg_time_estimate(u2, t2, ctx)
    c[~(ok1 & ok2)] = np.inf
    if not np.any(np.isfinite(c)):
        return None, np.inf
    best_path, best_cost = None, np.inf
    for i in np.argsort(c)[:3]:
        if not np.isfinite(c[i]):
            break
        p, cost = _refine([Ra, Rw[i], Rb], ctx, margin, rng)
        if cost < best_cost:
            best_path, best_cost = p, cost
    return best_path, best_cost


def _roadmap(Ra, Rb, ctx, margin, rng):
    """Dijkstra on a random roadmap of safe attitudes (any number of waypoints)."""
    e = log_so3(Ra.T @ Rb)
    n = 4 * N_ROADMAP
    sig = rng.random(n // 2)
    near = (Ra @ _exp_batch(sig[:, None] * e[None, :])) @ _exp_batch(
        _random_rotvecs(rng, n // 2, np.radians(150.0)))
    far = Ra @ _random_rotations(rng, n - n // 2)
    P = np.concatenate([near, far], axis=0)
    _, _, ok = _geodesics(P, P, ctx, margin)       # zero-length: point check
    P = P[ok][:N_ROADMAP]
    nodes = np.concatenate([Ra[None], Rb[None], P], axis=0)
    m = len(nodes)
    I_, J_ = np.triu_indices(m, 1)
    u, th, okp = _geodesics(nodes[I_], nodes[J_], ctx, margin)
    w = _seg_time_estimate(u, th, ctx)
    adj = [[] for _ in range(m)]
    for a, b_, c in zip(I_[okp], J_[okp], w[okp]):
        adj[a].append((b_, c))
        adj[b_].append((a, c))
    dist = np.full(m, np.inf)
    prev = np.full(m, -1)
    dist[0] = 0.0
    heap = [(0.0, 0)]
    while heap:
        d, a = heapq.heappop(heap)
        if d > dist[a]:
            continue
        if a == 1:
            break
        for b_, c in adj[a]:
            if d + c < dist[b_]:
                dist[b_] = d + c
                prev[b_] = a
                heapq.heappush(heap, (d + c, b_))
    if not np.isfinite(dist[1]):
        return None, np.inf
    idx = [1]
    while idx[-1] != 0:
        idx.append(prev[idx[-1]])
    path = [nodes[i] for i in reversed(idx)]
    return _refine(path, ctx, margin, rng)


def _plan_leg(Ra, Rb, ctx, rng):
    """Chain of attitudes [Ra, W1, ..., Rb] whose geodesics are all safe."""
    for mdeg in CONE_MARGIN_DEG:
        margin = np.radians(mdeg)
        if np.isfinite(_path_cost([Ra, Rb], ctx, margin)):
            return [Ra, Rb]
        p1, c1 = _single_waypoint(Ra, Rb, ctx, margin, rng)
        p2, c2 = _roadmap(Ra, Rb, ctx, margin, rng)
        if c2 < c1:
            p1, c1 = p2, c2
        if p1 is not None:
            return p1
    return [Ra, Rb]       # no safe path found: fall back to the geodesic


# =========================================================== time allocation
def _axis_profile(u, theta, ctx, v0=0.0, n=600):
    """Time-optimal turn by theta about the body axis u, from rate v0 to rest.

    With w = u thd, Euler's equation gives tau = a thdd + g thd^2 with
    a = I u and g = u x I u (A3a).  The per-axis bound |tau_i| <= Tq_i gives,
    at each speed v, an interval [lo(v), hi(v)] of feasible thdd; the profile
    accelerates with hi until it meets the braking curve (thdd = lo) that
    ends at rest, with a coast at vmax in between if it is reached.
    """
    I, Tq = ctx["I"], ctx["Tq"]
    a = I @ u
    g = np.cross(u, a)

    def bounds(v):
        v2 = v * v
        lo = np.full(v.shape, -np.inf)
        hi = np.full(v.shape, np.inf)
        for i in range(3):
            if abs(a[i]) > 1e-12:
                l_ = (-Tq[i] - g[i] * v2) / a[i]
                h_ = (Tq[i] - g[i] * v2) / a[i]
                if a[i] < 0:
                    l_, h_ = h_, l_
                lo, hi = np.maximum(lo, l_), np.minimum(hi, h_)
            else:
                bad = abs(g[i]) * v2 > Tq[i]
                hi = np.where(bad, -np.inf, hi)
                lo = np.where(bad, np.inf, lo)
        return lo, hi

    # speed cap: omega limit, and keep at least 30 % of the rest acceleration
    vv = np.linspace(0.0, ctx["vmax"], 400)
    lo, hi = bounds(vv)
    good = (hi >= 0.3 * hi[0]) & (-lo >= 0.3 * -lo[0])
    vcap = vv[-1] if np.all(good) else vv[max(1, int(np.argmin(good)) - 1)]

    v0 = min(max(0.0, v0), vcap)

    def tables(vtop):
        # acceleration v0 -> vtop, braking vtop -> 0 (tabulated from rest up)
        va = np.linspace(v0, vtop, n)
        vd = np.linspace(0.0, vtop, n)
        vma, vmd = 0.5 * (va[1:] + va[:-1]), 0.5 * (vd[1:] + vd[:-1])
        dta = np.diff(va) / np.maximum(bounds(vma)[1], 1e-12)
        dtd = np.diff(vd) / np.maximum(-bounds(vmd)[0], 1e-12)
        ta = np.r_[0.0, np.cumsum(dta)]
        tha = np.r_[0.0, np.cumsum(vma * dta)]
        td = np.r_[0.0, np.cumsum(dtd)]
        thd = np.r_[0.0, np.cumsum(vmd * dtd)]
        return va, ta, tha, vd, td, thd

    tabs = tables(vcap)
    S = tabs[2] + np.interp(tabs[0], tabs[3], tabs[5])   # angle to stop via each peak speed
    if S[-1] <= theta:
        vp = vcap
    elif S[0] >= theta:
        vp = v0                    # cannot stop in time: brake at once
    else:
        vp = float(np.interp(theta, S, tabs[0]))
    va, ta, tha, vd, td, thd = tables(vp)
    Sp = tha[-1] + thd[-1]
    if Sp > theta:                 # interpolation residue: scale onto theta
        tha, thd = tha * theta / Sp, thd * theta / Sp
        coast = 0.0
    else:
        coast = (theta - Sp) / max(vp, 1e-12)
    return {"u": u, "theta": theta, "va": va, "ta": ta, "tha": tha, "vd": vd, "td": td,
            "thd": thd, "T1": ta[-1], "T2": coast, "T": ta[-1] + coast + td[-1], "vp": vp,
            "v0": v0}


def _profile_eval(p, t):
    """(angle, rate) of the profile p at time t since the segment start."""
    if t <= 0.0:
        return 0.0, p["v0"]
    if t >= p["T"]:
        return p["theta"], 0.0
    if t < p["T1"]:
        return float(np.interp(t, p["ta"], p["tha"])), float(np.interp(t, p["ta"], p["va"]))
    if t < p["T1"] + p["T2"]:
        return p["tha"][-1] + p["vp"] * (t - p["T1"]), p["vp"]
    r = p["T"] - t
    return p["theta"] - float(np.interp(r, p["td"], p["thd"])), float(np.interp(r, p["td"], p["vd"]))


# ================================================================== planning
def _make_ctx(mission, tau_lim=None):
    tau_lim = np.asarray(mission["tau_max"], float) if tau_lim is None else tau_lim
    return {
        "I": np.asarray(mission["inertia"], float),
        "Tq": TORQUE_FRACTION * tau_lim,
        "vmax": RATE_FRACTION * float(mission["omega_max"]),
        "b": np.asarray(mission["sensor_axis"], float),
        "cone_axes": [np.asarray(c["axis"], float) for c in mission["cones"]],
        "cone_half": [float(c["half_angle"]) for c in mission["cones"]],
    }


def _segment(P0, P1, ctx, v0=0.0):
    """Timed geodesic P0 -> P1 (None if P0 = P1)."""
    e = log_so3(P0.T @ P1)
    th = float(np.linalg.norm(e))
    if th < 1e-9:
        return None
    prof = _axis_profile(e / th, th, ctx, v0=v0)
    prof["R0"], prof["R1"] = P0, P1
    return prof


def _time_path(path, ctx):
    segs = [_segment(P0, P1, ctx) for P0, P1 in zip(path[:-1], path[1:])]
    return [s for s in segs if s is not None]


def plan_mission(mission):
    """Waypoint chains and timed segments for every leg of the mission."""
    ctx = _make_ctx(mission)
    attitudes = [np.asarray(mission["R0"], float)] + [np.asarray(T, float) for T in mission["targets"]]
    legs = []
    for k in range(len(attitudes) - 1):
        rng = np.random.default_rng(SEED + k)
        path = _plan_leg(attitudes[k], attitudes[k + 1], ctx, rng)
        legs.append({"path": path, "segs": _time_path(path, ctx), "target": attitudes[k + 1]})
    return legs


def _retime(memory, state, mission):
    """Re-time the rest of the mission with the current torque-limit estimate.

    The paths do not change (A4: a slower execution of a safe path is still
    safe); the current segment restarts from the current attitude and rate.
    """
    ctx = _make_ctx(mission, memory["tau_lim"])
    k = memory["leg"]
    for leg in memory["legs"][k + 1:]:
        leg["segs"] = _time_path(leg["path"], ctx)
    _restart_segment(memory, state, ctx)


def _restart_segment(memory, state, ctx):
    """Restart the current segment from the measured attitude and rate."""
    k = memory["leg"]
    if k < 0 or k >= len(memory["legs"]):
        return
    segs = memory["legs"][k]["segs"]
    j = memory["seg"]
    if not segs:
        return
    R, w = state["R"], state["omega"]
    P1 = segs[j]["R1"]
    u, _, ok = _geodesics(R, P1, ctx, np.radians(min(CONE_MARGIN_DEG)))
    if not ok[0]:
        return                 # the direct way back to the path is unsafe: keep the old reference
    cur = _segment(R, P1, ctx, v0=float(w @ u[0]))
    rest = [_segment(s["R0"], s["R1"], ctx) for s in segs[j + 1:]]
    memory["legs"][k]["segs"] = segs[:j] + ([cur] if cur is not None else []) + \
        [s for s in rest if s is not None]
    if cur is None:
        memory["seg"] = max(0, min(j, len(memory["legs"][k]["segs"]) - 1))
    memory["seg_t0"] = state["t"]


def _update_torque_estimate(memory, state, mission):
    """Detect wheels that deliver less than commanded; True if the estimate dropped.

    Over one control period the applied torque is constant, so it can be
    recovered from the measured rates:  tau = I dw/dt + w_mid x I w_mid.
    """
    prev = memory.get("prev")
    if prev is None or not ADAPT_TORQUE:
        return False
    I = np.asarray(mission["inertia"], float)
    w0, tau_cmd = prev
    w1 = state["omega"]
    wm = 0.5 * (w0 + w1)
    tau_app = I @ (w1 - w0) / mission["dt"] + np.cross(wm, I @ wm)
    lim = memory["tau_lim"]
    tau_max = np.asarray(mission["tau_max"], float)
    dropped = False
    for i in range(3):
        c, a = abs(tau_cmd[i]), tau_app[i] * np.sign(tau_cmd[i])
        if c > 0.2 * lim[i] and 0.0 < a < lim[i] * 0.995 and c - a > max(5e-3 * c, 1e-6):
            lim[i] = a
            dropped = True
    if dropped:
        # axes that have not saturated yet are assumed to have lost as much
        np.minimum(lim, np.min(lim / tau_max) * tau_max, out=lim)
    return dropped


# ================================================================ controller
def _reference(memory, state, mission):
    """Reference attitude, body rate and body-rate increment over one period."""
    legs = memory["legs"]
    t = state["t"]
    dt = mission["dt"]
    k = min(state["target_index"], len(legs) - 1)
    switched = memory["leg"] != k
    if switched:
        memory["leg"], memory["seg"], memory["seg_t0"] = k, 0, t
    if not legs[k]["segs"]:
        return legs[k]["target"], np.zeros(3), np.zeros(3)
    R, w = state["R"], state["omega"]
    j = memory["seg"]
    while j < len(legs[k]["segs"]) - 1 and t - memory["seg_t0"] >= legs[k]["segs"][j]["T"] - 1e-9:
        err = np.linalg.norm(log_so3(R.T @ legs[k]["segs"][j]["R1"]))
        if err < SETTLE_ANGLE and np.linalg.norm(w) < SETTLE_RATE:
            j += 1
            memory["seg"], memory["seg_t0"] = j, t
            switched = True
        else:
            break
    if switched:
        _restart_segment(memory, state, _make_ctx(mission, memory["tau_lim"]))
    segs = legs[k]["segs"]
    if not segs:
        return legs[k]["target"], np.zeros(3), np.zeros(3)
    j = memory["seg"]
    p = segs[j]
    ts = t - memory["seg_t0"]
    th0, v0 = _profile_eval(p, ts)
    _, v1 = _profile_eval(p, ts + dt)
    R_ref = p["R0"] @ exp_so3(p["u"] * th0)
    return R_ref, p["u"] * v0, p["u"] * (v1 - v0)


def compute_torque(state, mission, memory):
    """
    Return the body-frame torque to apply for the next control period.

    Inputs
    ------
    state : dict (a fresh copy every call)
        "t"            float     time (s)
        "R"            (3, 3)    attitude: maps body to world coordinates
        "omega"        (3,)      body angular velocity (rad/s)
        "target_index" int       index of the target currently being acquired
        "dwell"        float     time the acquisition tolerances have held (s)
        "n_targets"    int       number of targets in the mission
        "step"         int       control-step counter (0 on the first call)

    mission : dict (the complete mission, known from the first call)
        "inertia" (3,3), "tau_max" (3,), "omega_max", "sensor_axis" (3,),
        "cones" [{"name", "axis" (3,), "half_angle"}], "R0" (3,3),
        "targets" [ (3,3), ... ], "tol_angle", "tol_rate", "dwell_time",
        "T_max", "T_ref", "dt" (control period), "name", "family".
        See envelope/missions.py for units.

    memory : dict
        Controller memory between calls (emptied at the start of every
        mission).  Holds the plan made at the first call and the progress
        along it.

    Returns
    -------
    tau : (3,) array      body-frame torque (N m).
    """
    if "legs" not in memory:
        memory["legs"] = plan_mission(mission)
        memory["leg"], memory["seg"], memory["seg_t0"] = -1, 0, 0.0
        memory["tau_lim"] = np.asarray(mission["tau_max"], float).copy()

    R = state["R"]
    w = state["omega"]
    I = np.asarray(mission["inertia"], float)
    dt = mission["dt"]
    w_max = mission["omega_max"]

    R_ref, w_ref, dw_ref = _reference(memory, state, mission)
    retime = _update_torque_estimate(memory, state, mission)
    Re = R.T @ R_ref
    e = log_so3(Re)
    if ADAPT_TORQUE and (retime or np.linalg.norm(e) > RETIME_ERROR):
        _retime(memory, state, mission)
        R_ref, w_ref, dw_ref = _reference(memory, state, mission)
        Re = R.T @ R_ref
        e = log_so3(Re)
    tau_max = memory["tau_lim"]

    # computed torque in the current body frame
    w_ref_b = Re @ w_ref
    gyro = np.cross(w, I @ w)
    tau_ff = I @ (Re @ dw_ref) / dt + gyro
    tau_fb = I @ (WN ** 2 * e + 2.0 * ZETA * WN * (w_ref_b - w))

    # largest feedback fraction that keeps the total inside the torque box
    lam = 1.0
    for i in range(3):
        if tau_fb[i] > 1e-15:
            lam = min(lam, (tau_max[i] - tau_ff[i]) / tau_fb[i])
        elif tau_fb[i] < -1e-15:
            lam = min(lam, (-tau_max[i] - tau_ff[i]) / tau_fb[i])
    tau = tau_ff + max(0.0, lam) * tau_fb

    # rate guard: do not let ||w|| grow past RATE_GUARD * omega_max
    speed = np.linalg.norm(w)
    if speed > 1e-9:
        n = w / speed
        wdot = np.linalg.solve(I, tau - gyro)
        allowed = (RATE_GUARD * w_max - speed) / dt
        if n @ wdot > allowed:
            wdot = wdot - (n @ wdot - allowed) * n
            tau = I @ wdot + gyro

    tau = np.clip(tau, -tau_max, tau_max)
    memory["prev"] = (w.copy(), tau.copy())
    return tau
