#!/usr/bin/env python3
"""Stage 3 of the Gaia DR4 TNO search (30-150 au): orbits over the whole mission for the linked tracks.

Each raw track of stage 2 (tracklets within +-0.5 yr consistent with one line in the barycentric frame) is fitted with
a barycentric two-body orbit (Sun + planets' mass; light time from Gaia's JPL orbit), then grown: tracklets of the
regions along the predicted path whose position (and velocity) agree are attached, the window widened step by step
to the whole mission, refitted each time. Tracks are processed by size; one whose tracklets are mostly taken already
is skipped, so each body is fitted once.
Kept (candidate) with >= MIN_VISITS distinct visits over >= MIN_ARC_YR, rms <= MAX_RMS of the tracklet positions, a
bound orbit at 25-200 au. Output $GAIA_TNO_ROOT/objects.json (orbit, distance, motion, G, visits, tracklets, detection
ids) and objects.md.

    python tno_verify.py run [--workers N]
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time
from pathlib import Path

import numpy as np

import tno_common as C
from tno_common import G

GM_TOT = C.GM_SUN * 1.00134  # au^3/day^2: barycentric two-body motion of a distant body (Sun + planets)
C_AU_DAY = 173.1446326742403
TOL_IN = 1.0  # ": attachment within the fitted arc
TOL_GROW = 4.0  # ": attachment just outside it (the prediction is good to ~arcsec over a few months)
STEP_YR = 0.6  # yr: widening of the window per round
MIN_VISITS, MIN_ARC_YR, MAX_RMS = 6, 0.9, 0.3
EPOCH_GAP = 3.0
UNIT = 50  # tracks per verification task


# ---------------------------------------------------------------- two-body propagation (universal variables)
def _stumpff(z):
    c = np.empty_like(z)
    s = np.empty_like(z)
    p, n, o = z > 1e-8, z < -1e-8, np.abs(z) <= 1e-8
    sp, sn = np.sqrt(z[p]), np.sqrt(-z[n])
    c[p] = (1 - np.cos(sp)) / z[p]
    s[p] = (sp - np.sin(sp)) / sp**3
    c[n] = (np.cosh(sn) - 1) / (-z[n])
    s[n] = (np.sinh(sn) - sn) / sn**3
    c[o] = 0.5 - z[o] / 24
    s[o] = 1 / 6 - z[o] / 120
    return c, s


def propagate(r0, v0, dt, mu=GM_TOT):
    """Positions (n, 3) au at times dt (n,) days from the state (r0 au, v0 au/day)."""
    dt = np.atleast_1d(np.asarray(dt, float))
    r0n = np.linalg.norm(r0)
    vr0 = np.dot(r0, v0) / r0n
    alpha = 2 / r0n - np.dot(v0, v0) / mu
    sm = math.sqrt(mu)
    chi = sm * abs(alpha) * dt if alpha > 0 else sm * dt / r0n
    for _ in range(50):
        z = alpha * chi**2
        c, s = _stumpff(z)
        F = r0n * vr0 / sm * chi**2 * c + (1 - alpha * r0n) * chi**3 * s + r0n * chi - sm * dt
        dF = r0n * vr0 / sm * chi * (1 - alpha * chi**2 * s) + (1 - alpha * r0n) * chi**2 * c + r0n
        step = F / dF
        chi = chi - step
        if np.max(np.abs(step)) < 1e-12:
            break
    z = alpha * chi**2
    c, s = _stumpff(z)
    f = 1 - chi**2 / r0n * c
    g = dt - chi**3 / sm * s
    return f[:, None] * r0[None] + g[:, None] * v0[None]


def predict(state, t0, tcb):
    """Apparent unit vectors from Gaia at times tcb (days) for the state (6,) at t0; light time iterated twice."""
    tdb = G.tcb_to_tdb_jd(tcb)
    gpos, _ = G.gaia_state(tdb)
    tau = np.zeros_like(tcb)
    for _ in range(2):
        x = propagate(state[:3], state[3:], tcb - tau - t0)
        tau = np.linalg.norm(x - gpos, axis=1) / C_AU_DAY
    d = x - gpos
    return d / np.linalg.norm(d, axis=1, keepdims=True), np.linalg.norm(x, axis=1)


def _resid(state, t0, tcb, u):
    """Residuals (2n,) in arcsec, in the local east/north frame of each observation."""
    p, _ = predict(state, t0, tcb)
    ra, dec = G.vec_to_radec(u)
    a, d_ = np.radians(ra), np.radians(dec)
    e = np.stack([-np.sin(a), np.cos(a), np.zeros_like(a)], -1)
    n = np.stack([-np.sin(d_) * np.cos(a), -np.sin(d_) * np.sin(a), np.cos(d_)], -1)
    dv = p - u
    return np.concatenate([(dv * e).sum(1), (dv * n).sum(1)]) * C.AU_ARCSEC


def fit_orbit(state, t0, tcb, u, iters=12):
    """Levenberg-Marquardt on the state (6,) at t0. -> state, rms (")."""
    lam = 1e-3
    res = _resid(state, t0, tcb, u)
    cost = float(res @ res)
    scale = np.r_[np.full(3, 1e-6 * max(np.linalg.norm(state[:3]), 1)), np.full(3, 1e-9)]
    for _ in range(iters):
        J = np.empty((len(res), 6))
        for k in range(6):
            dp = np.zeros(6)
            dp[k] = scale[k]
            J[:, k] = (_resid(state + dp, t0, tcb, u) - res) / scale[k]
        A = J.T @ J
        b = J.T @ res
        improved = False
        for _ in range(8):
            try:
                step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-30), b)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            new = state - step
            r2 = _resid(new, t0, tcb, u)
            c2 = float(r2 @ r2)
            if c2 < cost:
                state, res, cost, lam, improved = new, r2, c2, lam * 0.3, True
                break
            lam *= 10
        if not improved or cost < 1e-6:
            break
    return state, math.sqrt(cost / max(len(u), 1))


def initial_state(tcb, u, s):
    """A starting orbit: barycentric positions at r = 1/s at the first and last times, straight between them."""
    r = 1 / s
    o = np.argsort(tcb)
    i0, i1 = o[0], o[-1]
    x = []
    for i in (i0, i1):
        gpos, _ = G.gaia_state(G.tcb_to_tdb_jd(np.array([tcb[i]])))
        gpos = gpos[0]
        gu = gpos @ u[i]
        rho = -gu + math.sqrt(gu**2 - gpos @ gpos + r**2)
        x.append(gpos + rho * u[i])
    t0 = float(np.mean(tcb))
    v = (x[1] - x[0]) / max(tcb[i1] - tcb[i0], 1.0)
    pos = x[0] + v * (t0 - tcb[i0])
    return np.r_[pos, v], t0


# ---------------------------------------------------------------- tracklets along a predicted path
_CACHE = {}


def _tracklets(q):
    if q not in _CACHE:
        if len(_CACHE) > 40:
            _CACHE.clear()
        z = np.load(C.ROOT / "tracklets" / f"region_{q:03d}.npz")
        _CACHE[q] = {k: z[k] for k in ("tcb", "u", "du", "sv", "g", "n", "indptr", "members")}
    return _CACHE[q]


def predict_grid(state, t0, t_lo, t_hi, step=0.25):
    """The predicted path on a time grid (days) -> function tcb -> unit vectors by linear interpolation (the curvature
    over a quarter day is ~0.02" at 30 au)."""
    tt = np.arange(t_lo - step, t_hi + 2 * step, step)
    p, _ = predict(state, t0, tt)

    def f(t):  # renormalised: near 1, arccos of a dot product turns a 1e-9 length error into arcseconds
        v = np.stack([np.interp(t, tt, p[:, k]) for k in range(3)], -1)
        return v / np.linalg.norm(v, axis=1, keepdims=True)
    return f


def regions_along(state, t0, t_lo, t_hi):
    import healpy as hp

    tt = np.arange(t_lo, t_hi + 5, 5.0)
    p, _ = predict(state, t0, tt)
    regs = set()
    for k in range(0, len(p), 4):
        regs |= {int(x) for x in hp.query_disc(C.NSIDE_REGION, p[k], math.radians(0.6), inclusive=True, nest=True)}
    return sorted(regs)


def grow(state, t0, members, rms, t_mis=(1650.0, 3700.0)):
    """Widen the window around the fitted arc to the whole mission, attaching tracklets. members: set of (region, idx)."""
    def arrays(mem):
        rr = sorted(mem)
        u = np.array([_tracklets(q)["u"][i] for q, i in rr])
        t = np.array([_tracklets(q)["tcb"][i] for q, i in rr])
        return rr, u, t

    rr, u, t = arrays(members)
    lo, hi = t.min(), t.max()
    for _ in range(12):
        new_lo, new_hi = max(t_mis[0], lo - STEP_YR * 365.25), min(t_mis[1], hi + STEP_YR * 365.25)
        added = 0
        path = predict_grid(state, t0, new_lo, new_hi)
        for q in regions_along(state, t0, new_lo, new_hi):
            z = _tracklets(q)
            m = (z["tcb"] >= new_lo) & (z["tcb"] <= new_hi)
            idx = np.flatnonzero(m)
            if not len(idx):
                continue
            p = path(z["tcb"][idx])
            sep = np.degrees(np.arccos(np.clip((p * z["u"][idx]).sum(1), -1, 1))) * 3600
            inside = (z["tcb"][idx] >= lo) & (z["tcb"][idx] <= hi)
            ok = sep <= np.where(inside, TOL_IN, TOL_GROW)
            for i in idx[ok]:
                if (q, int(i)) not in members:
                    members.add((q, int(i)))
                    added += 1
        rr, u, t = arrays(members)
        state, rms = fit_orbit(state, t0, t, u)
        # drop members that do not fit the new orbit
        p, _ = predict(state, t0, t)
        sep = np.degrees(np.arccos(np.clip((p * u).sum(1), -1, 1))) * 3600
        bad = sep > TOL_IN
        if bad.any() and (~bad).sum() >= 5:
            members = {rr[k] for k in np.flatnonzero(~bad)}
            rr, u, t = arrays(members)
            state, rms = fit_orbit(state, t0, t, u)
        lo, hi = new_lo, new_hi
        if lo <= t_mis[0] and hi >= t_mis[1] and not added:
            break
    return state, t0, members, rms


def elements(state):
    """Barycentric osculating a (au), e, i (deg, to the ecliptic) of the state (au, au/day)."""
    eps = math.radians(23.4392911)
    R = np.array([[1, 0, 0], [0, math.cos(eps), math.sin(eps)], [0, -math.sin(eps), math.cos(eps)]])
    r, v = R @ state[:3], R @ state[3:]
    h = np.cross(r, v)
    rn = np.linalg.norm(r)
    en = np.dot(v, v) / 2 - GM_TOT / rn
    a = -GM_TOT / (2 * en) if en < 0 else float("inf")
    ev = np.cross(v, h) / GM_TOT - r / rn
    return float(a), float(np.linalg.norm(ev)), float(math.degrees(math.acos(h[2] / np.linalg.norm(h))))


def verify_track(track):
    """track: dict(s, members [(region, idx)]) -> object dict or None."""
    members = {(int(q), int(i)) for q, i in track["members"]}
    rr = sorted(members)
    u = np.array([_tracklets(q)["u"][i] for q, i in rr])
    t = np.array([_tracklets(q)["tcb"][i] for q, i in rr])
    state, t0 = initial_state(t, u, track["s"])
    state, rms = fit_orbit(state, t0, t, u)
    if not np.isfinite(rms) or rms > 5.0:
        return None
    state, t0, members, rms = grow(state, t0, members, rms)
    rr = sorted(members)
    t = np.array([_tracklets(q)["tcb"][i] for q, i in rr])
    u = np.array([_tracklets(q)["u"][i] for q, i in rr])
    g = np.array([_tracklets(q)["g"][i] for q, i in rr])
    n = np.array([_tracklets(q)["n"][i] for q, i in rr])
    visits = int(len(np.unique(np.cumsum(np.r_[0, np.diff(np.sort(t)) > EPOCH_GAP]))))
    _, rdist = predict(state, t0, np.array([t0]))
    a, e, inc = elements(state)
    p0, _ = predict(state, t0, np.array([t0]))
    ra, dec = G.vec_to_radec(p0[0])
    det = []
    for q, i in rr:
        z = _tracklets(q)
        det += (q * (1 << 32) + z["members"][z["indptr"][i]:z["indptr"][i + 1]]).tolist()
    out = dict(r_au=round(float(rdist[0]), 3), a_au=round(a, 2) if np.isfinite(a) else None, e=round(e, 3),
               i_deg=round(inc, 2), t0_tcb=round(t0, 3), ra_t0=round(float(ra), 5), dec_t0=round(float(dec), 5),
               state=[float(x) for x in state], rms_arcsec=round(rms, 3), tracklets=len(rr), detections=int(n.sum()),
               visits=visits, arc_yr=round(float(np.ptp(t)) / 365.25, 2), g_med=round(float(np.median(g)), 2),
               g_scatter=round(float(np.subtract(*np.percentile(g, [84, 16])) / 2), 2),
               members=[[int(q), int(i)] for q, i in rr], det_ids=det)
    out["passed"] = bool(visits >= MIN_VISITS and out["arc_yr"] >= MIN_ARC_YR and rms <= MAX_RMS and np.isfinite(a)
                         and 25 <= out["r_au"] <= 200)
    return out


def load_raw():
    tracks = []
    for f in sorted(glob.glob(str(C.ROOT / "raw" / "region_*.npz"))):
        if ".part" in f:
            continue
        z = np.load(f)
        for k in range(len(z["s"])):
            a, b = z["off"][k], z["off"][k + 1]
            tracks.append(dict(region=int(Path(f).stem[7:10]), s=float(z["s"][k]),
                               members=list(zip(z["mem_region"][a:b].tolist(), z["mem_index"][a:b].tolist()))))
    return tracks


def verify_group(tracks):
    """Tracks of a few regions, largest first; one whose tracklets are mostly taken by a kept object is skipped."""
    tracks = sorted(tracks, key=lambda x: -len(x["members"]))
    taken = set()
    objects = []
    for tr in tracks:
        mem = {(int(q), int(i)) for q, i in tr["members"]}
        if len(mem & taken) >= 0.5 * len(mem):
            continue
        try:
            ob = verify_track(tr)
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            continue
        if ob is None:
            continue
        ob["from_region"] = tr["region"]
        objects.append(ob)
        if ob["passed"]:
            taken |= {tuple(m) for m in ob["members"]}
    return objects


def merge(objects):
    """Objects sharing half their tracklets are one: the one with most tracklets (then lowest rms) is kept."""
    objects = sorted(objects, key=lambda o: (-o["tracklets"], o["rms_arcsec"]))
    taken, out = set(), []
    for o in objects:
        m = {tuple(x) for x in o["members"]}
        if len(m & taken) >= 0.5 * len(m):
            continue
        out.append(o)
        taken |= m
    return out


def run(a):
    import concurrent.futures as cf

    t0 = time.time()
    tracks = load_raw()
    by_reg = {}
    for tr in tracks:
        by_reg.setdefault(tr["region"], []).append(tr)
    groups = []  # units of <= UNIT tracks of one region, largest regions first (scheduled dynamically)
    for q, trs in sorted(by_reg.items(), key=lambda x: -len(x[1])):
        trs = sorted(trs, key=lambda x: -len(x["members"]))
        groups += [trs[k:k + UNIT] for k in range(0, len(trs), UNIT)]
    objects = []
    with cf.ProcessPoolExecutor(max(1, a.workers)) as ex:
        for j, res in enumerate(ex.map(verify_group, [g for g in groups if g])):
            objects += res
            print(f"  group {j + 1}: {len(res)} fitted, {sum(o['passed'] for o in res)} passed, {time.time() - t0:.0f} s",
                  flush=True)
    keep = merge([o for o in objects if o["passed"]])
    out = dict(raw_tracks=len(tracks), fitted=len(objects), objects=keep,
               failed=[{k: v for k, v in o.items() if k not in ("members", "det_ids", "state")}
                       for o in objects if not o["passed"]][:2000])
    (C.ROOT / "objects.json").write_text(json.dumps(out))
    print(f"{len(tracks)} raw tracks, {len(objects)} fitted, {sum(o['passed'] for o in objects)} passed, "
          f"{len(keep)} objects after merging, {time.time() - t0:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["run"])
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    run(a)


if __name__ == "__main__":
    main()
