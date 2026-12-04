#!/usr/bin/env python3
"""Stage 2 of the Gaia DR4 TNO search (30-150 au): link tracklets with velocities, per HEALPix nside-8 region.

Frame: the tangent plane of the region's disc centre (arcsec), time in years. With s = 1/r (au^-1), a tracklet's
barycentric position and angular velocity are linear in s (the parallax basis P of gdr4.parallax_basis, Q = dP/dt):
    x(s) = xo + s P,   v(s) = uo + s Q.
Over +-DT_MAX a body moves on a straight line in that frame, up to the quadratic term of its changing distance.

Per anchor tracklet a of the region (time order; tracklets of tracks already kept are skipped), every tracklet j of
the disc DT_MIN..DT_MAX away (another visit) is tested:
1. position: |xo_j - xo_a - uo_a dt + s (P_j - P_a - Q_a dt)| <= K_SIG sig_a |dt| + tol(dt), and velocity:
   |uo_j - uo_a + s (Q_j - Q_a)| <= K_SIG sqrt(sig_a^2 + sig_j^2) + VTOL: each an interval in s, intersected with
   [1/R_MAX, 1/R_MIN]; survivors are the anchor's partners;
2. seeds: partner pairs (j, k) of two more visits with overlapping intervals; the three positions fix s (collinear in
   space-time); kept if the third position fits within tol and all three velocities agree;
3. grow: partners within tol of the seed's line attached; refit (position, velocity, s; plus a quadratic term from 4
   visits on), re-attached at GROW_TOL; kept with >= K_FINAL distinct visits, the anchor's included.
Output $GAIA_TNO_ROOT/raw/region_RRR.npz: per track the fitted s, the anchor, member tracklets (region, index).

    python tno_link.py run [--workers N] [--regions a-b | --region-list a,b,...]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numba as nb
import numpy as np

import tno_common as C
from tno_common import G

MARGIN_DEG = 4.0  # a TNO at 30 au moves up to ~4 deg in 1 yr (parallax loop and orbit)
DT_MIN, DT_MAX = 3.0 / 365.25, 1.0  # yr: other visits, within +-1 yr of the anchor. +-0.5 yr with 5 visits (first
# full run, 2026-12-03) found 17 known TNOs but few at G > 20: those have 10-15 tracklets over the mission, a median of
# 1-3 visits with tracklets per year (Varda, Ixion, Salacia, 2002 MS4)
EPOCH_GAP = 3.0 / 365.25  # yr: tracklets closer in time are one visit
SU_SCALE = 0.5  # tracklet velocity errors were stated for 0.12" a detection; known TNOs show ~0.06" (2026-12-03)
K_SIG = 3.0
TOL0, TOL2 = 3.0, 100.0  # tol(dt) = TOL0 + TOL2 dt^2 ("): positions + parallax linearisation; distance change
VTOL = 250.0  # "/yr: change of the angular velocity over the window
GROW_TOL = 2.0  # " after the refit with a quadratic term
K_FINAL = 4  # distinct visits of a kept track (stage 3 asks >= 6 over the mission)
MAX_PART = 4096  # partners kept per anchor


def _disc(q):
    import healpy as hp

    c = np.array(hp.pix2vec(C.NSIDE_REGION, q, nest=True))
    corners = hp.boundaries(C.NSIDE_REGION, q, step=4, nest=True).T
    rad = float(np.max(np.arccos(np.clip(corners @ c, -1, 1))))
    R = rad + math.radians(MARGIN_DEG)
    regs = sorted(int(x) for x in hp.query_disc(C.NSIDE_REGION, c, R, inclusive=True, nest=True))
    return c, R, regs


def load_disc(q):
    """Tracklets of the disc of region q -> dict of time-sorted arrays in the disc's tangent plane (yr, arcsec)."""
    c, R, regs = _disc(q)
    parts = []
    for x in regs:
        f = C.ROOT / "tracklets" / f"region_{x:03d}.npz"
        if not f.exists():
            raise FileNotFoundError(f)
        z = np.load(f)
        if not len(z["tcb"]):
            continue
        idx = np.flatnonzero(np.arccos(np.clip(z["u"] @ c, -1, 1)) <= R)
        if len(idx):
            parts.append(dict(tcb=z["tcb"][idx], u=z["u"][idx], du=z["du"][idx], sv=z["sv"][idx], g=z["g"][idx],
                              region=np.full(len(idx), x, np.int64), index=idx.astype(np.int64)))
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    o = np.argsort(d["tcb"], kind="stable")
    d = {k: v[o] for k, v in d.items()}
    P, xo = G.parallax_basis(d["u"], d["tcb"], c)
    Pp, _ = G.parallax_basis(d["u"], d["tcb"] + 0.5, c)
    Pm, _ = G.parallax_basis(d["u"], d["tcb"] - 0.5, c)
    u1 = d["u"] + d["du"]  # a 1-day step along the tracklet's motion
    u1 /= np.linalg.norm(u1, axis=1, keepdims=True)
    t = d["tcb"] / 365.25
    d.update(t=t, xo=xo, uo=(G.tangent_plane(u1, c) - xo) * 365.25, su=d["sv"] * 365.25 * SU_SCALE, P=P,
             Q=(Pp - Pm) * 365.25, ep=np.cumsum(np.r_[0, np.diff(t) > EPOCH_GAP]).astype(np.int64), centre=c, regs=regs)
    return d


@nb.njit(cache=True)
def _interval(cx, cy, dx, dy, R, lo, hi):
    """{s : |c + s d| <= R} intersected with [lo, hi] -> (lo, hi); empty if lo > hi."""
    a = dx * dx + dy * dy
    b = cx * dx + cy * dy
    cc = cx * cx + cy * cy - R * R
    if a <= 1e-30:
        return (lo, hi) if cc <= 0 else (1.0, 0.0)
    disc = b * b - a * cc
    if disc < 0:
        return 1.0, 0.0
    sq = math.sqrt(disc)
    return max(lo, (-b - sq) / a), min(hi, (-b + sq) / a)


@nb.njit(cache=True)
def _fit_line(t, xo, P, mem, n, quad, ta):
    """Least squares xo_i = X + V dt_i (+ A dt_i^2 / 2) - s P_i over mem[:n] -> theta (X0, X1, V0, V1, s, A0, A1)."""
    m = 7 if quad else 5
    M = np.zeros((m, m))
    b = np.zeros(m)
    row = np.zeros(m)
    for q in range(n):
        i = mem[q]
        dt = t[i] - ta
        for c in range(2):
            row[:] = 0.0
            row[c] = 1.0
            row[2 + c] = dt
            row[4] = -P[i, c]
            if quad:
                row[5 + c] = 0.5 * dt * dt
            for p in range(m):
                b[p] += row[p] * xo[i, c]
                for r in range(m):
                    M[p, r] += row[p] * row[r]
    for p in range(m):  # a tiny ridge: degenerate geometry then fails the residual tests instead of raising
        M[p, p] += 1e-9 * (1.0 + M[p, p])
    th = np.zeros(7)
    th[:m] = np.linalg.solve(M, b)
    return th


@nb.njit(cache=True)
def _res(th, t, xo, P, i, ta):
    dt = t[i] - ta
    px = th[0] + th[2] * dt - th[4] * P[i, 0] + 0.5 * th[5] * dt * dt
    py = th[1] + th[3] * dt - th[4] * P[i, 1] + 0.5 * th[6] * dt * dt
    return math.hypot(xo[i, 0] - px, xo[i, 1] - py)


@nb.njit(cache=True)
def _nvisits(ep, mem, n, stamp, gen):
    nv = 0
    for q in range(n):
        e = ep[mem[q]]
        if stamp[e] != gen:
            stamp[e] = gen
            nv += 1
    return nv


@nb.njit(cache=True)
def _link(t, xo, uo, su, P, Q, ep, g, anchors, smin, smax, dt_min, dt_max, k_sig, tol0, tol2, vtol, grow_tol, k_final,
          max_part, dg):
    """-> tracks (anchor, CSR offsets, member tracklets, s) and counters (partners, seeds, anchors tried)."""
    claimed = np.zeros(len(t), np.bool_)
    part = np.empty(max_part, np.int64)
    plo = np.empty(max_part)
    phi = np.empty(max_part)
    mem = np.empty(max_part + 1, np.int64)
    stamp = np.full(ep.max() + 2, -1, np.int64)
    gen = 0
    out_a = []
    out_off = [0]
    out_m = []
    out_s = []
    n_part = 0
    n_seed = 0
    n_tried = 0
    for ia in range(len(anchors)):
        a = anchors[ia]
        if claimed[a]:
            continue
        n_tried += 1
        ta = t[a]
        j0 = np.searchsorted(t, ta - dt_max)
        j1 = np.searchsorted(t, ta + dt_max, side="right")
        npart = 0
        for j in range(j0, j1):
            dt = t[j] - ta
            adt = abs(dt)
            if adt < dt_min or ep[j] == ep[a] or abs(g[j] - g[a]) > dg:
                continue
            R = k_sig * su[a] * adt + tol0 + tol2 * dt * dt
            l1, h1 = _interval(xo[j, 0] - xo[a, 0] - uo[a, 0] * dt, xo[j, 1] - xo[a, 1] - uo[a, 1] * dt,
                               P[j, 0] - P[a, 0] - Q[a, 0] * dt, P[j, 1] - P[a, 1] - Q[a, 1] * dt, R, smin, smax)
            if l1 > h1:
                continue
            Rv = k_sig * math.sqrt(su[a] * su[a] + su[j] * su[j]) + vtol
            l2, h2 = _interval(uo[j, 0] - uo[a, 0], uo[j, 1] - uo[a, 1], Q[j, 0] - Q[a, 0], Q[j, 1] - Q[a, 1], Rv,
                               l1, h1)
            if l2 > h2 or npart >= max_part:
                continue
            part[npart] = j
            plo[npart] = l2
            phi[npart] = h2
            npart += 1
        n_part += npart
        if npart < k_final - 1:
            continue
        found = False
        for pj in range(npart):
            if found:
                break
            j = part[pj]
            dtj = t[j] - ta
            for pk in range(pj + 1, npart):
                k = part[pk]
                if ep[k] == ep[j]:
                    continue
                lo = max(plo[pj], plo[pk])
                hi = min(phi[pj], phi[pk])
                if lo > hi:
                    continue
                dtk = t[k] - ta
                # s from collinearity: (x_j(s) - x_a(s)) / dt_j = (x_k(s) - x_a(s)) / dt_k
                cx = (xo[j, 0] - xo[a, 0]) / dtj - (xo[k, 0] - xo[a, 0]) / dtk
                cy = (xo[j, 1] - xo[a, 1]) / dtj - (xo[k, 1] - xo[a, 1]) / dtk
                dx = (P[j, 0] - P[a, 0]) / dtj - (P[k, 0] - P[a, 0]) / dtk
                dy = (P[j, 1] - P[a, 1]) / dtj - (P[k, 1] - P[a, 1]) / dtk
                dd = dx * dx + dy * dy
                if dd <= 0.0:
                    continue
                s = -(cx * dx + cy * dy) / dd
                if s < lo or s > hi:
                    continue
                vx = (xo[j, 0] - xo[a, 0] + s * (P[j, 0] - P[a, 0])) / dtj
                vy = (xo[j, 1] - xo[a, 1] + s * (P[j, 1] - P[a, 1])) / dtj
                rx = xo[k, 0] - xo[a, 0] + s * (P[k, 0] - P[a, 0]) - vx * dtk
                ry = xo[k, 1] - xo[a, 1] + s * (P[k, 1] - P[a, 1]) - vy * dtk
                tolk = tol0 + tol2 * max(dtj * dtj, dtk * dtk)
                if rx * rx + ry * ry > tolk * tolk:
                    continue
                okv = True
                for i in (a, j, k):
                    ex = uo[i, 0] + s * Q[i, 0] - vx
                    ey = uo[i, 1] + s * Q[i, 1] - vy
                    lim = k_sig * su[i] + vtol
                    if ex * ex + ey * ey > lim * lim:
                        okv = False
                if not okv:
                    continue
                n_seed += 1
                th = np.zeros(7)
                th[0], th[1], th[2], th[3], th[4] = xo[a, 0] + s * P[a, 0], xo[a, 1] + s * P[a, 1], vx, vy, s
                nv = 0
                nm = 0
                for it in range(3):  # attach (seed tolerance first), refit; a quadratic term from 4 visits on
                    nm = 1
                    mem[0] = a
                    for pq in range(npart):
                        i = part[pq]
                        dt = t[i] - ta
                        tl = (tol0 + tol2 * dt * dt) if it == 0 else grow_tol
                        if _res(th, t, xo, P, i, ta) <= tl:
                            mem[nm] = i
                            nm += 1
                    gen += 1
                    nv = _nvisits(ep, mem, nm, stamp, gen)
                    if nv < 3:
                        break
                    th = _fit_line(t, xo, P, mem, nm, nv >= 4, ta)
                    if th[4] < 0.8 * smin or th[4] > 1.2 * smax:
                        nv = 0
                        break
                if nv < k_final:
                    continue
                nm2 = 0  # members within grow_tol of the final fit
                for q in range(nm):
                    if _res(th, t, xo, P, mem[q], ta) <= grow_tol:
                        mem[nm2] = mem[q]
                        nm2 += 1
                gen += 1
                if _nvisits(ep, mem, nm2, stamp, gen) < k_final:
                    continue
                out_a.append(a)
                out_s.append(th[4])
                for q in range(nm2):
                    out_m.append(mem[q])
                    claimed[mem[q]] = True
                out_off.append(len(out_m))
                found = True
                break
    return (np.array(out_a, dtype=np.int64), np.array(out_off, dtype=np.int64), np.array(out_m, dtype=np.int64),
            np.array(out_s), n_part, n_seed, n_tried)


COST_S = 2.6 * 1020.0 / (452207 * 1189266)  # s per (anchor x disc tracklet): region 457 at +-0.5 yr and a 3-deg
# margin (2026-12-03), x2 for the +-1 yr window, x1.3 for the 4-deg margin
PART_S = 600.0  # target seconds per link task: dense regions' anchors are split into parts


def link_region(args):
    """args: region, or (region, part, parts) -> raw/region_RRR.npz (or region_RRR_pPPofNN.npz)."""
    q, part, parts = (args, 0, 1) if np.isscalar(args) else args
    out_f = C.ROOT / "raw" / (f"region_{q:03d}.npz" if parts == 1 else f"region_{q:03d}_p{part:02d}of{parts:02d}.npz")
    if out_f.exists():
        z = np.load(out_f)
        return q, json.loads(str(z["stats"]))
    t0 = time.time()
    d = load_disc(q)
    anchors = np.flatnonzero(d["region"] == q).astype(np.int64)[part::parts]
    ga, goff, gm, gs, npart, nseed, ntried = _link(
        d["t"], d["xo"], d["uo"], d["su"], d["P"], d["Q"], d["ep"], d["g"], anchors, 1 / C.R_MAX, 1 / C.R_MIN,
        DT_MIN, DT_MAX, K_SIG, TOL0, TOL2, VTOL, GROW_TOL, K_FINAL, MAX_PART, 0.6)
    st = dict(region=q, part=part, parts=parts, disc_tracklets=int(len(d["t"])), anchors=int(len(anchors)),
              anchors_tried=int(ntried),
              partners=int(npart), seeds=int(nseed), tracks=int(len(ga)), seconds=round(time.time() - t0, 1))
    out_f.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_f.with_name(out_f.name + f".part{os.getpid()}.npz")
    np.savez(tmp, s=gs, off=goff, anchor_region=d["region"][ga], anchor_index=d["index"][ga],
             mem_region=d["region"][gm], mem_index=d["index"][gm], mem_t=d["t"][gm], stats=json.dumps(st))
    tmp.replace(out_f)
    return q, st


def _weight(q):
    """Tracklets of region q (stage 1 stats): the link task's cost grows with them (and with its disc's)."""
    f = C.ROOT / "stats" / f"region_{q:03d}.json"
    return json.loads(f.read_text()).get("tracklets", 0) if f.exists() else 0


def main():
    import concurrent.futures as cf

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["run"])
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--regions", default=f"0-{C.N_REGIONS - 1}")
    ap.add_argument("--region-list", default=None)
    ap.add_argument("--shard", default=None, help="k/n: every n-th region of the (heaviest-first) list, from k")
    a = ap.parse_args()
    if a.region_list:
        regions = [int(x) for x in a.region_list.split(",")]
    else:
        lo, hi = (int(x) for x in a.regions.split("-"))
        regions = list(range(lo, hi + 1))
    w = {q: _weight(q) for q in range(C.N_REGIONS)}
    tasks = []
    for q in regions:  # parts from the estimated cost: anchors x tracklets of the disc
        cost = COST_S * w[q] * sum(w[x] for x in _disc(q)[2])
        n = max(1, math.ceil(cost / PART_S))
        tasks += [(q, p, n) if n > 1 else q for p in range(n)]
    tasks = sorted(tasks, key=lambda x: -_weight(x if np.isscalar(x) else x[0]) / (1 if np.isscalar(x) else x[2]))
    if a.shard:  # heaviest first, dealt round-robin to the nodes
        k, n = (int(x) for x in a.shard.split("/"))
        tasks = tasks[k::n]
    print(f"{len(tasks)} link tasks", flush=True)
    t0, ntr = time.time(), 0
    with cf.ProcessPoolExecutor(a.workers) as ex:
        for j, (q, st) in enumerate(ex.map(link_region, tasks, chunksize=1)):
            ntr += st["tracks"]
            if (j + 1) % 16 == 0 or j + 1 == len(tasks):
                print(f"  {j + 1}/{len(tasks)} tasks: {ntr:,} tracks, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
