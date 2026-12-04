#!/usr/bin/env python3
"""Stage 1 of the Gaia DR4 TNO search (30-150 au): tracklets with velocities, per HEALPix nside-8 region.

Per region (768), from the preprocessed detections (read in place):
1. the unmasked moving detections without a same-transit neighbour within D_ISO (spikes and trails dropped);
2. seed pairs DT_SEED apart whose displacement fits a body at 30-150 au: |d - s p| <= W dt + SIG for some s in
   [1/150, 1/30] (p: Gaia's reflex displacement for r = 1 au; W: the escape rate at 30 au), |dG| < DG_MAX;
3. connected components of the seeds, kept when compact: 2..N_MAX detections within SPAN_MAX days, a straight line
   in time within RMS_MAX, G range <= 2 G_SCATTER_MAX;
4. per tracklet a straight-line fit in its own tangent plane: mean time, direction at that time, angular velocity
   (3-D, rad/day) and the velocity's standard error per axis (SIG_POS per detection).
A TNO at 30-150 au moves 0.3-5"/h as Gaia sees it, so within a visit (transits 1.8 and 4.2 h apart, sometimes the next
revolution) its motion is measured: tracklets carry velocities.
Output $GAIA_TNO_ROOT/tracklets/region_RRR.npz and stats/region_RRR.json.

    python tno_tracklets.py run [--workers N] [--regions a-b | --region-list a,b,...]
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

DT_SEED = (0.9 / 24, 8.5 / 24)  # days: the two fields of view (1.77 h, 4.23 h) and the next revolution (6 h, 7.8 h)
W = C.omega_max(C.R_MIN) / 8766.0  # "/h: heliocentric escape rate at 30 au (~1.27"/h)
SIG = 0.3  # " allowance per seed pair
DG_MAX = 0.5
CELL = 60.0  # ": seed search grid, >= the largest displacement over DT_SEED[1] (~(1.3 + 5) "/h x 8.5 h)
N_MAX, SPAN_MAX, RMS_MAX, G_SCATTER_MAX = 10, 0.4, 0.35, 0.4
SIG_POS = 0.12  # " per detection (Gaia DR4 window centres: median 0.07", p90 0.17")
OUT = C.ROOT


def _basis(u):
    """East and north unit vectors at directions u (n, 3)."""
    ra, dec = G.vec_to_radec(u)
    a, d = np.radians(ra), np.radians(dec)
    e = np.stack([-np.sin(a), np.cos(a), np.zeros_like(a)], -1)
    n = np.stack([-np.sin(d) * np.cos(a), -np.sin(d) * np.sin(a), np.cos(d)], -1)
    return e, n


def build_tracklets(i, j, u, tcb, g):
    """Connected components of the seed pairs (i, j) -> list of member arrays (time-sorted) of compact tracklets."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if not len(i):
        return [], dict(components=0, over_nmax=0)
    nodes, inv = np.unique(np.r_[i, j], return_inverse=True)
    a, b = inv[: len(i)], inv[len(i):]
    n = len(nodes)
    ncomp, lab = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)), directed=False)
    o = np.argsort(lab, kind="stable")
    lab_s, nod_s = lab[o], nodes[o]
    starts = np.r_[0, np.flatnonzero(np.diff(lab_s)) + 1]
    sizes = np.diff(np.r_[starts, len(lab_s)])
    keep = []
    for s0, sz in zip(starts, sizes):
        if sz < 2 or sz > N_MAX:
            continue
        mem = nod_s[s0:s0 + sz]
        mem = mem[np.argsort(tcb[mem])]
        t = tcb[mem]
        if t[-1] - t[0] > SPAN_MAX or np.ptp(g[mem]) > 2 * G_SCATTER_MAX:
            continue
        keep.append(mem)
    return keep, dict(components=int(ncomp), over_nmax=int((sizes > N_MAX).sum()))


def fit_tracklets(mems, u, tcb, g):
    """Straight-line fits in each tracklet's tangent plane -> dict of arrays (failed fits dropped)."""
    out = {k: [] for k in ("tcb", "u", "du", "sv", "g", "n", "span", "rms")}
    kept = []
    for mem in mems:
        t = tcb[mem]
        tm = t.mean()
        um = u[mem].mean(0)
        um /= np.linalg.norm(um)
        xy = G.tangent_plane(u[mem], um)
        A = np.stack([np.ones(len(t)), t - tm], 1)
        coef, *_ = np.linalg.lstsq(A, xy, rcond=None)
        res = xy - A @ coef
        rms = float(np.sqrt((res**2).sum(1).mean()))
        if len(t) >= 3 and rms > RMS_MAX:
            continue
        e, n = _basis(um[None])
        (x0, y0), (vx, vy) = coef[0], coef[1]
        u0 = um + (x0 * e[0] + y0 * n[0]) / C.AU_ARCSEC
        u0 /= np.linalg.norm(u0)
        du = (vx * e[0] + vy * n[0]) / C.AU_ARCSEC  # rad/day
        sv = SIG_POS / math.sqrt(((t - tm) ** 2).sum())  # "/day per axis
        out["tcb"].append(tm)
        out["u"].append(u0)
        out["du"].append(du)
        out["sv"].append(sv)
        out["g"].append(float(g[mem].mean()))
        out["n"].append(len(t))
        out["span"].append(float(t[-1] - t[0]))
        out["rms"].append(rms)
        kept.append(mem)
    return {k: np.array(v) for k, v in out.items()}, kept


# ---------------------------------------------------------------- seed pairs
@nb.njit(cache=True)
def _seed_pairs(cx, cy, t, xy, g, p1, lo_dt, hi_dt, w, sig, smin, smax, dgmax, order, cstart, ckeys):
    out_i = []
    out_j = []
    n = len(t)
    for a in range(n):
        i = order[a]
        for ox in (-1, 0, 1):
            for oy in (-1, 0, 1):
                k = (cx[i] + ox) * 4000003 + (cy[i] + oy)
                c = np.searchsorted(ckeys, k)
                if c >= len(ckeys) or ckeys[c] != k:
                    continue
                for b in range(cstart[c], cstart[c + 1]):
                    j = order[b]
                    dt = t[j] - t[i]
                    if dt <= lo_dt or dt >= hi_dt:
                        continue
                    if abs(g[j] - g[i]) >= dgmax:
                        continue
                    dx = xy[j, 0] - xy[i, 0]
                    dy = xy[j, 1] - xy[i, 1]
                    px = p1[i, 0] * dt * 24.0
                    py = p1[i, 1] * dt * 24.0
                    pp = px * px + py * py
                    s = (dx * px + dy * py) / pp if pp > 0 else smin
                    s = min(max(s, smin), smax)
                    rx = dx - s * px
                    ry = dy - s * py
                    if rx * rx + ry * ry <= (w * dt * 24.0 + sig) ** 2:
                        out_i.append(i)
                        out_j.append(j)
    return np.array(out_i, dtype=np.int64), np.array(out_j, dtype=np.int64)


def run_region(q):
    import pyarrow.parquet as pq

    out_f = OUT / "tracklets" / f"region_{q:03d}.npz"
    st_f = OUT / "stats" / f"region_{q:03d}.json"
    if out_f.exists() and st_f.exists():
        return q, json.loads(st_f.read_text())
    t0 = time.time()
    mv = C.P2 / "moving" / f"region_{q:03d}.parquet"
    info = dict(region=q, moving=0, kept=0, seeds=0, tracklets=0)
    if mv.exists():
        t = pq.read_table(mv, columns=["ra_low_precision", "dec_low_precision", "tcb", "g_mag"])
        masked = np.load(C.P3 / "tracklets" / f"region_{q:03d}.npz")["masked"]
        nn = np.load(C.ISO / f"region_{q:03d}.npz")["nn_sep"]
        rows = np.flatnonzero(~masked & (nn > C.D_ISO))
        ra = t["ra_low_precision"].to_numpy()[rows].astype(np.float64)
        dec = t["dec_low_precision"].to_numpy()[rows].astype(np.float64)
        tcb = t["tcb"].to_numpy()[rows]
        g = 21 - t["g_mag"].to_numpy()[rows] / 64
        info.update(moving=int(t.num_rows), kept=int(len(rows)))
        del t
        import healpy as hp

        centre = np.array(hp.pix2vec(C.NSIDE_REGION, q, nest=True))
        u = G.radec_to_vec(ra, dec)
        xy = G.tangent_plane(u, centre)
        p1 = G.reflex_rate(tcb, ra, dec)  # "/h for r = 1 au
        cx = np.floor(xy[:, 0] / CELL).astype(np.int64)
        cy = np.floor(xy[:, 1] / CELL).astype(np.int64)
        key = cx * 4000003 + cy
        order = np.lexsort((tcb, key))
        ckeys, cstart = np.unique(key[order], return_index=True)
        cstart = np.append(cstart, len(order)).astype(np.int64)
        si, sj = _seed_pairs(cx, cy, tcb, xy, g, p1, DT_SEED[0], DT_SEED[1], W, SIG, 1 / C.R_MAX, 1 / C.R_MIN,
                               DG_MAX, order.astype(np.int64), cstart, ckeys)
        mems, cinfo = build_tracklets(si, sj, u, tcb, g)
        trk, kept = fit_tracklets(mems, u, tcb, g)
        n = np.array([len(m) for m in kept], np.int32)
        indptr = np.r_[0, np.cumsum(n)].astype(np.int64)
        members = rows[np.concatenate(kept)] if kept else np.zeros(0, np.int64)  # rows of the moving table
        out_f.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_f.with_name(out_f.name + f".part{os.getpid()}.npz")
        np.savez(tmp, tcb=trk["tcb"] if len(n) else np.zeros(0), u=trk["u"].reshape(-1, 3),
                 du=trk["du"].reshape(-1, 3), sv=trk["sv"] if len(n) else np.zeros(0),
                 g=trk["g"] if len(n) else np.zeros(0), n=n, span=trk["span"] if len(n) else np.zeros(0),
                 rms=trk["rms"] if len(n) else np.zeros(0), indptr=indptr, members=members,
                 first=members[indptr[:-1]] if len(n) else np.zeros(0, np.int64),
                 last=members[indptr[1:] - 1] if len(n) else np.zeros(0, np.int64))
        tmp.replace(out_f)
        area = hp.nside2pixarea(C.NSIDE_REGION, degrees=True)
        info.update(seeds=int(len(si)), components=cinfo["components"], clumps_over_nmax=cinfo["over_nmax"],
                    tracklets=int(len(n)), tracklets_per_deg2=round(len(n) / area, 1),
                    size_hist=np.bincount(n, minlength=N_MAX + 1)[2:].tolist() if len(n) else [])
    info["seconds"] = round(time.time() - t0, 1)
    st_f.parent.mkdir(parents=True, exist_ok=True)
    st_f.write_text(json.dumps(info))
    return q, info


def _weight(q):
    """Moving detections of region q (pass-2 stats of the preprocessing): the task's cost."""
    f = C.P2 / "stats" / f"region_{q:03d}.json"
    return json.loads(f.read_text()).get("moving", 0) if f.exists() else 0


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
    regions = sorted(regions, key=lambda q: -_weight(q))  # heaviest first: the long tasks start early
    if a.shard:
        k, n = (int(x) for x in a.shard.split("/"))
        regions = regions[k::n]
    t0, tr, mv = time.time(), 0, 0
    with cf.ProcessPoolExecutor(a.workers) as ex:
        for j, (q, info) in enumerate(ex.map(run_region, regions, chunksize=1)):
            tr, mv = tr + info["tracklets"], mv + info["moving"]
            if (j + 1) % 32 == 0 or j + 1 == len(regions):
                print(f"  {j + 1}/{len(regions)} regions: {mv:,} moving, {tr:,} tracklets, {time.time() - t0:.0f} s",
                      flush=True)


if __name__ == "__main__":
    main()
