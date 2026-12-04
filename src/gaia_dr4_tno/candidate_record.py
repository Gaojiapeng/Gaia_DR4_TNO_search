#!/usr/bin/env python3
"""The Gaia DR4 TNO candidate's detection record, and a chance test (2026-12-03).

Record: every Gaia on-board detection on the candidate's orbit (OnboardDetectionAfXp; transit_id identifies it in the
Gaia archive): time (UTC, from Gaia's TCB), RA/Dec as seen from Gaia (ICRS, deg; Gaia at L2, MPC observatory code
258), on-board G, field of view, CCD row, residual to the fitted two-body orbit.
-> candidate_positions.csv and candidate_positions.md in OUT_DIR.

Chance test: the candidate's own orbit moved to N_OFF random places 30"-600" away (same times, same field, so the same
sampling and the same density of detections): how many moving detections (unmasked, G within 0.6 of the candidate's)
fall within TOL of each moved path? The real path's count against that distribution.

    python candidate_record.py OUT_DIR
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

import tno_common as C
from tno_common import G
import tno_verify as V
import plot_candidate as PC

N_OFF, R_IN, R_OUT = 20000, 30.0, 600.0
TOLS = (0.25, 0.5, 1.0)


def record(ob):
    import pyarrow.parquet as pq
    from astropy.time import Time

    ids = np.array(ob["det_ids"], dtype=np.int64)
    rows = []
    for q in np.unique(ids >> 32):
        t = pq.read_table(C.P2 / "moving" / f"region_{q:03d}.parquet",
                          columns=["transit_id", "ra_low_precision", "dec_low_precision", "tcb", "g_mag"])
        r_ = ids[(ids >> 32) == q] & 0xFFFFFFFF
        for k in r_:
            rows.append((int(t["transit_id"][int(k)].as_py()), float(t["ra_low_precision"][int(k)].as_py()),
                         float(t["dec_low_precision"][int(k)].as_py()), float(t["tcb"][int(k)].as_py()),
                         21 - t["g_mag"][int(k)].as_py() / 64))
    rows.sort(key=lambda r: r[3])
    tid = np.array([r[0] for r in rows], dtype=np.int64)
    ra, dec, tcb, g = (np.array([r[k] for r in rows]) for k in (1, 2, 3, 4))
    p, _ = V.predict(np.array(ob["state"]), ob["t0_tcb"], tcb)
    res = np.degrees(np.arccos(np.clip((p * G.radec_to_vec(ra, dec)).sum(1), -1, 1))) * 3600
    utc = Time(G.tcb_to_tdb_jd(tcb), format="jd", scale="tdb").utc
    return dict(transit_id=tid, ra=ra, dec=dec, tcb=tcb, g=g, res=res, utc=utc.iso, mjd=utc.mjd,
                fov=G.fov(tid), row=G.ccd_row(tid))


def _sexa(ra, dec):
    h = ra / 15
    hh, mm = int(h), int((h % 1) * 60)
    ss = ((h % 1) * 60 % 1) * 60
    s = "-" if dec < 0 else "+"
    d = abs(dec)
    dd, dm = int(d), int((d % 1) * 60)
    ds = ((d % 1) * 60 % 1) * 60
    return f"{hh:02d} {mm:02d} {ss:06.3f}", f"{s}{dd:02d} {dm:02d} {ds:05.2f}"


def chance(ob, gmed):
    """Offsets of nearby moving detections from the predicted path at their own times -> counts for moved paths."""
    import pyarrow.parquet as pq
    from scipy.spatial import cKDTree

    st, t0 = np.array(ob["state"]), ob["t0_tcb"]
    path = V.predict_grid(st, t0, 1650.0, 3700.0)
    regs = V.regions_along(st, t0, 1650.0, 3700.0)
    off = []
    n_rows = 0
    for q in regs:
        f = C.P2 / "moving" / f"region_{q:03d}.parquet"
        if not f.exists():
            continue
        t = pq.read_table(f, columns=["ra_low_precision", "dec_low_precision", "tcb", "g_mag"])
        masked = np.load(C.P3 / "tracklets" / f"region_{q:03d}.npz")["masked"]
        g = 21 - t["g_mag"].to_numpy() / 64
        keep = np.flatnonzero(~masked & (np.abs(g - gmed) <= 0.6))
        n_rows += len(keep)
        for b0 in range(0, len(keep), 5_000_000):
            k = keep[b0:b0 + 5_000_000]
            u = G.radec_to_vec(t["ra_low_precision"].to_numpy()[k].astype(float), t["dec_low_precision"].to_numpy()[k].astype(float))
            p = path(t["tcb"].to_numpy()[k])
            near = (u * p).sum(1) > math.cos(math.radians((R_OUT + 5) / 3600))
            if not near.any():
                continue
            u, p = u[near], p[near]
            ra_p, dec_p = G.vec_to_radec(p)
            a, d_ = np.radians(ra_p), np.radians(dec_p)
            e = np.stack([-np.sin(a), np.cos(a), np.zeros_like(a)], -1)
            n = np.stack([-np.sin(d_) * np.cos(a), -np.sin(d_) * np.sin(a), np.cos(d_)], -1)
            dv = u - p
            off.append(np.stack([(dv * e).sum(1), (dv * n).sum(1)], -1) * C.AU_ARCSEC)
    off = np.concatenate(off)
    tree = cKDTree(off)
    rng = np.random.default_rng(12)
    rr = np.sqrt(rng.uniform(R_IN**2, (R_OUT - 2) ** 2, N_OFF))
    th = rng.uniform(0, 2 * np.pi, N_OFF)
    centres = np.stack([rr * np.cos(th), rr * np.sin(th)], -1)
    out = dict(regions=len(regs), rows_tested=int(n_rows), rows_within_600=int(len(off)), n_offsets=N_OFF)
    for tol in TOLS:
        real = len(tree.query_ball_point([0.0, 0.0], tol))
        counts = np.array([len(x) for x in tree.query_ball_point(centres, tol)])
        out[f"tol_{tol}"] = dict(real=int(real), moved_mean=float(counts.mean()), moved_max=int(counts.max()),
                                 moved_hist=np.bincount(counts).tolist())
    return out


def main(out_dir):
    ob, _ = PC._candidate()
    r = record(ob)
    out = Path(out_dir)
    with open(out / "candidate_positions.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["n", "utc", "mjd_utc", "tcb_days_since_J2010", "ra_deg", "dec_deg", "ra_hms", "dec_dms", "G_onboard",
                    "fov", "ccd_row", "residual_arcsec", "gaia_transit_id"])
        for k in range(len(r["ra"])):
            hms, dms = _sexa(r["ra"][k], r["dec"][k])
            w.writerow([k + 1, r["utc"][k], f"{r['mjd'][k]:.6f}", f"{r['tcb'][k]:.6f}", f"{r['ra'][k]:.6f}", f"{r['dec'][k]:.6f}",
                        hms, dms, f"{r['g'][k]:.2f}", int(r["fov"][k]), int(r["row"][k]), f"{r['res'][k]:.3f}", r["transit_id"][k]])
    ch = chance(ob, float(np.median(r["g"])))
    lines = ["# Gaia DR4 TNO candidate: detection record", "",
             "Gaia on-board detections (DR4 OnboardDetectionAfXp, window-centre positions, ~0.07\" precision), as seen "
             "from Gaia at L2 (MPC observatory code 258), ICRS. Times UTC (converted from Gaia's TCB). Residual: distance "
             "from the two-body orbit fitted to all of them.", "",
             "| # | UTC | RA (deg) | Dec (deg) | G | FoV | row | residual (\") |", "|---|---|---|---|---|---|---|---|"]
    for k in range(len(r["ra"])):
        lines.append(f"| {k + 1} | {r['utc'][k][:19]} | {r['ra'][k]:.5f} | {r['dec'][k]:.5f} | {r['g'][k]:.2f} | "
                     f"{int(r['fov'][k])} | {int(r['row'][k])} | {r['res'][k]:.3f} |")
    lines += ["", "## Chance test", "",
              f"The fitted orbit moved to {N_OFF:,} random places {R_IN:.0f}-{R_OUT:.0f}\" away (same times, same field). "
              f"Detections tested: unmasked moving detections with G within 0.6 of the candidate's in the {ch['regions']} regions "
              f"along the path ({ch['rows_tested']:,}; {ch['rows_within_600']:,} within {R_OUT:.0f}\" of the path at their "
              "own times).", "", "| within | real path | moved paths: mean | moved paths: most |", "|---|---|---|---|"]
    for tol in TOLS:
        c = ch[f"tol_{tol}"]
        lines.append(f"| {tol}\" | {c['real']} | {c['moved_mean']:.4f} | {c['moved_max']} |")
    (out / "candidate_positions.md").write_text("\n".join(lines) + "\n")
    (out / "candidate_chance_test.json").write_text(json.dumps(ch, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1])
