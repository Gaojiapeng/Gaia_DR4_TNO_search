#!/usr/bin/env python3
"""All Gaia detections on the TNO candidate's orbit, and the orbit refitted to them (2026-12-03).

The search's orbit stage attached tracklet members only (35 detections). The chance test (candidate_record.py) found
~105 unmasked moving detections of the candidate's brightness within 0.25" of the orbit: singles of visits where only
one field of view detected it. Here: every unmasked moving detection with G within 0.6 of the candidate's, within
TOL0 of the orbit; the orbit refitted to all of them (two-body, light time, Gaia's JPL orbit), members re-selected
within TOL of the refit, repeated; residuals, visits, arc; the refined elements and place on 2026-12-03.
-> candidate_positions_all.csv, candidate_positions_all.md (per detection and per visit) in OUT_DIR.

    python candidate_full_record.py OUT_DIR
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
import candidate_record as CR

TOL0, TOL = 0.5, 0.35  # ": first selection; members of the refit


def on_path(st, t0, gmed, tol):
    import pyarrow.parquet as pq

    path = V.predict_grid(st, t0, 1650.0, 3700.0)
    out = []
    for q in V.regions_along(st, t0, 1650.0, 3700.0):
        f = C.P2 / "moving" / f"region_{q:03d}.parquet"
        if not f.exists():
            continue
        t = pq.read_table(f, columns=["transit_id", "ra_low_precision", "dec_low_precision", "tcb", "g_mag"])
        masked = np.load(C.P3 / "tracklets" / f"region_{q:03d}.npz")["masked"]
        g = 21 - t["g_mag"].to_numpy() / 64
        k = np.flatnonzero(~masked & (np.abs(g - gmed) <= 0.6))
        u = G.radec_to_vec(t["ra_low_precision"].to_numpy()[k].astype(float), t["dec_low_precision"].to_numpy()[k].astype(float))
        sep = np.degrees(np.arccos(np.clip((u * path(t["tcb"].to_numpy()[k])).sum(1), -1, 1))) * 3600
        m = k[sep <= tol]
        for r in m:
            out.append((int(t["transit_id"][int(r)].as_py()), float(t["ra_low_precision"][int(r)].as_py()),
                        float(t["dec_low_precision"][int(r)].as_py()), float(t["tcb"][int(r)].as_py()), float(g[r]), q, int(r)))
    out.sort(key=lambda x: x[3])
    return out


def main(out_dir):
    from astropy.time import Time
    from astropy.coordinates import get_body_barycentric

    ob, _ = PC._candidate()
    st, t0 = np.array(ob["state"]), ob["t0_tcb"]
    linked = set(int(x) for x in ob["det_ids"])
    gmed = 20.45
    dets = on_path(st, t0, gmed, TOL0)
    for it in range(3):  # refit to all, re-select
        u = G.radec_to_vec(np.array([d[1] for d in dets]), np.array([d[2] for d in dets]))
        tt = np.array([d[3] for d in dets])
        st, rms = V.fit_orbit(st, t0, tt, u, iters=20)
        dets = on_path(st, t0, gmed, TOL)
    u = G.radec_to_vec(np.array([d[1] for d in dets]), np.array([d[2] for d in dets]))
    tt = np.array([d[3] for d in dets])
    st, rms = V.fit_orbit(st, t0, tt, u, iters=20)
    p, rdist = V.predict(st, t0, tt)
    res = np.degrees(np.arccos(np.clip((p * u).sum(1), -1, 1))) * 3600
    tid = np.array([d[0] for d in dets], dtype=np.int64)
    utc = Time(G.tcb_to_tdb_jd(tt), format="jd", scale="tdb").utc
    gid = np.array([d[5] * (1 << 32) + d[6] for d in dets], dtype=np.int64)
    in_linked = np.isin(gid, np.array(sorted(linked), dtype=np.int64))
    visit = np.cumsum(np.r_[0, np.diff(tt) > 0.5])
    # duplicates: two detections of one transit (same field of view within 10 s)?
    dup = int(np.sum((np.diff(tt) * 86400 < 10) & (np.diff(G.fov(tid)) == 0)))
    # heliocentric elements of the refit (as in plot_comparison.candidate)
    ob2 = dict(ob, state=[float(x) for x in st])
    jd = float(G.tcb_to_tdb_jd(np.array([t0]))[0])
    from astropy.coordinates import get_body_barycentric_posvel
    pp, vv = get_body_barycentric_posvel("sun", Time(jd, format="jd", scale="tdb"), ephemeris="builtin")
    r = st[:3] - np.array([pp.x.to_value("au"), pp.y.to_value("au"), pp.z.to_value("au")])
    v = st[3:] - np.array([vv.x.to_value("au/d"), vv.y.to_value("au/d"), vv.z.to_value("au/d")])
    eps = math.radians(23.4392911)
    R = np.array([[1, 0, 0], [0, math.cos(eps), math.sin(eps)], [0, -math.sin(eps), math.cos(eps)]])
    r, v = R @ r, R @ v
    h = np.cross(r, v)
    ev = np.cross(v, h) / C.GM_SUN - r / np.linalg.norm(r)
    a = 1 / (2 / np.linalg.norm(r) - v @ v / C.GM_SUN)
    inc = math.degrees(math.acos(h[2] / np.linalg.norm(h)))
    node = math.degrees(math.atan2(np.cross([0, 0, 1], h)[1], np.cross([0, 0, 1], h)[0])) % 360
    now = PC._geocentric_path(ob2, np.array([Time(PC.NOW, scale="tdb").jd]))
    summary = dict(detections=len(dets), in_linked_tracklets=int(in_linked.sum()), visits=int(visit[-1] + 1),
                   arc_yr=round(float(np.ptp(tt)) / 365.25, 3), first=utc[0].iso[:19], last=utc[-1].iso[:19],
                   rms_arcsec=round(float(np.sqrt(np.mean(res**2))), 3), median_res=round(float(np.median(res)), 3),
                   max_res=round(float(res.max()), 3), same_transit_duplicates=dup,
                   a_au=round(float(a), 3), e=round(float(np.linalg.norm(ev)), 4), i_deg=round(inc, 3), node_deg=round(node, 3),
                   r_au_t0=round(float(np.linalg.norm(st[:3])), 3), g_median=round(float(np.median([d[4] for d in dets])), 2),
                   place_2026_12_03=dict(ra=round(float(now[0][0]), 5), dec=round(float(now[1][0]), 5)), state=[float(x) for x in st],
                   t0_tcb=t0)
    out = Path(out_dir)
    with open(out / "candidate_positions_all.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["n", "utc", "mjd_utc", "ra_deg", "dec_deg", "ra_hms", "dec_dms", "G_onboard", "fov", "ccd_row",
                    "residual_arcsec", "visit", "in_linked_tracklet", "gaia_transit_id"])
        for k in range(len(dets)):
            hms, dms = CR._sexa(dets[k][1], dets[k][2])
            w.writerow([k + 1, utc[k].iso, f"{utc[k].mjd:.6f}", f"{dets[k][1]:.6f}", f"{dets[k][2]:.6f}", hms, dms,
                        f"{dets[k][4]:.2f}", int(G.fov(tid[k:k + 1])[0]), int(G.ccd_row(tid[k:k + 1])[0]), f"{res[k]:.3f}",
                        int(visit[k] + 1), "yes" if in_linked[k] else "no", tid[k]])
    lines = ["# Gaia DR4 TNO candidate: all Gaia detections on its orbit", "",
             f"{summary['detections']} detections in {summary['visits']} visits, {summary['first']} to {summary['last']} UTC "
             f"({summary['arc_yr']} yr). Orbit refitted to all of them: rms {summary['rms_arcsec']}\", median residual "
             f"{summary['median_res']}\", largest {summary['max_res']}\". The search's orbit stage had used "
             f"{summary['in_linked_tracklets']} of them (its tracklets); the rest are single detections of visits where one "
             "field of view saw it.", "",
             f"Refit, heliocentric ecliptic J2000: a = {summary['a_au']} au, e = {summary['e']}, i = {summary['i_deg']} deg, "
             f"node = {summary['node_deg']} deg; place on 2026-12-03 (geocentric): RA {summary['place_2026_12_03']['ra']} deg, "
             f"Dec {summary['place_2026_12_03']['dec']} deg.", "",
             "Positions: Gaia DR4 on-board detections (OnboardDetectionAfXp window centres, ~0.07\"), ICRS, as seen from "
             "Gaia at L2 (MPC observatory code 258). Times UTC.", "",
             "## Per visit", "", "| visit | UTC (first detection) | detections | RA (deg) | Dec (deg) | G | largest residual (\") |",
             "|---|---|---|---|---|---|---|"]
    for v_ in range(summary["visits"]):
        m = np.flatnonzero(visit == v_)
        lines.append(f"| {v_ + 1} | {utc[m[0]].iso[:16]} | {len(m)} | {np.mean([dets[k][1] for k in m]):.5f} | "
                     f"{np.mean([dets[k][2] for k in m]):.5f} | {np.median([dets[k][4] for k in m]):.2f} | {res[m].max():.3f} |")
    lines += ["", "Every detection (time, RA, Dec, G, field of view, CCD row, residual, Gaia transit_id): "
              "candidate_positions_all.csv."]
    (out / "candidate_positions_all.md").write_text("\n".join(lines) + "\n")
    (out / "candidate_refit.json").write_text(json.dumps(summary, indent=1))
    # for the figures: the refit orbit and every detection (Gaia TCB days since J2010, as the moving tables)
    full = dict(state=[float(x) for x in st], t0_tcb=t0, tcb=tt.tolist(), ra=[d[1] for d in dets], dec=[d[2] for d in dets],
                g=[d[4] for d in dets], transit_id=[int(x) for x in tid], gid=[int(x) for x in gid], residual=res.tolist(),
                visit=[int(x) for x in visit], in_linked=[bool(x) for x in in_linked], summary=summary)
    (C.ROOT / "candidate_full.json").write_text(json.dumps(full))
    print(json.dumps({k: v for k, v in summary.items() if k != "state"}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
