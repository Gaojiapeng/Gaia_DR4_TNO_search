#!/usr/bin/env python3
"""Is the Gaia DR4 TNO candidate in Gaia's own Solar System products? (2026-12-03)

Tables: the DR4 bulk download, under $GAIA_DR4_ROOT/bulk. They were downloaded whole (bulk files), so no
position was sent anywhere.
  Performance_verification/OnboardSsoAfDetection  on-board detections Gaia assigned to Solar System objects: known ones
                                                  by name, and its own unidentified ones (type 5, "Unmatched")
  Solar_system/SsoObservation                     per-CCD astrometry of the Solar System objects in DR4
  Science_Alerts/SsoAlerts                        transits behind Gaia-FUN-SSO alerts of unidentified objects
Checks:
  1. the candidate's transit_ids in each table;
  2. rows within R_NEAR of the candidate's predicted place at the row's own epoch;
  3. control: the known TNOs this search recovered, by transit_id;
  4. how fast Gaia's own unidentified bundles move, and how fast the candidate moves as Gaia sees it.
-> OUT_DIR/gaia_sso_check.md and .json

    python gaia_sso_check.py OUT_DIR
"""

from __future__ import annotations

import glob
import json
import re
import sys
from pathlib import Path

import numpy as np

import tno_common as C
from tno_common import G
import tno_verify as V

BULK = C.DR4ROOT / "bulk"
R_NEAR = 60.0  # arcsec
MASPS = 1000 / 3600  # 1"/h in mas/s
TYPES = {2: "planetary satellites", 3: "asteroids and TNOs", 4: "comets", 5: "Unmatched (Gaia's own unidentified)"}


def _tables():
    import pyarrow.parquet as pq

    onb = pq.read_table(BULK / "Performance_verification/OnboardSsoAfDetection/data/OnboardSsoAfDetection.parquet",
                        columns=["number_mp", "type", "denomination", "transit_id", "epoch", "ra", "dec", "approx_g_mag"])
    obs = pq.read_table(sorted(glob.glob(str(BULK / "Solar_system/SsoObservation/data/**/*.parquet"), recursive=True)),
                        columns=["transit_id", "epoch", "ra", "dec"])
    alerts = pq.read_table(sorted(glob.glob(str(BULK / "Science_Alerts/SsoAlerts/data/*.parquet"))), columns=["transit_id"])
    return onb, obs, alerts


def _near(st, t0, ra, dec, ep):
    """Rows in the track's box during the mission: separation from the candidate's predicted place at their epoch."""
    m = (ra > 200) & (ra < 228) & (dec > -63) & (dec < -50) & (ep > 1650) & (ep < 3700)
    idx = np.flatnonzero(m)
    if not len(idx):
        return 0, float("inf"), 0
    p, _ = V.predict(st, t0, ep[idx])
    sep = np.degrees(np.arccos(np.clip((p * G.radec_to_vec(ra[idx], dec[idx])).sum(1), -1, 1))) * 3600
    return len(idx), float(sep.min()), int((sep <= R_NEAR).sum())


def _bundle_rates(num, ep, ra, dec, sel):
    """Median apparent rate ("/h) of each bundle, from its detections less than a day apart."""
    out = []
    for n in np.unique(num[sel]):
        k = np.flatnonzero(sel & (num == n))
        k = k[np.argsort(ep[k])]
        u = G.radec_to_vec(ra[k], dec[k])
        dt = np.diff(ep[k])
        ds = np.degrees(np.arccos(np.clip((u[1:] * u[:-1]).sum(1), -1, 1))) * 3600
        ok = (dt > 0.01) & (dt < 1.0)
        if ok.any():
            out.append(float(np.median(ds[ok] / (dt[ok] * 24))))
    return np.array(out)


def _known_transits():
    """Transit ids of the detections of each known TNO the search recovered."""
    import pyarrow.parquet as pq

    objs = json.loads((C.ROOT / "objects.json").read_text())["objects"]
    km = json.loads((C.ROOT / "known_match.json").read_text())["objects"]
    cache, out = {}, []
    for ob, k in zip(objs, km):
        if not k.get("known"):
            continue
        ids = np.array(ob["det_ids"], dtype=np.int64)
        t = []
        for q in np.unique(ids >> 32):
            if q not in cache:
                cache[q] = pq.read_table(C.P2 / "moving" / f"region_{int(q):03d}.parquet",
                                         columns=["transit_id"])["transit_id"].to_numpy()
            t.append(cache[q][ids[(ids >> 32) == q] & 0xFFFFFFFF])
        out.append((k["known"], np.concatenate(t)))
    return out


def main(out_dir):
    onb, obs, alerts = _tables()
    num, ty, tid = (onb[c].to_numpy() for c in ("number_mp", "type", "transit_id"))
    ep, ra, dec = (onb[c].to_numpy() for c in ("epoch", "ra", "dec"))
    den = np.array(onb["denomination"].to_pylist(), dtype=object)
    cf = json.loads((C.ROOT / "candidate_full.json").read_text())
    ctid = np.array(cf["transit_id"], dtype=np.int64)
    st, t0, tc = np.array(cf["state"]), cf["t0_tcb"], np.array(cf["tcb"])
    res = dict(tables={"OnboardSsoAfDetection": onb.num_rows, "SsoObservation": obs.num_rows, "SsoAlerts": alerts.num_rows})

    # 1-2: the candidate
    sets = {"OnboardSsoAfDetection": np.unique(tid), "SsoObservation": np.unique(obs["transit_id"].to_numpy()),
            "SsoAlerts": np.unique(alerts["transit_id"].to_numpy())}
    res["candidate_transit_ids"] = len(ctid)
    res["candidate_in"] = {k: int(np.isin(ctid, s).sum()) for k, s in sets.items()}
    res["near_track"] = {}
    for k, (r_, d_, e_) in {"OnboardSsoAfDetection": (ra, dec, ep),
                            "SsoObservation": tuple(obs[c].to_numpy() for c in ("ra", "dec", "epoch"))}.items():
        n_box, nearest, n_near = _near(st, t0, r_, d_, e_)
        res["near_track"][k] = dict(rows_in_box=n_box, nearest_arcsec=round(nearest, 1), within_r_near=n_near)

    # 3: control
    S = np.unique(np.concatenate([sets["OnboardSsoAfDetection"], sets["SsoObservation"]]))
    ctrl = []
    for name, t in _known_transits():
        hit = np.isin(tid, t)
        ctrl.append(dict(object=name, ours=int(len(t)), in_gaia_sso=int(np.isin(t, S).sum()),
                         gaia_names=sorted(set(den[hit].tolist())) if hit.any() else []))
    res["control"] = ctrl

    # 4: speeds
    tcount = {int(t): int((ty == t).sum()) for t in np.unique(ty)}
    res["types_rows"] = tcount
    res["unmatched_bundles"] = int(len(np.unique(num[ty == 5])))
    v = _bundle_rates(num, ep, ra, dec, ty == 5)
    res["unmatched_rate_pct"] = {p: round(float(np.percentile(v, p)), 1) for p in (1, 5, 50)}
    res["unmatched_below_10_arcsec_h"] = int((v < 10).sum())
    p0, _ = V.predict(st, t0, tc)
    p1, _ = V.predict(st, t0, tc + 1 / 24)
    rc = np.degrees(np.arccos(np.clip((p0 * p1).sum(1), -1, 1))) * 3600
    res["candidate_rate_arcsec_h"] = [round(float(rc.min()), 2), round(float(rc.max()), 2)]

    # write
    out = Path(out_dir)
    (out / "gaia_sso_check.json").write_text(json.dumps(res, indent=1))
    n_ok = sum(c["in_gaia_sso"] > 0 for c in ctrl)
    L = ["# Is the candidate in Gaia's own Solar System products? (2026-12-03)", "",
         "DR4 bulk tables, downloaded whole (no position sent). Script: gaia_sso_check.py.", "",
         "| table | rows | candidate transit ids found | rows within 60\" of its predicted place |", "|---|---|---|---|"]
    for k in sets:
        nt = res["near_track"].get(k)
        L.append(f"| {k} | {res['tables'][k]:,} | {res['candidate_in'][k]} of {len(ctid)} | "
                 + (f"{nt['within_r_near']} (nearest {nt['nearest_arcsec']}\")" if nt else "n/a (no positions)") + " |")
    L += ["", f"Control: the {len(ctrl)} known TNOs this search recovered. {n_ok} are in Gaia's tables under their own "
          f"names; {sum(c['in_gaia_sso'] for c in ctrl)} of our {sum(c['ours'] for c in ctrl)} detections of them "
          "match Gaia's by transit id. Not there: "
          + ", ".join(c["object"] for c in ctrl if c["in_gaia_sso"] == 0) + ".", "",
          "| object | our detections | in Gaia's SSO tables | Gaia's name |", "|---|---|---|---|"]
    for c in ctrl:
        L.append(f"| {c['object']} | {c['ours']} | {c['in_gaia_sso']} | {', '.join(c['gaia_names'])} |")
    L += ["", f"Gaia's own unidentified objects (type 5, \"Unmatched\"): {res['unmatched_bundles']:,} bundles. Their "
          f"apparent rates: 1st percentile {res['unmatched_rate_pct'][1]}\"/h, 5th {res['unmatched_rate_pct'][5]}, "
          f"median {res['unmatched_rate_pct'][50]}; {res['unmatched_below_10_arcsec_h']} bundles below 10\"/h. "
          f"The candidate moves {rc.min():.1f}-{rc.max():.1f}\"/h ({rc.min() * MASPS:.2f}-{rc.max() * MASPS:.2f} mas/s) "
          "as Gaia sees it. DR4's blind search for unknown objects starts at 1.5 mas/s along scan (DR4 docs 12.2.5).",
          "", "Rows by type: " + ", ".join(f"{TYPES.get(t, t)} {n:,}" for t, n in tcount.items()) + "."]
    (out / "gaia_sso_check.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1])
