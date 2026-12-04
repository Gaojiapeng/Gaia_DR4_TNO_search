#!/usr/bin/env python3
"""Inputs for the 5:3 resonance test of the Gaia DR4 TNO candidate (2026-12-03): every observation and the fitted state.

Writes, for resonance_53.py (run in an environment with REBOUND):
  t_tdb       observation times (JD TDB)
  obs         observer barycentric positions (au, ICRS): Gaia (JPL orbit) or CTIO
  u           observed unit vectors (ICRS)
  sig         errors (arcsec): Gaia 0.09, DECam re-reduced with a 0.03" floor
  tau         light time (d) from the two-body Gaia+DECam fit (starting values)
  is_gaia     1 for Gaia rows
  state, t0_tdb, cov   the two-body Gaia+DECam fit (barycentric ICRS, au and au/d) at t0
-> $GAIA_TNO_ROOT/resonance/obs.npz

    python resonance_inputs.py
"""
import json

import numpy as np
from astropy.time import Time

import tno_common as C
from tno_common import G
import tno_verify as V
import decam_orbit as DO


def main():
    cf = json.loads((C.ROOT / "candidate_full.json").read_text())
    fit = json.loads((C.ROOT / "candidate_gaia_decam_gdr4.json").read_text())["gaia_decam"]
    st, t0 = np.array(fit["state"]), fit["t0_tcb"]
    tg = np.array(cf["tcb"])
    og, _ = G.gaia_state(G.tcb_to_tdb_jd(tg))
    dec = json.loads((C.ROOT / "decam_astrometry_gdr4.json").read_text())
    td = Time([d["utc"] for d in dec], scale="utc")
    tcb = np.r_[tg, DO.tdb_to_tcb(td.tdb.jd)]
    obs = np.r_[og, DO.ctio_bary(td)]
    u = np.r_[G.radec_to_vec(np.array(cf["ra"]), np.array(cf["dec"])),
              G.radec_to_vec(np.array([d["ra"] for d in dec]), np.array([d["dec"] for d in dec]))]
    sig = np.r_[np.full(len(tg), DO.SIG_GAIA), [max(d["sigma_arcsec"], DO.SIG_FLOOR) for d in dec]]
    tau = np.zeros(len(tcb))
    for _ in range(3):
        x = V.propagate(st[:3], st[3:], tcb - tau - t0)
        tau = np.linalg.norm(x - obs, axis=1) / V.C_AU_DAY
    out = C.ROOT / "resonance"
    out.mkdir(exist_ok=True)
    np.savez(out / "obs.npz", t_tdb=G.tcb_to_tdb_jd(tcb), obs=obs, u=u, sig=sig, tau=tau,
             is_gaia=np.r_[np.ones(len(tg)), np.zeros(len(dec))].astype(int), state=st,
             t0_tdb=float(G.tcb_to_tdb_jd(np.array([t0]))[0]), cov=np.array(fit["cov"]), c_au_day=V.C_AU_DAY,
             gm_tot_two_body=V.GM_TOT if hasattr(V, "GM_TOT") else np.nan)
    print("rows", len(tcb), "t0_tdb", float(G.tcb_to_tdb_jd(np.array([t0]))[0]), "->", out / "obs.npz")


if __name__ == "__main__":
    main()
