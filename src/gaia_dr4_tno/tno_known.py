#!/usr/bin/env python3
"""Stage 4 of the Gaia DR4 TNO search (30-150 au): known or new, and the recovery of known TNOs.

Known objects: MPC's orbits of the distant minor planets (Distant.txt, MPCORB format;
$GAIA_DR4_ROOT/ephem/Distant.txt), two-body heliocentric from their elements, the Sun's barycentric position
from astropy's built-in ephemeris, one light-time step, seen from Gaia (JPL orbit).
- Each object of stage 3 is compared with every known orbit at its epoch: known if within MATCH_DEG on the sky and
  MATCH_DR in distance (two-body propagation over ~10 yr from the MPC epoch is good to arcminutes).
- Recovery: known objects at 30-150 au mid-mission with predicted G = V - 0.15 < G_LIST (V = H + 5 log10(r Delta),
  phase ignored), matched or not, by G.
Output $GAIA_TNO_ROOT/known_match.json and RESULTS.md.

    python tno_known.py
"""

from __future__ import annotations

import json
import math

import numpy as np

import tno_common as C
from tno_common import G

import mpc_orbits as V  # MPC orbit reader and two-body positions (mpc_orbits.py)

MATCH_DEG, MATCH_DR = 0.25, 0.15
G_LIST = 21.0
V_MINUS_G = 0.15
T_MID = 2440.0  # tcb days since J2010 (2016-09): mid-mission


def sun_bary(jd_tdb):
    from astropy.coordinates import get_body_barycentric
    from astropy.time import Time

    p = get_body_barycentric("sun", Time(np.atleast_1d(jd_tdb), format="jd", scale="tdb"), ephemeris="builtin")
    return np.stack([p.x.to_value("au"), p.y.to_value("au"), p.z.to_value("au")], -1)


def known_directions(k, tcb):
    """Apparent unit vectors from Gaia of all known orbits at tcb (days), and their barycentric distances."""
    jd = float(G.tcb_to_tdb_jd(np.array([tcb]))[0])
    gpos, _ = G.gaia_state(np.array([jd]))
    sun = sun_bary(jd)[0]
    x = V.kepler_positions(k, jd) + sun
    tau = np.linalg.norm(x - gpos[0], axis=1) / 173.1446326742403
    x = V.kepler_positions(k, jd - tau) + sun  # one light-time step (the motion over ~6 h)
    d = x - gpos[0]
    return d / np.linalg.norm(d, axis=1, keepdims=True), np.linalg.norm(x, axis=1), np.linalg.norm(d, axis=1)


def main():
    k = V.known_list_mpc()
    obj = json.loads((C.ROOT / "objects.json").read_text())["objects"]
    rows = []
    for o in obj:
        u, r, _ = known_directions(k, o["t0_tcb"])
        p = G.radec_to_vec(o["ra_t0"], o["dec_t0"])
        sep = np.degrees(np.arccos(np.clip(u @ p, -1, 1)))
        j = int(np.argmin(sep))
        match = bool(sep[j] <= MATCH_DEG and abs(r[j] - o["r_au"]) / o["r_au"] <= MATCH_DR)
        o.update(known=k["name"][j] if match else None, nearest_known=k["name"][j], nearest_sep_deg=round(float(sep[j]), 4),
                 nearest_r_au=round(float(r[j]), 2))
        rows.append(o)
    # recovery of the known TNOs bright enough for Gaia
    u, r, delta = known_directions(k, T_MID)
    gpred = k["H"] + 5 * np.log10(r * delta) - V_MINUS_G
    sel = np.flatnonzero((r >= C.R_MIN) & (r <= C.R_MAX) & (gpred < G_LIST) & np.isfinite(gpred))
    found = {o["known"] for o in rows if o["known"]}
    rec = [dict(name=k["name"][i], r_au=round(float(r[i]), 1), g_pred=round(float(gpred[i]), 2),
                recovered=k["name"][i] in found) for i in sel]
    rec.sort(key=lambda x: x["g_pred"])
    out = dict(objects=[{kk: vv for kk, vv in o.items() if kk not in ("members", "det_ids", "state")} for o in rows],
               known_list=rec)
    (C.ROOT / "known_match.json").write_text(json.dumps(out, indent=1))
    new = [o for o in rows if not o["known"]]
    lines = ["# Gaia DR4 search for TNOs at 30-150 au: results", "",
             f"{len(rows)} objects with orbits over the mission; {len(rows) - len(new)} known (MPC), {len(new)} not in "
             f"MPC's distant-object list.", "",
             "| # | known as | r (au) | a (au) | e | i (deg) | G | visits | detections | arc (yr) | rms (\") | RA, Dec at t0 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n_, o in enumerate(sorted(rows, key=lambda o: o["g_med"])):
        lab = o["known"] or "**new** (nearest {} at {} deg)".format(o["nearest_known"], o["nearest_sep_deg"])
        lines.append(f"| {n_ + 1} | {lab} | {o['r_au']} | {o['a_au']} | {o['e']} | {o['i_deg']} | {o['g_med']} | "
                     f"{o['visits']} | {o['detections']} | {o['arc_yr']} | {o['rms_arcsec']} | "
                     f"{o['ra_t0']:.4f}, {o['dec_t0']:.4f} |")
    lines += ["", f"## Known TNOs at 30-150 au with predicted G < {G_LIST} mid-mission", "",
              "| G bin | known | recovered |", "|---|---|---|"]
    for lo, hi in ((17.5, 19.0), (19.0, 19.5), (19.5, 20.0), (20.0, 20.5), (20.5, 21.0)):
        m = [x for x in rec if lo <= x["g_pred"] < hi]
        if m:
            lines.append(f"| {lo}-{hi} | {len(m)} | {sum(x['recovered'] for x in m)} |")
    missed = [x for x in rec if not x["recovered"] and x["g_pred"] < 20.5]
    lines += ["", "Missed with predicted G < 20.5: " + (", ".join(f"{x['name']} (G {x['g_pred']}, {x['r_au']} au)"
                                                            for x in missed) or "none")]
    (C.ROOT / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
