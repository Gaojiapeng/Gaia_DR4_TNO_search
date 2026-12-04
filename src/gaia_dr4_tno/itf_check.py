#!/usr/bin/env python3
"""Is the Gaia DR4 TNO candidate in the MPC's Isolated Tracklet File? (2026-12-03)

The ITF (unlinked observations reported to the MPC) was downloaded whole, so no position was sent:
$GAIA_TNO_ROOT/external/mpc_itf_20261203/itf.txt.gz (80-column MPC format).
For every observation: the candidate's apparent place from the geocentre at that time (refitted two-body orbit,
plot_candidate._geocentric_path on a daily grid, interpolated and renormalised), and the separation. Topocentric
parallax at 43 au is < 0.2", ignored. Reports the nearest observations and the tracklets within R_LIST.

    python itf_check.py ITF_GZ OUT_DIR
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np

import tno_common as C
from tno_common import G
import plot_candidate as PC

R_LIST = 1800.0  # arcsec: list everything within 30'


def _num(a, cols):
    """Fixed-width digits -> numbers (blanks count as 0)."""
    d = a[:, cols].astype(np.int64) - 48
    d[(d < 0) | (d > 9)] = 0
    w = 10 ** np.arange(len(cols) - 1, -1, -1)
    return d @ w


def parse(path):
    raw = gzip.open(path, "rb").read()
    a = np.frombuffer(raw, np.uint8).reshape(-1, 81)
    typ = a[:, 14]
    keep = ~np.isin(typ, np.frombuffer(b"svrR", np.uint8)) & (a[:, 32] != 32) & (a[:, 44] != 32)
    a = a[keep]
    yr, mo = _num(a, [15, 16, 17, 18]), _num(a, [20, 21])
    day = _num(a, [23, 24]) + _num(a, list(range(26, 32))) / 1e6
    ra = (_num(a, [32, 33]) + _num(a, [35, 36]) / 60 + (_num(a, [38, 39]) + _num(a, [41, 42, 43]) / 1e3) / 3600) * 15
    dec = _num(a, [45, 46]) + _num(a, [48, 49]) / 60 + (_num(a, [51, 52]) + _num(a, [54, 55]) / 1e2) / 3600
    dec = np.where(a[:, 44] == ord("-"), -dec, dec)
    d0 = (np.array(yr - 1970, "datetime64[Y]") + np.array(mo - 1, "timedelta64[M]")).astype("datetime64[D]")
    jd_utc = d0.astype(np.int64) + 2440587.5 + day - 1
    return jd_utc, ra, dec, a


def main(itf, out_dir):
    jd, ra, dec, a = parse(itf)
    ob, _ = PC._candidate_full()
    jd_tdb = jd + 69.184 / 86400  # TT-UTC; the 30-60 s differences over the ITF span are < 0.1" at 2-4"/h
    grid = np.arange(np.floor(jd_tdb.min()) - 1, np.ceil(jd_tdb.max()) + 2, 1.0)
    gr, gd = PC._geocentric_path(ob, grid)
    gv = G.radec_to_vec(np.asarray(gr), np.asarray(gd))
    p = np.stack([np.interp(jd_tdb, grid, gv[:, k]) for k in range(3)], -1)
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    sep = np.degrees(np.arccos(np.clip((p * G.radec_to_vec(ra, dec)).sum(1), -1, 1))) * 3600
    o = np.argsort(sep)
    near = o[sep[o] <= R_LIST]
    res = dict(observations=int(len(jd)), date_range=[float(jd.min()), float(jd.max())],
               nearest_arcsec=[round(float(s), 1) for s in sep[o[:10]]],
               within={str(r): int((sep <= r).sum()) for r in (10, 60, 300, 1800)},
               near=[dict(sep_arcsec=round(float(sep[k]), 1), line=bytes(a[k, :80]).decode("ascii", "replace"))
                     for k in near[:50]])
    out = Path(out_dir)
    (out / "itf_check.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "near"}, indent=1))
    for r in res["near"][:30]:
        print(f"{r['sep_arcsec']:8.1f}\"  {r['line']}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
