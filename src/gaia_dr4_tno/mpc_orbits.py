"""MPC distant-object orbits (Distant.txt) and two-body heliocentric positions, for matching against known TNOs."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

import gdr4 as G

EPS = math.radians(23.4392911)
GM_SUN = 2.959122082855911e-4  # au^3/day^2


def _unpack_epoch(p):
    """MPC packed date (e.g. K2669 = 2026-06-09.0 TT) -> JD."""
    cen = {"I": 1800, "J": 1900, "K": 2000}[p[0]]
    y, m = cen + int(p[1:3]), int(p[3], 36)
    d = int(p[4], 36)
    a = (14 - m) // 12
    yy, mm = y + 4800 - a, m + 12 * a - 3
    jdn = d + (153 * mm + 2) // 5 + 365 * yy + yy // 4 - yy // 100 + yy // 400 - 32045
    return jdn - 0.5


def known_list_mpc(path=G.ROOT / "ephem" / "Distant.txt"):
    """MPC's distant-object orbits (MPCORB format, https://minorplanetcenter.net/iau/MPCORB/Distant.txt)."""
    rows = []
    for ln in Path(path).read_text().splitlines():
        if len(ln) < 103 or not ln[20:25].strip():
            continue
        try:
            rows.append((ln[166:194].strip() or ln[0:7].strip(), float(ln[92:103]), float(ln[70:79]), float(ln[59:68]),
                         float(ln[48:57]), float(ln[37:46]), float(ln[26:35]), _unpack_epoch(ln[20:25]),
                         float(ln[8:13]) if ln[8:13].strip() else np.nan))
        except ValueError:
            continue
    c = list(zip(*rows))
    return dict(name=list(c[0]), a=np.array(c[1]), e=np.array(c[2]), i=np.radians(c[3]), om=np.radians(c[4]),
                w=np.radians(c[5]), ma=np.radians(c[6]), epoch=np.array(c[7]), H=np.array(c[8]))


def kepler_positions(k, jd):
    """Heliocentric equatorial positions (au) of all listed bodies at JD (TDB); bound orbits only (e < 1)."""
    n = np.sqrt(GM_SUN / np.abs(k["a"]) ** 3)
    M = k["ma"] + n * (jd - k["epoch"])
    E = M.copy()
    for _ in range(30):
        E = E - (E - k["e"] * np.sin(E) - M) / (1 - k["e"] * np.cos(E))
    xv, yv = k["a"] * (np.cos(E) - k["e"]), k["a"] * np.sqrt(np.abs(1 - k["e"] ** 2)) * np.sin(E)
    co, so, ci, si, cw, sw = np.cos(k["om"]), np.sin(k["om"]), np.cos(k["i"]), np.sin(k["i"]), np.cos(k["w"]), np.sin(k["w"])
    x = (co * cw - so * sw * ci) * xv + (-co * sw - so * cw * ci) * yv
    y = (so * cw + co * sw * ci) * xv + (-so * sw + co * cw * ci) * yv
    z = (sw * si) * xv + (cw * si) * yv
    return np.stack([x, y * math.cos(EPS) - z * math.sin(EPS), y * math.sin(EPS) + z * math.cos(EPS)], 1)
