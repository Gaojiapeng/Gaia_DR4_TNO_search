"""Gaia DR4 helpers used by the TNO search: times, Gaia's orbit, directions and tangent-plane geometry.

Conventions:
- Positions: ICRF equatorial unit vectors and au; the barycentre (SSB) is the origin.
- Times: TCB as days since J2010 (JD 2455197.5), the scanning law's `jd_time`; TDB for the Horizons ephemeris
  (TDB = TCB - L_B (JD - T0) 86400 s + TDB0; about 18 s in 2017).
- Detections: rough window-centre RA/Dec, "coordinate directions ... corrected for aberration and solar-system light
  bending" (DR4 data model 25.5.5), i.e. astrometric directions from Gaia.
- transit_id: OBMT [ns] = 204800 * ((transit_id >> 17) & 0x3FFFFFFFFFF); FoV = 1 + (transit_id >> 15) & 3 (3, 4 =
  virtual objects); CCD row = (transit_id >> 12) & 7; AF1 across-scan pixel = transit_id & 0xFFF (25.5.5).
- Gaia's barycentric orbit: JPL Horizons (-139479), hourly tables in $GAIA_DR4_ROOT/ephem/gaia_bary_*.txt.
"""

from __future__ import annotations

import glob
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("GAIA_DR4_ROOT", Path(__file__).resolve().parents[2] / "data" / "gaia_dr4_root"))
J2010 = 2455197.5
C_AU_PER_DAY = 173.1446326742403
ARCSEC = np.pi / 180 / 3600
L_B, T0_JD, TDB0_S = 1.550519768e-8, 2443144.5003725, -6.55e-5


def fov(tid):
    return 1 + ((np.asarray(tid, dtype=np.int64) >> 15) & 0x03)


def ccd_row(tid):
    return (np.asarray(tid, dtype=np.int64) >> 12) & 0x07


def tcb_to_tdb_jd(tcb_days):
    jd_tcb = np.asarray(tcb_days, dtype=np.float64) + J2010
    return jd_tcb - (L_B * (jd_tcb - T0_JD) * 86400.0 - TDB0_S) / 86400.0


@lru_cache(maxsize=1)
def _gaia_table():
    rows = []
    for f in sorted(glob.glob(str(ROOT / "ephem" / "gaia_bary_*.txt"))):
        txt = Path(f).read_text()
        body = txt.split("$$SOE")[1].split("$$EOE")[0]
        for line in body.strip().splitlines():
            p = [x.strip() for x in line.split(",")]
            rows.append([float(p[0])] + [float(x) for x in p[2:8]])
    a = np.array(sorted({r[0]: r for r in rows}.values()))
    return a[:, 0], a[:, 1:4], a[:, 4:7]  # JD TDB, position au, velocity au/day


def gaia_state(tdb_jd):
    """Barycentric position (au) and velocity (au/day) of Gaia at TDB JD, cubic Hermite in the hourly table."""
    jd, x, v = _gaia_table()
    t = np.asarray(tdb_jd, dtype=np.float64)
    if t.min() < jd[0] or t.max() > jd[-1]:
        raise ValueError("time outside the Gaia ephemeris")
    i = np.clip(np.searchsorted(jd, t) - 1, 0, len(jd) - 2)
    h = jd[i + 1] - jd[i]
    s = ((t - jd[i]) / h)[..., None]
    h00, h10, h01, h11 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2
    pos = h00 * x[i] + h10 * h[..., None] * v[i] + h01 * x[i + 1] + h11 * h[..., None] * v[i + 1]
    dh00, dh10, dh01, dh11 = 6 * s**2 - 6 * s, 3 * s**2 - 4 * s + 1, -6 * s**2 + 6 * s, 3 * s**2 - 2 * s
    vel = (dh00 * x[i] + dh10 * h[..., None] * v[i] + dh01 * x[i + 1] + dh11 * h[..., None] * v[i + 1]) / h[..., None]
    return pos, vel


def radec_to_vec(ra_deg, dec_deg):
    a, d = np.radians(ra_deg), np.radians(dec_deg)
    return np.stack([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)], -1)


def vec_to_radec(u):
    u = np.asarray(u)
    n = np.linalg.norm(u, axis=-1)
    return np.degrees(np.arctan2(u[..., 1], u[..., 0])) % 360, np.degrees(np.arcsin(np.clip(u[..., 2] / n, -1, 1)))


def bary_direction(u_obs, tcb_days, r_bary):
    """Barycentric direction of a detection (unit vector u_obs from Gaia) for a trial barycentric distance r_bary (au):
    X = G + rho u with |X| = r. The light-time shift (~1.7 d at 300 au) is a constant-velocity epoch offset that the
    linear-motion link absorbs. -> unit vectors (n, 3)."""
    g, _ = gaia_state(tcb_to_tdb_jd(tcb_days))
    gu = (g * u_obs).sum(-1)
    rho = -gu + np.sqrt(gu**2 - (g * g).sum(-1) + np.asarray(r_bary) ** 2)
    x = g + rho[..., None] * u_obs
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def reflex_rate(tcb_days, ra_deg, dec_deg):
    """Apparent rate (arcsec/hour, east and north) of a body at 1 au with no motion of its own: divide by r (au).
    From Gaia's velocity perpendicular to the line of sight."""
    _, v = gaia_state(tcb_to_tdb_jd(tcb_days))
    u = radec_to_vec(ra_deg, dec_deg)
    a, d = np.radians(ra_deg), np.radians(dec_deg)
    e = np.stack([-np.sin(a), np.cos(a), np.zeros_like(a)], -1)
    n = np.stack([-np.sin(d) * np.cos(a), -np.sin(d) * np.sin(a), np.cos(d)], -1)
    vp = v - (v * u).sum(-1, keepdims=True) * u
    return -np.stack([(vp * e).sum(-1), (vp * n).sum(-1)], -1) / 24.0 * 206264.806


def tangent_plane(u, centre):
    """Gnomonic projection (arcsec) of unit vectors u about a centre unit vector: (xi east, eta north)."""
    c = np.asarray(centre, dtype=np.float64)
    ra0, dec0 = vec_to_radec(c)
    a0, d0 = np.radians(ra0), np.radians(dec0)
    e = np.array([-np.sin(a0), np.cos(a0), 0.0])
    n = np.array([-np.sin(d0) * np.cos(a0), -np.sin(d0) * np.sin(a0), np.cos(d0)])
    w = (u * c).sum(-1)
    return np.stack([(u @ e) / w, (u @ n) / w], -1) / ARCSEC


def parallax_basis(u, tcb_days, centre, r_ref=1.0e5):
    """Per detection, the tangent-plane shift (arcsec) per unit of s = 1/r (au^-1) that maps the observed direction to
    the barycentric one: xy_bary(s) = xy_obs + s * P. Linear in s to 0.05" at 150 au, 0.01" at 300 au (2026-12-02)."""
    xy_obs = tangent_plane(u, centre)
    return (tangent_plane(bary_direction(u, tcb_days, r_ref), centre) - xy_obs) * r_ref, xy_obs
