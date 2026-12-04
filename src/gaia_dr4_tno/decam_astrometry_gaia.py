#!/usr/bin/env python3
"""DECam astrometry of the candidate re-reduced against Gaia DR4 (2026-12-03).

For each DECam detection: Gaia DR4 stars (local AllSourceAstrometry copy, proper motion to the exposure epoch) within
R_REF of it, G 16-20.5, no other catalogue star within 3"; their centroids (2-D Gaussian) on the same CCD; a linear
pixel -> tangent-plane fit about the candidate (3-sigma clipped); the candidate's Gaussian centroid through it.
Error: centroid (fit covariance) and the fit's zero point (residual rms / sqrt(N)), in quadrature.
Photometry: Gaussian total flux with the CP zero point MAGZERO (counts for the whole exposure).
-> $GAIA_TNO_ROOT/decam_astrometry_gdr4.json
"""
import json, math, sys, warnings
import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from scipy.optimize import curve_fit

import tno_common as C
from tno_common import G
import plot_decam_orbit as PO

warnings.simplefilter("ignore")
CAT = C.DR4ROOT / "catalogue"
R_REF, G_LO, G_HI = 150.0, 16.0, 20.5
SH = 2 * (16 - 3)


def gauss2d(xy, amp, x0, y0, s, bg):
    x, y = xy
    return (amp * np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / (2 * s * s)) + bg).ravel()


def centroid(data, x, y, n=5):
    x0, y0 = int(round(x)), int(round(y))
    if x0 - n < 0 or y0 - n < 0 or x0 + n + 1 > data.shape[1] or y0 + n + 1 > data.shape[0]:
        return None
    box = data[y0 - n:y0 + n + 1, x0 - n:x0 + n + 1].astype(float)
    yy, xx = np.mgrid[y0 - n:y0 + n + 1, x0 - n:x0 + n + 1]
    bg = np.median(box)
    try:
        p, cov = curve_fit(gauss2d, (xx, yy), box.ravel(), p0=[box.max() - bg, x, y, 1.6, bg], maxfev=4000)
    except Exception:  # noqa: BLE001
        return None
    if not (0.7 < abs(p[3]) < 4.0) or math.hypot(p[1] - x, p[2] - y) > 2.0 or p[0] <= 0:
        return None
    return p, cov


def catalogue_near(ra0, dec0, radius):
    import healpy as hp
    key = np.load(CAT / "key.npy", mmap_mode="r")
    arrs = {k: np.load(CAT / f"{k}.npy", mmap_mode="r") for k in ("ra", "dec", "g", "pmra", "pmdec", "ep")}
    pix = np.sort(hp.query_disc(2**16, G.radec_to_vec(ra0, dec0), math.radians(radius / 3600), inclusive=True, nest=True))
    cut = np.flatnonzero(np.diff(pix) > 1) + 1
    rows = []
    for blk in np.split(pix, cut):
        a0, a1 = int(np.searchsorted(key, blk[0])), int(np.searchsorted(key, blk[-1] + 1))
        if a1 > a0:
            rows.append(np.arange(a0, a1))
    idx = np.concatenate(rows) if rows else np.zeros(0, int)
    return {k: np.asarray(v[idx], float) for k, v in arrs.items()}


def main():
    dec_in = json.loads((C.ROOT / "decam_astrometry.json").read_text())
    out = []
    for d in dec_in:
        t = Time(d["utc"], scale="utc")
        with fits.open(PO.DO.IMG / d["file"]) as h:
            hd, ph = h[d["ccd"]].header, h[0].header
            w = WCS(hd)
            data = h[d["ccd"]].data.astype(float)
        sat = float(hd.get("SATURATE", 4e4))
        zp = float(hd.get("MAGZERO", ph.get("MAGZERO")))
        xc, yc = w.all_world2pix(d["ra"], d["dec"], 0)
        cc = centroid(data, float(xc), float(yc))
        cpc, ccov = cc
        c = catalogue_near(d["ra"], d["dec"], R_REF)
        dt = t.decimalyear - c["ep"]
        ra_s = c["ra"] + np.nan_to_num(c["pmra"]) * dt / 3.6e6 / np.cos(np.radians(c["dec"]))
        de_s = c["dec"] + np.nan_to_num(c["pmdec"]) * dt / 3.6e6
        u = G.radec_to_vec(ra_s, de_s)
        # isolation from every catalogue entry (any G)
        from scipy.spatial import cKDTree
        tr = cKDTree(u)
        nn = np.array([len(x) for x in tr.query_ball_point(u, math.radians(3.0 / 3600))])
        sel = np.flatnonzero((c["g"] >= G_LO) & (c["g"] <= G_HI) & (nn == 1))
        xs, ys = w.all_world2pix(ra_s[sel], de_s[sel], 0)
        P, Q = [], []
        cen = G.radec_to_vec(d["ra"], d["dec"])
        xi_eta = G.tangent_plane(u[sel], cen)
        for k in range(len(sel)):
            r = centroid(data, xs[k], ys[k])
            if r is None or r[0][0] + r[0][4] > 0.8 * sat:
                continue
            P.append([r[0][1] - cpc[1], r[0][2] - cpc[2]])
            Q.append(xi_eta[k])
        P, Q = np.array(P), np.array(Q)
        keep = np.ones(len(P), bool)
        for _ in range(5):
            A = np.c_[np.ones(keep.sum()), P[keep]]
            cx, *_ = np.linalg.lstsq(A, Q[keep, 0], rcond=None)
            cy, *_ = np.linalg.lstsq(A, Q[keep, 1], rcond=None)
            Af = np.c_[np.ones(len(P)), P]
            res = np.hypot(Af @ cx - Q[:, 0], Af @ cy - Q[:, 1])
            rms = np.sqrt(np.mean(res[keep] ** 2) / 2)
            new = res < 3 * max(rms, 0.02) * math.sqrt(2)
            if (new == keep).all():
                break
            keep = new
        n = int(keep.sum())
        ra_c, dec_c = PO.untangent(d["ra"], d["dec"], cx[0], cy[0])
        scale = math.sqrt(abs(cx[1] * cy[2] - cx[2] * cy[1]))
        sig_c = math.sqrt(max(ccov[1, 1], 0) + max(ccov[2, 2], 0)) / math.sqrt(2) * scale
        sig = math.hypot(sig_c, rms / math.sqrt(n))
        flux = 2 * math.pi * cpc[0] * cpc[3] ** 2
        mag = zp - 2.5 * math.log10(flux)
        shift = float(np.degrees(np.arccos(np.clip(G.radec_to_vec(float(ra_c), float(dec_c)) @ cen, -1, 1))) * 3600)
        row = dict(d, ra=float(ra_c), dec=float(dec_c), sigma_arcsec=round(sig, 3), ref_stars=n, ref_rms_arcsec=round(float(rms), 3),
                   shift_from_cp_wcs_arcsec=round(shift, 3), mag_cp=round(mag, 2), photref=ph.get("PHOTREF", hd.get("PHOTREF")),
                   astcat="Gaia DR4 (local AllSourceAstrometry, pm to epoch)")
        out.append(row)
        print(f"{d['utc'][:19]} {d['band']} {d['exptime']:.0f}s: {n} stars, rms {rms:.3f}\", sigma {sig:.3f}\", "
              f"shift from CP WCS {shift:.3f}\", mag {mag:.2f}", flush=True)
    (C.ROOT / "decam_astrometry_gdr4.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
