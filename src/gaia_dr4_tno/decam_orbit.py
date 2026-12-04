#!/usr/bin/env python3
"""DECam astrometry of the candidate and an orbit fitted to Gaia + DECam (2026-12-03).

1. Positions: a 2-D Gaussian fitted to each DECam detection (decam_check.json, offset < 1") on its CCD, converted with
   the Community Pipeline WCS (tied to Gaia). Error: fit covariance plus 0.03" for the WCS, in quadrature.
2. Observer: CTIO = Earth (astropy built-in ephemeris) + the site (lat -30.16606, lon -70.81489, 2215 m) rotated by the
   Earth rotation angle (precession and polar motion ignored: < 0.001" at 43 au).
3. Fit: the barycentric state at the Gaia t0, least squares on Gaia (106, sigma 0.09") and DECam (sigma per point).
   Light time iterated; astrometric places on both sides (star-calibrated positions).
4. Compared with the Gaia-only orbit: residuals, elements, and the predicted place in 2027 with its 1-sigma scatter
   (2,000 states drawn from each fit's covariance).
-> $GAIA_TNO_ROOT/decam_astrometry.json, $GAIA_TNO_ROOT/candidate_gaia_decam.json, OUT_DIR/orbit_gaia_decam.md

    python decam_orbit.py OUT_DIR
"""
import json, math, sys, warnings
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from scipy.optimize import curve_fit, least_squares

import tno_common as C
from tno_common import G
import tno_verify as V
import plot_candidate as PC

warnings.simplefilter("ignore")
EXT = C.ROOT / "external"
IMG = EXT / "decam_images"
SIG_GAIA, SIG_WCS = 0.09, 0.03  # arcsec
LAT, LON, H_M = -30.16606, -70.81489, 2215.0
T_2027 = "2027-05-01T00:00:00"


def tdb_to_tcb(tdb_jd):
    """Inverse of G.tcb_to_tdb_jd (days since J2010 TCB)."""
    t = np.asarray(tdb_jd, float) - 2455197.5
    for _ in range(3):
        t = t + (np.asarray(tdb_jd, float) - G.tcb_to_tdb_jd(t))
    return t


def ctio_bary(t_utc):
    """Barycentric position (au) of CTIO at the given astropy Time(s)."""
    from astropy.coordinates import get_body_barycentric
    e = get_body_barycentric("earth", t_utc.tdb, ephemeris="builtin")
    e = np.stack([e.x.to_value("au"), e.y.to_value("au"), e.z.to_value("au")], -1)
    a, f = 6378.137, 1 / 298.257223563  # WGS84, km
    lat, lon = math.radians(LAT), math.radians(LON)
    n = a / math.sqrt(1 - f * (2 - f) * math.sin(lat) ** 2)
    xyz = np.array([(n + H_M / 1e3) * math.cos(lat) * math.cos(lon), (n + H_M / 1e3) * math.cos(lat) * math.sin(lon),
                    (n * (1 - f) ** 2 + H_M / 1e3) * math.sin(lat)]) / 149597870.7
    era = 2 * np.pi * (0.7790572732640 + 1.00273781191135448 * (t_utc.utc.jd - 2451545.0))  # UT1 ~ UTC
    c, s = np.cos(era), np.sin(era)
    topo = np.stack([c * xyz[0] - s * xyz[1], s * xyz[0] + c * xyz[1], np.full_like(c, xyz[2])], -1)
    return e + topo


def predict_from(state, t0, tcb, obs):
    tau = np.zeros_like(tcb)
    for _ in range(3):
        x = V.propagate(state[:3], state[3:], tcb - tau - t0)
        tau = np.linalg.norm(x - obs, axis=1) / V.C_AU_DAY
    d = x - obs
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def en_offsets(p, u):
    ra, dec = G.vec_to_radec(u)
    a, d_ = np.radians(ra), np.radians(dec)
    e = np.stack([-np.sin(a), np.cos(a), np.zeros_like(a)], -1)
    n = np.stack([-np.sin(d_) * np.cos(a), -np.sin(d_) * np.sin(a), np.cos(d_)], -1)
    dv = p - u
    return (dv * e).sum(1) * C.AU_ARCSEC, (dv * n).sum(1) * C.AU_ARCSEC


def gauss2d(xy, amp, x0, y0, s, bg):
    x, y = xy
    return (amp * np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / (2 * s * s)) + bg).ravel()


def measure_decam():
    rows = [r for r in json.load(open(EXT / "decam_check.json")) if r.get("ccd") and r.get("offset_arcsec", 9) < 1.0]
    meta = {m["archive_filename"].rsplit("/", 1)[-1]: m for m in json.load(open(EXT / "noirlab_decam_meta/candidate_exposures.json"))}
    out = []
    for r in rows:
        with fits.open(IMG / r["file"]) as h:
            hdu = h[r["ccd"]]
            w = WCS(hdu.header)
            x0, y0 = int(round(r["x"])), int(round(r["y"]))
            n = 8
            box = hdu.data[y0 - n:y0 + n + 1, x0 - n:x0 + n + 1].astype(float)
        yy, xx = np.mgrid[y0 - n:y0 + n + 1, x0 - n:x0 + n + 1]
        bg = np.median(box)
        p0 = [box.max() - bg, r["x"], r["y"], 1.6, bg]
        popt, pcov = curve_fit(gauss2d, (xx, yy), box.ravel(), p0=p0, maxfev=20000)
        ra, dec = w.all_pix2world(popt[1], popt[2], 0)
        pix = r["pix_arcsec"]
        sig = math.hypot(math.sqrt(max(pcov[1, 1], 0) + max(pcov[2, 2], 0)) / math.sqrt(2) * pix, SIG_WCS)
        t = Time(meta[r["file"]]["dateobs_center"].rstrip("Z"), scale="utc")
        out.append(dict(file=r["file"], utc=t.isot[:23], band=r["band"], exptime=r["exptime"], ra=float(ra), dec=float(dec),
                        sigma_arcsec=round(sig, 3), fwhm_arcsec=round(2.3548 * abs(popt[3]) * pix, 2), snr=round(r["snr"], 1),
                        ccd=r["ccd"], mjd_utc=float(t.mjd)))
    return out


def helio_elements(st, t0):
    from astropy.coordinates import get_body_barycentric_posvel
    jd = float(G.tcb_to_tdb_jd(np.array([t0]))[0])
    pp, vv = get_body_barycentric_posvel("sun", Time(jd, format="jd", scale="tdb"), ephemeris="builtin")
    r = st[:3] - np.array([pp.x.to_value("au"), pp.y.to_value("au"), pp.z.to_value("au")])
    v = st[3:] - np.array([vv.x.to_value("au/d"), vv.y.to_value("au/d"), vv.z.to_value("au/d")])
    eps = math.radians(23.4392911)
    R = np.array([[1, 0, 0], [0, math.cos(eps), math.sin(eps)], [0, -math.sin(eps), math.cos(eps)]])
    r, v = R @ r, R @ v
    h = np.cross(r, v)
    ev = np.cross(v, h) / C.GM_SUN - r / np.linalg.norm(r)
    a = 1 / (2 / np.linalg.norm(r) - v @ v / C.GM_SUN)
    return dict(a_au=round(float(a), 4), e=round(float(np.linalg.norm(ev)), 5),
                i_deg=round(math.degrees(math.acos(h[2] / np.linalg.norm(h))), 4),
                node_deg=round(math.degrees(math.atan2(h[0], -h[1])) % 360, 4))


SIG_FLOOR = 0.03  # arcsec, for re-reduced positions (refraction of a red object, PSF)


def main(out_dir, positions=None):
    cf = json.loads((C.ROOT / "candidate_full.json").read_text())
    st0, t0 = np.array(cf["state"]), cf["t0_tcb"]
    tg = np.array(cf["tcb"])
    ug = G.radec_to_vec(np.array(cf["ra"]), np.array(cf["dec"]))
    og, _ = G.gaia_state(G.tcb_to_tdb_jd(tg))

    if positions:  # re-reduced positions (decam_astrometry_gaia.py), with the error floor
        dec = json.loads(Path(positions).read_text())
        for d in dec:
            d["sigma_arcsec"] = round(max(d["sigma_arcsec"], SIG_FLOOR), 3)
    else:
        dec = measure_decam()
        (C.ROOT / "decam_astrometry.json").write_text(json.dumps(dec, indent=1))
    td = Time([d["utc"] for d in dec], scale="utc")
    tcb_d = tdb_to_tcb(td.tdb.jd)
    od = ctio_bary(td)
    ud = G.radec_to_vec(np.array([d["ra"] for d in dec]), np.array([d["dec"] for d in dec]))
    sd = np.array([d["sigma_arcsec"] for d in dec])

    def resid(st, use_decam=True):
        e1, n1 = en_offsets(predict_from(st, t0, tg, og), ug)
        out = [e1 / SIG_GAIA, n1 / SIG_GAIA]
        if use_decam:
            e2, n2 = en_offsets(predict_from(st, t0, tcb_d, od), ud)
            out += [e2 / sd, n2 / sd]
        return np.concatenate(out)

    fits_ = {}
    for key, use in (("gaia", False), ("gaia_decam", True)):
        sol = least_squares(lambda s: resid(s, use), st0, x_scale=np.r_[np.full(3, 1e-6), np.full(3, 1e-8)], xtol=1e-14, ftol=1e-14)
        J = sol.jac
        cov = np.linalg.pinv(J.T @ J)
        st = sol.x
        e1, n1 = en_offsets(predict_from(st, t0, tg, og), ug)
        e2, n2 = en_offsets(predict_from(st, t0, tcb_d, od), ud)
        rng = np.random.default_rng(7)
        draws = rng.multivariate_normal(st, cov, 2000)
        t27 = Time(T_2027, scale="utc")
        o27 = ctio_bary(Time([T_2027], scale="utc"))
        tc27 = tdb_to_tcb(np.array([t27.tdb.jd]))
        p_nom = predict_from(st, t0, tc27, o27)[0]
        pd_ = np.array([predict_from(s, t0, tc27, o27)[0] for s in draws])
        de, dn = en_offsets(pd_, np.repeat(p_nom[None], len(pd_), 0))
        ra27, dec27 = G.vec_to_radec(p_nom[None])
        fits_[key] = dict(state=[float(x) for x in st], t0_tcb=t0, cov=cov.tolist(),
                          rms_gaia=round(float(np.sqrt(np.mean(e1 ** 2 + n1 ** 2))), 3),
                          decam_offsets=[round(float(math.hypot(a, b)), 3) for a, b in zip(e2, n2)],
                          decam_offsets_en=[[round(float(a), 3), round(float(b), 3)] for a, b in zip(e2, n2)],
                          elements=helio_elements(st, t0),
                          place_2027_05_01=dict(ra=round(float(np.ravel(ra27)[0]), 5), dec=round(float(np.ravel(dec27)[0]), 5),
                                                sigma_e=round(float(np.std(de)), 3), sigma_n=round(float(np.std(dn)), 3)))
        a_draws = [helio_elements(s, t0)["a_au"] for s in draws[:300]]
        fits_[key]["sigma_a_au"] = round(float(np.std(a_draws)), 4)
    tag = "_gdr4" if positions else ""
    (C.ROOT / f"candidate_gaia_decam{tag}.json").write_text(json.dumps(dict(decam=dec, **fits_), indent=1))

    g, gd = fits_["gaia"], fits_["gaia_decam"]
    L = ["# Orbit from Gaia + DECam (2026-12-03)", "",
         ("DECam positions: 2-D Gaussian centroids re-reduced against Gaia DR4 (decam_astrometry_gaia.py; error floor 0.03\"); "
          if positions else "DECam positions: 2-D Gaussian centroids on the Community Pipeline images (WCS tied to Gaia); ")
         + "time = mid-exposure; observer = CTIO. Script: decam_orbit.py.", "",
         "| UTC | band | exp (s) | RA (deg) | Dec (deg) | sigma (\") | off Gaia-only orbit (\") | off Gaia+DECam orbit (\") |",
         "|---|---|---|---|---|---|---|---|"]
    for k, d in enumerate(dec):
        L.append(f"| {d['utc'][:19]} | {d['band']} | {d['exptime']:.0f} | {d['ra']:.6f} | {d['dec']:.6f} | {d['sigma_arcsec']} | "
                 f"{g['decam_offsets'][k]} | {gd['decam_offsets'][k]} |")
    L += ["", "| fit | Gaia rms (\") | a (au) | e | i (deg) | node (deg) | sigma a (au) | 2027-05-01 place, 1-sigma E x N (\") |",
          "|---|---|---|---|---|---|---|---|"]
    for key, f in (("Gaia only", g), ("Gaia + DECam", gd)):
        el, p = f["elements"], f["place_2027_05_01"]
        L.append(f"| {key} | {f['rms_gaia']} | {el['a_au']} | {el['e']} | {el['i_deg']} | {el['node_deg']} | {f['sigma_a_au']} | "
                 f"{p['sigma_e']} x {p['sigma_n']} |")
    (Path(out_dir) / f"orbit_gaia_decam{tag}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
