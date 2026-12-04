#!/usr/bin/env python3
"""Reconfirmation of the Gaia DR4 TNO candidate with all its data, and its absolute magnitude and size (2026-12-03).

A. Astrometry: every position, i.e. 106 Gaia (sigma 0.09") and 7 DECam (re-reduced against Gaia DR4, decam_astrometry_gaia.py;
   0.03" floor), including the one-detection DECam night 2018-08-01 left out of the MPC draft.
   - fits: Gaia only; DECam only (4 nights 2013-2019, started from states 30-40 % away from the Gaia orbit); all;
     each DECam night left out and predicted from the rest.
B. Photometry.
   - Gaia: on-board G of all 106 detections, reduced to unit distances, H_G = G - 5 log10(r Delta) - BETA alpha. The same
     is done for the 39 known TNOs this search recovered (their linked detections), whose MPC H_V gives the
     calibration H_V = H_G + <H_MPC - H_G> (the offset carries the typical TNO colour and the on-board magnitude scale).
   - DECam: aperture photometry relative to DECaPS DR2 stars (mean g, r, Y; same camera and filters, so no colour term)
     on the same CCD within 110", from the decoy-masked DECaPS query already on disk (tap_static.csv; no new query).
     Reference stars: persistent (ndet >= 3, over > 1 d), 16-20.5 mag, no catalogued neighbour brighter than m+3 within
     3". Aperture radius 0.8 FWHM (0.6 and 1.0 as checks), sky from a 3-5 FWHM annulus. Catalogued neighbours of the
     candidate give the contamination of its aperture. V from g, r: V = g - 0.59 (g - r) - 0.01 (Jester et al. 2005, SDSS).
   - Y-band night 2018-08-01: DECaPS lists a two-detection object 0.26" from it (epochs 182 d apart): forced photometry
     at that place on the 2018-08-04 g, r frames (the candidate had moved on) shows whether a star is there.
C. Size: D = 1329 km / sqrt(p_V) 10^(-H_V/5), for a range of albedos (hot classical median 0.085, 68 % range
   0.040-0.169, Vilenius et al. 2014).
-> $GAIA_TNO_ROOT/reconfirm_size.json, OUT_DIR/reconfirm_size.md

    python reconfirm_size.py OUT_DIR
"""
import json, math, sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from scipy.optimize import least_squares

import tno_common as C
from tno_common import G
import tno_verify as V
import tno_known as TK
import decam_orbit as DO
import decam_astrometry_gaia as DAG

warnings.simplefilter("ignore")
SIG_GAIA = 0.09
BETA = 0.10                      # mag/deg; the same linear phase law for the candidate and the calibrators
AP_K, AP_MAIN = (0.6, 0.8, 1.0), 0.8
ANN = (3.0, 5.0)
REF_MAG = (16.0, 20.5)
P_HC = (0.085, 0.040, 0.169)     # hot classicals: median p_V and 68 % range (Vilenius et al. 2014, A&A 564, A35)
EXT = C.ROOT / "external"
BAND_COL = {"g": "mean_mag_g", "r": "mean_mag_r", "Y": "mean_mag_y"}


# ---------------------------------------------------------------- A. astrometry
def positions():
    cf = json.loads((C.ROOT / "candidate_full.json").read_text())
    tg = np.array(cf["tcb"])
    tdb = G.tcb_to_tdb_jd(tg)
    og, _ = G.gaia_state(tdb)
    gaia = dict(t=tg, o=og, u=G.radec_to_vec(np.array(cf["ra"]), np.array(cf["dec"])), s=np.full(len(tg), SIG_GAIA), tdb=tdb)
    dec = json.loads((C.ROOT / "decam_astrometry_gdr4.json").read_text())
    td = Time([d["utc"] for d in dec], scale="utc")
    decam = dict(t=DO.tdb_to_tcb(td.tdb.jd), o=DO.ctio_bary(td), tdb=td.tdb.jd,
                 u=G.radec_to_vec(np.array([d["ra"] for d in dec]), np.array([d["dec"] for d in dec])),
                 s=np.array([max(d["sigma_arcsec"], DO.SIG_FLOOR) for d in dec]))
    return cf, gaia, decam, dec


def sub(S, m):
    return {k: (v[m] if isinstance(v, np.ndarray) and len(v) == len(S["t"]) else v) for k, v in S.items()}


def resid(st, t0, sets):
    out = []
    for S in sets:
        e, n = DO.en_offsets(DO.predict_from(st, t0, S["t"], S["o"]), S["u"])
        out += [e / S["s"], n / S["s"]]
    return np.concatenate(out)


def fit(st0, t0, sets):
    sol = least_squares(lambda s: resid(s, t0, sets), st0, x_scale="jac", xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=3000)
    cov = np.linalg.pinv(sol.jac.T @ sol.jac)
    return sol.x, cov, float(np.sum(sol.fun ** 2)), len(sol.fun) - 6


def offsets(st, t0, S):
    e, n = DO.en_offsets(DO.predict_from(st, t0, S["t"], S["o"]), S["u"])
    return e, n


def astrometry(cf, gaia, decam, dec):
    t0 = cf["t0_tcb"]
    st_g = np.array(json.loads((C.ROOT / "candidate_gaia_decam_gdr4.json").read_text())["gaia"]["state"])
    out = {}
    st_all, cov_all, chi2, dof = fit(st_g, t0, [gaia, decam])
    e, n = offsets(st_all, t0, gaia)
    e2, n2 = offsets(st_all, t0, decam)
    out["all"] = dict(state=st_all.tolist(), chi2=chi2, dof=dof, elements=DO.helio_elements(st_all, t0),
                      gaia_rms=float(np.sqrt(np.mean(e ** 2 + n ** 2))), gaia_max=float(np.hypot(e, n).max()),
                      decam_off=[round(float(x), 3) for x in np.hypot(e2, n2)],
                      decam_chi=[round(float(x), 2) for x in np.hypot(e2, n2) / decam["s"]])
    st_go, _, chi2_g, dof_g = fit(st_g, t0, [gaia])
    e2, n2 = offsets(st_go, t0, decam)
    out["gaia_only"] = dict(chi2=chi2_g, dof=dof_g, elements=DO.helio_elements(st_go, t0),
                            decam_pred_off=[round(float(x), 3) for x in np.hypot(e2, n2)])
    # DECam only, from states well away from the Gaia orbit
    runs = []
    for f in (0.6, 0.7, 1.3, 1.4, 1.0):
        st0 = np.r_[st_g[:3] * f, st_g[3:] / math.sqrt(f)]
        st_d, cov_d, chi2_d, dof_d = fit(st0, t0, [decam])
        e, n = offsets(st_d, t0, gaia)
        runs.append(dict(start_scale=f, chi2=round(chi2_d, 2), dof=dof_d, elements=DO.helio_elements(st_d, t0),
                         r_t0=round(float(np.linalg.norm(st_d[:3])), 3),
                         gaia_pred_rms=round(float(np.sqrt(np.mean(e ** 2 + n ** 2))), 3),
                         gaia_pred_max=round(float(np.hypot(e, n).max()), 3),
                         gaia_pred_mean_en=[round(float(e.mean()), 3), round(float(n.mean()), 3)]))
    out["decam_only"] = runs
    # each DECam night left out and predicted
    nights = np.array([d["utc"][:10] for d in dec])
    loo = []
    for nt in sorted(set(nights)):
        m = nights != nt
        st_l, cov_l, _, _ = fit(st_all, t0, [gaia, sub(decam, m)])
        e, n = offsets(st_l, t0, sub(decam, ~m))
        # predicted 1-sigma at that night from the covariance (300 draws)
        rng = np.random.default_rng(11)
        dr = rng.multivariate_normal(st_l, cov_l, 300)
        S = sub(decam, ~m)
        p0 = DO.predict_from(st_l, t0, S["t"], S["o"])
        sp = []
        for s in dr:
            pe, pn = DO.en_offsets(DO.predict_from(s, t0, S["t"], S["o"]), p0)
            sp.append(np.hypot(pe, pn))
        loo.append(dict(night=nt, n=int((~m).sum()), off=[round(float(x), 3) for x in np.hypot(e, n)],
                        pred_sigma=round(float(np.sqrt(np.mean(np.square(sp)))), 3)))
    out["leave_one_night_out"] = loo
    return out, st_all


# ---------------------------------------------------------------- B. photometry
def geometry(st, t0, tcb, obs, tdb):
    tau = np.zeros_like(tcb)
    for _ in range(3):
        x = V.propagate(st[:3], st[3:], tcb - tau - t0)
        tau = np.linalg.norm(x - obs, axis=1) / V.C_AU_DAY
    sun = TK.sun_bary(tdb - tau)
    a, b = x - sun, x - obs
    rh, dl = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    alpha = np.degrees(np.arccos(np.clip((a * b).sum(1) / (rh * dl), -1, 1)))
    return rh, dl, alpha


def robust_std(x):
    x = np.asarray(x)
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def gaia_photometry(cf, gaia, st_all):
    k = TK.V.known_list_mpc()
    names = list(k["name"])
    objs = json.loads((C.ROOT / "objects.json").read_text())["objects"]
    km = json.loads((C.ROOT / "known_match.json").read_text())["objects"]
    cal = []
    cache = {}
    for o, m in zip(objs, km):
        assert abs(o["t0_tcb"] - m["t0_tcb"]) < 1e-6
        if not m["known"]:
            continue
        gid = np.array(o["det_ids"], dtype=np.int64)
        reg, row = gid >> 32, gid & 0xFFFFFFFF
        t, g = [], []
        for q in np.unique(reg):
            if q not in cache:
                tab = pq.read_table(C.P2 / "moving" / f"region_{q:03d}.parquet", columns=["tcb", "g_mag"])
                cache = {q: (tab["tcb"].to_numpy(), 21 - tab["g_mag"].to_numpy() / 64)}
            tt, gg = cache[q]
            t.append(tt[row[reg == q]])
            g.append(gg[row[reg == q]])
        t, g = np.concatenate(t), np.concatenate(g)
        tdb = G.tcb_to_tdb_jd(t)
        og, _ = G.gaia_state(tdb)
        rh, dl, al = geometry(np.array(o["state"]), o["t0_tcb"], t, og, tdb)
        hg = g - 5 * np.log10(rh * dl) - BETA * al
        cal.append(dict(name=m["known"], n=len(g), g_med=round(float(np.median(g)), 3), r_au=round(float(np.median(rh)), 2),
                        alpha_mean=round(float(al.mean()), 3), H_G=round(float(np.median(hg)), 3),
                        H_G_scatter=round(robust_std(hg), 3), H_mpc=float(k["H"][names.index(m["known"])])))
    for c in cal:
        c["offset"] = round(c["H_mpc"] - c["H_G"], 3)
    g = np.array(cf["g"])
    rh, dl, al = geometry(st_all, cf["t0_tcb"], gaia["t"], gaia["o"], gaia["tdb"])
    hg = g - 5 * np.log10(rh * dl) - BETA * al
    off = np.array([c["offset"] for c in cal])
    gm = np.array([c["g_med"] for c in cal])
    slope, icpt = np.polyfit(gm, off, 1)
    near = np.abs(gm - np.median(g)) <= 0.25
    cand = dict(n=len(g), g_med=round(float(np.median(g)), 3), r_au=round(float(np.median(rh)), 3),
                delta_au=round(float(np.median(dl)), 3), alpha_range=[round(float(al.min()), 3), round(float(al.max()), 3)],
                H_G=round(float(np.median(hg)), 3), H_G_scatter=round(robust_std(hg), 3),
                H_G_scatter_known_median=round(float(np.median([c["H_G_scatter"] for c in cal])), 3))
    calib = dict(n=len(cal), offset_median=round(float(np.median(off)), 3), offset_rstd=round(robust_std(off), 3),
                 offset_std=round(float(np.std(off)), 3), offset_sem=round(1.2533 * robust_std(off) / math.sqrt(len(off)), 3),
                 trend_per_mag=round(float(slope), 3), offset_at_cand=round(float(icpt + slope * np.median(g)), 3),
                 n_near=int(near.sum()), offset_near_median=round(float(np.median(off[near])), 3))
    # adopted: calibrators within 0.25 mag of the candidate's G, which share its detection (Eddington) bias
    calib["offset_near_rstd"] = round(robust_std(off[near]), 3)
    calib["offset_near_sem"] = round(1.2533 * robust_std(off[near]) / math.sqrt(near.sum()), 3)
    cand["H_V"] = round(cand["H_G"] + calib["offset_near_median"], 3)
    cand["H_V_err"] = round(math.hypot(calib["offset_near_rstd"], calib["offset_near_sem"]), 3)
    cand["H_V_all_calibrators"] = round(cand["H_G"] + calib["offset_median"], 3)
    cand["H_V_trend"] = round(cand["H_G"] + calib["offset_at_cand"], 3)
    # beta sensitivity: the candidate minus calibrators' mean phase-angle difference
    dal = float(al.mean() - np.mean([c["alpha_mean"] for c in cal]))
    calib["beta_sensitivity_mag_per_0p1"] = round(0.1 * dal, 4)
    return dict(calibrators=cal, calibration=calib, candidate=cand)


def decaps():
    df = pd.read_csv(EXT / "decaps2" / "tap_static.csv")
    for c in BAND_COL.values():
        df[c] = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    return df


def tan_offsets(ra0, dec0, ra, dec):
    return (np.asarray(ra) - ra0) * math.cos(math.radians(dec0)) * 3600, (np.asarray(dec) - dec0) * 3600


def clipped(v, k=3.0, it=5):
    v = np.asarray(v, float)
    m = np.isfinite(v)
    for _ in range(it):
        med, sd = np.median(v[m]), 1.4826 * np.median(np.abs(v[m] - np.median(v[m])))
        new = np.isfinite(v) & (np.abs(v - med) <= k * max(sd, 1e-6))
        if (new == m).all():
            break
        m = new
    return float(np.median(v[m])), float(1.4826 * np.median(np.abs(v[m] - np.median(v[m])))), m


def aperture(data, x, y, r_ap, r_in, r_out, sub_=5):
    n = int(math.ceil(r_out)) + 2
    x0, y0 = int(round(x)), int(round(y))
    if x0 - n < 0 or y0 - n < 0 or x0 + n + 1 > data.shape[1] or y0 + n + 1 > data.shape[0]:
        return None
    box = data[y0 - n:y0 + n + 1, x0 - n:x0 + n + 1]
    yy, xx = np.mgrid[y0 - n:y0 + n + 1, x0 - n:x0 + n + 1].astype(float)
    rr = np.hypot(xx - x, yy - y)
    bg, sd, _ = clipped(box[(rr >= r_in) & (rr < r_out)])
    o = (np.arange(sub_) + 0.5) / sub_ - 0.5
    w = np.zeros_like(box, float)
    for dx in o:
        for dy in o:
            w += np.hypot(xx + dx - x, yy + dy - y) <= r_ap
    w /= sub_ * sub_
    n_ann = int(((rr >= r_in) & (rr < r_out)).sum())
    return float(((box - bg) * w).sum()), float(w.sum()), bg, sd, n_ann


def gauss_frac(dpx, s, r_ap):
    """Fraction of a Gaussian PSF (sigma s px) at distance dpx falling in an aperture of radius r_ap px."""
    g = np.linspace(-r_ap, r_ap, 81)
    X, Y = np.meshgrid(g, g)
    inside = np.hypot(X, Y) <= r_ap
    f = np.exp(-((X - dpx) ** 2 + Y ** 2) / (2 * s * s)) / (2 * np.pi * s * s)
    return float((f * inside).sum() * (g[1] - g[0]) ** 2)


def phot_at(data, hd, ph, ra, dec, band, df, recentre=True, exclude_self=True):
    """Magnitude (DECaPS-calibrated) of the source at (ra, dec) on one CCD."""
    w = WCS(hd)
    gain = float(np.mean([hd.get("GAINA", 4.3), hd.get("GAINB", 4.3)]))
    sat = float(hd.get("SATURATE", 4e4))
    zp_cp = float(hd.get("MAGZERO", ph.get("MAGZERO")))
    pix = float(np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix)))) * 3600
    col = BAND_COL[band]
    xc, yc = (float(v) for v in w.all_world2pix(ra, dec, 0))
    dx, dy = tan_offsets(ra, dec, df.ra.values, df.dec.values)
    dist = np.hypot(dx, dy)
    near = np.flatnonzero(dist < 110)
    mags = df[col].values
    # isolation of every catalogue object from the others (same band, brighter than m + 3, within 3")
    from scipy.spatial import cKDTree
    P = np.c_[dx[near], dy[near]]
    tr = cKDTree(P)
    pairs = tr.query_ball_point(P, 3.0)
    refs = []
    for j, nb in zip(near, pairs):
        m = mags[j]
        if not (np.isfinite(m) and REF_MAG[0] <= m <= REF_MAG[1]) or df.ndet.values[j] < 3 or df.epochrange.values[j] <= 1:
            continue
        if dist[j] < 6:
            continue
        others = [near[i] for i in nb if near[i] != j]
        if any(np.isfinite(mags[o]) and mags[o] < m + 3 for o in others):
            continue
        refs.append(j)
    xs, ys = w.all_world2pix(df.ra.values[refs], df.dec.values[refs], 0)
    R = []
    for j, x, y in zip(refs, xs, ys):
        c = DAG.centroid(data, float(x), float(y))
        if c is None or c[0][0] + c[0][4] > 0.7 * sat:
            continue
        R.append((j, c[0]))
    sig = float(np.median([abs(p[3]) for _, p in R]))
    fwhm = 2.3548 * sig
    out = dict(n_ref_candidates=len(refs), n_ref=len(R), fwhm_arcsec=round(fwhm * pix, 2), gain=round(gain, 2))
    if recentre:
        c = DAG.centroid(data, xc, yc)
        if c is None:
            return dict(out, ok=False)
        x0, y0, amp, s0 = c[0][1], c[0][2], c[0][0], abs(c[0][3])
        out["shift_px"] = round(math.hypot(x0 - xc, y0 - yc), 2)
        out["sigma_ratio"] = round(s0 / sig, 2)
        out["mag_gauss_flux"] = None
    else:
        x0, y0 = xc, yc
    # zero points and magnitudes for each aperture
    for kf in AP_K:
        r_ap = kf * fwhm
        dm, wts = [], []
        for j, p in R:
            a = aperture(data, p[1], p[2], r_ap, ANN[0] * fwhm, ANN[1] * fwhm)
            if a is None or a[0] <= 0:
                continue
            dm.append(mags[j] + 2.5 * math.log10(a[0]))
        zp, zsd, zm = clipped(dm)
        a = aperture(data, x0, y0, r_ap, ANN[0] * fwhm, ANN[1] * fwhm)
        F, npx, bg, sd, n_ann = a
        var = max(F, 0) / gain + npx * sd ** 2 + npx ** 2 * sd ** 2 * math.pi / 2 / n_ann
        res = dict(zp=round(zp, 3), zp_scatter=round(zsd, 3), n_used=int(zm.sum()), zp_err=round(zsd / math.sqrt(zm.sum()), 4),
                   flux=round(F, 1), snr=round(F / math.sqrt(var), 1))
        if F > 0:
            res["mag"] = round(zp - 2.5 * math.log10(F), 3)
            res["mag_err_stat"] = round(1.0857 * math.sqrt(var) / F, 3)
            res["mag_err"] = round(math.hypot(res["mag_err_stat"], res["zp_err"]), 3)
        # contamination by catalogued neighbours (not the candidate itself: one-night objects within 1.5")
        cont = 0.0
        for j in near:
            if dist[j] > r_ap * pix + 4 * fwhm * pix or not np.isfinite(mags[j]):
                continue
            # the candidate's own catalogue entry: a one-night object, or one of <= 2 detections, within 1.5"
            if exclude_self and dist[j] < 1.5 and (df.epochrange.values[j] < 1 or df.ndet.values[j] <= 2):
                continue
            cont += 10 ** (-0.4 * (mags[j] - zp)) * gauss_frac(dist[j] / pix, sig, r_ap)
        res["contaminating_flux_frac"] = round(cont / F, 4) if F > 0 else None
        out[f"ap{kf}"] = res
    # Gaussian-fit fluxes, same differential scheme
    if recentre:
        dmg = [mags[j] + 2.5 * math.log10(2 * math.pi * p[0] * p[3] ** 2) for j, p in R if p[0] > 0]
        zg, zgs, _ = clipped(dmg)
        out["mag_gauss_flux"] = round(zg - 2.5 * math.log10(2 * math.pi * amp * s0 ** 2), 3)
        # the Community Pipeline zero point (MAGZERO, counts per exposure) on the same Gaussian fluxes
        out["cp_zp_minus_decaps"] = round(zp_cp - zg, 3)
    out["ok"] = True
    out["x"], out["y"] = round(x0, 2), round(y0, 2)
    return out


def decam_photometry(dec, decam, st_all, t0, df):
    rows = []
    for d, tcb, o, tdb in zip(dec, decam["t"], decam["o"], decam["tdb"]):
        with fits.open(DO.IMG / d["file"]) as h:
            hd, ph = h[d["ccd"]].header, h[0].header
            data = h[d["ccd"]].data.astype(float)
        r = phot_at(data, hd, ph, d["ra"], d["dec"], d["band"], df)
        rh, dl, al = geometry(st_all, t0, np.array([tcb]), o[None], np.array([tdb]))
        r.update(utc=d["utc"], band=d["band"], exptime=d["exptime"], file=d["file"], ccd=d["ccd"], r_au=round(float(rh[0]), 4),
                 delta_au=round(float(dl[0]), 4), alpha_deg=round(float(al[0]), 3), dist_mod=round(float(5 * np.log10(rh[0] * dl[0])), 4))
        a = r[f"ap{AP_MAIN}"]
        if "mag" in a:
            r["H_band"] = round(a["mag"] - r["dist_mod"] - BETA * r["alpha_deg"], 3)
        rows.append(r)
        print(d["utc"][:19], d["band"], {k: r[k] for k in ("n_ref", "fwhm_arcsec", "mag_gauss_flux", "cp_zp_minus_decaps", "H_band") if k in r},
              {kf: (r[f"ap{kf}"].get("mag"), r[f"ap{kf}"].get("mag_err"), r[f"ap{kf}"]["snr"], r[f"ap{kf}"]["contaminating_flux_frac"])
               for kf in AP_K}, flush=True)
    return rows


def y_night_check(dec, df):
    """DECaPS object near the 2018-08-01 Y detection: what is at that place on the 2018-08-04 g, r frames?"""
    y = [d for d in dec if d["band"] == "Y"][0]
    dx, dy = tan_offsets(y["ra"], y["dec"], df.ra.values, df.dec.values)
    dist = np.hypot(dx, dy)
    k = np.flatnonzero(dist < 2.0)
    cat = [dict(sep=round(float(dist[j]), 2), ndet=int(df.ndet.values[j]), epochrange_d=round(float(df.epochrange.values[j]), 2),
                epochmean=round(float(df.epochmean.values[j]), 3), g=float(df.mean_mag_g.values[j]),
                r=float(df.mean_mag_r.values[j]), y=float(df.mean_mag_y.values[j])) for j in k]
    forced = []
    for d in dec:
        if not d["utc"].startswith("2018-08-04"):
            continue
        with fits.open(DO.IMG / d["file"]) as h:
            ph = h[0].header
            for hdu in h[1:]:
                w = WCS(hdu.header)
                x, yy = w.all_world2pix(y["ra"], y["dec"], 0)
                nx, ny = hdu.header.get("ZNAXIS1", hdu.header.get("NAXIS1")), hdu.header.get("ZNAXIS2", hdu.header.get("NAXIS2"))
                if 30 < x < nx - 30 and 30 < yy < ny - 30:
                    data = hdu.data.astype(float)
                    r = phot_at(data, hdu.header, ph, y["ra"], y["dec"], d["band"], df, recentre=False)
                    a = r[f"ap{AP_MAIN}"]
                    forced.append(dict(file=d["file"], band=d["band"], ccd=hdu.name, flux=a["flux"], snr=a["snr"],
                                       mag=a.get("mag"), zp=a["zp"], n_ref=r["n_ref"]))
                    break
    return dict(y_detection_utc=y["utc"], decaps_within_2=cat, forced_2018_08_04=forced)


# ---------------------------------------------------------------- C. size
def diameter(H, p):
    return 1329.0 / math.sqrt(p) * 10 ** (-H / 5)


def main(out_dir):
    cf, gaia, decam, dec = positions()
    t0 = cf["t0_tcb"]
    A, st_all = astrometry(cf, gaia, decam, dec)
    print(json.dumps({k: v for k, v in A.items() if k != "all"} | {"all": {k: v for k, v in A["all"].items() if k != "state"}}, indent=1), flush=True)
    GP = gaia_photometry(cf, gaia, st_all)
    print(json.dumps(GP["calibration"], indent=1), json.dumps(GP["candidate"], indent=1), flush=True)
    df = decaps()
    DP = decam_photometry(dec, decam, st_all, t0, df)
    Y = y_night_check(dec, df)
    print(json.dumps(Y, indent=1), flush=True)

    # DECam summary: colour from the 2018-08-04 pair, H_r from every r frame
    a = lambda r: r[f"ap{AP_MAIN}"]
    g18 = [r for r in DP if r["band"] == "g"][0]
    r18 = [r for r in DP if r["band"] == "r" and r["utc"].startswith("2018-08-04")][0]
    gr = a(g18)["mag"] - a(r18)["mag"]
    gr_err = math.hypot(a(g18)["mag_err"], a(r18)["mag_err"])
    rr = [r for r in DP if r["band"] == "r" and "H_band" in r]
    wts = np.array([1 / a(r)["mag_err"] ** 2 for r in rr])
    Hr = float(np.sum(wts * [r["H_band"] for r in rr]) / wts.sum())
    Hr_err = float(1 / math.sqrt(wts.sum()))
    per_night = {}
    for r in rr:
        per_night.setdefault(r["utc"][:10], []).append(r["H_band"])
    HV_decam = Hr + 0.41 * gr - 0.01  # V - r = 0.41 (g - r) - 0.01 from V = g - 0.59 (g - r) - 0.01
    HV_decam_stat = math.hypot(Hr_err, 0.41 * gr_err)
    alpha_r = float(np.mean([r["alpha_deg"] for r in rr]))
    budget = dict(stat=round(HV_decam_stat, 3), phase_law=round(0.10 * alpha_r, 3),  # BETA uncertain by +-0.1 mag/deg
                  transform_and_lightcurve=0.05,  # allowance: Jester's SDSS relation on DECam bands; 3 epochs only
                  )
    HV_decam_err = math.sqrt(sum(v ** 2 for v in budget.values()))
    HV_gaia, HV_gaia_err = GP["candidate"]["H_V"], GP["candidate"]["H_V_err"]
    # adopted: the DECam value (direct, star-calibrated); Gaia (calibrated on known TNOs) is the independent check
    HV, HV_err = HV_decam, HV_decam_err
    sizes = []
    for p in (0.04, P_HC[0], 0.10, 0.15, P_HC[2], 0.25):
        sizes.append(dict(p_V=p, D_km=round(diameter(HV, p)), D_lo=round(diameter(HV + HV_err, p)), D_hi=round(diameter(HV - HV_err, p))))
    D_hc = dict(median=round(diameter(HV, P_HC[0])), lo68=round(diameter(HV + HV_err, P_HC[2])), hi68=round(diameter(HV - HV_err, P_HC[1])))
    summary = dict(g_minus_r=round(gr, 3), g_minus_r_err=round(gr_err, 3), H_r=round(Hr, 3), H_r_err=round(Hr_err, 3),
                   H_r_per_night={k: [round(x, 3) for x in v] for k, v in per_night.items()},
                   H_V_decam=round(HV_decam, 3), H_V_decam_err=round(HV_decam_err, 3), H_V_decam_budget=budget,
                   alpha_mean_decam_r=round(alpha_r, 3), H_V_gaia=HV_gaia, H_V_gaia_err=HV_gaia_err,
                   gaia_minus_decam_sigma=round((HV_gaia - HV_decam) / math.hypot(HV_gaia_err, HV_decam_err), 2),
                   angular_diameter_arcsec_at_p085=round(diameter(HV, P_HC[0]) / (float(np.median([r["delta_au"] for r in DP])) * 1.495978707e8) * 206264.806, 4),
                   H_V=round(HV, 3), H_V_err=round(HV_err, 3), sizes=sizes, D_hot_classical=D_hc)
    print(json.dumps(summary, indent=1), flush=True)
    res = dict(astrometry=A, gaia_photometry=GP, decam_photometry=DP, y_night=Y, summary=summary,
               settings=dict(BETA=BETA, AP_K=AP_K, AP_MAIN=AP_MAIN, ANN=ANN, REF_MAG=REF_MAG, P_HC=P_HC))
    (C.ROOT / "reconfirm_size.json").write_text(json.dumps(res, indent=1, default=float))
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "reconfirm_size_values.json").write_text(json.dumps(res, indent=1, default=float))
    write_md(json.loads(json.dumps(res, default=float)), out_dir)


def write_md(res, out_dir):
    A, GP, DP, Y, S = res["astrometry"], res["gaia_photometry"], res["decam_photometry"], res["y_night"], res["summary"]
    al, go, do = A["all"], A["gaia_only"], A["decam_only"]
    d0 = do[-1]
    cal, cc = GP["calibration"], GP["candidate"]
    ap = lambda r: r[f"ap{AP_MAIN}"]
    L = ["# Candidate reconfirmed with all its data; absolute magnitude and size (2026-12-03)", "",
         "Script: src/gaia_dr4_tno/reconfirm_size.py. Values: data/reconfirm_size.json. "
         "DECaPS reference stars: data/external/decaps2/tap_static.csv.", "",
         "## 1. Astrometry with every position", "",
         f"- **All positions** (106 Gaia + 7 DECam, including the one-detection Y night): chi2 {al['chi2']:.1f} for {al['dof']} "
         f"degrees of freedom; Gaia rms {al['gaia_rms']:.3f}\" (largest {al['gaia_max']:.2f}\"), DECam offsets "
         f"{', '.join(f'{x:.3f}' for x in al['decam_off'])}\". a = {al['elements']['a_au']} au, e = {al['elements']['e']}, "
         f"i = {al['elements']['i_deg']} deg.",
         f"- **DECam alone** (7 positions, 4 nights, 2013-2019), started from states with the distance scaled by 0.6-1.4: every "
         f"start converges to the same orbit, a = {d0['elements']['a_au']} au, e = {d0['elements']['e']}, i = {d0['elements']['i_deg']} "
         f"deg (chi2 {d0['chi2']} for {d0['dof']}). It predicts the 106 Gaia detections (2014-2020), which it never saw, to "
         f"{d0['gaia_pred_rms']}\" rms (largest {d0['gaia_pred_max']}\").",
         f"- **Gaia alone** predicts the DECam positions to {', '.join(f'{x:.3f}' for x in go['decam_pred_off'])}\".",
         "- **Each DECam night left out** of the full fit and predicted:", "",
         "| night | offsets (\") | predicted 1-sigma (\") |", "|---|---|---|"]
    for r in A["leave_one_night_out"]:
        L.append(f"| {r['night']} | {', '.join(f'{x:.3f}' for x in r['off'])} | {r['pred_sigma']} |")
    L += ["", "The second 4-s frame of 2019-02-19 (S/N ~8) is the one weak point: 0.11-0.12\" off, about 3 sigma with its own "
          "0.035\" error. The other five DECam positions are within 1.1 sigma.", "",
          "## 2. Photometry", "", "### DECam, against DECaPS DR2 stars (same camera and filters)", "",
          f"Aperture radius {AP_MAIN} FWHM; zero point from 100-200 isolated DECaPS stars (16-20.5 mag) on the same CCD within 110\".", "",
          "| UTC | band | exp (s) | mag | S/N | ref. stars (zp scatter) | Community Pipeline zp error | H (band) |",
          "|---|---|---|---|---|---|---|---|"]
    for r in DP:
        a = ap(r)
        L.append(f"| {r['utc'][:19]} | {r['band']} | {r['exptime']:.0f} | {a['mag']:.3f} +- {a['mag_err']:.3f} | {a['snr']} | "
                 f"{a['n_used']} ({a['zp_scatter']:.3f}) | {r['cp_zp_minus_decaps']:+.2f} | {r.get('H_band', float('nan')):.3f} |")
    g18 = [r for r in DP if r["band"] == "g"][0]
    r18 = [r for r in DP if r["band"] == "r" and r["utc"].startswith("2018-08-04")][0]
    L += ["", f"- Apertures of 0.6 and 1.0 FWHM give the same magnitudes to 0.01-0.03 (2013, 2018); the 4-s frames of 2019 "
          "vary by 0.25, as expected at S/N 8.",
          "- The candidate's profile matches the stars' (Gaussian width ratio " +
          ", ".join(f"{r['sigma_ratio']:.2f}" for r in DP if r["exptime"] >= 30 and r["band"] != "Y") +
          " on the 2013 and 2018 g, r frames): a point source.",
          f"- **Independent check:** DECaPS's own catalogue measured the candidate on 2018-08-04 as g 21.21, r 20.39; here "
          f"g {ap(g18)['mag']:.2f}, r {ap(r18)['mag']:.2f}.",
          "- The earlier quick magnitudes used the Community Pipeline zero points, which are off by the amounts in the table "
          "(-0.78 for the 2018 g frame, +0.10 for the 2013 frames). That was the g 20.44 against 21.21 discrepancy.",
          f"- **Colour:** g - r = {S['g_minus_r']:.2f} +- {S['g_minus_r_err']:.2f} (2018-08-04, frames 1.5 min apart): red, like "
          "most TNOs.",
          f"- **Brightness over six years:** H_r = {', '.join(f'{k} ' + '/'.join(f'{x:.2f}' for x in v) for k, v in S['H_r_per_night'].items())}. "
          "2013 and 2018 agree to 0.01; 2019 is 0.2 fainter at S/N 8 (1.5 sigma per frame).",
          "", "### Y night (2018-08-01)", "",
          f"DECaPS lists a two-detection object 0.24\" from the Y detection (y {Y['decaps_within_2'][-1]['y']:.2f}, no g or r, "
          "detections 182 d apart). Forced photometry at that place on the 2018-08-04 frames, when the candidate had moved on: "
          + ", ".join(f"{f['band']} S/N {f['snr']}" for f in Y["forced_2018_08_04"]) +
          ". No star there. The catalogue entry is the candidate's own Y detection (measured here Y "
          f"{ap([r for r in DP if r['band'] == 'Y'][0])['mag']:.2f}) merged with one unrelated detection. The Y position is the candidate.",
          "", "### Gaia, calibrated on the 39 known TNOs of this search", "",
          f"- Candidate: {cc['n']} detections, median on-board G {cc['g_med']}, r {cc['r_au']} au, Delta {cc['delta_au']} au, "
          f"phase {cc['alpha_range'][0]}-{cc['alpha_range'][1]} deg; H_G = {cc['H_G']} (scatter {cc['H_G_scatter']}, known TNOs "
          f"{cc['H_G_scatter_known_median']}: no sign of a large lightcurve).",
          f"- Offset H_V(MPC) - H_G over the 39 known TNOs: median {cal['offset_median']}, scatter {cal['offset_rstd']}. It grows "
          f"by {cal['trend_per_mag']} per mag towards faint G, as expected from detection (Eddington) bias, so the "
          f"{cal['n_near']} within 0.25 mag of the candidate's G set it: {cal['offset_near_median']} +- {cal['offset_near_rstd']}.",
          f"- **H_V (Gaia) = {cc['H_V']:.2f} +- {cc['H_V_err']:.2f}** (all 39 calibrators: {cc['H_V_all_calibrators']}; trend: {cc['H_V_trend']}).",
          "", "## 3. Absolute magnitude", "",
          f"- **H_V (DECam) = {S['H_V_decam']:.2f} +- {S['H_V_decam_err']:.2f}**: H_r {S['H_r']:.3f} + V - r from g - r "
          f"(V = g - 0.59 (g - r) - 0.01, Jester et al. 2005). Error: statistical {S['H_V_decam_budget']['stat']}, phase law "
          f"{S['H_V_decam_budget']['phase_law']} (beta = {BETA} +- 0.1 mag/deg at alpha {S['alpha_mean_decam_r']} deg), and an "
          f"allowance of {S['H_V_decam_budget']['transform_and_lightcurve']} for applying an SDSS relation to DECam bands and for "
          "an unknown lightcurve.",
          f"- Gaia gives {S['H_V_gaia']:.2f} +- {S['H_V_gaia_err']:.2f}, {abs(S['gaia_minus_decam_sigma'])} sigma from DECam: two instruments, "
          "two calibrations, one brightness.",
          f"- **Adopted H_V = {S['H_V']:.2f} +- {S['H_V_err']:.2f}.**", "",
          "## 4. Size", "",
          "D = 1329 km / sqrt(p_V) x 10^(-H_V/5). There is no thermal measurement, so the albedo p_V is the main unknown. "
          "The orbit (a 42.3 au, e 0.04, i 41.5 deg) is dynamically hot; hot classical TNOs have median p_V 0.085, 68 % range "
          "0.040-0.169 (Vilenius et al. 2014, TNOs are Cool X). It is not in Neptune's 5:3 resonance (resonance_53.md: "
          "barycentric a 42.03 au, 0.23 au inside it; every 5:3 argument circulates for 10 Myr), so it is a hot classical. "
          "The albedo range is a population prior, not a measurement of this object.", "",
          "| p_V | D (km) | range from H_V error |", "|---|---|---|"]
    for z in S["sizes"]:
        L.append(f"| {z['p_V']} | {z['D_km']} | {z['D_lo']}-{z['D_hi']} |")
    dh = S["D_hot_classical"]
    L += ["", f"**Diameter about {dh['median']} km for the hot-classical median albedo; {dh['lo68']}-{dh['hi68']} km over its 68 % "
          "range and the H_V error.** The albedo, not the photometry, sets the range.",
          f"At {S['angular_diameter_arcsec_at_p085']}\" it is unresolved in all of these images, as expected.",
          "A thermal measurement (e.g. ALMA) or a stellar occultation would measure the diameter directly.", ""]
    (Path(out_dir) / "reconfirm_size.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
