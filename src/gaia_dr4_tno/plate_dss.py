#!/usr/bin/env python3
"""An independent plate check with the STScI Digitized Sky Survey (DSS) scans.

The SuperCOSMOS search (plate_fetch.py, plate_check.py, plate_measure.py) used SuperCOSMOS scans. The DSS holds
separate scans, made at STScI, of the POSS-I, POSS-II, Quick-V, SERC, AAO and ESO Schmidt plates. This script asks
which DSS plates contain the candidate's predicted place (from the 2013-2020 orbit only, plate_epochs.py), then
measures the candidate on each of them.

1. discover: header-only (1') DSS cutouts along the predicted track, every STEP_D days in 1949-2005 and for every
   DSS survey, give the plate the DSS server picks at each place (PLATEID, plate centre, date, hour angle). For each
   distinct plate, the plate's mid-exposure UT comes from its hour angle and centre (see ut_mid). The track is then
   predicted at that time, and the plate is kept if the DSS server picks the same plate at the predicted place.
   Writes $GAIA_TNO_ROOT/plates/dss/plates_dss.json.
2. fetch: 6' cutouts of each kept plate centred on the predicted place (FITS, not committed: the DSS images are
   licensed CC BY-NC-SA 4.0) -> plates/dss/<survey>_<plateid>.fits.
3. measure: see measure() -> plates/dss/detections_dss.json.

    python plate_dss.py discover
    python plate_dss.py retime
    python plate_dss.py fetch
    python plate_dss.py measure
"""
import io, json, math, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plate_epochs as PE  # noqa: E402

ROOT = Path(os.environ.get("GAIA_TNO_ROOT", Path(__file__).resolve().parents[2] / "data"))
D = ROOT / "plates" / "dss"
URL = "https://archive.stsci.edu/cgi-bin/dss_search"
SURVEYS = ["poss1_red", "poss1_blue", "poss2ukstu_red", "poss2ukstu_blue", "poss2ukstu_ir", "quickv",
           "phase2_gsc1", "phase2_gsc2"]
STEP_D = 120.0
JD0, JD1 = 2433282.5, 2453371.5   # 1950-01-01 .. 2005-01-01


def get(survey, ra, dec, size_arcmin, tries=4):
    for k in range(tries):
        try:
            r = requests.get(URL, timeout=120, params=dict(v=survey, r=f"{ra:.6f}", d=f"{dec:.6f}", e="J2000",
                                                           h=size_arcmin, w=size_arcmin, f="fits"))
            r.raise_for_status()
            return r.content if r.content[:6] == b"SIMPLE" else None
        except requests.RequestException:
            time.sleep(5 * (k + 1))
    return None


def header(content):
    from astropy.io import fits
    h = fits.open(io.BytesIO(content))[0].header
    keys = ["SURVEY", "PLATEID", "PLTLABEL", "REGION", "DATE-OBS", "EXPOSURE", "OBSHA", "PLATERA", "PLATEDEC",
            "EMULSION", "FILTER", "TELESCOP", "SITELAT", "SITELONG", "BANDPASS"]
    return {k: (h[k].strip() if isinstance(h.get(k), str) else h.get(k)) for k in keys}


def ut_mid(hd):
    """Mid-exposure UT (JD) from the DSS header, and the rule used.

    Checked against the logged start LST of the SuperCOSMOS plate table for every plate seen along the track
    (README: results/plates_dss.md):
    - POSS-I: DATE-OBS's clock field is the start time in decimal hours ("09:68" = 9.68 h); it reproduces the
      logged start LST to 2-4 min on all 11 matched plates. Mid = start + exposure / 2.
    - UK Schmidt (SERC-J/EJ/ER/I, AAO-SES): the clock field is the mid-exposure time in hours and minutes; it equals
      the time of day of SuperCOSMOS's mid-exposure MJD on all matched plates.
    Other surveys are not needed here and return None."""
    from astropy.time import Time
    dobs = hd.get("DATE-OBS", hd.get("date_obs"))
    date, clock = dobs[:10], dobs[11:16]
    hh, mm = (int(x) for x in clock.split(":"))
    surv = hd.get("SURVEY", hd.get("survey", ""))
    exp = float(hd.get("EXPOSURE", hd.get("exposure_min", 0)))
    jd0 = Time(date, scale="utc").jd
    if surv.startswith("POSSI-"):
        return jd0 + (hh + mm / 100) / 24 + exp / 2 / 1440, "POSS-I: decimal-hour start + exposure/2"
    if surv.startswith(("SERC", "AAO")):
        return jd0 + (hh + mm / 60) / 24, "UK Schmidt: hh:mm mid-exposure"
    return None, "unknown convention"


def ssa_mid(label, survey):
    """SuperCOSMOS plate-table date and mid-exposure MJD of the same plate (matched by plate number), or None."""
    import csv, re
    ids = {"POSSI-E": ("5", "9"), "SERC-J": ("1",), "SERC-EJ": ("1",), "SERC-ER": ("2",), "AAO-SES": ("2",),
           "SERC-I": ("3",)}.get(survey)
    if ids is None:
        return None
    num = re.sub(r"^\D+", "", label).lstrip("0")
    for r in csv.DictReader(open(ROOT / "plates" / "ssa" / "plates.csv")):
        r = {k: v.strip() for k, v in r.items()}
        if r["surveyID"] in ids and r["plateNum"].lstrip("0") == num:
            return r["utDateObs"][:10], float(r["mjd"])
    return None


def discover():
    D.mkdir(parents=True, exist_ok=True)
    tr = PE.Track()
    jds = np.arange(JD0, JD1, STEP_D)
    pos = [tr.radec(j)[:2] for j in jds]
    pos = [(float(a[0]), float(b[0])) for a, b in pos]
    jobs = [(s, ra, dec) for ra, dec in pos for s in SURVEYS]
    print(f"{len(jobs)} header requests")
    with ThreadPoolExecutor(4) as ex:
        res = list(ex.map(lambda j: get(j[0], j[1], j[2], 1), jobs))
    plates = {}
    for (s, ra, dec), c in zip(jobs, res):
        if c is None:
            continue
        hd = header(c)
        key = (hd["SURVEY"], hd["PLATEID"])
        plates.setdefault(key, dict(hd, dss_survey=s))
    print(f"{len(plates)} distinct plates seen along the track")
    kept = []
    for (surv, pid), hd in sorted(plates.items(), key=lambda kv: kv[1]["DATE-OBS"]):
        jd, rule = ut_mid(hd)
        if jd is None:  # survey whose time convention is not established: use the clock as mid-exposure
            from astropy.time import Time
            clock = hd["DATE-OBS"][11:16].split(":")
            jd = Time(hd["DATE-OBS"][:10], scale="utc").jd + (int(clock[0]) + int(clock[1]) / 60) / 24
        ra, dec, delta, r, alpha = tr.radec(jd)
        p99, mx, _, _ = PE.spread(ra, dec)
        c = get(hd["dss_survey"], ra[0], dec[0], 1)
        same = c is not None and header(c)["PLATEID"] == pid
        row = dict(survey=surv, dss_survey=hd["dss_survey"], plateid=pid, label=hd["PLTLABEL"],
                   date_obs=hd["DATE-OBS"], exposure_min=hd["EXPOSURE"], obsha_h=hd["OBSHA"],
                   emulsion=hd["EMULSION"], filter=hd["FILTER"], telescope=hd["TELESCOP"],
                   plate_ra=hd["PLATERA"], plate_dec=hd["PLATEDEC"], jd_mid=jd,
                   pred_ra=float(ra[0]), pred_dec=float(dec[0]), unc99_arcsec=round(p99, 1),
                   V=round(PE.v_mag(r, delta, alpha), 2), served_at_prediction=bool(same))
        print(f"{surv:9s} {pid:6s} {hd['PLTLABEL']:9s} {hd['DATE-OBS']:20s} exp {hd['EXPOSURE']:5.0f}  "
              f"served at prediction: {same}")
        if same:
            kept.append(row)
    (D / "plates_dss.json").write_text(json.dumps(kept, indent=1))
    print(f"{len(kept)} plates contain the predicted place and are served there")


def retime():
    """Each kept plate gets one or two epochs: its DSS date and, where the SuperCOSMOS plate table puts the plate on a
    different day, that one too. The candidate's predicted place is computed at each."""
    from astropy.time import Time
    tr = PE.Track()
    rows = json.loads((D / "plates_dss.json").read_text())
    for row in rows:
        jd, rule = ut_mid(row)
        epochs = [dict(source="DSS", jd_mid=jd, rule=rule)]
        ss = ssa_mid(row["label"], row["survey"])
        if ss is not None:
            row["ssa_utdate"], row["ssa_mid_mjd"] = ss
            jd_ssa = ss[1] + 2400000.5
            if abs(jd_ssa - jd) > 0.5:
                epochs.append(dict(source="SuperCOSMOS MJD", jd_mid=jd_ssa, rule="SuperCOSMOS plate table"))
        if row["survey"] == "POSSI-O":  # O976 was taken just before E976; SuperCOSMOS has no O plates
            epochs.append(dict(source="SuperCOSMOS date of the E plate (+1 d)", jd_mid=jd + 1.0,
                               rule="DSS time on the E plate's SuperCOSMOS date"))
        for e in epochs:
            ra, dec, delta, r, alpha = tr.radec(e["jd_mid"])
            p99, _, _, _ = PE.spread(ra, dec)
            e.update(utc=Time(e["jd_mid"], format="jd").iso[:16], pred_ra=float(ra[0]), pred_dec=float(dec[0]),
                     unc99_arcsec=round(p99, 1), V=round(PE.v_mag(r, delta, alpha), 2))
        row["jd_mid"], row["pred_ra"], row["pred_dec"] = epochs[0]["jd_mid"], epochs[0]["pred_ra"], epochs[0]["pred_dec"]
        row["unc99_arcsec"], row["V"] = epochs[0]["unc99_arcsec"], epochs[0]["V"]
        row["epochs"] = epochs
        print(row["survey"], row["label"], [(e["source"], e["utc"]) for e in epochs])
    (D / "plates_dss.json").write_text(json.dumps(rows, indent=1))


CUT = 6.0          # arcmin, cutout size
MATCH_REF = 2.5    # arcsec: a plate source with a counterpart this close on another epoch, or in Gaia, is static
N_DECOY = 200      # decoy places per plate for the empirical false-match rate


def fname(row, tag=""):
    return D / f"{row['dss_survey']}_{row['plateid']}{tag}.fits"


def fetch():
    """Cutouts of each target plate at the prediction, and of every other DSS survey at the same place (references)."""
    rows = json.loads((D / "plates_dss.json").read_text())
    for row in rows:
        out = fname(row)
        if not out.exists():
            c = get(row["dss_survey"], row["pred_ra"], row["pred_dec"], CUT)
            if c is not None:
                out.write_bytes(c)
        for s in SURVEYS:
            ref = D / f"{row['dss_survey']}_{row['plateid']}_ref_{s}.fits"
            if ref.exists() or s == row["dss_survey"]:
                continue
            c = get(s, row["pred_ra"], row["pred_dec"], CUT)
            if c is not None:
                ref.write_bytes(c)
        print("fetched", row["survey"], row["plateid"])


def sources(img, w, fwhm_px, nsig=3.0):
    """Background-subtracted detections (DAOStarFinder on a 2-D background), sky positions and fluxes."""
    from astropy.stats import sigma_clipped_stats
    from photutils.background import Background2D, MedianBackground
    from photutils.detection import DAOStarFinder
    bkg = Background2D(img, 32, filter_size=3, bkg_estimator=MedianBackground())
    data = img - bkg.background
    _, _, sd = sigma_clipped_stats(data, sigma=3)
    t = DAOStarFinder(fwhm=fwhm_px, threshold=nsig * sd, sharplo=0.1, sharphi=1.2, roundlo=-1.5, roundhi=1.5)(data)
    if t is None:
        return np.zeros((0, 2)), np.zeros(0), np.zeros(0), data, sd
    x, y = np.asarray(t["xcentroid"]), np.asarray(t["ycentroid"])
    sky = w.pixel_to_world(x, y)
    return np.c_[x, y], sky.ra.deg, sky.dec.deg, data, sd


def gaia_field(ra, dec, radius_deg, epoch_jd):
    from astroquery.gaia import Gaia
    Gaia.ROW_LIMIT = -1
    t = Gaia.launch_job_async(f"""SELECT ra, dec, pmra, pmdec, ref_epoch, phot_g_mean_mag AS g
        FROM gaiadr3.gaia_source WHERE 1=CONTAINS(POINT(ra,dec), CIRCLE({ra},{dec},{radius_deg}))""").get_results()
    ep = 2000.0 + (epoch_jd - 2451545.0) / 365.25
    dt = ep - np.asarray(t["ref_epoch"], float)
    pmra, pmde = np.nan_to_num(np.asarray(t["pmra"], float)), np.nan_to_num(np.asarray(t["pmdec"], float))
    de = np.asarray(t["dec"], float) + pmde * dt / 3.6e6
    ra_ = np.asarray(t["ra"], float) + pmra * dt / 3.6e6 / np.cos(np.radians(de))
    return ra_, de, np.asarray(t["g"], float)


def tangent(ra, dec, ra0, dec0):
    """Gnomonic offsets (arcsec, east and north) about (ra0, dec0)."""
    a, d, a0, d0 = map(np.radians, (ra, dec, ra0, dec0))
    cc = np.sin(d) * np.sin(d0) + np.cos(d) * np.cos(d0) * np.cos(a - a0)
    xi = np.cos(d) * np.sin(a - a0) / cc
    eta = (np.sin(d) * np.cos(d0) - np.cos(d) * np.sin(d0) * np.cos(a - a0)) / cc
    return np.degrees(xi) * 3600, np.degrees(eta) * 3600


def nearest(xa, ya, xb, yb):
    if len(xb) == 0:
        return np.full(len(xa), np.inf)
    from scipy.spatial import cKDTree
    d, _ = cKDTree(np.c_[xb, yb]).query(np.c_[xa, ya])
    return d


def measure():
    """On each target plate: detections, a local astrometric tie to Gaia DR3, orphans and the candidate.

    - Detections: DAOStarFinder at 3 sigma on the background-subtracted cutout.
    - Astrometry: the cutout's WCS positions are mapped onto Gaia DR3 (moved to the plate epoch with proper motions)
      with a linear (6-term) fit in the tangent plane about the prediction, using matches within 2", 3-sigma clipped.
    - Orphans: detections with no Gaia DR3 source within 2.5" and no detection within 2.5" on any other-epoch DSS
      plate of the same place (references taken more than 1 d from the target plate).
    - Candidate: the orphan nearest the prediction, if inside the search radius: 99 % clone radius + half the trail
      length + 2". Chance: the probability that an orphan falls this close by chance, from the orphan density in the
      cutout (excluding the search circle). Decoy control: the same search at N_DECOY random places in the cutout.
    - Magnitude: a rough calibration of the aperture (4") flux against Gaia G of matched stars (linear in
      instrumental magnitude, 15 < G < 20.5); photographic bands differ from G, so this is indicative only."""
    from astropy.io import fits
    from astropy.wcs import WCS
    from photutils.aperture import CircularAperture, aperture_photometry
    plates = json.loads((D / "plates_dss.json").read_text())
    # one measurement per plate and candidate epoch; the cutout is centred on the DSS-epoch prediction
    rows = [dict({k: v for k, v in p.items() if k != "epochs"}, cut_ra=p["pred_ra"], cut_dec=p["pred_dec"],
                 epoch_source=e["source"], epoch_utc=e["utc"], jd_mid=e["jd_mid"], pred_ra=e["pred_ra"],
                 pred_dec=e["pred_dec"], unc99_arcsec=e["unc99_arcsec"], V=e["V"])
            for p in plates for e in p["epochs"]]
    rng = np.random.default_rng(1954)
    out = []
    for row in rows:
        f = fname(row)
        if not f.exists():
            continue
        h = fits.open(f)[0]
        img, w = h.data.astype(float), WCS(h.header)
        pix = float(abs(w.proj_plane_pixel_scales()[0].to_value("arcsec")))
        rate = row.get("rate_arcsec_h")
        ra0, de0 = row["pred_ra"], row["pred_dec"]
        # rate of motion from the track, +-30 min
        tr = PE.Track()
        a1, d1 = [v[0] for v in tr.radec(row["jd_mid"] - 1 / 48)[:2]]
        a2, d2 = [v[0] for v in tr.radec(row["jd_mid"] + 1 / 48)[:2]]
        e1, n1 = tangent(a1, d1, ra0, de0)
        e2, n2 = tangent(a2, d2, ra0, de0)
        rate = float(np.hypot(e2 - e1, n2 - n1))  # arcsec per hour
        pa = float(np.degrees(np.arctan2(e2 - e1, n2 - n1)) % 360)
        trail = rate * row["exposure_min"] / 60
        fwhm = max(2.0, 3.0 / pix)
        xy, ra, de, data, sd = sources(img, w, fwhm)
        g_ra, g_de, g_g = gaia_field(ra0, de0, CUT / 60 * 0.75, row["jd_mid"])
        xe, xn = tangent(ra, de, ra0, de0)
        ge, gn = tangent(g_ra, g_de, ra0, de0)
        # astrometric tie
        from scipy.spatial import cKDTree
        dist, idx = cKDTree(np.c_[ge, gn]).query(np.c_[xe, xn])
        ok = (dist < 2.0) & (g_g[idx] < 20)
        for _ in range(4):
            A = np.c_[np.ones(ok.sum()), xe[ok], xn[ok]]
            ce, *_ = np.linalg.lstsq(A, ge[idx[ok]], rcond=None)
            cn, *_ = np.linalg.lstsq(A, gn[idx[ok]], rcond=None)
            A_all = np.c_[np.ones(len(xe)), xe, xn]
            rr = np.hypot(A_all @ ce - ge[idx], A_all @ cn - gn[idx])
            s = 1.4826 * np.median(rr[ok])
            ok &= rr < max(3 * s, 0.5)
        A_all = np.c_[np.ones(len(xe)), xe, xn]
        te, tn = A_all @ ce, A_all @ cn
        tie_rms = float(np.sqrt(np.mean(rr[ok] ** 2)))
        # static: Gaia, or any other-epoch reference detection
        static = nearest(te, tn, ge, gn) < MATCH_REF
        refs = []
        for rf in sorted(D.glob(f"{row['dss_survey']}_{row['plateid']}_ref_*.fits")):
            hr = fits.open(rf)[0]
            hd = {k: hr.header.get(k) for k in ("DATE-OBS", "SURVEY", "PLATEID")}
            from astropy.time import Time
            if abs(Time(hd["DATE-OBS"][:10]).jd - row["jd_mid"]) < 1.5 or hd["PLATEID"] == row["plateid"]:
                continue
            wr = WCS(hr.header)
            pr = float(abs(wr.proj_plane_pixel_scales()[0].to_value("arcsec")))
            _, rra, rde, _, _ = sources(hr.data.astype(float), wr, max(2.0, 3.0 / pr))
            re_, rn_ = tangent(rra, rde, ra0, de0)
            # tie the reference to Gaia too (zero-point shift only) so the 2.5" match is fair
            dd, ii = cKDTree(np.c_[ge, gn]).query(np.c_[re_, rn_])
            m = dd < 2.0
            if m.sum() > 5:
                re_ = re_ + np.median(ge[ii[m]] - re_[m])
                rn_ = rn_ + np.median(gn[ii[m]] - rn_[m])
            static |= nearest(te, tn, re_, rn_) < MATCH_REF
            refs.append(f"{hd['SURVEY']} {hd['PLATEID']} {hd['DATE-OBS'][:10]}")
        r_search = row["unc99_arcsec"] + trail / 2 + 2.0
        orph = ~static
        de_ = np.hypot(te, tn)
        half = CUT * 60 / 2 - 15
        c_e, c_n = tangent(row["cut_ra"], row["cut_dec"], ra0, de0)  # cutout centre in this epoch's frame
        inner = (np.abs(te - c_e) < half) & (np.abs(tn - c_n) < half)
        dens = (orph & inner & (de_ > r_search)).sum() / ((2 * half) ** 2 - math.pi * r_search ** 2)  # per arcsec^2
        cand = np.where(orph & (de_ < r_search))[0]
        # decoys: random places at least r_search from the prediction and the cutout edge
        nd = 0
        for _ in range(N_DECOY):
            while True:
                pe, pn = rng.uniform(-half + r_search, half - r_search, 2) + np.array([c_e, c_n])
                if np.hypot(pe, pn) > 2 * r_search:
                    break
            nd += bool((orph & (np.hypot(te - pe, tn - pn) < r_search)).any())
        # rough magnitudes
        phot = aperture_photometry(data, CircularAperture(xy, 4.0 / pix))["aperture_sum"] if len(xy) else []
        mi = -2.5 * np.log10(np.clip(np.asarray(phot, float), 1e-3, None))
        cal = ok & (g_g[idx] > 15) & (g_g[idx] < 20.5)
        zp = np.polyfit(mi[cal], g_g[idx][cal], 1) if cal.sum() > 10 else None
        res = dict(row, pixel_arcsec=round(pix, 3), rate_arcsec_h=round(rate, 2), motion_pa_deg=round(pa, 1),
                   trail_arcsec=round(trail, 1), search_radius_arcsec=round(r_search, 1), n_detections=int(len(te)),
                   n_tie=int(ok.sum()), tie_rms_arcsec=round(tie_rms, 2), references=refs,
                   orphan_density_per_arcmin2=round(dens * 3600, 3),
                   decoy_hit_fraction=round(nd / N_DECOY, 3), found=bool(len(cand)))
        if len(cand):
            k = cand[np.argmin(de_[cand])]
            p_chance = 1 - math.exp(-dens * math.pi * de_[k] ** 2)
            res.update(off_e=round(float(te[k]), 2), off_n=round(float(tn[k]), 2), sep=round(float(de_[k]), 2),
                       n_orphans_in_search=int(len(cand)), p_chance=round(p_chance, 4),
                       mag_G_rough=round(float(np.polyval(zp, mi[k])), 2) if zp is not None else None,
                       x=float(xy[k, 0]), y=float(xy[k, 1]))
        out.append(res)
        msg = (f"{row['survey']:9s} {row['label']:7s} {row['epoch_utc']} ({row['epoch_source']}) V {row['V']:.2f} unc {row['unc99_arcsec']:5.1f}\" "
               f"trail {trail:4.1f}\" search {r_search:4.1f}\": tie {tie_rms:.2f}\" ({ok.sum()}), {len(refs)} refs, "
               f"orphans {dens*3600:.2f}/arcmin2, decoy hits {nd}/{N_DECOY}")
        if len(cand):
            msg += f" -> FOUND {res['sep']:.2f}\" ({res['off_e']:+.2f}, {res['off_n']:+.2f}), p_chance {res['p_chance']:.3f}, G~{res['mag_G_rough']}"
        print(msg)
    (D / "detections_dss.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"discover": discover, "retime": retime, "fetch": fetch, "measure": measure}[sys.argv[1]]()
