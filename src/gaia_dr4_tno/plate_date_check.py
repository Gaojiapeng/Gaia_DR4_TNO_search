#!/usr/bin/env python3
"""On which UT date were the plates taken? A test with known asteroids.

The DSS and the SuperCOSMOS plate table disagree by one day on two of the plates that contain the candidate's
predicted place (plate_dss.py):
- POSS-I E976: DSS 1954-02-09, SuperCOSMOS 1954-02-10 (same time of day, start 09:41 UT, LST 11:13);
- SERC-I 17073: DSS 1996-04-28 12:44 UT (mid-exposure), SuperCOSMOS mid-exposure MJD 1996-04-27 12:44 UT (its own
  utDateObs says 04-28; its MJD is one day earlier on every UK Schmidt plate checked).
Main-belt asteroids move ~0.25 deg/day, so only one date's set of known asteroids can be on a plate.

For each plate and date: IMCCE SkyBoT at mid-exposure within 0.45 deg of the candidate's predicted place, for the
plate's observatory (675 Palomar, 260 Siding Spring). Every asteroid with V < VMAX gets the mean plate value in a
4"-wide box along its predicted trail minus the median of the same box shifted 30-45" to either side; z is that
signal relative to the same measurement at 30 random places in the cutout (median and MAD). A real trail gives a
large z.

Inputs: 60' DSS cutouts of the plates (fetched to $GAIA_TNO_ROOT/plates/dss/*_60arcmin.fits; not committed).
Writes $GAIA_TNO_ROOT/plates/dss/date_check.json.
"""
import json, math, os, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plate_dss as PD  # noqa: E402

ROOT = Path(os.environ.get("GAIA_TNO_ROOT", Path(__file__).resolve().parents[2] / "data"))
D = ROOT / "plates" / "dss"
PLATES = {
    "POSS-I E976": dict(survey="poss1_red", label="E976", ra=163.6470, dec=9.1121, mpc="675", exp_min=45.0,
                        dates={"1954-02-09 (DSS)": 2434782.5 + (9 + 41 / 60) / 24 + 22.5 / 1440,
                               "1954-02-10 (SuperCOSMOS)": 2434783.5 + (9 + 41 / 60) / 24 + 22.5 / 1440}),
    "SERC-I 17073": dict(survey="poss2ukstu_ir", label="I17073", ra=187.9581, dec=-37.0769, mpc="260", exp_min=90.0,
                         dates={"1996-04-28 (DSS)": 2450201.5 + (12 + 44 / 60) / 24,
                                "1996-04-27 (SuperCOSMOS MJD)": 2450200.5 + (12 + 44 / 60) / 24}),
    # UK Schmidt plates on the ecliptic whose SuperCOSMOS MJD is also a day before the DSS date (no candidate here):
    # a test of the two conventions, since the SERC-I 17073 field has no known asteroid brighter than VMAX
    "SERC-ER 12550": dict(survey="poss2ukstu_red", label="OR12550", ra=180.641, dec=-0.278, mpc="260", exp_min=95.0,
                          dates={"1988-04-20 (DSS)": 2447271.5 + (12 + 39 / 60) / 24,
                                 "1988-04-19 (SuperCOSMOS MJD)": 47270.5277948 + 2400000.5}),
    "SERC-I 14191": dict(survey="poss2ukstu_ir", label="I14191", ra=180.641, dec=-0.278, mpc="260", exp_min=90.0,
                         dates={"1991-03-07 (DSS)": 2448322.5 + (15 + 18 / 60) / 24,
                                "1991-03-06 (SuperCOSMOS MJD)": 48321.6377933 + 2400000.5}),
}
VMAX = 19.0


def skybot(jd, ra, dec, radius_deg, mpc):
    """Known asteroids on the plate at jd (IMCCE SkyBoT, observatory 675 = Palomar), V < VMAX."""
    from astroquery.imcce import Skybot
    from astropy.coordinates import SkyCoord
    from astropy.time import Time
    import astropy.units as u
    try:
        t = Skybot.cone_search(SkyCoord(ra * u.deg, dec * u.deg), radius_deg * u.deg, Time(jd, format="jd"),
                               location=mpc)
    except ValueError:  # SkyBoT returns no table when no known body is in the field
        return []
    col = {c: np.asarray(getattr(t[c], "value", t[c]), float) for c in ("RA", "DEC", "V", "posunc", "RA_rate", "DEC_rate")}
    keep = np.where(col["V"] < VMAX)[0]
    return [dict(name=f"({t['Number'][k]}) {t['Name'][k]}", ra=col["RA"][k], dec=col["DEC"][k], V=col["V"][k],
                 posunc_arcsec=col["posunc"][k], rate_ra=col["RA_rate"][k], rate_dec=col["DEC_rate"][k])
            for k in keep]


def trail_snr(img, w, ra, dec, rate_e, rate_n, pix, exp_min):
    """Signal along the predicted trail (mid-exposure position +- half the trail) vs. parallel boxes 30" away."""
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    L = math.hypot(rate_e, rate_n) * exp_min / 60
    ue, un = (rate_e / math.hypot(rate_e, rate_n), rate_n / math.hypot(rate_e, rate_n)) if L > 0 else (1, 0)
    pe, pn = -un, ue  # perpendicular
    def box(off):
        s = []
        for t in np.linspace(-L / 2, L / 2, max(3, int(L / pix) + 1)):
            for q in np.linspace(-2, 2, 5):
                e = t * ue + (q + off) * pe
                n = t * un + (q + off) * pn
                c = SkyCoord(ra * u.deg, dec * u.deg).spherical_offsets_by(e * u.arcsec, n * u.arcsec)
                x, y = w.world_to_pixel(c)
                xi, yi = int(round(float(x))), int(round(float(y)))
                if not (0 <= xi < img.shape[1] and 0 <= yi < img.shape[0]):
                    return None
                s.append(img[yi, xi])
        return float(np.mean(s))
    on = box(0)
    offs = [box(o) for o in (-45, -30, 30, 45)]
    offs = [o for o in offs if o is not None]
    if on is None or len(offs) < 2:
        return None, L
    return on - float(np.median(offs)), L


def main():
    from astropy.io import fits
    from astropy.wcs import WCS
    D.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    out = {}
    for name, P in PLATES.items():
        f = D / f"{P['label']}_60arcmin.fits"
        if not f.exists():
            f.write_bytes(PD.get(P["survey"], P["ra"], P["dec"], 60))
        h = fits.open(f)[0]
        hd = PD.header(open(f, "rb").read())
        assert hd["PLTLABEL"] == P["label"], hd["PLTLABEL"]
        img, w = h.data.astype(float), WCS(h.header)
        pix = float(abs(w.proj_plane_pixel_scales()[0].to_value("arcsec")))
        out[name] = {}
        for lab, jd in P["dates"].items():
            ast = skybot(jd, P["ra"], P["dec"], 0.45, P["mpc"])
            rows = []
            for a in ast:
                s_, L = trail_snr(img, w, a["ra"], a["dec"], a["rate_ra"], a["rate_dec"], pix, P["exp_min"])
                ctrl = []
                for _ in range(30):
                    dr, dd = rng.uniform(-0.4, 0.4, 2)
                    c, _ = trail_snr(img, w, P["ra"] + dr / math.cos(math.radians(P["dec"])), P["dec"] + dd,
                                     a["rate_ra"], a["rate_dec"], pix, P["exp_min"])
                    if c is not None:
                        ctrl.append(c)
                if s_ is None or len(ctrl) < 10:
                    continue
                z = (s_ - np.median(ctrl)) / (1.4826 * np.median(np.abs(np.array(ctrl) - np.median(ctrl))))
                rows.append(dict(a, trail_arcsec=round(L, 1), signal=round(s_, 1), z=round(float(z), 1)))
            zs = np.array([r["z"] for r in rows])
            out[name][lab] = dict(jd_mid=jd, n_asteroids=len(rows), n_z_gt5=int((zs > 5).sum()),
                                  median_z=round(float(np.median(zs)), 2) if len(zs) else None, asteroids=rows)
            print(f"{name}, {lab}: {len(rows)} asteroids V < {VMAX} on the cutout; trails detected (z > 5): "
                  f"{(zs > 5).sum()}")
            for r in sorted(rows, key=lambda r: r["V"]):
                print(f"   {r['name']:28s} V {r['V']:5.2f} trail {r['trail_arcsec']:5.1f}\" z {r['z']:+6.1f}")
    (D / "date_check.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
