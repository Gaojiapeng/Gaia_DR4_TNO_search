#!/usr/bin/env python3
"""Forced photometry on the DSS scans at given places, and the DSS stamp figure.

1. forced: the signal-to-noise of a 2"-radius aperture (background: annulus 6-10") at
   - the SuperCOSMOS detection on POSS-I E976 (data/plates/plate_detections.json), on the DSS scan of the same plate
     and on every other-epoch DSS plate of that place;
   - the DSS orphan source nearest the 1996-04-28 prediction on SERC-I 17073 (plates/dss/detections_dss.json).
   The noise is the scatter of the same aperture at 400 random places in the cutout. Writes plates/dss/forced_dss.json.
2. figure OUT_DIR: 60" stamps (north up, east left) of each target plate at each epoch's prediction, with the
   prediction, its 99 % clone radius, the predicted trail, the SuperCOSMOS detection and the DSS orphan marked, and one
   other-epoch reference plate of the same place. Writes OUT_DIR/plates_dss.png.

    python plate_dss_check.py forced
    python plate_dss_check.py figure ../../results/figures
"""
import json, math, os, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plate_dss as PD  # noqa: E402

ROOT = Path(os.environ.get("GAIA_TNO_ROOT", Path(__file__).resolve().parents[2] / "data"))
D = ROOT / "plates" / "dss"


def forced_snr(path, ra, dec, r_ap=2.0, rng=np.random.default_rng(7)):
    from astropy.io import fits
    from astropy.wcs import WCS
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    from photutils.aperture import CircularAperture, CircularAnnulus, aperture_photometry
    h = fits.open(path)[0]
    img, w = h.data.astype(float), WCS(h.header)
    pix = float(abs(w.proj_plane_pixel_scales()[0].to_value("arcsec")))
    x, y = w.world_to_pixel(SkyCoord(ra * u.deg, dec * u.deg))
    n = img.shape[0]
    pts = np.r_[[[float(x), float(y)]], rng.uniform(15 / pix, n - 15 / pix, (400, 2))]
    ap, an = CircularAperture(pts, r_ap / pix), CircularAnnulus(pts, 6 / pix, 10 / pix)
    bk = []
    for m in an.to_mask():
        v = m.multiply(img)
        bk.append(np.nan if v is None else np.median(v[m.data > 0]))
    f = np.asarray(aperture_photometry(img, ap)["aperture_sum"]) - np.array(bk) * ap.area
    ctrl = f[1:][np.isfinite(f[1:])]
    sd = 1.4826 * np.median(np.abs(ctrl - np.median(ctrl)))
    return float((f[0] - np.median(ctrl)) / sd), dict(SURVEY=h.header.get("SURVEY"), PLATEID=h.header.get("PLATEID"),
                                                       PLTLABEL=h.header.get("PLTLABEL"),
                                                       DATE=h.header.get("DATE-OBS", "")[:10])


def centroid(path, ra, dec, box_arcsec=5.0):
    """Gaussian centroid in a box around (ra, dec) on the background-subtracted plate, as an offset (arcsec)."""
    from astropy.io import fits
    from astropy.wcs import WCS
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    from photutils.centroids import centroid_2dg
    h = fits.open(path)[0]
    img, w = h.data.astype(float), WCS(h.header)
    pix = float(abs(w.proj_plane_pixel_scales()[0].to_value("arcsec")))
    x, y = (float(v) for v in w.world_to_pixel(SkyCoord(ra * u.deg, dec * u.deg)))
    hb = max(2, int(round(box_arcsec / pix)))
    xi, yi = int(round(x)), int(round(y))
    sub = img[yi - hb:yi + hb + 1, xi - hb:xi + hb + 1]
    sub = sub - np.median(img[yi - 6 * hb:yi + 6 * hb, xi - 6 * hb:xi + 6 * hb])
    dx, dy = centroid_2dg(sub)
    c = w.pixel_to_world(xi - hb + dx, yi - hb + dy)
    e, n = PD.tangent(c.ra.deg, c.dec.deg, ra, dec)
    return dict(off_e=round(float(e), 2), off_n=round(float(n), 2), box_arcsec=box_arcsec, pixel_arcsec=round(pix, 2))


def forced():
    out = {}
    ssa = [r for r in json.loads((ROOT / "plates" / "plate_detections.json").read_text())
           if r.get("found") and r["survey"] == "POSS-I E"][0]
    det = json.loads((D / "detections_dss.json").read_text())
    targets = [("SuperCOSMOS detection on POSS-I E976 (1954)", "poss1_red_08WO", ssa["ra"], ssa["dec"])]
    s96 = [r for r in det if r["label"] == "I17073" and r["epoch_source"] == "DSS" and r["found"]]
    if s96:
        from astropy.io import fits
        from astropy.wcs import WCS
        r = s96[0]
        w = WCS(fits.open(D / f"{r['dss_survey']}_{r['plateid']}.fits")[0].header)
        c = w.pixel_to_world(r["x"], r["y"])
        targets.append(("DSS orphan nearest the 1996-04-28 prediction on SERC-I 17073", "poss2ukstu_ir_A39V",
                        float(c.ra.deg), float(c.dec.deg)))
    for lab, stem, ra, dec in targets:
        rows = []
        for f in [D / f"{stem}.fits"] + sorted(D.glob(f"{stem}_ref_*.fits")):
            snr, hd = forced_snr(f, ra, dec)
            rows.append(dict(hd, file=f.name, snr=round(snr, 1)))
            print(f"{lab}: {hd['SURVEY']:9s} {hd['PLTLABEL']:9s} {hd['DATE']}  S/N {snr:+5.1f}")
        out[lab] = dict(ra=ra, dec=dec, plates=rows, centroid_on_target_plate=centroid(D / f"{stem}.fits", ra, dec))
        c = out[lab]["centroid_on_target_plate"]
        print(f"   centroid on the target plate: {c['off_e']:+.2f}\" E, {c['off_n']:+.2f}\" N of the given place")
    (D / "forced_dss.json").write_text(json.dumps(out, indent=1))


def figure(out_dir):
    import matplotlib.pyplot as plt
    from astropy.io import fits
    from astropy.wcs import WCS
    from astropy.visualization import ZScaleInterval
    from reproject import reproject_interp
    det = json.loads((D / "detections_dss.json").read_text())
    ssa = [r for r in json.loads((ROOT / "plates" / "plate_detections.json").read_text())
           if r.get("found") and r["survey"] == "POSS-I E"][0]
    HALF, PIX = 30.0, 0.5
    n = int(2 * HALF / PIX)
    panels = []
    for r in det:
        ref_pref = {"POSSI-E": "poss2ukstu_red", "POSSI-O": "poss2ukstu_blue", "SERC-I": "poss2ukstu_red"}[r["survey"]]
        panels.append((r, PD.fname(r), D / f"{r['dss_survey']}_{r['plateid']}_ref_{ref_pref}.fits"))
    fig, axs = plt.subplots(2, len(panels), figsize=(2.6 * len(panels), 5.6))
    for j, (r, f, fr) in enumerate(panels):
        out = WCS(naxis=2)
        out.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        out.wcs.crval = [r["pred_ra"], r["pred_dec"]]
        out.wcs.crpix = [(n + 1) / 2, (n + 1) / 2]
        out.wcs.cdelt = [-PIX / 3600, PIX / 3600]
        for i, path in enumerate([f, fr]):
            ax = axs[i, j]
            if not path.exists():
                ax.axis("off")
                continue
            h = fits.open(path)[0]
            img, _ = reproject_interp((h.data.astype(float), WCS(h.header)), out, shape_out=(n, n))
            lo, hi = ZScaleInterval().get_limits(img[np.isfinite(img)])
            ax.imshow(img, origin="lower", cmap="gray_r", vmin=lo, vmax=hi, extent=[HALF, -HALF, -HALF, HALF],
                      interpolation="nearest")
            t = np.linspace(0, 2 * np.pi, 100)
            ax.plot(r["unc99_arcsec"] * np.cos(t), r["unc99_arcsec"] * np.sin(t), color="#1f77b4", lw=0.8)
            L = r["trail_arcsec"] / 2
            pa = math.radians(r["motion_pa_deg"])
            ax.plot([-L * math.sin(pa), L * math.sin(pa)], [-L * math.cos(pa), L * math.cos(pa)], color="#1f77b4", lw=1.5)
            if r["survey"] == "POSSI-E":
                e, nn = PD.tangent(ssa["ra"], ssa["dec"], r["pred_ra"], r["pred_dec"])
                ax.plot(e, nn, marker="s", ms=9, mfc="none", mec="#2ca02c", mew=1.2)
            if r.get("found"):
                ax.plot(r["off_e"], r["off_n"], marker="o", ms=10, mfc="none", mec="#d62728", mew=1.2)
            ax.set_xlim(HALF, -HALF)
            ax.set_ylim(-HALF, HALF)
            ax.tick_params(labelsize=7)
            hd = h.header
            # which date the asteroid tests support (plate_date_check.py): SuperCOSMOS for POSS-I, DSS for UK Schmidt
            right = (r["survey"].startswith("POSSI") and r["epoch_source"] != "DSS") or \
                (r["survey"].startswith(("SERC", "AAO")) and r["epoch_source"] == "DSS")
            title = (f"{r['survey']} {r['label']}\n{r['epoch_utc'][:10]} "
                     f"({'DSS' if r['epoch_source'] == 'DSS' else 'SSA'} date, {'supported' if right else 'rejected'})"
                     if i == 0 else f"ref: {hd.get('SURVEY')} {hd.get('DATE-OBS', '')[:10]}")
            ax.set_title(title, fontsize=7.5)
    fig.suptitle("DSS scans at the candidate's predicted place (blue: 99 % radius and trail; green square: SuperCOSMOS "
                 "1954 detection; red circle: nearest DSS orphan)", fontsize=8)
    fig.tight_layout()
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(out_dir) / "plates_dss.png", dpi=150)
    print("wrote", Path(out_dir) / "plates_dss.png")


if __name__ == "__main__":
    {"forced": forced, "figure": lambda: figure(sys.argv[2])}[sys.argv[1]]()
