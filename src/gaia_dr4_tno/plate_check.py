#!/usr/bin/env python3
"""Look for the candidate on the SuperCOSMOS plate cutouts fetched by plate_fetch.py; decoy tracks are the control.

For every cutout: the plate (number, field, mid-exposure MJD, exposure) from its header. A cutout is a TARGET cutout if
its plate is the one wanted for that track place (same mid-exposure time); every other cutout at the same place is a
COMPARISON (another plate, another date). On target cutouts, the plate's own detections (IAM_DATA) within R of the
predicted place are listed, where R = the 99 % clone radius + half the trail + 2". A detection counts as MOVING-LIKE if
no comparison plate has a detection within 2.5" of it. Decoy tracks go through the same steps: their moving-like rate
is the false-alarm rate.

For the real track the predicted place is recomputed at the plate's own MJD from the N-body clones (plate_epochs.py);
decoys use their requested place (their wanted plate's MJD).

    python plate_check.py OUT_DIR       -> OUT_DIR/plates_check.json, OUT_DIR/figures/plates_stamps.png
"""
import json, math, os, re, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("GAIA_TNO_ROOT", Path(__file__).resolve().parents[2] / "data"))
S = ROOT / "plates" / "sss"
SURVEY_OF_BAND = {"J": "SERC-J", "R": "SERC-R/AAO-R", "I": "SERC-I", "E": "ESO-R", "P": "POSS-I E", "A": "POSS-I E",
                  "B": "POSS-II B", "F": "POSS-II R", "N": "POSS-II I"}


def load(n):
    from astropy.io import fits
    f = S / f"{n:03d}.fits.gz"
    if not f.exists():
        return None
    h = fits.open(f)
    H = h[0].header
    hk = {str(H[k]).split()[0]: " ".join(str(H[k]).split()[1:]) for k in H if k.startswith("HKLIN")}
    det = h[2].data
    sub = h[1].data
    return dict(img=h[0].data.astype(float), hdr=H, plate=str(H.get("PLATENUM")), field=H.get("FIELDNUM"),
                mjd=float(H["MJD-OBS"]), date=str(H["DATE-OBS"]), emulsion=str(H["EMULSION"]), filt=str(H["FILTER"]),
                exp_min=float(hk.get("PLATE.EXPOSURE", "nan")), det_ra=np.array(det["RA"]), det_dec=np.array(det["DEC"]),
                det_area=np.array(det["AREA"]), det_class=np.array(det["CLASS"]), det_a=np.array(det["A_I"]),
                det_b=np.array(det["B_I"]), det_pa=np.array(det["PA"]),
                sub_ra=np.array(sub["RA"]), sub_dec=np.array(sub["DEC"]),
                sub_mag={k: np.array(sub[k]) for k in ("B_J", "R_1", "R_2", "I")})


def wcs_of(H):
    """TAN + CD WCS from the SSS header (the extra plate-solution keywords confuse wcslib)."""
    from astropy.wcs import WCS
    w = WCS(naxis=2)
    w.wcs.ctype = [H["CTYPE1"], H["CTYPE2"]]
    w.wcs.crval = [H["CRVAL1"], H["CRVAL2"]]
    w.wcs.crpix = [H["CRPIX1"], H["CRPIX2"]]
    w.wcs.cd = [[H["CD1_1"], H["CD1_2"]], [H["CD2_1"], H["CD2_2"]]]
    return w


def sep_arcsec(ra1, dec1, ra2, dec2):
    dra = ((np.asarray(ra2) - ra1 + 540) % 360 - 180) * math.cos(math.radians(dec1))
    return np.hypot(dra, np.asarray(dec2) - dec1) * 3600


def main(out_dir):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import plate_epochs as PE
    out = Path(out_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    reqs = json.loads((S / "requests.json").read_text())
    real = json.loads((S / "targets.json").read_text())["real_track_label"]
    tr = PE.Track()
    # group requests by track place (same track and same wanted plate)
    places = defaultdict(list)
    for r in reqs:
        places[(r["track"], r["plate_wanted"])].append(r)
    res = []
    for (track, pw), rs in sorted(places.items()):
        cuts = [(r, load(r["n"])) for r in rs]
        cuts = [(r, c) for r, c in cuts if c is not None]
        if not cuts:
            res.append(dict(track=track, real=track == real, plate_wanted=pw, status="no cutouts"))
            continue
        mjd_w = rs[0]["mjd"]
        tgt = [(r, c) for r, c in cuts if abs(c["mjd"] - mjd_w) < 0.02]
        cmp_ = [(r, c) for r, c in cuts if abs(c["mjd"] - mjd_w) >= 0.02]
        if not tgt:
            res.append(dict(track=track, real=track == real, plate_wanted=pw, status="wanted plate not served",
                            served=[(r["band"], c["plate"], c["date"]) for r, c in cuts]))
            continue
        r, c = tgt[0]
        if track == real:
            ra_c, dec_c, delta, rh, alpha = tr.radec(c["mjd"] + 2400000.5)
            ra0, dec0 = float(ra_c[0]), float(dec_c[0])
            p99, _, e_off, n_off = PE.spread(ra_c, dec_c)
            ra1, dec1, *_ = tr.radec(c["mjd"] + 2400000.5 + 1 / 24)
            rate = float(sep_arcsec(ra0, dec0, ra1[0], dec1[0]))
            V = PE.v_mag(rh, delta, alpha)
        else:
            ra0, dec0, rate = r["ra"], r["dec"], 3.0
            year = 1858.87 + c["mjd"] / 365.25
            p99 = float(np.interp(year, [1950, 1978, 1987, 1996], [25, 9, 5, 2.5]))
            e_off = n_off = None
            V = None
        trail = rate * c["exp_min"] / 60
        R = p99 + trail / 2 + 2.0
        d = sep_arcsec(ra0, dec0, c["det_ra"], c["det_dec"])
        hits = []
        for k in np.flatnonzero(d < R):
            static = []
            for rr, cc in cmp_:
                dd = sep_arcsec(float(c["det_ra"][k]), float(c["det_dec"][k]), cc["det_ra"], cc["det_dec"])
                static.append(dict(band=rr["band"], plate=cc["plate"], date=cc["date"], nearest=round(float(dd.min()), 2)
                                   if len(dd) else None))
            ds = sep_arcsec(float(c["det_ra"][k]), float(c["det_dec"][k]), c["sub_ra"], c["sub_dec"])
            j = int(np.argmin(ds)) if len(ds) else None
            mags = {m: float(v[j]) for m, v in c["sub_mag"].items()} if j is not None and ds[j] < 1.5 else {}
            moving_like = all(s["nearest"] is None or s["nearest"] > 2.5 for s in static) and len(static) > 0
            hits.append(dict(ra=float(c["det_ra"][k]), dec=float(c["det_dec"][k]), sep=round(float(d[k]), 2),
                             area=int(c["det_area"][k]), cls=int(c["det_class"][k]),
                             a_um=float(c["det_a"][k]) / 100, b_um=float(c["det_b"][k]) / 100, pa=float(c["det_pa"][k]),
                             mags=mags, comparisons=static, moving_like=bool(moving_like)))
        res.append(dict(track=track, real=track == real, plate_wanted=pw, status="ok", band=r["band"],
                        survey=SURVEY_OF_BAND[r["band"]], plate=c["plate"], field=c["field"], date=c["date"],
                        mjd=c["mjd"], exp_min=c["exp_min"], emulsion=c["emulsion"], filter=c["filt"],
                        pred_ra=ra0, pred_dec=dec0, R_arcsec=round(R, 1), unc99=round(p99, 1),
                        trail_arcsec=round(trail, 1), V_pred=None if V is None else round(V, 2),
                        n_comparisons=len(cmp_), hits=hits, n_tgt=r["n"], n_cmp=[rr["n"] for rr, _ in cmp_]))
    (out / "plates_check.json").write_text(json.dumps(res, indent=1))
    # summary
    for lab in ("REAL", "decoys"):
        sel = [x for x in res if (x["real"] if lab == "REAL" else not x["real"])]
        ok = [x for x in sel if x["status"] == "ok"]
        mv = [x for x in ok if any(h["moving_like"] for h in x["hits"])]
        print(f"{lab}: places {len(sel)}, target plate served {len(ok)}, with a moving-like detection {len(mv)}")
    for x in res:
        if x["real"]:
            if x["status"] != "ok":
                print("  ", x["plate_wanted"], x["status"], x.get("served"))
                continue
            print(f"   {x['date']} {x['survey']:12s} plate {x['plate']} exp {x['exp_min']:.0f} min  V {x['V_pred']}  "
                  f"R {x['R_arcsec']}\"  comparisons {x['n_comparisons']}  hits {len(x['hits'])}")
            for h in x["hits"]:
                print(f"      sep {h['sep']:5.2f}\" area {h['area']:3d} class {h['cls']} a/b {h['a_um']:.0f}/{h['b_um']:.0f} um "
                      f"pa {h['pa']:.0f} mags {h['mags']} moving_like {h['moving_like']} "
                      f"nearest on others {[s['nearest'] for s in h['comparisons']]}")
    stamps(res, real, tr, out)


def stamps(res, real, tr, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from astropy.wcs import WCS
    rows = [x for x in res if x["real"] and x["status"] == "ok"]
    if not rows:
        return
    ncol = 1 + max(len(x["n_cmp"]) for x in rows)
    fig, axs = plt.subplots(len(rows), ncol, figsize=(2.6 * ncol, 2.75 * len(rows)), squeeze=False)
    half = 45.0   # arcsec
    for i, x in enumerate(rows):
        for j, n in enumerate([x["n_tgt"]] + x["n_cmp"]):
            ax = axs[i, j]
            c = load(n)
            w = wcs_of(c["hdr"])
            px, py = w.all_world2pix(x["pred_ra"], x["pred_dec"], 0)
            s = half / (abs(c["hdr"]["CD2_2"]) * 3600)
            y0, y1, x0, x1 = int(py - s), int(py + s), int(px - s), int(px + s)
            sub = c["img"][max(y0, 0):y1, max(x0, 0):x1]
            if sub.size == 0:
                ax.axis("off")
                continue
            lo, hi = np.percentile(sub, [5, 99.5])
            ax.imshow(sub, origin="lower", cmap="gray_r", vmin=lo, vmax=hi,
                      extent=[max(x0, 0) - px, x1 - px, max(y0, 0) - py, y1 - py])
            r_px = x["R_arcsec"] / (abs(c["hdr"]["CD2_2"]) * 3600)
            ax.add_patch(plt.Circle((0, 0), r_px, fill=False, color="#e0453a" if j == 0 else "#257de0", lw=0.9))
            ax.set_xticks([]), ax.set_yticks([])
            band = [r for r in json.loads((S / "requests.json").read_text()) if r["n"] == n][0]["band"]
            ax.set_title(f"{SURVEY_OF_BAND[band]} {c['date']}" + ("\n(predicted epoch)" if j == 0 else "\n(other epoch)"),
                         fontsize=7)
        for j in range(1 + len(x["n_cmp"]), ncol):
            axs[i, j].axis("off")
    fig.suptitle("Candidate's predicted place on SuperCOSMOS plates (90\" boxes, north up, east left; circle: search radius)",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "figures" / "plates_stamps.png", dpi=150)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
