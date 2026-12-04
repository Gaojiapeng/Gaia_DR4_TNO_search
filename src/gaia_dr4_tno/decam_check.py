#!/usr/bin/env python3
"""The candidate in archival DECam images (2026-12-03).

For each target exposure (decam_fetch.py; whole InstCal files from the NOIRLab archive): the candidate's place from
the Earth's centre at mid-exposure (refitted two-body orbit; topocentric parallax < 0.2", ignored), the CCD that
holds it (CP WCS), a stamp around it, and the brightest peak within R_FIND of it: offset, S/N, rough magnitude
(MAGZERO + 2.5 log10 EXPTIME), and the nearest Gaia DR4 catalogue source (local copy). Writes decam_check.json
and stamps.npz (for the figure) under OUT_DIR.

    python decam_check.py OUT_DIR
"""
import json, sys, warnings
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS, FITSFixedWarning

import plot_candidate as PC
import plot_gaia_field as F
import tno_common as C
from tno_common import G

warnings.simplefilter("ignore", FITSFixedWarning)
IMG = C.ROOT / "external" / "decam_images"
META = C.ROOT / "external" / "noirlab_decam_meta" / "candidate_exposures.json"
HALF, R_FIND = 20.0, 3.0  # arcsec
# a Lustre read of this file hangs on scratch (2026-12-03); the two exposures 2 and 4 min later cover the same place
SKIP = {"c4d_130421_015549_ooi_r_v1.fits.fz"}


def measure(stamp, cx, cy, pix, fwhm_pix):
    """Background, noise, the brightest peak within R_FIND of (cx, cy), its centroid and aperture S/N."""
    bg = np.nanmedian(stamp)
    noise = 1.4826 * np.nanmedian(np.abs(stamp - bg))
    s = np.nan_to_num(stamp - bg)
    yy, xx = np.mgrid[:s.shape[0], :s.shape[1]]
    near = np.hypot(xx - cx, yy - cy) <= R_FIND / pix
    k = np.argmax(np.where(near, s, -np.inf))
    py, px = np.unravel_index(k, s.shape)
    r_ap = max(1.0, 0.75 * fwhm_pix)
    ap = np.hypot(xx - px, yy - py) <= r_ap
    w = np.clip(s * ap, 0, None)
    ccx, ccy = (w * xx).sum() / max(w.sum(), 1e-9), (w * yy).sum() / max(w.sum(), 1e-9)
    flux = s[ap].sum()
    snr = flux / (noise * np.sqrt(ap.sum()))
    return dict(bg=float(bg), noise=float(noise), peak_px=[int(px), int(py)], centroid=[float(ccx), float(ccy)],
                flux=float(flux), snr=float(snr), offset_arcsec=float(np.hypot(ccx - cx, ccy - cy) * pix))


def main(out_dir):
    ob, _ = PC._candidate_full()
    tg = [t for t in json.load(open(META)) if t["public"]]
    res, stamps = [], {}
    for t in tg:
        name = t["archive_filename"].rsplit("/", 1)[-1]
        tt = Time(t["dateobs_center"].rstrip("Z"), scale="utc")
        pr, pdd = PC._geocentric_path(ob, np.array([tt.tdb.jd]))
        ra0, dec0 = float(np.ravel(pr)[0]), float(np.ravel(pdd)[0])
        row = dict(file=name, utc=t["dateobs_center"][:19], band=t["ifilter"][:2].strip(), exptime=t["exposure"],
                   proposal=t["proposal"], pred_ra=ra0, pred_dec=dec0, ccd=None)
        if name in SKIP:
            row["note"] = "skipped: file read hangs on scratch"
            res.append(row)
            print(row["utc"], name, "skipped", flush=True)
            continue
        with fits.open(IMG / name) as h:
            ph = h[0].header
            for hdu in h[1:]:
                hd = hdu.header  # header only: the data are decompressed just for the CCD that holds the place
                if "CTYPE1" not in hd:
                    continue
                nx, ny = hd.get("ZNAXIS1", hd.get("NAXIS1")), hd.get("ZNAXIS2", hd.get("NAXIS2"))
                w = WCS(hd)
                x, y = w.all_world2pix(ra0, dec0, 0)
                if not (10 <= x < nx - 10 and 10 <= y < ny - 10):
                    continue
                data = hdu.data.astype(float)
                pix = float(np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix))) * 3600)
                n = int(HALF / pix)
                x0, y0 = int(round(float(x))), int(round(float(y)))
                st = data[max(0, y0 - n):y0 + n + 1, max(0, x0 - n):x0 + n + 1]
                cx, cy = float(x) - max(0, x0 - n), float(y) - max(0, y0 - n)
                fwhm = float(hd.get("FWHM", ph.get("FWHM", 4.0)) or 4.0)
                m = measure(st, cx, cy, pix, fwhm)
                zp = hd.get("MAGZERO", ph.get("MAGZERO"))
                mag = (zp + 2.5 * np.log10(t["exposure"]) - 2.5 * np.log10(m["flux"])) if (zp and m["flux"] > 0) else None
                rr, dd, gg = F.sources_near(ra0, dec0, 10.0)
                sep = np.degrees(np.arccos(np.clip(G.radec_to_vec(rr, dd) @ G.radec_to_vec(ra0, dec0), -1, 1))) * 3600 if len(rr) else np.array([np.inf])
                row.update(ccd=hd.get("EXTNAME"), x=float(x), y=float(y), pix_arcsec=pix, fwhm_arcsec=fwhm * pix,
                           mag=None if mag is None else float(mag), gaia_nearest_arcsec=float(sep.min()),
                           gaia_nearest_G=None if not len(rr) else float(gg[np.argmin(sep)]), **m)
                stamps[name] = dict(stamp=st, cx=cx, cy=cy, pix=pix)
                break
        res.append(row)
        print(f"{row['utc']} {row['band']:2s} {row['exptime']:4.0f}s {name:38s} ccd {row['ccd']}",
              "" if row["ccd"] is None else f"offset {row['offset_arcsec']:.2f}\" S/N {row['snr']:.1f} mag {row['mag'] if row['mag'] is None else round(row['mag'], 2)} "
              f"FWHM {row['fwhm_arcsec']:.1f}\" nearest Gaia star {row['gaia_nearest_arcsec']:.1f}\"", flush=True)
    out = Path(out_dir)
    (out / "decam_check.json").write_text(json.dumps(res, indent=1, default=float))
    np.savez_compressed(out / "decam_stamps.npz", **{k: v["stamp"] for k, v in stamps.items()},
                        meta=json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "stamp"} for k, v in stamps.items()}))


if __name__ == "__main__":
    main(sys.argv[1])
