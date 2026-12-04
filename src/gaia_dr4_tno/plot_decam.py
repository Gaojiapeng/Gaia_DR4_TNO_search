#!/usr/bin/env python3
"""Figure: the candidate in archival DECam images (2026-12-03), from decam_check.py's stamps.

40" stamps at the predicted place (ring), CCD pixel axes (not north-up), asinh stretch; dark mode as gaia_field
(accent #338ced). Detections: offset from the prediction and aperture S/N. Last panel: 2015, a star 1.9" away.
    python plot_decam.py EXT_DIR OUT_DIR
"""
import json, sys
from pathlib import Path
import numpy as np

ACC, INK, INK2, SURF = "#338ced", "#efefef", "#9c9c9c", "#191919"
SHOW = ["c4d_130421_015759_ooi_r_v1.fits.fz", "c4d_130421_020008_ooi_r_v1.fits.fz", "c4d_180801_233052_ooi_Y_v1.fits.fz",
        "c4d_180804_235718_ooi_g_v1.fits.fz", "c4d_180804_235923_ooi_r_v1.fits.fz", "c4d_190219_082548_ooi_r_v1.fits.fz",
        "c4d_190219_083012_ooi_r_v1.fits.fz", "c4d_150129_061025_ooi_VR_v1.fits.fz"]


def main(ext, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
    ext = Path(ext)
    res = {r["file"]: r for r in json.load(open(ext / "decam_check.json"))}
    z = np.load(ext / "decam_stamps.npz")
    meta = json.loads(str(z["meta"]))
    fig, axs = plt.subplots(2, 4, figsize=(13, 7.4), dpi=200)
    fig.patch.set_facecolor(SURF)
    for ax, name in zip(axs.ravel(), SHOW):
        r, m, st = res[name], meta[name], z[name]
        bg = np.nanmedian(st)
        nz = 1.4826 * np.nanmedian(np.abs(st - bg))
        img = np.arcsinh((st - bg) / (3 * nz))
        lo, hi = np.nanpercentile(img, [5, 99.7])
        n = st.shape[0]
        ext_ = [-m["cx"] * m["pix"], (st.shape[1] - m["cx"]) * m["pix"], -m["cy"] * m["pix"], (n - m["cy"]) * m["pix"]]
        ax.imshow(img, origin="lower", cmap="gray", vmin=lo, vmax=hi, extent=ext_, interpolation="nearest")
        ax.add_patch(plt.Circle((0, 0), 2.0, fill=False, color=ACC, linewidth=1.2))
        ax.set_xlim(-20, 20); ax.set_ylim(-20, 20)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#303030")
        ax.set_title(f"{r['utc'][:16].replace('T', ' ')} UT, {r['band']} {r['exptime']:.0f} s", fontsize=9, loc="left", color=INK)
        note = (f"offset {r['offset_arcsec']:.2f}″, S/N {r['snr']:.0f}" if r["offset_arcsec"] < 1
                else f"blended: star {r['gaia_nearest_arcsec']:.1f}″ away")
        ax.text(0.03, 0.04, note, transform=ax.transAxes, fontsize=8, color=INK, va="bottom",
                bbox=dict(boxstyle="square,pad=0.25", fc="black", ec="none", alpha=0.7))
        ax.plot([12, 17], [17, 17], color=INK, lw=1.0)
        ax.text(14.5, 15.8, "5″", fontsize=7, color=INK, ha="center", va="top")
    fig.text(0.03, 0.955, "The Gaia DR4 TNO candidate in archival DECam images", fontsize=14, weight="bold", color=INK)
    fig.text(0.03, 0.918, "Ring: the place predicted by the orbit fitted to Gaia alone (2″ radius). 40″ stamps, CCD pixel axes "
             "(not north-up). No persistent DECaPS source at any of these places.", fontsize=8.5, color=INK2)
    fig.subplots_adjust(left=0.03, right=0.985, top=0.87, bottom=0.03, wspace=0.06, hspace=0.16)
    out = Path(out_dir)
    for e in ("png", "pdf"):
        fig.savefig(out / f"decam_detections.{e}", facecolor=SURF)
    print(out / "decam_detections.png")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
