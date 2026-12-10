#!/usr/bin/env python3
"""Figure: the candidate's DECam images lined up with its orbit (2026-12-03).

Orbit: fitted to the 106 Gaia and 7 DECam detections (decam_orbit.py -> candidate_gaia_decam.json).
(top) one stamp per night and band, 24", north up, east left, resampled from the CP image with its WCS (two frames
      averaged where a night has two in one band); line: the orbit's path seen from CTIO over +-14 h; ring: the
      predicted place at mid-exposure;
(middle) the track on the sky 2013-2020 as seen from the Earth's centre, Gaia detections (dots), DECam detections
      (diamonds), each stamp tied to its place; background: the Gaia DR4 catalogue drawn as an image, as in gaia_field
      (plot_gaia_field.render_wide: G flux summed per pixel, asinh stretch), not a photograph; overlays outlined in black;
(bottom) offsets of every detection from the orbit.
Dark mode as gaia_field. Gaia #338ced, DECam #00b894 (dataviz validator: all checks pass on #191919; tritan 6.9, so
the series also differ in marker shape and are labelled directly).

    python plot_decam_orbit.py OUT_DIR
"""
import json, math, sys, warnings
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from scipy.ndimage import map_coordinates

import tno_common as C
from tno_common import G
import plot_candidate as PC
import decam_orbit as DO
import plot_gaia_field as F  # the catalogue drawn as an image (background of the sky panel)

warnings.simplefilter("ignore")
GAIA, DECAM, INK, INK2, SURF, GRID = "#338ced", "#00b894", "#efefef", "#9c9c9c", "#191919", "#303030"
HALF, PIX = 12.0, 0.15  # arcsec
# ordered by right ascension, east (left) to west, like the sky panel below, so the ties do not cross
GROUPS = [("2019-02-19", "r"), ("2018-08-04", "r"), ("2018-08-04", "g"), ("2018-08-01", "Y"), ("2013-04-21", "r")]


def untangent(ra0, dec0, xi, eta):
    """Gnomonic inverse: offsets east/north (arcsec) about (ra0, dec0) -> ra, dec (deg)."""
    x, y = np.radians(np.asarray(xi) / 3600), np.radians(np.asarray(eta) / 3600)
    a0, d0 = math.radians(ra0), math.radians(dec0)
    rho = np.hypot(x, y)
    c = np.arctan(rho)
    rho = np.where(rho == 0, 1e-20, rho)
    dec = np.arcsin(np.cos(c) * math.sin(d0) + y * np.sin(c) * math.cos(d0) / rho)
    ra = a0 + np.arctan2(x * np.sin(c), rho * math.cos(d0) * np.cos(c) - y * math.sin(d0) * np.sin(c))
    return np.degrees(ra) % 360, np.degrees(dec)


def stamp(files_ccd, ra0, dec0):
    g = np.arange(-HALF, HALF + 1e-9, PIX)
    xi, eta = np.meshgrid(g, g)
    ra, dec = untangent(ra0, dec0, xi.ravel(), eta.ravel())
    out = []
    for f, ccd in files_ccd:
        with fits.open(DO.IMG / f) as h:
            w = WCS(h[ccd].header)
            x, y = w.all_world2pix(ra, dec, 0)
            data = h[ccd].data.astype(float)
        out.append(map_coordinates(data, [y, x], order=1, cval=np.nan).reshape(xi.shape))
    return np.nanmean(out, axis=0)


def main(out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import ConnectionPatch, Rectangle
    import matplotlib.patheffects as pe
    halo = [pe.withStroke(linewidth=2.6, foreground="black")]  # overlays stay legible on the star field
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK2})

    sol = json.loads((C.ROOT / "candidate_gaia_decam.json").read_text())
    fit = sol["gaia_decam"]
    st, t0 = np.array(fit["state"]), fit["t0_tcb"]
    dec_obs = sol["decam"]
    chk = {r["file"]: r for r in json.load(open(DO.EXT / "decam_check.json"))}
    cf = json.loads((C.ROOT / "candidate_full.json").read_text())
    ob = dict(cf, state=list(st), t0_tcb=t0)

    fig = plt.figure(figsize=(13, 11.6), dpi=200)
    fig.patch.set_facecolor(SURF)
    gs = fig.add_gridspec(3, 5, height_ratios=[1.0, 1.75, 0.8], left=0.06, right=0.985, top=0.885, bottom=0.055,
                          hspace=0.3, wspace=0.08)

    # middle: the track
    ax = fig.add_subplot(gs[1, :])
    ax.set_facecolor("black")
    jd = np.arange(Time("2013-01-15").jd, Time("2020-03-01").jd, 1.0)
    rp, dp = PC._geocentric_path(ob, jd)
    ax.plot(rp, dp, color=GAIA, linewidth=0.9, zorder=1, path_effects=halo)
    ax.plot(cf["ra"], cf["dec"], "o", ms=3.4, color=GAIA, mec="black", mew=0.6, zorder=2)
    dra, ddec = [d["ra"] for d in dec_obs], [d["dec"] for d in dec_obs]
    ax.plot(dra, ddec, "D", ms=7, color=DECAM, mec="black", mew=0.9, zorder=3)
    for yr in range(2013, 2021):
        jj = Time(f"{yr}-01-01").jd
        if jd[0] <= jj <= jd[-1]:
            r_, d_ = PC._geocentric_path(ob, np.array([jj]))
            ax.plot(r_, d_, "|", ms=7, mew=1.2, color=INK, zorder=2, path_effects=halo)
            ax.annotate(str(yr), (float(r_[0]), float(d_[0])), xytext=(0, -13), textcoords="offset points", fontsize=7.5,
                        color=INK, ha="center", path_effects=halo)
    cosd = math.cos(math.radians(-56))
    ax.set_xlim(222.0, 205.0)
    ax.set_ylim(-59.6, -52.4)
    ax.set_aspect(1 / cosd, adjustable="datalim")  # widen the RA range to fill the row
    ax.apply_aspect()  # after the data are plotted: the final limits, for the background
    (ra_hi, ra_lo), (dec_lo, dec_hi) = ax.get_xlim(), ax.get_ylim()
    bg_img, nsrc = F.render_wide(ra_lo, ra_hi, dec_lo, dec_hi, (0.012 / cosd, 0.012))
    ax.imshow(F.stretch(bg_img, soft=3.0, hi_pct=99.8, lo_pct=25), origin="lower", extent=[ra_lo, ra_hi, dec_lo, dec_hi],
              cmap="gray", vmin=0, vmax=1, interpolation="lanczos", aspect=1 / cosd, zorder=0)
    ax.set_xlim(ra_hi, ra_lo)
    ax.set_ylim(dec_lo, dec_hi)
    ax.add_patch(Rectangle((0.69, 0.035), 0.297, 0.18, transform=ax.transAxes, fc="black", ec=GRID, lw=0.6, alpha=0.75,
                           zorder=4))
    for k_, (lab, mk, col, ms_) in enumerate([("Orbit, seen from Earth (loops: the Earth's year)", None, GAIA, 0),
                                               ("DECam detections (7, on 4 nights)", "D", DECAM, 6),
                                               ("Gaia detections (106)", "o", GAIA, 4)]):
        yy = 0.16 - 0.055 * k_
        if mk is None:
            ax.plot([0.700, 0.722], [yy + 0.012, yy + 0.012], color=col, lw=1.0, transform=ax.transAxes, zorder=5)
        else:
            ax.plot([0.711], [yy + 0.012], mk, ms=ms_, color=col, mec="black", transform=ax.transAxes, zorder=5)
        ax.text(0.73, yy, lab, transform=ax.transAxes, color=INK, fontsize=8.5, va="bottom", zorder=5)
    ax.text(0.012, 0.035, f"Background: {nsrc / 1e6:.0f} million Gaia DR4 catalogue sources drawn as an image\n"
            "(G flux, asinh stretch), not a photograph", transform=ax.transAxes, color=INK, fontsize=7.8, va="bottom",
            zorder=5, bbox=dict(boxstyle="square,pad=0.35", fc="black", ec=GRID, lw=0.6, alpha=0.75))
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.set_xlabel("Right ascension (deg)", fontsize=8.5)
    ax.set_ylabel("Declination (deg)", fontsize=8.5)

    # top: stamps
    for k, (night, band) in enumerate(GROUPS):
        mem = [i for i, d in enumerate(dec_obs) if d["utc"].startswith(night) and d["band"] == band]
        files = [(dec_obs[i]["file"], dec_obs[i]["ccd"]) for i in mem]
        tm = Time([dec_obs[i]["utc"] for i in mem], scale="utc")
        tmid = Time(np.mean(tm.mjd), format="mjd", scale="utc")
        tcb = DO.tdb_to_tcb(np.array([tmid.tdb.jd]))
        p = DO.predict_from(st, t0, tcb, DO.ctio_bary(Time([tmid.isot], scale="utc")))
        ra0, dec0 = (float(np.ravel(v)[0]) for v in G.vec_to_radec(p))
        img = stamp(files, ra0, dec0)
        bg = np.nanmedian(img)
        nz = 1.4826 * np.nanmedian(np.abs(img - bg))
        a = np.arcsinh((img - bg) / (2.5 * nz))
        lo, hi = np.nanpercentile(a, [3, 99.6])
        sa = fig.add_subplot(gs[0, k])
        sa.imshow(a, origin="lower", cmap="gray", vmin=lo, vmax=hi, extent=[-HALF, HALF, -HALF, HALF], interpolation="nearest")
        sa.set_xlim(HALF, -HALF)  # east left
        ts = Time(tmid.mjd + np.linspace(-14, 14, 57) / 24, format="mjd", scale="utc")
        pp = DO.predict_from(st, t0, DO.tdb_to_tcb(ts.tdb.jd), DO.ctio_bary(ts))
        xy = G.tangent_plane(pp, G.radec_to_vec(ra0, dec0))
        sa.plot(xy[:, 0], xy[:, 1], color=GAIA, linewidth=0.8, alpha=0.9)
        sa.annotate("", xy=xy[-1], xytext=xy[-6], arrowprops=dict(arrowstyle="-|>", color=GAIA, lw=0.8, mutation_scale=8))
        sa.add_patch(plt.Circle((0, 0), 1.6, fill=False, color=DECAM, linewidth=1.2))
        sa.set_facecolor("black")
        sa.set_xlim(HALF, -HALF)
        sa.set_ylim(-HALF, HALF)
        sa.set_aspect("equal")
        sa.set_xticks([]); sa.set_yticks([])
        for s in sa.spines.values():
            s.set_color(DECAM)
            s.set_linewidth(0.8)
        nfr = len(mem)
        exp = dec_obs[mem[0]]["exptime"]
        offs = [fit["decam_offsets"][i] for i in mem]
        snr = [chk[dec_obs[i]["file"]]["snr"] for i in mem]
        sa.set_title(f"{night}  {band}, {nfr} x {exp:.0f} s" if nfr > 1 else f"{night}  {band}, {exp:.0f} s",
                     fontsize=8.8, loc="left", color=INK)
        sa.text(0.04, 0.04, f"off orbit {max(offs):.2f}″\nS/N {min(snr):.0f}" + (f"-{max(snr):.0f}" if nfr > 1 else ""),
                transform=sa.transAxes, fontsize=7.5, color=INK, va="bottom",
                bbox=dict(boxstyle="square,pad=0.25", fc="black", ec="none", alpha=0.7))
        sa.plot([-HALF + 1.5, -HALF + 6.5], [HALF - 1.6, HALF - 1.6], color=INK, lw=1.0)
        sa.text(-HALF + 4, HALF - 2.4, "5″", fontsize=7, color=INK, ha="center", va="top")
        con = ConnectionPatch(xyA=(0.5, 0.0), coordsA=sa.transAxes, xyB=(np.mean([dec_obs[i]["ra"] for i in mem]),
                              np.mean([dec_obs[i]["dec"] for i in mem])), coordsB=ax.transData, color=DECAM, lw=0.8,
                              shrinkB=5, zorder=3, path_effects=[pe.withStroke(linewidth=2.2, foreground="black")])
        fig.add_artist(con)

    # bottom: offsets from the orbit
    rx = fig.add_subplot(gs[2, :])
    rx.set_facecolor(SURF)
    tg = Time(G.tcb_to_tdb_jd(np.array(cf["tcb"])), format="jd", scale="tdb").decimalyear
    og, _ = G.gaia_state(G.tcb_to_tdb_jd(np.array(cf["tcb"])))
    e1, n1 = DO.en_offsets(DO.predict_from(st, t0, np.array(cf["tcb"]), og), G.radec_to_vec(np.array(cf["ra"]), np.array(cf["dec"])))
    rx.plot(tg, np.hypot(e1, n1), "o", ms=3.2, color=GAIA, mec=SURF, mew=0.4)
    td = Time([d["utc"] for d in dec_obs], scale="utc").decimalyear
    rx.plot(td, fit["decam_offsets"], "D", ms=6, color=DECAM, mec=SURF, mew=0.9)
    rx.set_xlim(2012.9, 2020.3)
    rx.set_ylim(0, 0.3)
    rx.grid(True, color=GRID, linewidth=0.5)
    rx.set_axisbelow(True)
    for s in rx.spines.values():
        s.set_color(GRID)
    rx.tick_params(colors=INK2, labelsize=8)
    rx.set_ylabel("Offset from orbit (″)", fontsize=8.5)
    rx.set_xlabel("Year", fontsize=8.5)
    rx.plot([2013.03], [0.263], "D", ms=6, color=DECAM, mec=SURF)
    rx.text(2013.12, 0.255, "DECam", color=INK, fontsize=8.5)
    rx.plot([2014.83], [0.263], "o", ms=4, color=GAIA, mec=SURF)
    rx.text(2014.9, 0.255, "Gaia (2014.75-2020.0)", color=INK, fontsize=8.5)
    rx.text(2020.25, 0.255, f"rms: Gaia {fit['rms_gaia']:.3f}″, DECam {np.sqrt(np.mean(np.square(fit['decam_offsets']))):.3f}″",
            color=INK2, fontsize=8, ha="right")

    el = fit["elements"]
    fig.text(0.06, 0.955, "The candidate's DECam images lined up with its orbit", fontsize=14, weight="bold", color=INK)
    fig.text(0.06, 0.93, f"One orbit through 106 Gaia and 7 DECam detections, April 2013 to January 2020: a = {el['a_au']:.3f} au, "
             f"e = {el['e']:.4f}, i = {el['i_deg']:.2f}°.", fontsize=8.8, color=INK2)
    fig.text(0.06, 0.912, "Stamps, ordered east to west as on the sky below: 24″, north up, east left; blue line: the orbit's path over ±14 h, arrow: direction "
             "of motion; green ring: its place at mid-exposure.", fontsize=8.8, color=INK2)
    out = Path(out_dir)
    for e in ("png", "pdf"):
        fig.savefig(out / f"decam_orbit.{e}", facecolor=SURF)
    print(out / "decam_orbit.png")


if __name__ == "__main__":
    main(sys.argv[1])
