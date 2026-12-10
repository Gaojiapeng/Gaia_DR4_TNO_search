#!/usr/bin/env python3
"""Figure: the Gaia DR4 TNO candidate on the Gaia sky (2026-12-03).

Gaia DR4 does release pixel data, but none of it shows the candidate. Epoch images (the CCD windows of each transit:
1-D strips for G > 16, plus a small 2-D sky-mapper window) and residual images are filed under catalogued sources.
Full-frame images exist only for nine crowded fields; the nearest, omega Cen, is 7.1 deg from the track. So the
background is the Gaia DR4 catalogue itself (a local copy of AllSourceAstrometry, 2.25e9
sources): every source in the field drawn at its Gaia position with its G flux, asinh-stretched. Wide field: fluxes summed per pixel. Close-ups: a Gaussian spot per source (display width, not
Gaia's PSF). The candidate is not in the catalogue (it moves; the catalogue holds sources that repeat at one place), so
there is no Gaia image of it; its Gaia on-board detections (time, position and on-board G, no pixels) are drawn the
same way as the catalogue sources, a spot at their position with their on-board G flux, and ringed. A close-up holds
all detections of one visit (up to ~2 days), so the spots are the object at different times, not one exposure.
(top) the field along the track, 2014-2027: fitted orbit in the Gaia years, prediction to 2027, all 106 detections,
      the predicted place on 2026-12-03, the four close-ups numbered;
(1-4) the visit with most detections in each quarter of the mission, box sized to the visit's motion (60-200"), north
      up, east left: the detections (spots in rings), the fitted orbit for 12 h before and after the visit (not across
      it, where it would hide the spots), an arrow beside the track for the direction of motion, the nearest catalogue
      source.
Dark mode (dataviz skill palette): accent #338ced on black, validated (contrast >= 3:1); text #efefef / #9c9c9c.

    python plot_gaia_field.py OUT_DIR
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

import tno_common as C
from tno_common import G
import tno_verify as V
import plot_candidate as PC

ACC, INK, INK2, SURF, GRIDD = "#338ced", "#efefef", "#9c9c9c", "#191919", "#303030"
CAT = C.DR4ROOT / "catalogue"
SH = 2 * (16 - 3)  # catalogue keys: nested HEALPix at nside 2^16; an nside-8 region spans q << SH .. (q + 1) << SH


def _arrays():
    return (np.load(CAT / "key.npy", mmap_mode="r"), np.load(CAT / "ra.npy", mmap_mode="r"),
            np.load(CAT / "dec.npy", mmap_mode="r"), np.load(CAT / "g.npy", mmap_mode="r"))


def render_wide(ra_lo, ra_hi, dec_lo, dec_hi, pix_deg):
    """Summed G flux of all catalogue sources per (RA, Dec) pixel."""
    import healpy as hp

    key, ra, dec, g = _arrays()
    nx = int(math.ceil((ra_hi - ra_lo) / pix_deg[0]))
    ny = int(math.ceil((dec_hi - dec_lo) / pix_deg[1]))
    img = np.zeros(ny * nx)
    rr, dd = np.meshgrid(np.linspace(ra_lo, ra_hi, 80), np.linspace(dec_lo, dec_hi, 40))
    regs = sorted(set(hp.ang2pix(8, rr.ravel(), dd.ravel(), nest=True, lonlat=True).tolist()))
    n = 0
    for q in regs:
        a0, a1 = int(np.searchsorted(key, q << SH)), int(np.searchsorted(key, (q + 1) << SH))
        for b0 in range(a0, a1, 20_000_000):
            b1 = min(a1, b0 + 20_000_000)
            r_, d_, g_ = np.asarray(ra[b0:b1]), np.asarray(dec[b0:b1]), np.asarray(g[b0:b1], np.float64)
            m = (r_ >= ra_lo) & (r_ < ra_hi) & (d_ >= dec_lo) & (d_ < dec_hi) & np.isfinite(g_)
            ix = ((r_[m] - ra_lo) / pix_deg[0]).astype(np.int64)
            iy = ((d_[m] - dec_lo) / pix_deg[1]).astype(np.int64)
            img += np.bincount(iy * nx + ix, weights=10 ** (-0.4 * (g_[m] - 20)), minlength=ny * nx)
            n += int(m.sum())
    return img.reshape(ny, nx), n


def sources_near(ra0, dec0, radius_arcsec):
    """Catalogue sources within radius of (ra0, dec0): ra, dec, g."""
    import healpy as hp

    key, ra, dec, g = _arrays()
    pix = np.sort(hp.query_disc(2**16, G.radec_to_vec(ra0, dec0), math.radians(radius_arcsec / 3600), inclusive=True,
                                nest=True))
    cut = np.flatnonzero(np.diff(pix) > 1) + 1
    out = []
    for blk in np.split(pix, cut):  # contiguous pixel ranges -> contiguous rows
        a0, a1 = int(np.searchsorted(key, blk[0])), int(np.searchsorted(key, blk[-1] + 1))
        if a1 > a0:
            out.append((np.asarray(ra[a0:a1]), np.asarray(dec[a0:a1]), np.asarray(g[a0:a1], np.float64)))
    if not out:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    r_, d_, g_ = (np.concatenate([o[k] for o in out]) for k in range(3))
    sep = np.degrees(np.arccos(np.clip(G.radec_to_vec(r_, d_) @ G.radec_to_vec(ra0, dec0), -1, 1))) * 3600
    m = (sep <= radius_arcsec) & np.isfinite(g_)
    return r_[m], d_[m], g_[m]


def add_spots(img, xy, g_, half, pix, sigma):
    """Add a Gaussian spot of G flux at each tangent-plane position (arcsec) to img, a (2 half)" box."""
    n = img.shape[0]
    ax_ = (np.arange(n) + 0.5) * pix - half
    w = int(math.ceil(4 * sigma / pix))
    for (x, y), gg in zip(xy, g_):
        ix, iy = int((x + half) / pix), int((y + half) / pix)
        i0, i1, j0, j1 = max(0, ix - w), min(n, ix + w + 1), max(0, iy - w), min(n, iy + w + 1)
        if i0 >= i1 or j0 >= j1:
            continue
        gx = np.exp(-0.5 * ((ax_[i0:i1] - x) / sigma) ** 2)
        gy = np.exp(-0.5 * ((ax_[j0:j1] - y) / sigma) ** 2)
        img[j0:j1, i0:i1] += 10 ** (-0.4 * (gg - 20)) * np.outer(gy, gx)
    return img


def render_cutout(ra0, dec0, half, pix, sigma):
    """Gaussian spots of the catalogue sources in a (2 half)" box about (ra0, dec0), tangent plane, east to the left."""
    r_, d_, g_ = sources_near(ra0, dec0, half * 1.5)
    c = G.radec_to_vec(ra0, dec0)
    xy = G.tangent_plane(G.radec_to_vec(r_, d_), c)
    n = int(round(2 * half / pix))
    img = add_spots(np.zeros((n, n)), xy, g_, half, pix, sigma)
    return img, xy, g_


def stretch(img, soft, hi_pct=99.7, lo_pct=None):
    """asinh stretch; lo_pct sets the black point (the wide field: a dark sky between the star clouds)."""
    s = np.arcsinh(img / soft)
    vmax = np.percentile(s[s > 0], hi_pct) if (s > 0).any() else 1.0
    vmin = np.percentile(s, lo_pct) if lo_pct is not None else 0.0
    return np.clip((s - vmin) / max(vmax - vmin, 1e-12), 0, 1)


def main(out_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from astropy.time import Time

    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK2, "axes.titlecolor": INK})
    ob, _ = PC._candidate_full()  # the orbit refitted to all its detections (candidate_full_record.py)
    det = PC._detections(ob)  # ra, dec, tcb (days since J2010), time-sorted: all 106
    gdet = np.asarray(ob["g_all"], float)  # their on-board G, same order
    st, t0 = np.array(ob["state"]), ob["t0_tcb"]

    fig = plt.figure(figsize=(13, 10.6), dpi=200)
    fig.patch.set_facecolor(SURF)
    gs = fig.add_gridspec(2, 4, height_ratios=[2.15, 1.0], left=0.055, right=0.985, top=0.857, bottom=0.05,
                          hspace=0.16, wspace=0.08)

    # wide field
    ra_lo, ra_hi, dec_lo, dec_hi = 203.5, 240.5, -65.8, -51.5
    cosd = math.cos(math.radians(-58.6))
    pix = (0.012 / cosd, 0.012)
    img, nsrc = render_wide(ra_lo, ra_hi, dec_lo, dec_hi, pix)
    ax = fig.add_subplot(gs[0, :])
    ax.set_facecolor("black")
    ax.imshow(stretch(img, soft=3.0, hi_pct=99.8, lo_pct=25), origin="lower", extent=[ra_lo, ra_hi, dec_lo, dec_hi], cmap="gray", vmin=0, vmax=1,
              interpolation="lanczos", aspect=1 / cosd)
    jd_g = np.arange(Time("2014-07-25").jd, Time("2020-01-20").jd, 1.0)
    jd_p = np.arange(Time("2020-01-20").jd, Time("2027-08-01").jd, 1.0)
    rg, dg = PC._geocentric_path(ob, jd_g)
    rp, dp_ = PC._geocentric_path(ob, jd_p)
    import matplotlib.patheffects as pe

    halo = [pe.withStroke(linewidth=2.6, foreground="black")]  # a dark outline: the overlays stay legible on the star field
    ax.plot(rp, dp_, color=ACC, linewidth=1.0, linestyle=(0, (4, 3)), label="Orbit 2020–2027 (predicted)", path_effects=halo)
    ax.plot(rg, dg, color=ACC, linewidth=1.0, label="Orbit 2014–2020 (fitted, Gaia years)", path_effects=halo)
    ax.plot(det[:, 0], det[:, 1], "o", ms=4.5, color=ACC, mec="black", mew=0.6, zorder=3, label=f"Gaia detections ({len(det)})")
    rn, dn = PC._geocentric_path(ob, np.array([Time(PC.NOW, scale="tdb").jd]))
    ax.plot(rn, dn, "D", ms=6.5, color=ACC, mec="black", mew=0.7, zorder=4, label="Predicted place, 3 Dec 2026")
    ax.annotate(f"3 Dec 2026\nRA {float(rn[0]):.3f}°, Dec {float(dn[0]):.3f}°", (float(rn[0]), float(dn[0])),
                xytext=(239.6, -63.6), textcoords="data", fontsize=8, color=INK, ha="left", va="top",
                bbox=dict(boxstyle="square,pad=0.25", fc="black", ec="none", alpha=0.7),
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.8, shrinkB=4))

    # visits for the close-ups: >= 2 detections, spread in time
    vis = np.cumsum(np.r_[0, np.diff(det[:, 2]) > 0.5])
    vids = np.unique(vis)
    vt = np.array([det[vis == v, 2].mean() for v in vids])
    vn = np.array([(vis == v).sum() for v in vids])
    edges = np.quantile(vt, [0, 0.25, 0.5, 0.75, 1.0])
    pick = []
    for qq in range(4):  # the visit with most detections in each quarter of the mission
        sel = np.flatnonzero((vt >= edges[qq]) & (vt <= edges[qq + 1]) & (vn >= 2))
        if len(sel):
            pick.append(int(vids[sel[np.argmax(vn[sel])]]))
    pick = sorted(set(pick))
    for n_, v in enumerate(pick):
        m = vis == v
        ax.annotate(str(n_ + 1), (det[m, 0].mean(), det[m, 1].mean()), xytext=(-12, 10), textcoords="offset points",
                    fontsize=9, color=INK, weight="bold", ha="center",
                    bbox=dict(boxstyle="circle,pad=0.2", fc="black", ec=INK2, lw=0.6, alpha=0.8))
    ax.set_xlim(ra_hi, ra_lo)
    ax.set_ylim(dec_lo, dec_hi)
    for s in ax.spines.values():
        s.set_color(GRIDD)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.set_xlabel("Right ascension (deg)", fontsize=8.5)
    ax.set_ylabel("Declination (deg)", fontsize=8.5)
    leg = ax.legend(loc="upper left", frameon=True, fontsize=7.8, labelcolor=INK, facecolor="black", edgecolor=GRIDD,
                    framealpha=0.7)
    ax.set_title(f"The field along the track, 2014–2027: {nsrc / 1e6:.0f} million Gaia DR4 catalogue sources",
                 fontsize=10, loc="left")

    # close-ups
    for n_, v in enumerate(pick):
        m = np.flatnonzero(vis == v)
        ra0, dec0 = det[m, 0].mean(), det[m, 1].mean()
        ext = float(np.max(np.hypot(*G.tangent_plane(G.radec_to_vec(det[m, 0], det[m, 1]), G.radec_to_vec(ra0, dec0)).T)))
        half = max(30.0, math.ceil((ext + 12) / 10) * 10)  # the box fits the visit's motion
        pxs, sig, ring = 2 * half / 500, 0.28 * half / 30, 1.6 * half / 30
        bar = 10 if half <= 40 else 20
        cimg, sxy, sg = render_cutout(ra0, dec0, half, pxs, sig)
        c = G.radec_to_vec(ra0, dec0)
        dxy = G.tangent_plane(G.radec_to_vec(det[m, 0], det[m, 1]), c)
        cimg = add_spots(cimg, dxy, gdet[m], half, pxs, sig)  # the detections, drawn like the catalogue sources
        ax = fig.add_subplot(gs[1, n_])
        ax.set_facecolor("black")
        ax.imshow(stretch(cimg, soft=0.05, hi_pct=99.9), origin="lower", extent=[-half, half, -half, half], cmap="gray",
                  vmin=0, vmax=1, interpolation="nearest")
        # the fitted orbit 12 h before the first and after the last detection only: a line through the spots hides them
        for ta, tb in ((det[m, 2].min() - 0.5, det[m, 2].min()), (det[m, 2].max(), det[m, 2].max() + 0.5)):
            pp, _ = V.predict(st, t0, np.linspace(ta, tb, 30))
            pxy = G.tangent_plane(pp, c)
            ax.plot(pxy[:, 0], pxy[:, 1], color=ACC, linewidth=0.7, alpha=0.9)
        for (x, y) in dxy:
            ax.add_patch(plt.Circle((x, y), ring, fill=False, color=ACC, linewidth=0.9))
        if len(dxy) >= 2:  # direction of motion: an arrow beside the chain of rings, first to last
            u_ = (dxy[-1] - dxy[0]) / np.hypot(*(dxy[-1] - dxy[0]))
            off = 2.4 * ring * np.array([-u_[1], u_[0]])
            ax.annotate("", xy=dxy[-1] + off, xytext=dxy[0] + off,
                        arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.7, shrinkA=0, shrinkB=0, mutation_scale=7))
        # nearest catalogue source to the detections
        dmin = np.min(np.hypot(*(sxy[:, None, :] - dxy[None, :, :]).transpose(2, 0, 1)), axis=0) if len(sxy) else np.array([np.inf])
        when = Time(G.tcb_to_tdb_jd(np.array([det[m[0], 2]]))[0], format="jd", scale="tdb").utc.iso[:16]
        hrs = (det[m, 2].max() - det[m, 2].min()) * 24
        ax.set_xlim(half, -half)
        ax.set_ylim(-half, half)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(GRIDD)
        ax.set_title(f"({n_ + 1}) {when} UT, {2 * half:.0f}″ box", fontsize=8.5, loc="left")
        ax.text(0.03, 0.04, f"{len(m)} detections over {hrs:.1f} h, G {gdet[m].min():.1f}–{gdet[m].max():.1f}\n"
                f"nearest catalogue source: median {np.median(dmin):.1f}″, closest {dmin.min():.1f}″",
                transform=ax.transAxes, fontsize=7.3, color=INK, va="bottom",
                bbox=dict(boxstyle="square,pad=0.25", fc="black", ec="none", alpha=0.65))
        f_ = half / 30  # scale bar (east left)
        ax.plot([-half + 4 * f_, -half + 4 * f_ + bar], [half - 4 * f_, half - 4 * f_], color=INK, linewidth=1.0)
        ax.text(-half + 4 * f_ + bar / 2, half - 6.5 * f_, f"{bar}″", fontsize=7, color=INK, ha="center", va="top",
                bbox=dict(boxstyle="square,pad=0.15", fc="black", ec="none", alpha=0.7))
    fig.text(0.055, 0.958, "The Gaia DR4 TNO candidate on the Gaia sky", fontsize=14, color=INK, weight="bold")
    fig.text(0.055, 0.937, "Not a photograph: the Gaia DR4 catalogue drawn as an image, each source a spot at its Gaia position and "
             "G flux (asinh stretch). The candidate moves, so it is not in the catalogue,", fontsize=8.5, color=INK2)
    fig.text(0.055, 0.921, "and no DR4 pixel data show it (epoch images are filed under catalogued sources; full-frame images cover "
             "only nine crowded fields, the nearest 7° away).", fontsize=8.5, color=INK2)
    fig.text(0.055, 0.905, f"Its {len(det)} Gaia detections (time, position, on-board G) are drawn the same way. Close-ups: all "
             "detections of one visit (spots in rings, at different times); the visit with most detections in each quarter",
             fontsize=8.5, color=INK2)
    fig.text(0.055, 0.889, "of the mission, box sized to its motion, north up, east left; line: the fitted orbit before and after the "
             "visit; arrow: direction of motion.", fontsize=8.5, color=INK2)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"gaia_field.{ext}", facecolor=SURF)
    print(out / "gaia_field.png", nsrc)


if __name__ == "__main__":
    main(sys.argv[1])
