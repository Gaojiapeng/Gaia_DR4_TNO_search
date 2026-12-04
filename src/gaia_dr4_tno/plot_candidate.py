#!/usr/bin/env python3
"""Figure of the Gaia DR4 TNO search's new candidate (2026-12-03).

(a) all 40 objects with orbits, galactic coordinates: known TNOs in grey, the candidate in the accent, the Milky Way band
    (|b| < 10 deg) and the ecliptic for context;
(b) the candidate's sky track: Gaia detections, the fitted orbit 2014-2020 and its prediction to 2027, the predicted
    place on 2026-12-03, the galactic plane;
(c) residuals of each detection to the fitted orbit;
(d) inclination against semimajor axis (barycentric osculating) of the 40 objects.
Colours: one accent (#257de0) for the candidate, de-emphasis grey (#8a8a8a) for the known objects (validated with the
dataviz skill's validator: contrast >= 3:1, all-pairs CVD dE 15.6, normal-vision 17.6). Inputs $GAIA_TNO_ROOT
objects.json and known_match.json. The table view is RESULTS.md.

    python plot_candidate.py OUT_DIR
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

import tno_common as C
from tno_common import G
import tno_verify as V

ACCENT, GREY = "#257de0", "#8a8a8a"
INK, INK2, GRID, AXIS, WASH = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#efefef"
NOW = "2026-12-03"


def _candidate():
    full = json.loads((C.ROOT / "objects.json").read_text())["objects"]
    km = {round(o["ra_t0"], 4): o for o in json.loads((C.ROOT / "known_match.json").read_text())["objects"]}
    known = [(o, km[round(o["ra_t0"], 4)]["known"]) for o in full]
    new = [o for o, k in known if not k]
    return new[0], known


def _candidate_full():
    """The candidate with its orbit refitted to all its Gaia detections (candidate_full_record.py: 106 in 37 visits),
    and those detections (ob["det"]: RA, Dec, TCB days since J2010; ob["g_all"])."""
    ob, objs = _candidate()
    f = C.ROOT / "candidate_full.json"
    if not f.exists():
        return ob, objs
    d = json.loads(f.read_text())
    ob = dict(ob, state=d["state"], t0_tcb=d["t0_tcb"], visits=d["summary"]["visits"], arc_yr=d["summary"]["arc_yr"])
    a, e, i = V.elements(np.array(d["state"]))
    o = np.argsort(d["tcb"])
    ob.update(a_au=round(a, 2), e=round(e, 3), i_deg=round(i, 2), det=np.stack([d["ra"], d["dec"], d["tcb"]], 1)[o],
              g_all=np.array(d["g"])[o], g_med=round(float(np.median(d["g"])), 2))
    return ob, objs


def _detections(ob):
    import pyarrow.parquet as pq

    if "det" in ob:  # the full set (candidate_full.json)
        return ob["det"]

    ids = np.array(ob["det_ids"], dtype=np.int64)
    parts = []
    for q in np.unique(ids >> 32):
        t = pq.read_table(C.P2 / "moving" / f"region_{q:03d}.parquet", columns=["ra_low_precision", "dec_low_precision", "tcb"])
        r_ = ids[(ids >> 32) == q] & 0xFFFFFFFF
        parts.append(np.stack([t["ra_low_precision"].to_numpy()[r_], t["dec_low_precision"].to_numpy()[r_], t["tcb"].to_numpy()[r_]], 1))
    d = np.concatenate(parts).astype(float)
    return d[np.argsort(d[:, 2])]


def _geocentric_path(ob, dates_tdb_jd):
    """Apparent places from Earth (astropy built-in ephemeris) along the fitted two-body orbit."""
    from astropy.coordinates import get_body_barycentric
    from astropy.time import Time

    st, t0 = np.array(ob["state"]), ob["t0_tcb"]
    t = Time(dates_tdb_jd, format="jd", scale="tdb")
    e = get_body_barycentric("earth", t, ephemeris="builtin")
    e = np.stack([e.x.to_value("au"), e.y.to_value("au"), e.z.to_value("au")], -1)
    tcb = dates_tdb_jd - 2455197.5
    x = V.propagate(st[:3], st[3:], tcb - t0)
    x = V.propagate(st[:3], st[3:], tcb - np.linalg.norm(x - e, axis=1) / 173.1446326742403 - t0)
    d = x - e
    return G.vec_to_radec(d / np.linalg.norm(d, axis=1, keepdims=True))


def _style(ax):
    for s in ax.spines.values():
        s.set_color(AXIS)
        s.set_linewidth(0.6)
    ax.tick_params(colors=INK2, labelsize=8, width=0.6, length=3)
    ax.grid(True, color=GRID, linewidth=0.5, linestyle="-")
    ax.set_axisbelow(True)


def main(out_dir):
    import healpy as hp
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from astropy.time import Time

    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK2, "axes.titlecolor": INK})
    ob, objs = _candidate_full()
    det = _detections(ob)
    pred, _ = V.predict(np.array(ob["state"]), ob["t0_tcb"], det[:, 2])
    u = G.radec_to_vec(det[:, 0], det[:, 1])
    res = np.degrees(np.arccos(np.clip((pred * u).sum(1), -1, 1))) * 3600
    yr = 2010 + det[:, 2] / 365.25

    fig = plt.figure(figsize=(12, 9.2), dpi=200)
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(2, 2, left=0.05, right=0.97, top=0.845, bottom=0.07, hspace=0.32, wspace=0.18)

    # (a) all-sky, galactic coordinates, l increasing to the left
    ax = fig.add_subplot(gs[0, 0], projection="mollweide")
    rot = hp.Rotator(coord=["C", "G"])
    to_x = lambda l: -np.radians(((np.asarray(l) + 180) % 360) - 180)  # noqa: E731
    xx = np.linspace(-np.pi, np.pi, 200)
    ax.fill_between(xx, np.radians(-10), np.radians(10), color=WASH, linewidth=0, zorder=0)
    lam = np.linspace(0, 360, 721)
    el, eb = hp.Rotator(coord=["E", "G"])(lam, np.zeros_like(lam), lonlat=True)
    ex, ey = to_x(el), np.radians(eb)
    cut = np.flatnonzero(np.abs(np.diff(ex)) > np.pi) + 1
    for seg_x, seg_y in zip(np.split(ex, cut), np.split(ey, cut)):
        ax.plot(seg_x, seg_y, color=INK2, linewidth=0.7, zorder=1)
    # the candidate's orbit: one revolution of the refitted two-body orbit, directions as seen from the Sun (the
    # barycentre: within 0.01 au); the Gaia years thicker; an arrow 2020-2028 for the direction of motion
    st_c, t0_c = np.array(ob["state"]), ob["t0_tcb"]
    a_c, _, _ = V.elements(st_c)
    per = 2 * math.pi * math.sqrt(a_c**3 / V.GM_TOT)  # days

    def sky(dt):
        x = V.propagate(st_c[:3], st_c[3:], np.asarray(dt, float))
        r_, d_ = G.vec_to_radec(x / np.linalg.norm(x, axis=1, keepdims=True))
        l_, b_ = rot(r_, d_, lonlat=True)
        return to_x(l_), np.radians(b_)

    ox, oy = sky(np.linspace(0, per, 2400))
    cut = np.flatnonzero(np.abs(np.diff(ox)) > np.pi) + 1
    for k_, (sx, sy) in enumerate(zip(np.split(ox, cut), np.split(oy, cut))):
        ax.plot(sx, sy, color=ACCENT, linewidth=0.9, zorder=2,
                label=f"Candidate's orbit, one revolution (~{per / 365.25:.0f} yr)" if k_ == 0 else None)
    gx, gy = sky(np.linspace(1666.0 - t0_c, 3671.0 - t0_c, 120))  # 2014-07-25 to 2020-01-20 (TCB days since J2010)
    ax.plot(gx, gy, color=ACCENT, linewidth=2.6, solid_capstyle="round", zorder=3, label="Arc observed by Gaia, 2014–2020")
    ax_, ay_ = sky(np.array([3671.0 - t0_c, 3671.0 - t0_c + 8 * 365.25]))
    ax.annotate("", xy=(ax_[1], ay_[1]), xytext=(ax_[0], ay_[0]),
                arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=1.2, mutation_scale=9, shrinkA=0, shrinkB=0), zorder=3)
    k_lab = int(0.58 * len(ox))
    ax.annotate(f"Its orbit, inclined {ob['i_deg']:.1f}° to the ecliptic", (ox[k_lab], oy[k_lab]), xytext=(8, 8),
                textcoords="offset points", fontsize=7.5, color=INK2)
    kl, kb = rot([o["ra_t0"] for o, k in objs if k], [o["dec_t0"] for o, k in objs if k], lonlat=True)
    ax.plot(to_x(kl), np.radians(kb), "o", ms=4.5, color=GREY, mec="white", mew=0.6, zorder=2, label="Known TNOs found (39)")
    nl, nb = rot(ob["ra_t0"], ob["dec_t0"], lonlat=True)
    ax.plot(to_x(nl), np.radians(nb), "o", ms=8, color=ACCENT, mec="white", mew=0.8, zorder=3, label="New candidate")
    ax.annotate("New candidate", (to_x(nl), np.radians(nb)), xytext=(10, -16), textcoords="offset points", fontsize=8.5,
                color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    # the band's label where it collides least: farthest from the dots, the orbit, the ecliptic and the candidate's label
    obst_x = np.r_[to_x(kl), ox, ex, to_x(nl) + np.radians(np.linspace(0, 55, 12))]
    obst_y = np.r_[np.radians(kb), oy, ey, np.full(12, np.radians(nb) - np.radians(4))]
    best, best_d = None, -1.0
    for xc in np.radians(np.arange(-140, 141, 5)):
        bx = xc + np.radians(np.linspace(-44, 44, 9))
        d_ = np.min(np.hypot(bx[:, None] - obst_x[None, :], (np.radians(-2.5) - obst_y)[None, :]))
        if d_ > best_d:
            best, best_d = xc, d_
    ax.text(best, np.radians(-2.5), "Milky Way, |b| < 10°", fontsize=7.5, color=INK2, ha="center", va="center")
    ax.text(to_x(28), np.radians(-38), "Ecliptic", fontsize=7.5, color=INK2, ha="center")
    ax.set_xticks(np.radians([-120, -60, 0, 60, 120]))
    ax.set_xticklabels([])
    ax.set_yticks(np.radians([-60, -30, 0, 30, 60]))
    ax.tick_params(axis="y", labelsize=7.5, colors=INK2)
    ax.text(0.5, -0.06, "Galactic centre in the middle, longitude increasing to the left; latitude marked",
            transform=ax.transAxes, fontsize=7.5, color=INK2, ha="center")
    ax.grid(True, color=GRID, linewidth=0.5)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.33), ncol=2, frameon=False, fontsize=8, labelcolor=INK2)
    ax.set_title("(a) Where: the 40 objects found, galactic coordinates", fontsize=10, loc="left", pad=14)

    # (b) the candidate's track (RA increasing to the left, true aspect at its declination)
    ax = fig.add_subplot(gs[0, 1])
    _style(ax)
    jd_gaia = np.arange(Time("2014-07-25").jd, Time("2020-01-20").jd, 1.0)
    jd_pred = np.arange(Time("2020-01-20").jd, Time("2027-08-01").jd, 1.0)
    ra_g, dec_g = _geocentric_path(ob, jd_gaia)
    ra_p, dec_p = _geocentric_path(ob, jd_pred)
    ax.plot(ra_p, dec_p, color=ACCENT, linewidth=0.8, linestyle=(0, (4, 3)), alpha=0.9, label="Orbit 2020–2027 (predicted)")
    ax.plot(ra_g, dec_g, color=ACCENT, linewidth=0.8, label="Orbit 2014–2020 (fitted, Gaia years)")
    ax.plot(det[:, 0], det[:, 1], "o", ms=5, color=ACCENT, mec="white", mew=0.7, zorder=3, label=f"Gaia detections ({len(det)})")
    ra_n, dec_n = _geocentric_path(ob, np.array([Time(NOW, scale="tdb").jd]))
    ax.plot(ra_n, dec_n, "D", ms=6.5, color=ACCENT, mec="white", mew=0.8, zorder=4, label="Predicted place, 3 Dec 2026")
    ax.annotate(f"Predicted, 3 Dec 2026\nRA {float(ra_n[0]):.3f}°\nDec {float(dec_n[0]):.3f}°",
                (float(ra_n[0]), float(dec_n[0])), xytext=(239.8, -57.6), textcoords="data", fontsize=8, color=INK,
                ha="left", va="top", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    for y_lab in (2014, 2016, 2018, 2020):  # sparse year labels at the first detection of that year
        k = np.flatnonzero(np.floor(yr) == y_lab)
        if len(k):
            ax.annotate(str(y_lab), (det[k[0], 0], det[k[0], 1]), xytext=(-6, 9), textcoords="offset points", fontsize=8,
                        color=INK2, ha="right", bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.9))
    # the galactic plane through the panel
    ll = np.linspace(300, 330, 200)
    gra, gdec = hp.Rotator(coord=["G", "C"])(ll, np.zeros_like(ll), lonlat=True)
    gra = gra % 360
    ax.plot(gra, gdec, color=GREY, linewidth=0.8, zorder=1)
    xlo, xhi = 240.5, 203.5
    k = int(np.argmin(np.abs(gra - 239.3)))
    ax.text(239.3, gdec[k] + 0.45, "Galactic plane (b = 0°)", fontsize=7.5, color=INK2, ha="left")
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(-65.8, -51.5)  # room below the galactic plane for the legend
    ax.set_aspect(1 / math.cos(math.radians(-58)))
    ax.set_xlabel("Right ascension (deg)", fontsize=8.5)
    ax.set_ylabel("Declination (deg)", fontsize=8.5)
    ax.legend(loc="lower right", frameon=False, fontsize=7.5, labelcolor=INK2)
    ax.set_title(f"(b) What Gaia saw: {len(det)} detections, {int(yr.min())}–{int(yr.max())}, and the path to 2027",
                 fontsize=10, loc="left")

    # (c) residuals per detection
    ax = fig.add_subplot(gs[1, 0])
    _style(ax)
    ax.plot(yr, res, "o", ms=5, color=ACCENT, mec="white", mew=0.7, zorder=3)
    med = float(np.median(res))
    ax.axhline(med, color=INK2, linewidth=0.6, zorder=2)
    ax.set_xlim(2014.6, 2020.15)
    ax.set_ylim(0, 0.3)
    ax.set_xlabel("Year", fontsize=8.5)
    ax.set_ylabel("Distance from the fitted orbit (arcsec)", fontsize=8.5)
    ax.set_title("(c) Orbit fit: residual of each detection (two-body, one orbit)", fontsize=10, loc="left")
    ax.text(0.99, 0.95, f"{len(det)} detections, {ob.get('visits', '?')} visits, {(det[-1, 2] - det[0, 2]) / 365.25:.2f}-yr arc, "
            f"rms {np.sqrt(np.mean(res**2)):.3f}″; line: median {med:.3f}″", transform=ax.transAxes, fontsize=8, color=INK2, ha="right", va="top",
            bbox=dict(boxstyle="square,pad=0.2", fc="white", ec="none", alpha=0.9))

    # (d) inclination against semimajor axis
    ax = fig.add_subplot(gs[1, 1])
    _style(ax)
    ka = np.array([o["a_au"] for o, k in objs if k])
    ki = np.array([o["i_deg"] for o, k in objs if k])
    ax.plot(ka, ki, "o", ms=5, color=GREY, mec="white", mew=0.7, zorder=2, label="Known TNOs found (39)")
    ax.plot([ob["a_au"]], [ob["i_deg"]], "o", ms=8, color=ACCENT, mec="white", mew=0.8, zorder=3, label="New candidate")
    ax.annotate(f"New candidate\na = {ob['a_au']:.1f} au, e = {ob['e']:.2f}, i = {ob['i_deg']:.1f}°",
                (ob["a_au"], ob["i_deg"]), xytext=(18, 2), textcoords="offset points", fontsize=8, color=INK, va="center",
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    for o, k in objs:
        if k and "Eris" in k:
            ax.annotate("Eris", (o["a_au"], o["i_deg"]), xytext=(6, 4), textcoords="offset points", fontsize=7.5, color=INK2)
    ax.set_xscale("log")
    from matplotlib.ticker import NullFormatter
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(34, 180)
    ax.set_xticks([40, 50, 70, 100, 150])
    ax.set_xticklabels(["40", "50", "70", "100", "150"])
    ax.set_ylim(0, 50)
    ax.set_xlabel("Semimajor axis (au, barycentric)", fontsize=8.5)
    ax.set_ylabel("Inclination to the ecliptic (deg)", fontsize=8.5)
    ax.legend(loc="upper right", frameon=False, fontsize=7.5, labelcolor=INK2)
    ax.set_title("(d) Orbits of the 40 objects", fontsize=10, loc="left")

    fig.text(0.05, 0.955, "A new trans-Neptunian object candidate in Gaia DR4", fontsize=14, color=INK, weight="semibold")
    fig.text(0.05, 0.928, f"r = {ob['r_au']:.1f} au, G = {ob['g_med']:.2f} (H ≈ 4.2), a high-inclination classical orbit, in the "
             "southern Milky Way 40° from the ecliptic.", fontsize=8.5, color=INK2)
    fig.text(0.05, 0.910, f"{len(det)} Gaia detections in {ob.get('visits', '?')} visits, {int(yr.min())}–{int(yr.max())}, one orbit "
             f"(rms {np.sqrt(np.mean(res**2)):.2f}″). Not in MPC's distant-object list, JPL's TNO catalogue or the DECam candidate "
             "list (checked 3 Dec 2026).", fontsize=8.5, color=INK2)
    fig.text(0.05, 0.892, "Recovered in archival DECam images on four nights, 2013–2019, at the places the Gaia orbit "
             "predicts (decam_orbit.png).", fontsize=8.5, color=INK2)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"new_tno_candidate.{ext}", facecolor="white")
    print(out / "new_tno_candidate.png")


if __name__ == "__main__":
    main(sys.argv[1])
