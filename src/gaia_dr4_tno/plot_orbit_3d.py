#!/usr/bin/env python3
"""The candidate's orbit in 3-D among the planets, Pluto and the known Kuiper belt.

Heliocentric J2000 ecliptic coordinates (the Sun's offset from the barycentre, < 0.01 au, is ignored).
- Candidate: one revolution of the Gaia + DECam two-body orbit ($GAIA_TNO_ROOT/candidate_gaia_decam_gdr4.json), the arc
  observed from 2013-04-21 (DECam) to 2020-01-01 (Gaia) thicker, and its place on DATE.
- Planets: Earth and Jupiter-Neptune orbits sampled over one period from astropy's built-in ephemeris, places on DATE.
- Pluto and the known objects with 30 < a < 60 au: MPC Distant.txt elements, two-body (mpc_orbits.py), places on DATE.
- Parts of an orbit below the ecliptic are dashed.
Panels: (a) oblique view; (b) edge-on to the ecliptic, looking along the candidate's line of nodes, so its orbit shows
as a line at its inclination.

    python plot_orbit_3d.py OUT_DIR
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

import mpc_orbits as M
import tno_common as C
import tno_verify as V
from tno_common import G

DATE = "2026-12-04"
EPS = math.radians(23.4392911)
ACCENT, GREY, LIGHT = "#257de0", "#8a8a8a", "#c4c4c4"
INK, INK2, SUN = "#191919", "#666666", "#f2a600"
PLANETS = (("Earth", 1.0), ("Jupiter", 11.86), ("Saturn", 29.46), ("Uranus", 84.01), ("Neptune", 164.8))


def ecl(x):
    """ICRS equatorial (n, 3) -> J2000 ecliptic (n, 3)."""
    x = np.atleast_2d(x)
    return np.stack([x[:, 0], x[:, 1] * math.cos(EPS) + x[:, 2] * math.sin(EPS),
                     -x[:, 1] * math.sin(EPS) + x[:, 2] * math.cos(EPS)], 1)


def helio_planet(body, t):
    from astropy.coordinates import get_body_barycentric

    p, s = get_body_barycentric(body, t, ephemeris="builtin"), get_body_barycentric("sun", t, ephemeris="builtin")
    return ecl(np.stack([(p.x - s.x).to_value("au"), (p.y - s.y).to_value("au"), (p.z - s.z).to_value("au")], -1))


def one_body(k, i):
    return {kk: (vv[i:i + 1] if isinstance(vv, np.ndarray) else [vv[i]]) for kk, vv in k.items()}


def line_split(ax, xyz, color, lw, zorder, label=None, alpha=1.0):
    """Solid above the ecliptic, dashed below."""
    z = xyz[:, 2]
    for above in (True, False):
        m = (z >= 0) if above else (z < 0)
        seg = np.where(m[:, None], xyz, np.nan)
        ax.plot(seg[:, 0], seg[:, 1], seg[:, 2], color=color, lw=lw, ls="-" if above else (0, (3, 2)),
                zorder=zorder, alpha=alpha, label=label if above else None, solid_capstyle="round")


def main(out_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import astropy.units as u_
    from astropy.time import Time
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    now = Time(DATE, scale="utc")
    jd_now = now.tdb.jd
    tcb_now = now.tcb.jd - G.J2010

    # the candidate
    gde = json.loads((C.ROOT / "candidate_gaia_decam_gdr4.json").read_text())["gaia_decam"]
    st, t0, el = np.array(gde["state"]), gde["t0_tcb"], gde["elements"]
    per = 2 * math.pi * math.sqrt(V.elements(st)[0] ** 3 / V.GM_TOT)
    orbit = ecl(V.propagate(st[:3], st[3:], np.linspace(0, per, 2400)))
    t_arc = np.array([Time("2013-04-21", scale="utc").tcb.jd, Time("2020-01-01", scale="utc").tcb.jd]) - G.J2010
    arc = ecl(V.propagate(st[:3], st[3:], np.linspace(*t_arc, 200) - t0))
    here = ecl(V.propagate(st[:3], st[3:], np.array([tcb_now - t0])))[0]

    # planets, Pluto, known objects at 30-60 au
    pl_orb = {n: helio_planet(n.lower(), now + np.linspace(0, p, 500) * 365.25 * u_.day) for n, p in PLANETS}
    pl_now = {n: helio_planet(n.lower(), now)[0] for n, _ in PLANETS}
    k = M.known_list_mpc()
    ip = next(i for i, n in enumerate(k["name"]) if "Pluto" in n)
    kp = one_body(k, ip)
    p_per = 2 * math.pi * math.sqrt(k["a"][ip] ** 3 / M.GM_SUN)
    pluto = np.concatenate([ecl(M.kepler_positions(kp, jd_now + d)) for d in np.linspace(0, p_per, 700)])
    pluto_now = ecl(M.kepler_positions(kp, jd_now))[0]
    sel = (k["a"] > 30) & (k["a"] < 60) & (k["e"] < 1)
    kb = ecl(M.kepler_positions(k, jd_now))[sel]
    i_med = float(np.degrees(np.median(k["i"][sel])))

    fig = plt.figure(figsize=(13.5, 7.0), dpi=200)
    fig.patch.set_facecolor("white")
    fig.text(0.04, 0.955, "The candidate's orbit among the planets and the known Kuiper belt", fontsize=15,
             fontweight="bold", color=INK)
    fig.text(0.04, 0.918, f"Heliocentric, J2000 ecliptic. Candidate: Gaia + DECam orbit, a {el['a_au']:.2f} au, "
                          f"e {el['e']:.3f}, i {el['i_deg']:.1f}°, one revolution ~{per / 365.25:.0f} yr; thick: the arc "
                          f"observed 2013–2020; dot: its place on {DATE}.", fontsize=9.5, color=INK2)
    fig.text(0.04, 0.893, f"Grey dots: the {sel.sum():,} known objects with 30 < a < 60 au (MPC Distant.txt of "
                          f"2026-12-03) on {DATE}. Dashed: below the ecliptic. Shaded disc: the ecliptic plane to 50 au.",
             fontsize=9.5, color=INK2)

    views = ((0.0, 0.03, 0.54, 0.86, dict(elev=24, azim=-62), "persp", "(a) Oblique view; planets and Pluto on " + DATE),
             (0.5, 0.03, 0.5, 0.86, dict(elev=0, azim=el["node_deg"]), "ortho",
              "(b) Edge-on to the ecliptic, along the candidate's line of nodes"))
    for x0, y0, w, h, view, proj, title in views:
        ax = fig.add_axes([x0, y0, w, h], projection="3d", computed_zorder=False)
        ax.set_proj_type(proj)
        ax.view_init(**view)
        R = 50.0
        th = np.linspace(0, 2 * np.pi, 361)
        disc = [list(zip(R * np.cos(th), R * np.sin(th), np.zeros_like(th)))]
        ax.add_collection3d(Poly3DCollection(disc, facecolor="#9a9a9a", alpha=0.07, edgecolor="none", zorder=0))
        ax.plot(R * np.cos(th), R * np.sin(th), 0 * th, color=LIGHT, lw=0.8, zorder=0.5)
        ax.scatter(kb[:, 0], kb[:, 1], kb[:, 2], s=1.6, c=GREY, alpha=0.45, linewidths=0, depthshade=False, zorder=1)
        for n, _ in PLANETS:
            ax.plot(*pl_orb[n].T, color=INK2, lw=0.8 if n != "Earth" else 0.6, zorder=2)
            ax.scatter(*pl_now[n], s=12 if n != "Earth" else 4, c=INK2, depthshade=False, zorder=2.5)
        line_split(ax, pluto, GREY, 1.0, 2.2)
        ax.scatter(*pluto_now, s=12, c=GREY, depthshade=False, zorder=2.5)
        ax.scatter(0, 0, 0, s=40, c=SUN, edgecolors=INK, linewidths=0.5, depthshade=False, zorder=3)
        line_split(ax, orbit, ACCENT, 1.8, 4)
        ax.plot(*arc.T, color=ACCENT, lw=4.5, solid_capstyle="round", zorder=5)
        ax.scatter(*here, s=55, c=ACCENT, edgecolors="white", linewidths=1.0, depthshade=False, zorder=6)
        ax.set_xlim(-R, R)
        ax.set_ylim(-R, R)
        ax.set_zlim(-R * 0.62, R * 0.62)
        ax.set_box_aspect((1, 1, 0.62), zoom=1.45 if proj == "persp" else 1.35)
        ax.set_axis_off()
        ax.text2D(0.03, 0.97, title, transform=ax.transAxes, fontsize=11, fontweight="bold", color=INK, va="top")
        if proj == "persp":
            txt = dict(fontsize=8.5, color=INK2, zorder=7)
            for n in ("Jupiter", "Saturn", "Uranus", "Neptune"):
                ax.text(*(pl_now[n] * 1.0 + np.array([0, 0, 1.8])), n, ha="center", **txt)
            ax.text(*(pluto_now + np.array([0, 0, 2.2])), "Pluto", ha="center", color=GREY, fontsize=8.5, zorder=7)
            ax.text(0, 0, -4.5, "Sun", ha="center", **txt)
            from mpl_toolkits.mplot3d import proj3d

            def note(xyz, s, dxy, **kw):   # a label offset on screen, with a leader line
                x2, y2, _ = proj3d.proj_transform(*xyz, ax.get_proj())
                ax.annotate(s, xy=(x2, y2), xytext=dxy, textcoords="offset points", color=INK, zorder=8,
                            arrowprops=dict(arrowstyle="-", color=INK, lw=0.7, shrinkA=2, shrinkB=4), **kw)
            note(here, f"the candidate on {DATE}", (40, -28), fontsize=9.5, fontweight="bold", va="top")
            note(arc[len(arc) // 2], "observed 2013–2020\n(DECam, Gaia)", (-22, -34), fontsize=8.5, ha="right",
                 va="top")
        else:
            ax.text(0, 0, -6, "Sun", ha="center", fontsize=8.5, color=INK2, zorder=7)
            # the inclination: the orbit appears as a line through the Sun; annotate the angle to the ecliptic
            u = np.array([-math.sin(math.radians(el["node_deg"])), math.cos(math.radians(el["node_deg"])), 0.0])
            r_txt = 22.0
            ang = np.radians(np.linspace(0, el["i_deg"], 40))
            for sgn in (1,):
                arcx = np.outer(np.cos(ang), u * r_txt * sgn) + np.outer(np.sin(ang), [0, 0, r_txt])
                ax.plot(*arcx.T, color=INK, lw=0.9, zorder=7)
            mid = math.radians(el["i_deg"] / 2)
            ax.text(*(u * (r_txt + 4) * math.cos(mid) + np.array([0, 0, (r_txt + 4) * math.sin(mid)])),
                    f"i = {el['i_deg']:.1f}°", color=INK, fontsize=10, fontweight="bold", zorder=7)
            ax.text(*(u * -46 + np.array([0, 0, 2.5])), "ecliptic", color=INK2, fontsize=8.5, zorder=7)
            ax.text(*(u * 14 + np.array([0, 0, -30])), f"known objects at 30–60 au:\nmedian i = {i_med:.1f}°",
                    color=INK2, fontsize=8.5, zorder=7)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"orbit_3d.{ext}", facecolor="white")
    print(out / "orbit_3d.png", f"{sel.sum()} known objects at 30-60 au; period {per / 365.25:.1f} yr")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
