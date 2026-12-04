#!/usr/bin/env python3
"""Figure: the Gaia DR4 TNO candidate's size and orbit against known TNOs and recent candidates (2026-12-03).

Groups (all orbits heliocentric osculating, ecliptic J2000):
- known TNOs: MPC's distant-object list (Distant.txt of 2026-12-03), a >= 30 au, provisional designations before 2025
  (numbered objects included);
- recent discoveries: the same list, designations of 2025-2026;
- recent candidates: the DECam archive search (huangzs/decam-tno-candidates, 150 unconfirmed candidates; a public
  download, its candidates.csv passed as an argument);
- the Gaia candidate: this search (H from its Gaia G with V = G + 0.15, phase ignored).
Panels: (a) absolute magnitude H (size) against semimajor axis; (b) inclination against semimajor axis; (c) how many
objects of each group are brighter than H (size rank); (d) the classical belt, inclination against eccentricity.
Colours (dataviz skill, validated all-pairs in light mode): candidate #257de0, recent #f47230, DECam #00b894, known
#cccccc (dots) / #6b6b6b (line). Orange and aqua sit below 3:1 on white: direct labels and the table view carry them.
Also writes size_orbit_comparison.md (the table view).

    python plot_comparison.py DECAM_CANDIDATES_CSV OUT_DIR
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

import tno_common as C
from tno_common import G
import tno_verify as V
import mpc_orbits as VT

BLUE, ORANGE, AQUA, KGREY, KLINE = "#257de0", "#f47230", "#00b894", "#cccccc", "#6b6b6b"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
V_MINUS_G = 0.15


def diameter(H, p=0.10):
    return 1329.0 / math.sqrt(p) * 10 ** (-H / 5)


def candidate():
    """The new object: heliocentric elements of the orbit refitted to all its Gaia detections (candidate_full.json,
    candidate_full_record.py), and H from those detections: G + (V - G) - 5 log10(r Delta), r from the Sun, Delta from
    Gaia, median over detections."""
    from astropy.coordinates import get_body_barycentric_posvel
    from astropy.time import Time

    d = json.loads((C.ROOT / "candidate_full.json").read_text())
    st, t0 = np.array(d["state"]), d["t0_tcb"]
    jd = float(G.tcb_to_tdb_jd(np.array([t0]))[0])
    p, v = get_body_barycentric_posvel("sun", Time(jd, format="jd", scale="tdb"), ephemeris="builtin")
    r = st[:3] - np.array([p.x.to_value("au"), p.y.to_value("au"), p.z.to_value("au")])
    vv = st[3:] - np.array([v.x.to_value("au/d"), v.y.to_value("au/d"), v.z.to_value("au/d")])
    eps = math.radians(23.4392911)
    R = np.array([[1, 0, 0], [0, math.cos(eps), math.sin(eps)], [0, -math.sin(eps), math.cos(eps)]])
    r, vv = R @ r, R @ vv
    mu = C.GM_SUN
    h = np.cross(r, vv)
    ev = np.cross(vv, h) / mu - r / np.linalg.norm(r)
    a = 1 / (2 / np.linalg.norm(r) - vv @ vv / mu)
    inc = math.degrees(math.acos(h[2] / np.linalg.norm(h)))
    g, tcb = np.array(d["g"]), np.array(d["tcb"])
    gpos, _ = G.gaia_state(G.tcb_to_tdb_jd(tcb))
    x = V.propagate(st[:3], st[3:], tcb - t0)
    sun = get_body_barycentric_posvel("sun", Time(G.tcb_to_tdb_jd(tcb), format="jd", scale="tdb"), ephemeris="builtin")[0]
    sun = np.stack([sun.x.to_value("au"), sun.y.to_value("au"), sun.z.to_value("au")], -1)
    Hd = g + V_MINUS_G - 5 * np.log10(np.linalg.norm(x - sun, axis=1) * np.linalg.norm(x - gpos, axis=1))
    out = dict(a=float(a), e=float(np.linalg.norm(ev)), i=inc, H=float(np.median(Hd)), H_scatter=float(np.std(Hd)),
               n_det=len(g), H_err=0.3, H_source="its Gaia G (V = G + 0.15, phase ignored; ±0.3 shown)",
               D=(diameter(float(np.median(Hd)), 0.10), diameter(float(np.median(Hd)), 0.05)))
    f = C.ROOT / "reconfirm_size.json"  # measured H_V and size range (reconfirm_size.py), when available
    if f.exists():
        s_ = json.loads(f.read_text())["summary"]
        out.update(H=s_["H_V"], H_err=s_["H_V_err"], D=(s_["D_hot_classical"]["lo68"], s_["D_hot_classical"]["hi68"]),
                   H_source=f"DECam photometry (H_V {s_['H_V']:.2f} ± {s_['H_V_err']:.2f})")
    return out


def _style(ax):
    for s in ax.spines.values():
        s.set_color(AXIS)
        s.set_linewidth(0.6)
    ax.tick_params(colors=INK2, labelsize=8, width=0.6, length=3)
    ax.grid(True, color=GRID, linewidth=0.5, linestyle="-")
    ax.set_axisbelow(True)


def _log_a(ax, lo=30, hi=2500):
    from matplotlib.ticker import NullFormatter

    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ticks = [t for t in (30, 40, 50, 70, 100, 200, 500, 1000, 2000) if lo <= t <= hi]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:,}" for t in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())


def main(decam_csv, out_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK2, "axes.titlecolor": INK})
    k = VT.known_list_mpc()
    a, e, inc, H = k["a"], k["e"], np.degrees(k["i"]), k["H"]
    names = np.array(k["name"], dtype=object)
    tno = (a >= 30) & np.isfinite(H)
    recent = np.array([n.startswith("2025 ") or n.startswith("2026 ") for n in names]) & tno
    known = tno & ~recent
    rows = list(csv.DictReader(open(decam_csv)))
    fl = lambda x: float(x) if x not in ("", None) else np.nan  # noqa: E731
    d = {c: np.array([fl(r[c]) for r in rows]) for c in ("a_au", "e", "i_deg", "H")}
    dm = np.isfinite(d["a_au"]) & np.isfinite(d["H"])
    cand = candidate()

    groups = [  # (mask/arrays, label, colour, marker size, alpha, zorder)
        ((a[known], e[known], inc[known], H[known]), f"Known TNOs, designated before 2025 ({known.sum():,})", KGREY, 1.6, 1.0, 1),
        ((a[recent], e[recent], inc[recent], H[recent]), f"Recent discoveries, designated 2025–2026 ({recent.sum():,})", ORANGE, 2.2, 0.75, 2),
        ((d["a_au"][dm], d["e"][dm], d["i_deg"][dm], d["H"][dm]), f"DECam archive candidates, unconfirmed ({dm.sum()})", AQUA, 4.5, 1.0, 3),
    ]
    fig = plt.figure(figsize=(12, 9.6), dpi=200)
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(2, 2, left=0.065, right=0.975, top=0.84, bottom=0.07, hspace=0.30, wspace=0.17)

    def scatter(ax, xi, yi):
        for (arr, lab, col, ms, al, z) in groups:
            ax.plot(arr[xi], arr[yi], "o", ms=ms, color=col, alpha=al, mec="white" if ms >= 4 else "none", mew=0.6,
                    zorder=z, label=lab, rasterized=ms < 4)

    # (a) size against orbit size
    ax = fig.add_subplot(gs[0, 0])
    _style(ax)
    scatter(ax, 0, 3)
    ax.errorbar([cand["a"]], [cand["H"]], yerr=[[cand["H_err"]], [cand["H_err"]]], fmt="o", ms=9, color=BLUE, mec="white", mew=0.9, ecolor=BLUE,
                elinewidth=1.0, capsize=0, zorder=5, label="Gaia DR4 candidate (this search)")
    big = {"Eris": (80, -1.35), "Pluto": (31, -0.75), "Makemake": (52, -0.25), "Haumea": (52, 0.35), "Sedna": (580, 1.45),
           "Gonggong": (78, 1.75), "Orcus": (31, 1.45), "Quaoar": (52, 2.25)}  # label places (a, H): in empty space
    for nm, (tx, ty) in big.items():
        j = [x for x in np.flatnonzero(tno) if nm in names[x]]
        if j:
            ax.annotate(nm, (a[j[0]], H[j[0]]), xytext=(tx, ty), textcoords="data", fontsize=7.5, color=INK2, va="center",
                        arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.5, shrinkA=1, shrinkB=2))
    j = [x for x in np.flatnonzero(recent) if "2026 ED138" in names[x]]
    if j:
        ax.plot(a[j[0]], H[j[0]], "o", ms=6, color=ORANGE, mec="white", mew=0.7, zorder=4)
        ax.annotate("2026 ED138 (found 2026 in Rubin data)", (a[j[0]], H[j[0]]), xytext=(52, 3.0), textcoords="data",
                    fontsize=7.5, color=INK2, va="center", arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.5, shrinkB=2))
    ax.annotate(f"Gaia candidate\nH ≈ {cand['H']:.1f}, D ≈ {cand['D'][0]:,.0f}–{cand['D'][1]:,.0f} km",
                (cand["a"], cand["H"]), xytext=(140, 4.1), textcoords="data", fontsize=8, color=INK, va="center",
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    _log_a(ax)
    ax.set_ylim(11, -1.8)
    ax.set_xlabel("Semimajor axis (au)", fontsize=8.5)
    ax.set_ylabel("Absolute magnitude H (brighter = larger)", fontsize=8.5)
    ax.set_title("(a) Size against orbit size", fontsize=10, loc="left")
    ax.text(0.99, 0.97, "Diameter at albedo 0.10:\nH 2 ≈ 1,680 km · H 4 ≈ 670 km\nH 6 ≈ 265 km · H 8 ≈ 105 km",
            transform=ax.transAxes, fontsize=7.2, color=INK2, ha="right", va="top")

    # (b) inclination against semimajor axis
    ax = fig.add_subplot(gs[0, 1])
    _style(ax)
    scatter(ax, 0, 2)
    ax.plot([cand["a"]], [cand["i"]], "o", ms=9, color=BLUE, mec="white", mew=0.9, zorder=5)
    ax.annotate(f"Gaia candidate, i = {cand['i']:.1f}°", (cand["a"], cand["i"]), xytext=(40, 22), textcoords="offset points",
                fontsize=8, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    _log_a(ax)
    ax.set_ylim(0, 60)
    n_hi = int(((inc > 60) & tno).sum())
    ax.set_xlabel("Semimajor axis (au)", fontsize=8.5)
    ax.set_ylabel("Inclination to the ecliptic (deg)", fontsize=8.5)
    ax.set_title("(b) Orbit tilt", fontsize=10, loc="left")
    ax.text(0.99, 0.97, f"{n_hi} known objects with i > 60° not shown", transform=ax.transAxes, fontsize=7.2, color=INK2,
            ha="right", va="top")

    # (c) size rank: number of objects brighter than H, per group
    ax = fig.add_subplot(gs[1, 0])
    _style(ax)
    hh = np.linspace(-1.5, 10.5, 400)
    for arr_H, lab, col in ((H[known], "Known, before 2025", KLINE), (H[recent], "Recent discoveries, 2025–2026", ORANGE),
                            (d["H"][dm], "DECam candidates", AQUA)):
        n = np.array([(arr_H < x).sum() for x in hh])
        ax.step(hh, np.where(n > 0, n, np.nan), where="post", color=col, linewidth=1.1, label=lab)
    nb = int((H[tno] < cand["H"]).sum())
    ax.axvline(cand["H"], color=BLUE, linewidth=1.0, zorder=3)
    ax.plot([cand["H"]], [max(nb, 1)], "o", ms=8, color=BLUE, mec="white", mew=0.9, zorder=4)
    ax.annotate(f"Gaia candidate, H ≈ {cand['H']:.1f}:\n{nb} known TNOs are brighter (larger)", (cand["H"], max(nb, 1)),
                xytext=(-12, 28), textcoords="offset points", fontsize=8, color=INK, ha="right",
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    ax.set_yscale("log")
    ax.set_xlim(-1.5, 10.5)
    ax.set_ylim(0.8, 2e4)
    ax.set_yticks([1, 10, 100, 1000, 10000])
    ax.set_yticklabels(["1", "10", "100", "1,000", "10,000"])
    ax.set_xlabel("Absolute magnitude H", fontsize=8.5)
    ax.set_ylabel("Objects brighter than H", fontsize=8.5)
    ax.legend(loc="upper left", frameon=False, fontsize=7.5, labelcolor=INK2)
    ax.set_title("(c) Size rank", fontsize=10, loc="left")

    # (d) the classical belt: inclination against eccentricity
    ax = fig.add_subplot(gs[1, 1])
    _style(ax)
    cb = lambda aa: (aa > 40) & (aa < 48)  # noqa: E731
    for (arr, lab, col, ms, al, z) in groups:
        m = cb(arr[0])
        ax.plot(arr[1][m], arr[2][m], "o", ms=ms, color=col, alpha=al, mec="white" if ms >= 4 else "none", mew=0.6, zorder=z,
                rasterized=ms < 4)
    ax.plot([cand["e"]], [cand["i"]], "o", ms=9, color=BLUE, mec="white", mew=0.9, zorder=5)
    hc = tno & cb(a) & (e < 0.1)
    n_hi_c = int((hc & (inc > 35)).sum())
    br = np.flatnonzero(hc & (inc > 35))
    best = br[np.argmin(H[br])] if len(br) else None
    note = (f"Gaia candidate, e = {cand['e']:.2f}, i = {cand['i']:.1f}°\n{n_hi_c} of {hc.sum():,} known with e < 0.1 have i > 35°;"
            + (f"\nthe brightest of them: H {H[best]:.2f}" if best is not None else ""))
    ax.annotate(note, (cand["e"], cand["i"]), xytext=(30, 14), textcoords="offset points", fontsize=8, color=INK,
                bbox=dict(boxstyle="square,pad=0.25", fc="white", ec="none", alpha=0.9),
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    ax.set_xlim(0, 0.35)
    ax.set_ylim(0, 50)
    ax.set_xlabel("Eccentricity", fontsize=8.5)
    ax.set_ylabel("Inclination to the ecliptic (deg)", fontsize=8.5)
    ax.set_title("(d) The classical belt, a = 40–48 au", fontsize=10, loc="left")

    h_, l_ = fig.axes[0].get_legend_handles_labels()
    order = [3, 0, 1, 2] if len(h_) == 4 else list(range(len(h_)))
    fig.legend([h_[o] for o in order], [l_[o] for o in order], loc="upper left", bbox_to_anchor=(0.06, 0.905), ncol=2,
               frameon=False, fontsize=8, labelcolor=INK2, markerscale=1.6, handletextpad=0.4, columnspacing=1.6)
    fig.text(0.065, 0.955, "The Gaia DR4 candidate against known TNOs and recent candidates", fontsize=14, color=INK, weight="bold")
    fig.text(0.065, 0.932, "Orbits heliocentric osculating; known objects from MPC's distant-object list (3 Dec 2026); H of the "
             f"candidate from {cand['H_source']}.", fontsize=8.5, color=INK2)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"size_orbit_comparison.{ext}", facecolor="white")

    # table view: the brightest objects with the candidate in place
    o = np.argsort(np.where(tno, H, 99))[: nb + 5]
    rows_t = [(names[j], H[j], a[j], e[j], inc[j], "recent (2025-26)" if recent[j] else "known") for j in o]
    rows_t.append(("Gaia DR4 candidate", cand["H"], cand["a"], cand["e"], cand["i"], "this search (Gaia + DECam)"))
    rows_t.sort(key=lambda r: r[1])
    lines = ["# The Gaia DR4 candidate among the brightest (largest) TNOs", "",
             f"H of the candidate {cand['H']:.2f} +- {cand['H_err']:.2f}, from {cand['H_source']}; diameter "
             f"{cand['D'][0]:,.0f}-{cand['D'][1]:,.0f} km. Known objects: MPC "
             f"Distant.txt (3 Dec 2026), a >= 30 au. DECam candidates: H {np.nanmin(d['H']):.2f}-{np.nanmax(d['H']):.2f}.", "",
             "The diameter column assumes albedo 0.10 for every object, for a like-for-like scale only. It overstates the "
             "largest dwarf planets, whose surfaces are much more reflective: Eris and Pluto are about 2,300-2,400 km "
             "across, not 5,500-7,500 km. The ranking by H does not depend on it.", "",
             "| rank by H | object | H | D at albedo 0.10 (km) | a (au) | e | i (deg) | group |", "|---|---|---|---|---|---|---|---|"]
    for n_, r_ in enumerate(rows_t):
        lines.append(f"| {n_ + 1} | {r_[0]} | {r_[1]:.2f} | {diameter(r_[1]):,.0f} | {r_[2]:.2f} | {r_[3]:.3f} | {r_[4]:.2f} | {r_[5]} |")
    (out / "size_orbit_comparison.md").write_text("\n".join(lines) + "\n")
    print(out / "size_orbit_comparison.png", cand)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
