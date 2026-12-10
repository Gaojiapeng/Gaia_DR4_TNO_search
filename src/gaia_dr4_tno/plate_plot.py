#!/usr/bin/env python3
"""Figure: the candidate's observations 1954-2020 on its sky track, and their offsets from the 2013-2020 orbit.

1. residuals (REBOUND env): offsets (east, north; arcsec) of every observation (106 Gaia + 7 DECam + 3 plates) from
   the N-body orbit fitted to 2013-2020 data only (resonance_53.py ic.npz), and from the refit with the plates
   (plates/fit_with_plates.json). Writes $GAIA_TNO_ROOT/plates/residuals.npz.
2. plot (astropy env): (a) RA/Dec track 1950-2027 with the observations; (b) distance from the 2013-2020 orbit vs
   year, against the 99 % radius of its 553 clones (the prediction's uncertainty).

    python plate_plot.py residuals
    python plate_plot.py plot OUT_DIR
"""
import json, math, os, sys
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("GAIA_TNO_ROOT", Path(__file__).resolve().parents[2] / "data"))
P = ROOT / "plates"
KIND = {0: "DECam", 1: "Gaia", 2: "plate"}


def residuals():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import resonance_53 as RZ
    d0 = dict(np.load(RZ.R / "obs.npz"))
    pl = dict(np.load(P / "obs_plates.npz"))
    d = dict(d0)
    for k in ("t_tdb", "obs", "u", "sig", "tau"):
        d[k] = np.concatenate([d0[k], pl[k]])
    kind = np.concatenate([d0["is_gaia"], np.full(len(pl["t_tdb"]), 2)])
    ic = np.load(RZ.R / "ic.npz")
    fit = json.loads((P / "fit_with_plates.json").read_text())
    e0, n0 = RZ.en_offsets(RZ.predict(ic["state"], d), d["u"])
    e1, n1 = RZ.en_offsets(RZ.predict(np.array(fit["state"]), d), d["u"])
    np.savez(P / "residuals.npz", t_tdb=d["t_tdb"], kind=kind, e0=e0, n0=n0, e1=e1, n1=n1, u=d["u"],
             plate_label=pl["label"])
    for k in (0, 1, 2):
        m = kind == k
        print(KIND[k], m.sum(), "before: median %.3f max %.3f" % (np.median(np.hypot(e0[m], n0[m])), np.hypot(e0[m], n0[m]).max()),
              "after: median %.3f max %.3f" % (np.median(np.hypot(e1[m], n1[m])), np.hypot(e1[m], n1[m]).max()))


def plot(out_dir):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import plate_epochs as PE
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from astropy.time import Time

    INK, INK2, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#dcdcdc"
    COL = {"plate": "#257de0", "DECam": "#f47230", "Gaia": "#00b894"}     # validated slots 1-3, light mode
    MK = {"plate": "D", "DECam": "s", "Gaia": "o"}
    NAME = {"plate": "Schmidt plates (1954, 1985, 1987)", "DECam": "DECam (2013-2019)", "Gaia": "Gaia DR4 (2014-2020)"}
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": "#bdbdbd"})
    r = np.load(P / "residuals.npz", allow_pickle=True)
    kind = np.array([KIND[int(k)] for k in r["kind"]])
    year = 2000.0 + (r["t_tdb"] - 2451545.0) / 365.25
    ra_o = np.degrees(np.arctan2(r["u"][:, 1], r["u"][:, 0])) % 360
    dec_o = np.degrees(np.arcsin(r["u"][:, 2]))
    tr = PE.Track()

    # the track and the clone envelope (geocentric), 1950-2027 every 20 d
    jd = np.arange(Time("1950-01-01").jd, Time("2020-07-01").jd, 10.0)
    jd = jd[(jd > tr.t[0] + 5) & (jd < tr.t[-1] - 5)]
    track, env = [], []
    for j in jd:
        ra, dec, *_ = tr.radec(j)
        track.append((ra[0], dec[0]))
        env.append(PE.spread(ra, dec)[0])
    track, env = np.array(track), np.array(env)
    yr_track = 2000.0 + (jd - 2451545.0) / 365.25

    fig = plt.figure(figsize=(13.0, 6.2), dpi=200)
    fig.text(0.04, 0.955, "The candidate on archival plates: 66 years of observations on one orbit", fontsize=14.5,
             fontweight="bold", color=INK)
    fig.text(0.04, 0.915, "Orbit: N-body fit to the 2013-2020 data only (Gaia DR4 + DECam), integrated back to 1950. "
             "The plates were found where it predicted; adding them changes nothing else.", fontsize=9.5, color=INK2)
    fig.text(0.04, 0.018, "Band in (b): uncertainty of the position predicted by the 2013-2020 orbit. The points also carry "
             "their own measurement errors: Gaia ~0.07\" per axis, DECam 0.03\",\nplates ~0.5-0.8\" (SuperCOSMOS "
             "catalogue positions). ESO plate times: one sidereal day after the SuperCOSMOS MJD (the plate log gives the "
             "local evening date).", fontsize=8, color=INK2, linespacing=1.4)

    # (a) sky track
    ax = fig.add_axes([0.05, 0.15, 0.40, 0.69])
    ax.plot(track[:, 0], track[:, 1], color="#8c8c8c", lw=0.6, zorder=1)
    for y in range(1950, 2021, 10):
        k = int(np.argmin(np.abs(yr_track - y)))
        ax.plot(track[k, 0], track[k, 1], "o", ms=3.5, color=INK2, zorder=2)
        ax.annotate(str(y), (track[k, 0], track[k, 1]), xytext=(9, -9), textcoords="offset points", fontsize=8,
                    color=INK2)
    for kd in ("Gaia", "DECam", "plate"):
        m = kind == kd
        ax.scatter(ra_o[m], dec_o[m], s=26 if kd != "Gaia" else 14, marker=MK[kd], color=COL[kd],
                   edgecolors="white", linewidths=0.8, zorder=4 if kd == "plate" else 3, label=NAME[kd])
    offs = {"1954": (-58, 6), "1985": (-62, 26), "1987": (-62, -6)}
    for lab, ra_, de_ in zip(r["plate_label"], ra_o[kind == "plate"], dec_o[kind == "plate"]):
        sv, dt = lab.rsplit(" ", 1)
        ax.annotate(f"{sv}  {dt}", (ra_, de_), xytext=offs[dt[:4]], textcoords="offset points", fontsize=8, color=INK,
                    ha="right", va="center", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkA=2, shrinkB=4))
    ax.set_xlim(240, 155)                       # east to the left
    ax.set_ylim(-62, 16)
    ax.set_xlabel("RA (deg)")
    ax.set_ylabel("Dec (deg)")
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("(a) Sky track, 1950-2020 (geocentric; ticks every 10 yr)", fontsize=10.5, loc="left", color=INK,
                 fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.5, frameon=False)

    # (b) offsets from the 2013-2020 orbit
    bx = fig.add_axes([0.54, 0.15, 0.43, 0.69])
    bx.fill_between(yr_track, 1e-3, env, color=BAND, lw=0, zorder=0)
    bx.plot(yr_track, env, color=INK2, lw=0.9, zorder=1)
    bx.annotate("prediction uncertainty\n(99 % of 553 orbit clones)", (1958, float(np.interp(1958, yr_track, env))),
                xytext=(1966, 45), fontsize=8.5, color=INK2,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    off0 = np.hypot(r["e0"], r["n0"])
    off1 = np.hypot(r["e1"], r["n1"])
    for kd in ("Gaia", "DECam", "plate"):
        m = kind == kd
        bx.scatter(year[m], np.maximum(off0[m], 2e-3), s=30 if kd != "Gaia" else 12, marker=MK[kd], color=COL[kd],
                   edgecolors="white", linewidths=0.8, zorder=4 if kd == "plate" else 3, label=NAME[kd])
    boffs = {"1954": ((0, -12), "center"), "1985": ((-8, -12), "right"), "1987": ((8, -12), "left")}
    for lab, y_, o0, o1 in zip(r["plate_label"], year[kind == "plate"], off0[kind == "plate"], off1[kind == "plate"]):
        sv, dt = lab.rsplit(" ", 1)
        xy, ha = boffs[dt[:4]]
        bx.annotate(f"{sv} {dt[:4]}: {o0:.1f}\"\n(after refit: {o1:.1f}\")", (y_, o0), xytext=xy,
                    textcoords="offset points", fontsize=8, color=INK, ha=ha, va="top")
    bx.set_yscale("log")
    bx.set_ylim(5e-3, 120)
    bx.set_xlim(1948, 2024)
    bx.set_xlabel("year")
    bx.set_ylabel("distance from the 2013-2020 orbit (arcsec)")
    bx.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    bx.grid(color=GRID, lw=0.6, which="major")
    bx.set_axisbelow(True)
    for s in ("top", "right"):
        bx.spines[s].set_visible(False)
    bx.set_title("(b) Observed minus predicted, before including the plates", fontsize=10.5, loc="left", color=INK,
                 fontweight="bold")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"plates_orbit.{ext}", facecolor="white")
    print(out / "plates_orbit.png")


if __name__ == "__main__":
    {"residuals": residuals, "plot": lambda: plot(sys.argv[2])}[sys.argv[1]]()
