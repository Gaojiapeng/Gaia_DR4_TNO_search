#!/usr/bin/env python3
"""Animated GIF: how the candidate moves, 1950 to today, with every real observation of it.

Panels (dark mode; observation colours from the validated dark categorical slots 1-3, also told apart by marker shape):
(a) from above the Solar System (heliocentric J2000 ecliptic): the giant planets (astropy built-in ephemeris), the
    candidate's whole orbit (two-body, Gaia + DECam fit; dashed below the ecliptic) and its N-body path since 1950
    (plate_epochs.py track, data/plates/track_nbody.npz);
(b) from the side (orthographic, 14 deg above the planets' plane, 65 deg off the candidate's line of nodes): the
    planets' plane as a disc to 50 au, the candidate's orbit tilted across it;
(c) on the sky (geocentric RA/Dec of the N-body track) with each observation shown when it happens: 3 Schmidt plates,
    7 DECam positions on 4 nights, 106 Gaia DR4 detections (directions from data/plates/residuals.npz; Gaia's are
    as seen from Gaia, at most 46" from geocentric, invisible at this scale);
(d) a 6 x 6 deg close-up that follows it (gnomonic, east left): the yearly loops (Earth's motion around the Sun) on top
    of the slow drift (its own orbit), last 1.5 years of path;
strip: the real images, shown when taken: plates (SuperCOSMOS scans, 40" boxes at the detection, north up, east left)
    and DECam (40" stamps at the predicted place, CCD axes). Dates are UT of mid-exposure (the ESO plate log gives the
    local evening date, one day earlier).
The frames go to ffmpeg (two passes: one palette for all frames, then a GIF that stores only what changes).

    python plot_motion_gif.py OUT_DIR        -> OUT_DIR/candidate_motion.gif
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tno_common as C  # noqa: E402
import tno_verify as V  # noqa: E402
import plate_epochs as PE  # noqa: E402
import plate_check as PC  # noqa: E402

TODAY = "2026-12-10"
EPS = math.radians(23.4392911)
W, H, DPI = 960, 600, 80
SURF, INK, INK2, GRID, FAINT, SUN = "#191919", "#efefef", "#9c9c9c", "#2c2c2c", "#5a5a5a", "#d28e05"
COL = {"plate": "#338ced", "DECam": "#e76624", "Gaia": "#00a888"}   # dark slots 1-3 (validator: all checks pass)
MK = {"plate": "D", "DECam": "s", "Gaia": "o"}
ZOOM, TRAIL = 3.0, 1.5          # deg half-width of (d); years of path shown in (d)
VIEW_AZ_OFF, VIEW_EL = 65.0, 14.0  # (b): viewer azimuth from the candidate's ascending node, elevation (deg)
PLANETS = (("jupiter", "J", 11.86), ("saturn", "S", 29.46), ("uranus", "Uranus", 84.01), ("neptune", "Neptune", 164.8))
MON = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
DECAM_STAMP = {"2013-04-21": "c4d_130421_015759_ooi_r_v1.fits.fz", "2018-08-01": "c4d_180801_233052_ooi_Y_v1.fits.fz",
               "2018-08-04": "c4d_180804_235923_ooi_r_v1.fits.fz", "2019-02-19": "c4d_190219_082548_ooi_r_v1.fits.fz"}
PLATE_NAME = {"POSS-I E": "POSS-I (Palomar)", "ESO-R": "ESO Schmidt"}


def ecl(x):
    x = np.atleast_2d(x)
    return np.stack([x[:, 0], x[:, 1] * math.cos(EPS) + x[:, 2] * math.sin(EPS),
                     -x[:, 1] * math.sin(EPS) + x[:, 2] * math.cos(EPS)], 1)


def year_of(jd):
    return 2000.0 + (np.asarray(jd) - 2451545.0) / 365.25


def jd_of(year):
    return 2451545.0 + (year - 2000.0) * 365.25


def tangent(ra, dec, ra0, dec0):
    """Gnomonic projection (deg) about (ra0, dec0); xi positive to the east."""
    ra, dec, ra0, dec0 = map(np.radians, (np.asarray(ra, float), np.asarray(dec, float), ra0, dec0))
    cosc = np.sin(dec0) * np.sin(dec) + np.cos(dec0) * np.cos(dec) * np.cos(ra - ra0)
    xi = np.cos(dec) * np.sin(ra - ra0) / cosc
    eta = (np.cos(dec0) * np.sin(dec) - np.sin(dec0) * np.cos(dec) * np.cos(ra - ra0)) / cosc
    return np.degrees(xi), np.degrees(eta)


def untangent(xi, eta, ra0, dec0):
    xi, eta, ra0, dec0 = map(np.radians, (np.asarray(xi, float), np.asarray(eta, float), ra0, dec0))
    rho = np.hypot(xi, eta)
    c = np.arctan(rho)
    dec = np.arcsin(np.cos(c) * np.sin(dec0) + eta * np.sin(c) * np.cos(dec0) / rho)
    ra = ra0 + np.arctan2(xi * np.sin(c), rho * np.cos(dec0) * np.cos(c) - eta * np.sin(dec0) * np.sin(c))
    return np.degrees(ra) % 360, np.degrees(dec)


def geometry(jd_utc):
    """Nominal N-body orbit at UTC JDs: geocentric astrometric RA/Dec (deg), heliocentric ecliptic position (au)."""
    from astropy.time import Time
    from astropy.coordinates import get_body_barycentric
    tr = PE.Track()
    t = Time(jd_utc, format="jd", scale="utc")
    tdb = t.tdb.jd
    vec = lambda b: np.stack([b.x.to_value("au"), b.y.to_value("au"), b.z.to_value("au")], -1)  # noqa: E731
    eb = vec(get_body_barycentric("earth", t.tdb, ephemeris="builtin"))
    sb = vec(get_body_barycentric("sun", t.tdb, ephemeris="builtin"))
    X = tr.X[:, 0]
    bary = lambda tt: np.stack([np.interp(tt, tr.t, X[:, k]) for k in range(3)], -1)  # noqa: E731
    x = bary(tdb)
    for _ in range(3):
        x = bary(tdb - np.linalg.norm(x - eb, axis=1) / PE.C_AU_DAY)
    u = (x - eb) / np.linalg.norm(x - eb, axis=1, keepdims=True)
    ra = np.degrees(np.arctan2(u[:, 1], u[:, 0])) % 360
    dec = np.degrees(np.arcsin(u[:, 2]))
    return ra, dec, ecl(bary(tdb) - sb)


def planets_helio(jd_utc):
    from astropy.time import Time
    from astropy.coordinates import get_body_barycentric
    t = Time(jd_utc, format="jd", scale="utc")
    s = get_body_barycentric("sun", t.tdb, ephemeris="builtin")
    out = {}
    for name, *_ in PLANETS + (("earth", "", 1.0),):
        p = get_body_barycentric(name, t.tdb, ephemeris="builtin")
        out[name] = ecl(np.stack([(p.x - s.x).to_value("au"), (p.y - s.y).to_value("au"), (p.z - s.z).to_value("au")], -1))
    return out


def stamps():
    """The real images: (capture JD, kind, label, image with north up / east left for plates, slot centre px)."""
    from astropy.time import Time
    P = C.ROOT / "plates"
    det = sorted([x for x in json.loads((P / "plate_detections.json").read_text()) if x["found"]], key=lambda x: x["mjd_mid"])
    chk = [x for x in json.loads((P / "check" / "plates_check.json").read_text()) if x["status"] == "ok"]
    out = []
    for x in det:
        n = next(c["n_tgt"] for c in chk if c["date"] == x["date"] and c["survey"] == x["survey"])
        c = PC.load(n)
        h = c["hdr"]
        px, py = PC.wcs_of(h).all_world2pix(x["ra"], x["dec"], 0)
        s = 20.0 / (abs(h["CD2_2"]) * 3600)
        img = c["img"][int(py - s):int(py + s) + 1, int(px - s):int(px + s) + 1]
        if h["CD1_1"] > 0:
            img = img[:, ::-1]
        if h["CD2_2"] < 0:
            img = img[::-1, :]
        lo, hi = np.percentile(img, [2, 99.7])
        out.append(dict(jd=x["mjd_mid"] + 2400000.5, kind="plate", label=f"{PLATE_NAME[x['survey']]}\n{Time(x['mjd_mid'], format='mjd').iso[:10]}",
                        img=np.clip((img - lo) / (hi - lo), 0, 1)))
    z = np.load(C.ROOT / "external" / "decam_stamps.npz", allow_pickle=True)
    r = np.load(P / "residuals.npz", allow_pickle=True)
    jd_dec = r["t_tdb"][r["kind"] == 0] - 69.184 / 86400
    for date, key in DECAM_STAMP.items():
        img = z[key].astype(float)
        med = np.median(img)
        mad = 1.4826 * np.median(np.abs(img - med))
        v = np.arcsinh((img - med) / (3 * mad))
        lo, hi = np.percentile(v, [5, 99.8])
        jd = float(min(j for j in jd_dec if Time(j, format="jd").iso[:10] == date))
        out.append(dict(jd=jd, kind="DECam", label=f"DECam (Blanco 4 m)\n{date}", img=np.clip((v - lo) / (hi - lo), 0, 1)))
    return sorted(out, key=lambda s: s["jd"])


def frame_list(events, jd_today):
    fr = []

    def seg(y0, y1, step, dur):
        y = y0
        while y < y1 - 1e-9:
            fr.append((jd_of(y), dur, None))
            y += step
    seg(1950.0, 2013.0, 0.3, 40)          # delays on a 40 ms grid (ffmpeg's GIF time base)
    seg(2013.0, 2020.05, 1 / 30, 40)
    seg(2020.05, float(year_of(jd_today)), 0.1, 40)
    fr += [(e["jd"], 1720, e) for e in events]
    fr.append((jd_today, 5000, "today"))
    return sorted(fr, key=lambda f: f[0])


def main(out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Arc
    import matplotlib.patheffects as pe
    from astropy.time import Time
    from PIL import Image

    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.edgecolor": "#444444", "axes.facecolor": SURF,
                         "figure.facecolor": SURF})
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jd_today = Time(TODAY, scale="utc").jd

    # --- data -------------------------------------------------------------------------------------------------------
    jd_tr = np.arange(jd_of(1949.6), jd_today + 1, 5.0)
    ra_tr, dec_tr, hel_tr = geometry(jd_tr)
    r = np.load(C.ROOT / "plates" / "residuals.npz", allow_pickle=True)
    kind_o = np.array(["DECam", "Gaia", "plate"])[r["kind"].astype(int)]
    jd_o = r["t_tdb"] - 69.184 / 86400
    ra_o = np.degrees(np.arctan2(r["u"][:, 1], r["u"][:, 0])) % 360
    dec_o = np.degrees(np.arcsin(r["u"][:, 2]))
    nights = np.array([Time(j, format="jd").iso[:10] for j in jd_o])
    gde = json.loads((C.ROOT / "candidate_gaia_decam_gdr4.json").read_text())["gaia_decam"]
    st, el = np.array(gde["state"]), gde["elements"]
    per = 2 * math.pi * math.sqrt(V.elements(st)[0] ** 3 / V.GM_TOT)
    orbit = ecl(V.propagate(st[:3], st[3:], np.linspace(0, per, 1500)))
    inc, node = el["i_deg"], math.radians(el["node_deg"])
    psi, ev_ = node + math.radians(VIEW_AZ_OFF), math.radians(VIEW_EL)
    x_hat = np.array([-math.sin(psi), math.cos(psi), 0.0])                     # (b) screen right
    y_hat = np.array([-math.sin(ev_) * math.cos(psi), -math.sin(ev_) * math.sin(psi), math.cos(ev_)])  # screen up
    pl_orb = {}
    for name, _, p in PLANETS:
        pl_orb[name] = planets_helio(jd_of(1950.0) + np.linspace(0, p * 365.25, 400))[name]
    pl_orb["earth"] = planets_helio(jd_of(2000.0) + np.linspace(0, 365.25, 100))["earth"]
    events = stamps()
    frames = frame_list(events, jd_today)
    jd_fr = np.array([f[0] for f in frames])
    pl_fr = planets_helio(jd_fr)
    ymd = Time(jd_fr, format="jd", scale="utc").ymdhms
    r_today = float(np.linalg.norm(hel_tr[-1]))

    # --- figure -----------------------------------------------------------------------------------------------------
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)

    def add(x, y, w, h):
        return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])

    def ftext(x, y, s, **kw):
        return fig.text(x / W, 1 - y / H, s, **kw)

    halo = [pe.withStroke(linewidth=2.5, foreground=SURF)]
    ftext(16, 24, "How the Gaia DR4 candidate moves", fontsize=15, fontweight="bold", va="baseline")
    ftext(16, 44, "Real data: its fitted orbit and every observation of it, 1954-2020: 3 photographic plates, "
                  "4 DECam nights, 106 Gaia detections", fontsize=9, color=INK2, va="baseline")
    t_date = ftext(944, 30, "", fontsize=20, fontweight="bold", ha="right", va="baseline", family="DejaVu Sans Mono")
    t_tag = ftext(944, 46, "", fontsize=9, ha="right", va="baseline", color=INK2)

    # (a) from above
    axA = add(25, 92, 250, 250)
    ftext(20, 84, "(a) From above the Solar System", fontsize=10, fontweight="bold", va="baseline")
    axA.set_xlim(-50, 50), axA.set_ylim(-50, 50), axA.set_aspect("equal"), axA.set_axis_off()
    for name, lab, _ in PLANETS:
        o = pl_orb[name]
        axA.plot(o[:, 0], o[:, 1], color=FAINT, lw=0.7, zorder=1)
        rr = float(np.mean(np.hypot(o[:, 0], o[:, 1])))
        ang = math.radians({"J": -40, "S": -140}.get(lab, 118))
        axA.text(rr * math.cos(ang), rr * math.sin(ang) + (1.0 if len(lab) > 1 else -1.0), lab, fontsize=7, color=INK2, ha="center",
                 va="bottom" if len(lab) > 1 else "top", path_effects=halo)
    axA.plot(pl_orb["earth"][:, 0], pl_orb["earth"][:, 1], color=FAINT, lw=0.6)
    axA.plot([0], [0], "o", ms=5, color=SUN, zorder=3)
    for above in (True, False):
        m = orbit[:, 2] >= 0 if above else orbit[:, 2] < 0
        seg = np.where(m[:, None], orbit, np.nan)
        axA.plot(seg[:, 0], seg[:, 1], color="#7a7a7a", lw=0.9, ls="-" if above else (0, (3, 2)), zorder=2)
    a_path, = axA.plot([], [], color=INK, lw=1.8, zorder=4, solid_capstyle="round")
    a_pl, = axA.plot([], [], "o", ms=3.5, color=INK2, ls="none", zorder=3)
    a_dot, = axA.plot([], [], "o", ms=7, color=INK, mec=SURF, mew=1.0, zorder=5)
    a_lab = axA.text(0, 0, "candidate", fontsize=8, color=INK, path_effects=halo, zorder=6)
    axA.text(-49, -49, "solid: above the planets' plane\ndashed: below", fontsize=6.5, color=INK2, va="bottom")
    axA.plot([30, 40], [-47, -47], color=INK2, lw=1.0)
    axA.text(35, -45.5, "10 au", fontsize=6.5, color=INK2, ha="center", va="bottom")

    # (b) from the side
    PX = lambda P: (np.atleast_2d(P) @ x_hat, np.atleast_2d(P) @ y_hat)  # noqa: E731
    th = np.linspace(0, 2 * np.pi, 361)
    disc = np.c_[50 * np.cos(th), 50 * np.sin(th), 0 * th]
    ymax = 1.06 * max(np.abs(PX(orbit)[1]).max(), np.abs(PX(disc)[1]).max())
    hb = int(round(250 * ymax / 52))
    axB = add(25, 378, 250, hb)
    ftext(20, 368, f"(b) From the side: its orbit is tilted {inc:.1f}°", fontsize=10, fontweight="bold", va="baseline")
    axB.set_xlim(-52, 52), axB.set_ylim(-ymax, ymax), axB.set_aspect("equal"), axB.set_axis_off()
    dx, dy = PX(disc)
    axB.fill(dx, dy, color="#9a9a9a", alpha=0.10, lw=0, zorder=0)
    axB.plot(dx, dy, color=FAINT, lw=0.7, zorder=1)
    k_lab = int(np.argmin(dx))
    axB.text(dx[k_lab] + 1, dy[k_lab] + 1.5, "planets' plane\n(to 50 au)", fontsize=6.5, color=INK2, ha="left",
             va="bottom", linespacing=1.1)
    for name, *_ in PLANETS:
        ox, oy = PX(pl_orb[name])
        axB.plot(ox, oy, color=FAINT, lw=0.6, zorder=1)
    ox, oy = PX(orbit)
    for above in (True, False):
        m = orbit[:, 2] >= 0 if above else orbit[:, 2] < 0
        axB.plot(np.where(m, ox, np.nan), np.where(m, oy, np.nan), color="#7a7a7a", lw=0.9,
                 ls="-" if above else (0, (3, 2)), zorder=2)
    axB.plot([0], [0], "o", ms=4.5, color=SUN, zorder=3)
    b_path, = axB.plot([], [], color=INK, lw=1.8, zorder=4, solid_capstyle="round")
    b_pl, = axB.plot([], [], "o", ms=3, color=INK2, ls="none", zorder=3)
    b_dot, = axB.plot([], [], "o", ms=7, color=INK, mec=SURF, mew=1.0, zorder=5)

    ftext(20, 556, "Orbit: N-body fit to the Gaia DR4 and DECam positions\n(2013-2020) with the giant planets, "
                   "integrated back to 1950.\nPlanets: astropy built-in ephemeris. Images: 40\" boxes;\n"
                   "plates north up, east left; DECam in CCD axes.", fontsize=7, color=INK2, va="top",
          linespacing=1.3)

    # (c) on the sky
    axC = add(335, 92, 285, 345)
    ftext(305, 84, "(c) On the sky, 1950-2026", fontsize=10, fontweight="bold", va="baseline")
    axC.set_xlim(240, 155), axC.set_ylim(-64, 16)
    axC.grid(color=GRID, lw=0.6), axC.set_axisbelow(True)
    axC.tick_params(labelsize=7.5, length=2.5)
    axC.set_xlabel("right ascension (deg)", fontsize=8), axC.set_ylabel("declination (deg)", fontsize=8, labelpad=2)
    axC.plot(ra_tr, dec_tr, color=FAINT, lw=0.5, zorder=1)
    for y in range(1950, 2021, 10):
        k = int(np.argmin(np.abs(year_of(jd_tr) - y)))
        axC.plot(ra_tr[k], dec_tr[k], "o", ms=2.5, color=INK2, zorder=2)
        axC.text(ra_tr[k] - 2.5, dec_tr[k] - 1.0, str(y), fontsize=7, color=INK2, va="top", zorder=2,
                 path_effects=halo)
    c_path, = axC.plot([], [], color=INK, lw=0.9, zorder=3)
    c_win, = axC.plot([], [], color=INK2, lw=0.8, zorder=3)
    c_sc = {k: axC.scatter([], [], s={"plate": 34, "DECam": 28, "Gaia": 11}[k], marker=MK[k], color=COL[k],
                           edgecolors=SURF, linewidths=0.5, zorder=8 if k != "Gaia" else 7) for k in COL}
    c_dot, = axC.plot([], [], "o", ms=6, color=INK, mec=SURF, mew=1.0, zorder=6)
    c_flash, = axC.plot([], [], "o", ms=17, mfc="none", mec=INK, mew=1.3, zorder=9)
    handles = [Line2D([], [], ls="none", marker=MK[k], color=COL[k], mec=SURF, ms=6 if k != "Gaia" else 5) for k in
               ("plate", "DECam", "Gaia")]
    leg = axC.legend(handles, ["", "", ""], loc="upper left", fontsize=8, frameon=False, handletextpad=0.4,
                     borderaxespad=0.4, labelspacing=0.45)
    for t in leg.get_texts():
        t.set_color(INK)

    # (d) close-up
    axD = add(665, 92, 270, 270)
    ftext(665, 84, "(d) Following it: 6° box, last 1.5 years", fontsize=10, fontweight="bold",
          va="baseline")
    axD.set_xlim(ZOOM, -ZOOM), axD.set_ylim(-ZOOM, ZOOM), axD.set_aspect("equal")
    axD.set_xticks([]), axD.set_yticks([])
    d_lc = LineCollection([], linewidths=1.4, zorder=3, capstyle="round")
    axD.add_collection(d_lc)
    d_sc = {k: axD.scatter([], [], s={"plate": 50, "DECam": 42, "Gaia": 18}[k], marker=MK[k], color=COL[k],
                           edgecolors=SURF, linewidths=0.6, zorder=8 if k != "Gaia" else 7) for k in COL}
    axD.plot([0], [0], "o", ms=7.5, color=INK, mec=SURF, mew=1.0, zorder=6)
    d_flash, = axD.plot([], [], "o", ms=20, mfc="none", mec=INK, mew=1.3, zorder=9)
    axD.plot([-ZOOM + 1.4, -ZOOM + 0.4], [-ZOOM + 0.35] * 2, color=INK2, lw=1.2)
    axD.text(-ZOOM + 0.9, -ZOOM + 0.5, "1°", fontsize=7.5, color=INK2, ha="center", va="bottom")
    cx_, cy_ = ZOOM - 1.05, ZOOM - 0.95           # compass corner (screen top left; x axis runs east to the left)
    axD.annotate("", (cx_, cy_ + 0.7), (cx_, cy_), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.8))
    axD.annotate("", (cx_ + 0.7, cy_), (cx_, cy_), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.8))
    axD.text(cx_, cy_ + 0.78, "N", fontsize=6.5, color=INK2, ha="center", va="bottom")
    axD.text(cx_ + 0.7, cy_ - 0.12, "E", fontsize=6.5, color=INK2, ha="center", va="top")

    ftext(655, 384, "Two motions add up", fontsize=9.5, fontweight="bold", va="baseline")
    ftext(655, 398, "Loops: the Earth goes round the Sun once a year, so our\nviewpoint swings and the object "
                    "seems to loop (±1.3°).", fontsize=8, color=INK2, va="top", linespacing=1.3)
    ftext(655, 428, f"Drift: the object itself orbits the Sun once in ~{per / 365.25:.0f} years\n"
                    f"(1.3° a year), on an orbit tilted {inc:.1f}° to the planets'.", fontsize=8, color=INK2,
          va="top", linespacing=1.3)

    t_era = ftext(335, 478, "", fontsize=10, va="baseline")

    # image strip
    slots = []
    for i, s in enumerate(events):
        ax = add(335 + i * 88, 490, 76, 76)
        ax.set_xticks([]), ax.set_yticks([])
        im = ax.imshow(s["img"], cmap="gray", vmin=0, vmax=1, origin="lower", interpolation="nearest",
                       extent=[-20, 20, -20, 20])
        ax.set_xlim(-20, 20), ax.set_ylim(-20, 20)
        for sgn in (-1, 1):
            ax.plot([5 * sgn, 9 * sgn], [0, 0], color=COL[s["kind"]], lw=1.3)
            ax.plot([0, 0], [5 * sgn, 9 * sgn], color=COL[s["kind"]], lw=1.3)
        tl = ftext(335 + i * 88 + 38, 574, s["label"], fontsize=6.5, ha="center", va="top", color=INK2,
                   linespacing=1.2)
        slots.append((ax, im, tl, s))

    # --- one frame ----------------------------------------------------------------------------------------------------
    def draw(fi):
        jd, dur, ev = frames[fi]
        ra0, dec0 = float(np.interp(jd, jd_tr, ra_tr)), float(np.interp(jd, jd_tr, dec_tr))
        hel0 = np.array([np.interp(jd, jd_tr, hel_tr[:, k]) for k in range(3)])
        past = jd_tr <= jd
        hp = np.vstack([hel_tr[past], hel0])
        a_path.set_data(hp[:, 0], hp[:, 1])
        a_dot.set_data([hel0[0]], [hel0[1]])
        a_lab.set_position((hel0[0] + 3.0, hel0[1] + 2.5))
        a_pl.set_data([pl_fr[n][fi, 0] for n, *_ in PLANETS], [pl_fr[n][fi, 1] for n, *_ in PLANETS])
        b_path.set_data(*PX(hp))
        b_dot.set_data(*PX(hel0))
        b_pl.set_data(*PX(np.array([pl_fr[n][fi] for n, *_ in PLANETS])))

        c_path.set_data(np.r_[ra_tr[past], ra0], np.r_[dec_tr[past], dec0])
        c_dot.set_data([ra0], [dec0])
        e = np.linspace(-ZOOM, ZOOM, 25)
        bx = np.r_[e, np.full(25, ZOOM), e[::-1], np.full(25, -ZOOM)]
        by = np.r_[np.full(25, -ZOOM), e, np.full(25, ZOOM), e[::-1]]
        wr, wd = untangent(bx, by, ra0, dec0)
        c_win.set_data(wr, wd)
        seen = jd_o <= jd + 1e-6
        counts = []
        for k in ("plate", "DECam", "Gaia"):
            m = seen & (kind_o == k)
            c_sc[k].set_offsets(np.c_[ra_o[m], dec_o[m]] if m.any() else np.empty((0, 2)))
            xi, eta = tangent(ra_o[m], dec_o[m], ra0, dec0)
            near = (np.abs(xi) < ZOOM * 1.3) & (np.abs(eta) < ZOOM * 1.3)
            d_sc[k].set_offsets(np.c_[xi[near], eta[near]] if near.any() else np.empty((0, 2)))
            counts.append(len(set(nights[m])) if k == "DECam" else int(m.sum()))
        for t, s in zip(leg.get_texts(), (f"Schmidt plates  {counts[0]}/3", f"DECam nights  {counts[1]}/4",
                                          f"Gaia detections  {counts[2]}/106")):
            t.set_text(s)

        tr_m = (jd_tr >= jd - TRAIL * 365.25) & past
        xi, eta = tangent(np.r_[ra_tr[tr_m], ra0], np.r_[dec_tr[tr_m], dec0], ra0, dec0)
        pts = np.c_[xi, eta]
        segs = np.stack([pts[:-1], pts[1:]], 1) if len(pts) > 1 else np.empty((0, 2, 2))
        alpha = np.ceil(np.linspace(0.12, 1.0, len(segs)) * 6) / 6 if len(segs) else np.empty(0)
        rgb = np.array(matplotlib.colors.to_rgb(INK))
        d_lc.set_segments(segs)
        d_lc.set_color(np.c_[np.tile(rgb, (len(segs), 1)), alpha] if len(segs) else np.empty((0, 4)))

        if isinstance(ev, dict):
            k = int(np.argmin(np.abs(jd_o - ev["jd"])))
            c_flash.set_data([ra_o[k]], [dec_o[k]])
            fx, fy = tangent(ra_o[k], dec_o[k], ra0, dec0)
            d_flash.set_data([fx], [fy])
        else:
            c_flash.set_data([], [])
            d_flash.set_data([], [])
        for ax, im, tl, s in slots:
            taken = s["jd"] <= jd + 1e-6
            im.set_visible(taken)
            for ln in ax.lines:
                ln.set_visible(taken)
            hl = isinstance(ev, dict) and ev is s
            for sp in ax.spines.values():
                sp.set_edgecolor(COL[s["kind"]] if taken else "#3a3a3a")
                sp.set_linewidth(2.6 if hl else (1.2 if taken else 0.8))
                sp.set_linestyle("-" if taken else (0, (2, 2)))
            tl.set_color(INK if taken else "#6a6a6a")
            tl.set_fontweight("bold" if hl else "normal")

        y_, mo_, d_ = int(ymd["year"][fi]), int(ymd["month"][fi]), int(ymd["day"][fi])
        t_date.set_text(f"{y_} {MON[mo_ - 1]} {d_:02d}")
        yr = float(year_of(jd))
        if ev == "today":
            t_tag.set_text("today")
            t_era.set_text(f"Today: {r_today:.1f} au from the Sun, deep in the southern sky. It can be observed again "
                           f"from early 2027.")
        elif isinstance(ev, dict):
            t_tag.set_text("photographic plate" if ev["kind"] == "plate" else "DECam image")
            t_era.set_text(("Found decades later on this archival plate, by tracing the orbit back in time."
                            if ev["kind"] == "plate" else "Found later in archival DECam images, at the place the "
                                                          "orbit predicts."))
        else:
            t_tag.set_text("predicted place" if yr >= 2020.05 else "")
            if yr < 2013.0:
                t_era.set_text("Before 2013: nobody knew it was there, but old photographic sky surveys caught it.")
            elif yr < 2020.05:
                t_era.set_text("2013-2020: Gaia's on-board detector logged it 106 times; DECam imaged it on 4 nights.")
            else:
                t_era.set_text("Since 2020: no observations yet; the orbit predicts where it is.")
        fig.canvas.draw()
        return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())

    import subprocess
    import tempfile
    path = out / "candidate_motion.gif"
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        tmp = Path(tmp)
        lines = ["ffconcat version 1.0"]
        for fi, (_, dur, ev) in enumerate(frames):
            f = tmp / f"{fi:04d}.png"
            draw(fi).save(f)
            last = fi == len(frames) - 1          # the last file is listed twice and both copies get its duration
            lines += [f"file {f.name}", f"duration {dur / (2000 if last else 1000):.3f}"]
        lines.append(f"file {f.name}")
        (tmp / "list.txt").write_text("\n".join(lines) + "\n")
        ff = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
        subprocess.run(ff + ["-f", "concat", "-safe", "0", "-i", str(tmp / "list.txt"), "-vf",
                             "palettegen=max_colors=192:stats_mode=full", str(tmp / "palette.png")], check=True)
        subprocess.run(ff + ["-f", "concat", "-safe", "0", "-i", str(tmp / "list.txt"), "-i", str(tmp / "palette.png"),
                             "-lavfi", "paletteuse=dither=none:diff_mode=rectangle", "-vsync", "vfr", "-loop", "0",
                             str(path)], check=True)
    durs = [f[1] for f in frames]
    print(path, len(frames), "frames", f"{sum(durs) / 1000:.1f} s", f"{path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
