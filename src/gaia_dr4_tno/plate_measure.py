#!/usr/bin/env python3
"""The candidate's detections on the SuperCOSMOS plates, and an orbit refit that includes them.

Timing: SSA's MJD for a plate is the mid-exposure time computed from the logged date (taken as UT) and the logged LST.
For the ESO Schmidt plates the logged date is the local date of the evening, so the UT date is one day later: the true
mid-exposure is one sidereal day (0.99727 d) after SSA's MJD. Both ESO detections need exactly this shift; the Palomar
(POSS-I) plate needs none.

1. measure (astropy env): on each real-track target plate, the plate's own detection (IAM_DATA) nearest the predicted
   place at the corrected time; position, calibrated magnitude, shape, offsets from the prediction; the orphan density
   of that plate (detections with no counterpart within 2.5" on the other-epoch plates of the same spot) and the chance
   of an orphan this close. Writes $GAIA_TNO_ROOT/plates/plate_detections.json and plates/obs_plates.npz.
2. refit (REBOUND env): the N-body fit of resonance_53.py with the plate positions added (sigma 0.5" ESO, 0.8" POSS-I).
   Writes plates/fit_with_plates.json.

    python plate_measure.py measure
    python plate_measure.py refit
"""
import json, math, os, sys
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("GAIA_TNO_ROOT", Path(__file__).resolve().parents[2] / "data"))
P = ROOT / "plates"
SIDEREAL_DAY = 0.99726957
SHIFT = {"ESO-R": SIDEREAL_DAY}
SIGMA = {"ESO-R": 0.5, "POSS-I E": 0.8, "SERC-J": 0.5, "SERC-R/AAO-R": 0.5, "SERC-I": 0.6}
MATCH = 4.0   # arcsec: a detection within this of the corrected prediction counts


def measure():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import plate_check as PC, plate_epochs as PE
    from astropy.time import Time
    from astropy.coordinates import get_body_barycentric
    res = json.loads((P / "check" / "plates_check.json").read_text())
    tr = PE.Track()
    out = []
    for x in res:
        if not x["real"] or x["status"] != "ok":
            continue
        c = PC.load(x["n_tgt"])
        cmps = [PC.load(n) for n in x["n_cmp"]]
        mjd = c["mjd"] + SHIFT.get(x["survey"], 0.0)
        ra, dec, delta, rh, alpha = tr.radec(mjd + 2400000.5)
        p99, _, _, _ = PE.spread(ra, dec)
        ra0, dec0 = float(ra[0]), float(dec[0])
        d = PC.sep_arcsec(ra0, dec0, c["det_ra"], c["det_dec"])
        # orphans in the central 130" (inside every comparison cutout)
        orph = []
        for k in range(len(c["det_ra"])):
            r_, d_ = float(c["det_ra"][k]), float(c["det_dec"][k])
            if PC.sep_arcsec(ra0, dec0, r_, d_) > 130:
                continue
            near = [float(PC.sep_arcsec(r_, d_, cc["det_ra"], cc["det_dec"]).min()) if len(cc["det_ra"]) else 99
                    for cc in cmps]
            if min(near) > 2.5:
                orph.append(k)
        dens = len(orph) / (math.pi * 130 ** 2)              # per arcsec^2
        k = int(np.argmin(d)) if len(d) else None
        row = dict(date=x["date"], survey=x["survey"], plate=c["plate"], exp_min=c["exp_min"], emulsion=c["emulsion"],
                   filter=c["filt"], mjd_ssa=c["mjd"], mjd_mid=mjd, time_shift_d=SHIFT.get(x["survey"], 0.0),
                   pred_ra=ra0, pred_dec=dec0, unc99=round(p99, 1), V_pred=round(PE.v_mag(rh, delta, alpha), 2),
                   n_comparisons=len(cmps), orphan_density_per_arcmin2=round(dens * 3600, 3))
        if k is not None and d[k] < MATCH and k in orph:
            e = ((c["det_ra"][k] - ra0 + 540) % 360 - 180) * 3600 * math.cos(math.radians(dec0))
            n = (c["det_dec"][k] - dec0) * 3600
            ds = PC.sep_arcsec(float(c["det_ra"][k]), float(c["det_dec"][k]), c["sub_ra"], c["sub_dec"])
            j = int(np.argmin(ds))
            mags = {m: round(float(v[j]), 2) for m, v in c["sub_mag"].items() if ds[j] < 1.5 and float(v[j]) < 90}
            sc = 1e-2 * 1e-3 * 67.14 if x["survey"] != "ESO-R" else 1e-2 * 1e-3 * 67.5   # 0.01 um -> arcsec
            row.update(found=True, ra=float(c["det_ra"][k]), dec=float(c["det_dec"][k]), off_e=round(float(e), 2),
                       off_n=round(float(n), 2), sep=round(float(d[k]), 2), area_px=int(c["det_area"][k]),
                       a_arcsec=round(float(c["det_a"][k]) * sc, 2), b_arcsec=round(float(c["det_b"][k]) * sc, 2),
                       pa_deg=float(c["det_pa"][k]), mags=mags,
                       p_chance=round(1 - math.exp(-dens * math.pi * float(d[k]) ** 2), 5))
        else:
            row.update(found=False)
        out.append(row)
    (P / "plate_detections.json").write_text(json.dumps(out, indent=1))
    for r in out:
        print(json.dumps(r))
    # observations for the refit
    found = [r for r in out if r["found"]]
    t = Time([r["mjd_mid"] for r in found], format="mjd", scale="utc")
    eb = get_body_barycentric("earth", t.tdb, ephemeris="builtin")
    obs = np.stack([eb.x.to_value("au"), eb.y.to_value("au"), eb.z.to_value("au")], -1)
    ra, dec = np.radians([r["ra"] for r in found]), np.radians([r["dec"] for r in found])
    u = np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], -1)
    delta = np.array([tr.radec(r["mjd_mid"] + 2400000.5)[2] for r in found])
    np.savez(P / "obs_plates.npz", t_tdb=t.tdb.jd, obs=obs, u=u, sig=np.array([SIGMA[r["survey"]] for r in found]),
             tau=delta / PE.C_AU_DAY, label=np.array([f"{r['survey']} {r['date']}" for r in found]))


def refit():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import resonance_53 as RZ
    from scipy.optimize import least_squares
    d0 = dict(np.load(RZ.R / "obs.npz"))
    pl = dict(np.load(P / "obs_plates.npz"))
    d = dict(d0)
    for k in ("t_tdb", "obs", "u", "sig", "tau"):
        d[k] = np.concatenate([d0[k], pl[k]])
    d["is_gaia"] = np.concatenate([d0["is_gaia"], np.full(len(pl["t_tdb"]), 2)])
    ic = np.load(RZ.R / "ic.npz")

    def resid(s, dd):
        e, n = RZ.en_offsets(RZ.predict(s, dd), dd["u"])
        return np.r_[e / dd["sig"], n / dd["sig"]], e, n

    _, e0, n0 = resid(ic["state"], d)
    sol = least_squares(lambda s: resid(s, d)[0], ic["state"], x_scale=np.r_[np.full(3, 1e-6), np.full(3, 1e-8)],
                        xtol=1e-14, ftol=1e-14)
    r1, e1, n1 = resid(sol.x, d)
    cov = np.linalg.pinv(sol.jac.T @ sol.jac)
    msun, sun, m, _ = RZ.planets()
    mu = RZ.K2 * (msun + sum(m.values()))
    a0 = RZ.elements(ic["state"][None, :3], ic["state"][None, 3:], mu)
    a1 = RZ.elements(sol.x[None, :3], sol.x[None, 3:], mu)
    draws = np.random.default_rng(7).multivariate_normal(sol.x, cov, 2000)
    ad = RZ.elements(draws[:, :3], draws[:, 3:], mu)[0]
    g, dc, p = d["is_gaia"] == 1, d["is_gaia"] == 0, d["is_gaia"] == 2
    info = dict(n_obs=int(len(d["t_tdb"])), n_plates=int(p.sum()), chi2=float(np.sum(r1 ** 2)), dof=int(len(r1) - 6),
                plates_before=[dict(label=str(l), e=round(float(a), 2), n=round(float(b), 2))
                               for l, a, b in zip(pl["label"], e0[p], n0[p])],
                plates_after=[dict(label=str(l), e=round(float(a), 2), n=round(float(b), 2))
                              for l, a, b in zip(pl["label"], e1[p], n1[p])],
                gaia_rms_before=float(np.sqrt(np.mean(e0[g] ** 2 + n0[g] ** 2))),
                gaia_rms_after=float(np.sqrt(np.mean(e1[g] ** 2 + n1[g] ** 2))),
                decam_after=[round(float(x), 3) for x in np.hypot(e1[dc], n1[dc])],
                a_bary_before=float(a0[0][0]), a_bary_after=float(a1[0][0]), sigma_a_after=float(np.std(ad)),
                e_after=float(a1[1][0]), i_after_deg=float(np.degrees(a1[2][0])), state=sol.x.tolist(), cov=cov.tolist(),
                t0_tdb=float(d["t0_tdb"]))
    (P / "fit_with_plates.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k not in ("state", "cov")}, indent=1))


if __name__ == "__main__" and sys.argv[1] in ("measure", "refit"):
    {"measure": measure, "refit": refit}[sys.argv[1]]()


def figure(out_dir):
    """Stamps: each plate with a detection (60" box at the predicted place, corrected time) and the other-epoch plates
    of the same spot."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import plate_check as PC
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    det = [r for r in json.loads((P / "plate_detections.json").read_text()) if r["found"]]
    det.sort(key=lambda r: r["mjd_mid"])
    res = {x["n_tgt"]: x for x in json.loads((P / "check" / "plates_check.json").read_text())
           if x["real"] and x["status"] == "ok"}
    reqs = {r["n"]: r for r in json.loads((P / "sss" / "requests.json").read_text())}
    rows = []
    for r in det:
        x = next(v for v in res.values() if v["date"] == r["date"] and v["survey"] == r["survey"])
        rows.append((r, [x["n_tgt"]] + x["n_cmp"]))
    ncol = max(len(n) for _, n in rows)
    fig, axs = plt.subplots(len(rows), ncol, figsize=(2.5 * ncol, 3.05 * len(rows)), squeeze=False)
    half = 30.0
    for i, (r, ns) in enumerate(rows):
        for j, n in enumerate(ns):
            ax = axs[i, j]
            c = PC.load(n)
            w = PC.wcs_of(c["hdr"])
            px, py = w.all_world2pix(r["pred_ra"], r["pred_dec"], 0)
            sc = abs(c["hdr"]["CD2_2"]) * 3600
            s = half / sc
            y0, y1, x0, x1 = int(py - s), int(py + s) + 1, int(px - s), int(px + s) + 1
            sub = c["img"][max(y0, 0):y1, max(x0, 0):x1]
            lo, hi = np.percentile(sub, [2, 99.7])
            ax.imshow(sub, origin="lower", cmap="gray_r", vmin=lo, vmax=hi, interpolation="nearest",
                      extent=[(max(x0, 0) - px) * sc, (x1 - px) * sc, (max(y0, 0) - py) * sc, (y1 - py) * sc])
            ax.invert_xaxis() if c["hdr"]["CD1_1"] > 0 else None
            for t in (-1, 1):   # tick marks 6-10" from the predicted place, outside the image of the object
                ax.plot([6 * t, 10 * t], [0, 0], color="#e0453a" if j == 0 else "#257de0", lw=1.2)
                ax.plot([0, 0], [6 * t, 10 * t], color="#e0453a" if j == 0 else "#257de0", lw=1.2)
            ax.set_xticks([]), ax.set_yticks([])
            band = reqs[n]["band"]
            name = PC.SURVEY_OF_BAND[band]
            if j == 0:
                ax.set_title(f"{name} {r['date']}\nR {r['mags'].get('R_1', float('nan')):.2f}, {r['sep']:.1f}\" from "
                             f"prediction", fontsize=7.5, color="#b8322a")
            else:
                ax.set_title(f"{name} {c['date']}\n(other epoch: empty)", fontsize=7.5)
        for j in range(len(ns), ncol):
            axs[i, j].axis("off")
    fig.suptitle("The candidate on archival Schmidt plates (SuperCOSMOS scans; 60\" boxes, north up, east left;\n"
                 "ticks: predicted place from the 2013-2020 orbit; ESO times one sidereal day after the SSA MJD)",
                 fontsize=8.5)
    fig.tight_layout()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "plates_recovery.png", dpi=170)
    print(out / "plates_recovery.png")


if __name__ == "__main__" and sys.argv[1] == "figure":
    figure(sys.argv[2])
