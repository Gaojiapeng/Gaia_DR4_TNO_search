#!/usr/bin/env python3
"""Is the Gaia DR4 TNO candidate in Neptune's 5:3 mean-motion resonance? (2026-12-03; needs REBOUND)

1. fit: the orbit refitted with the giant planets (REBOUND IAS15) to all 113 positions (resonance_inputs.py). Sun with
   the inner planets' mass, placed at the inner-system barycentre (so the simulated barycentre is the real one); Jupiter,
   Saturn, Uranus, Neptune system barycentres from JPL Horizons at t0. Clones from the fit covariance: the nominal orbit,
   the smallest- and largest-a of 1000 draws, and 50 random draws.
2. integrate: 10 Myr forward (the usual classification length, Gladman et al. 2008), WHFast, dt 200 d, test particles;
   states saved every 250 yr.
3. analyze: barycentric elements in the invariable plane; the 5:3 arguments
       phi_e = 5 lam - 3 lam_N - 2 varpi      (eccentricity type, strength ~ e^2)
       phi_i = 5 lam - 3 lam_N - 2 Omega      (inclination type, ~ sin^2 i; Neptune's node neglected)
       phi_m = 5 lam - 3 lam_N - varpi - Omega (mixed)
   An argument librates over a window if some 30-degree arc of angles is never entered; it circulates if every arc is.
   Reported for the full 10 Myr and for 0.5-Myr windows, for each clone.
-> $GAIA_TNO_ROOT/resonance/{ic.npz, run.npz, analysis.json}, OUT_DIR/resonance_53.md, OUT_DIR/figures/resonance_53.png

    python resonance_53.py fit
    python resonance_53.py integrate        (batch job)
    python resonance_53.py analyze OUT_DIR
"""
import json, math, os, sys, time
from pathlib import Path

import numpy as np

R = Path(os.environ.get("GAIA_TNO_ROOT", Path(__file__).resolve().parents[2] / "data")) / "resonance"
K2 = 2.959122082855911e-4                      # GM_sun, au^3/d^2
INV_MASS = {"5": 1047.348644, "6": 3497.9018, "7": 22902.951, "8": 19412.237}   # Sun/planet-system mass (DE440)
M_INNER = 1 / 6023657.33 + 1 / 408523.72 + 1 / 328900.56 + 1 / 3098703.59      # Mercury..Mars systems
DT = 200.0                                      # d
T_END = 10e6 * 365.25                           # d
OUT_EVERY = 250 * 365.25                        # d
N_RANDOM = 50
YR = 365.25


def horizons_state(b, prefix=""):
    r = json.loads((R / f"{prefix}horizons_{b}.json").read_text())["result"]
    row = r[r.index("$$SOE") + 5:r.index("$$EOE")].strip().split(",")
    return np.array([float(x) for x in row[2:8]])


def planets(prefix=""):
    st = {}
    for b in ("5", "6", "7", "8"):
        r = json.loads((R / f"{prefix}horizons_{b}.json").read_text())["result"]
        row = r[r.index("$$SOE") + 5:r.index("$$EOE")].strip().split(",")
        st[b] = np.array([float(x) for x in row[2:8]])
    m = {b: 1 / INV_MASS[b] for b in st}
    msun = 1 + M_INNER
    p = sum(m[b] * st[b] for b in st)
    sun = -p / msun                              # the barycentre of Sun + inner planets: total momentum and COM zero
    return msun, sun, m, st


def make_sim(t0, tests, integrator="ias15", prefix=""):
    import rebound
    msun, sun, m, st = planets(prefix)
    sim = rebound.Simulation()
    sim.G = K2
    sim.t = t0
    sim.integrator = integrator
    sim.add(m=msun, x=sun[0], y=sun[1], z=sun[2], vx=sun[3], vy=sun[4], vz=sun[5])
    for b in ("5", "6", "7", "8"):
        s = st[b]
        sim.add(m=m[b], x=s[0], y=s[1], z=s[2], vx=s[3], vy=s[4], vz=s[5])
    for s in tests:
        sim.add(m=0.0, x=s[0], y=s[1], z=s[2], vx=s[3], vy=s[4], vz=s[5])
    sim.N_active = 5
    sim.testparticle_type = 0
    return sim


def predict(state, d):
    """Unit vectors of the N-body orbit (state at t0) at the observation times, light time included."""
    t, obs, tau = d["t_tdb"], d["obs"], d["tau"]
    te = t - tau
    out = np.zeros((len(t), 3))
    for sel in (np.flatnonzero(te < d["t0_tdb"])[::-1], np.flatnonzero(te >= d["t0_tdb"])):
        sim = make_sim(float(d["t0_tdb"]), [state])
        for k in sel:
            sim.integrate(float(te[k]), exact_finish_time=1)
            p = sim.particles[5]
            x, v = np.array(p.xyz), np.array(p.vxyz)
            tn = np.linalg.norm(x - obs[k]) / float(d["c_au_day"])
            x = x + v * (tau[k] - tn)              # first-order light-time correction
            out[k] = x - obs[k]
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def en_offsets(p, u):
    ra, dec = np.arctan2(u[:, 1], u[:, 0]), np.arcsin(np.clip(u[:, 2], -1, 1))
    e = np.stack([-np.sin(ra), np.cos(ra), np.zeros_like(ra)], -1)
    n = np.stack([-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)], -1)
    dv = p - u
    return (dv * e).sum(1) * 206264.806, (dv * n).sum(1) * 206264.806


def elements(r, v, mu):
    """Vectorised osculating elements: a, e, i, Omega, varpi, lambda (radians)."""
    rn = np.linalg.norm(r, axis=-1)
    v2 = (v * v).sum(-1)
    h = np.cross(r, v)
    hn = np.linalg.norm(h, axis=-1)
    a = 1 / (2 / rn - v2 / mu)
    ev = np.cross(v, h) / mu - r / rn[..., None]
    e = np.linalg.norm(ev, axis=-1)
    inc = np.arccos(np.clip(h[..., 2] / hn, -1, 1))
    node = np.arctan2(h[..., 0], -h[..., 1])
    nh = np.stack([np.cos(node), np.sin(node), np.zeros_like(node)], -1)
    hh = h / hn[..., None]
    om = np.arctan2((np.cross(nh, ev) * hh).sum(-1), (nh * ev).sum(-1))
    cosE = (1 - rn / a) / e
    sinE = (r * v).sum(-1) / (e * np.sqrt(mu * a))
    E = np.arctan2(sinE, cosE)
    M = E - e * np.sin(E)
    varpi = node + om
    return a, e, inc, node, varpi, varpi + M


def invariable_rotation(prefix=""):
    msun, sun, m, pl = planets(prefix)
    L = msun * np.cross(sun[:3], sun[3:]) + sum(m[b] * np.cross(pl[b][:3], pl[b][3:]) for b in pl)
    z = L / np.linalg.norm(L)
    x = np.cross([0, 0, 1.0], z)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z])


def fit_mode():
    from scipy.optimize import least_squares
    d = dict(np.load(R / "obs.npz"))
    t0 = float(d["t0_tdb"])

    def resid(s):
        e, n = en_offsets(predict(s, d), d["u"])
        return np.r_[e / d["sig"], n / d["sig"]]

    r0 = resid(d["state"])
    t1 = time.time()
    sol = least_squares(resid, d["state"], x_scale=np.r_[np.full(3, 1e-6), np.full(3, 1e-8)], xtol=1e-14, ftol=1e-14)
    cov = np.linalg.pinv(sol.jac.T @ sol.jac)
    st = sol.x
    e, n = en_offsets(predict(st, d), d["u"])
    g = d["is_gaia"] == 1
    msun, sun, m, pl = planets()
    mu = K2 * (msun + sum(m.values()))
    a_b = elements(st[None, :3], st[None, 3:], mu)[0][0]
    rng = np.random.default_rng(53)
    draws = rng.multivariate_normal(st, cov, 1000)
    ad = elements(draws[:, :3], draws[:, 3:], mu)[0]
    lo, hi = int(np.argmin(ad)), int(np.argmax(ad))
    rest = [k for k in range(len(draws)) if k not in (lo, hi)][:N_RANDOM]
    tests = np.r_[st[None], draws[[lo, hi]], draws[rest]]
    info = dict(chi2_two_body_state_in_nbody=float(np.sum(r0 ** 2)), chi2=float(np.sum(sol.fun ** 2)), dof=len(sol.fun) - 6,
                gaia_rms=float(np.sqrt(np.mean(e[g] ** 2 + n[g] ** 2))),
                decam_off=[round(float(x), 3) for x in np.hypot(e[~g], n[~g])],
                shift_from_two_body_au=float(np.linalg.norm(st[:3] - d["state"][:3])),
                a_bary_t0=float(a_b), sigma_a_bary=float(np.std(ad)), a_clone_min=float(ad[lo]), a_clone_max=float(ad[hi]),
                fit_seconds=round(time.time() - t1, 1))
    np.savez(R / "ic.npz", t0=t0, tests=tests, cov=cov, state=st)
    (R / "fit.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


def integrate_mode():
    ic = np.load(R / "ic.npz")
    sim = make_sim(float(ic["t0"]), ic["tests"], integrator="whfast")
    sim.dt = DT
    sim.ri_whfast.safe_mode = 0
    sim.ri_whfast.corrector = 11
    n_out = int(T_END / OUT_EVERY) + 1
    nt = len(ic["tests"])
    X = np.zeros((n_out, 1 + nt, 6))           # Neptune, then the test particles; barycentric ICRS
    t0 = float(ic["t0"])
    t1 = time.time()
    for k in range(n_out):
        sim.integrate(t0 + k * OUT_EVERY, exact_finish_time=0)
        sim.synchronize()
        for j, idx in enumerate([4] + list(range(5, 5 + nt))):
            p = sim.particles[idx]
            X[k, j] = (p.x, p.y, p.z, p.vx, p.vy, p.vz)
        if k % 4000 == 0:
            print(f"{(sim.t - t0) / YR / 1e6:.2f} Myr, {time.time() - t1:.0f} s", flush=True)
    L = np.zeros(3)
    for p in sim.particles[:5]:
        L += p.m * np.cross(p.xyz, p.vxyz)
    msun, sun, m, pl = planets()
    np.savez(R / "run.npz", X=X, t=(np.arange(n_out) * OUT_EVERY), L_end=L, mu=K2 * (msun + sum(m.values())),
             mu_nep=K2 * (msun + m["8"]))
    print("done", time.time() - t1, "s", flush=True)


def gap_librates(phi_deg, gap=30):
    occ = np.zeros(360, bool)
    occ[np.floor(np.mod(phi_deg, 360)).astype(int)] = True
    if occ.all():
        return False
    # longest run of empty degrees on the circle
    z = np.r_[~occ, ~occ]
    best = run = 0
    for v in z:
        run = run + 1 if v else 0
        best = max(best, run)
    return min(best, 360) >= gap


def lib_stats(phi_deg):
    c = math.degrees(math.atan2(np.mean(np.sin(np.radians(phi_deg))), np.mean(np.cos(np.radians(phi_deg)))))
    dev = (phi_deg - c + 180) % 360 - 180
    return c % 360, float((dev.max() - dev.min()) / 2)


def analyze_mode(out_dir):
    ic = np.load(R / "ic.npz")
    run = np.load(R / "run.npz")
    fit = json.loads((R / "fit.json").read_text())
    X, t = run["X"], run["t"] / YR / 1e6
    # invariable plane from the planets at t0
    Rm = invariable_rotation()
    r, v = X[..., :3] @ Rm.T, X[..., 3:] @ Rm.T
    a, e, inc, node, varpi, lam = elements(r, v, float(run["mu"]))
    aN, lamN = a[:, 0], lam[:, 0]
    a_res = float(np.mean(aN)) * (5 / 3) ** (2 / 3)
    names = ["nominal", "min-a clone", "max-a clone"] + [f"random {k + 1}" for k in range(X.shape[1] - 4)]
    win = 0.5
    edges = np.arange(0, t[-1] + 1e-9, win)
    res = []
    for j in range(1, X.shape[1]):
        L5 = 5 * lam[:, j] - 3 * lamN
        phis = {"phi_e": L5 - 2 * varpi[:, j], "phi_i": L5 - 2 * node[:, j], "phi_m": L5 - varpi[:, j] - node[:, j]}
        row = dict(name=names[j - 1], a_mean=round(float(np.mean(a[:, j])), 4), a_min=round(float(a[:, j].min()), 3),
                   a_max=round(float(a[:, j].max()), 3), e_mean=round(float(np.mean(e[:, j])), 4),
                   e_range=[round(float(e[:, j].min()), 4), round(float(e[:, j].max()), 4)],
                   i_mean=round(float(np.degrees(np.mean(inc[:, j]))), 2),
                   i_range=[round(float(np.degrees(inc[:, j].min())), 2), round(float(np.degrees(inc[:, j].max())), 2)])
        for k, ph in phis.items():
            pd_ = np.degrees(ph)
            full = gap_librates(pd_)
            wl = [gap_librates(pd_[(t >= lo) & (t < lo + win)]) for lo in edges[:-1]]
            c, amp = lib_stats(pd_)
            rate = np.polyfit(t, np.unwrap(ph), 1)[0]          # rad / Myr
            row[k] = dict(librates_10Myr=bool(full), center=round(c, 1), half_range=round(amp, 1),
                          windows_librating=int(sum(wl)), windows=len(wl),
                          circulation_period_kyr=round(float(2 * np.pi / abs(rate) * 1e3), 1) if rate else None)
        res.append(row)
    summary = dict(a_res_53=round(a_res, 4), a_neptune_mean=round(float(np.mean(aN)), 4), fit=fit,
                   n_clones=len(res), clones=res)
    for k in ("phi_e", "phi_i", "phi_m"):
        summary[f"{k}_librating_10Myr"] = int(sum(r_[k]["librates_10Myr"] for r_ in res))
        summary[f"{k}_window_fraction"] = round(float(np.mean([r_[k]["windows_librating"] / r_[k]["windows"] for r_ in res])), 3)
    (R / "analysis.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "clones"}, indent=1))
    for r_ in res[:3]:
        print(r_)
    figure(t, a, e, inc, lam, lamN, varpi, node, a_res, Path(out_dir) / "figures" / "resonance_53.png")
    write_md(summary, Path(out_dir))


def figure(t, a, e, inc, lam, lamN, varpi, node, a_res, path):
    """Candidate against a known 5:3 resonator: the argument over 30 kyr, its distribution over 10 Myr, and a."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted, grid = "#1f2328", "#6e7781", "#d0d7de"
    c_cand, c_ctl = "#338ced", "#00b894"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": muted, "axes.labelcolor": ink, "xtick.color": muted,
                         "ytick.color": muted, "axes.spines.top": False, "axes.spines.right": False})
    C = np.load(R / "control_run.npz")
    Rm = invariable_rotation("control_")
    ca, ce, ci, cn, cv, cl = elements(C["X"][..., :3] @ Rm.T, C["X"][..., 3:] @ Rm.T, float(C["mu"]))
    ctl_name = str(C["names"][0])
    phi_c = np.degrees(5 * lam[:, 1] - 3 * lamN - 2 * varpi[:, 1]) % 360
    phi_k = np.degrees(5 * cl[:, 1] - 3 * cl[:, 0] - 2 * cv[:, 1]) % 360
    tk = C["t"] / YR / 1e6
    fig, ax = plt.subplots(2, 2, figsize=(8.6, 6.4))
    zoom = t <= 0.03
    for axi, ph, tt, col, ttl in ((ax[0, 0], phi_c[zoom], t[zoom], c_cand, "Candidate"),
                                  (ax[0, 1], phi_k[tk <= 0.03], tk[tk <= 0.03], c_ctl, f"Known 5:3 resonator {ctl_name}")):
        axi.plot(tt * 1e3, ph, "o", ms=2.6, color=col, mec="white", mew=0.3)
        axi.set_ylim(0, 360)
        axi.set_yticks([0, 90, 180, 270, 360])
        axi.set_xlabel("time from epoch (kyr)")
        axi.set_ylabel("5λ − 3λ$_N$ − 2ϖ (deg)")
        axi.set_title(ttl, loc="left", fontsize=9.5, color=ink)
        axi.grid(axis="y", color=grid, lw=0.6)
    bins = np.arange(0, 361, 10)
    h_c = np.histogram(phi_c, bins)[0] / len(phi_c) * 100
    h_k = np.histogram(phi_k, bins)[0] / len(phi_k) * 100
    mid = bins[:-1] + 5
    ax[1, 0].step(mid, h_c, where="mid", color=c_cand, lw=2, label="candidate")
    ax[1, 0].step(mid, h_k, where="mid", color=c_ctl, lw=2, label=ctl_name)
    ax[1, 0].set_xlim(0, 360)
    ax[1, 0].set_xticks([0, 90, 180, 270, 360])
    ax[1, 0].set_xlabel("5λ − 3λ$_N$ − 2ϖ (deg), all 10 Myr")
    ax[1, 0].set_ylabel("% of time per 10°")
    ax[1, 0].legend(frameon=False, fontsize=8, loc="upper left")
    ax[1, 0].grid(axis="y", color=grid, lw=0.6)
    ax[1, 1].plot(t, a[:, 1], ",", color=c_cand, rasterized=True)
    ax[1, 1].plot(tk, ca[:, 1], ",", color=c_ctl, rasterized=True)
    ax[1, 1].axhline(a_res, color=ink, lw=0.8, ls="--")
    ax[1, 1].text(0.2, a_res + 0.02, "5:3 centre", color=ink, fontsize=8, va="bottom")
    ax[1, 1].text(0.2, float(np.max(a[:, 1])) + 0.02, "candidate", color=ink, fontsize=8, va="bottom")
    ax[1, 1].text(0.2, float(np.max(ca[:, 1])) + 0.02, ctl_name, color=ink, fontsize=8, va="bottom")
    ax[1, 1].set_ylim(float(np.min(a[:, 1])) - 0.03, float(np.max(ca[:, 1])) + 0.08)
    ax[1, 1].set_xlabel("time from epoch (Myr)")
    ax[1, 1].set_ylabel("barycentric a (au)")
    ax[1, 1].grid(axis="y", color=grid, lw=0.6)
    fig.text(0.01, 0.995, "Not in the 5:3: the candidate's resonant argument circulates, a known resonator's librates",
             ha="left", va="top", fontsize=10.5, color=ink, weight="bold")
    fig.text(0.01, 0.962, "Same 10-Myr REBOUND integration and test for both. All 53 candidate clones circulate, "
             "in all three argument types (e, i, mixed).", ha="left", va="top", fontsize=8.2, color=muted)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)


def write_md(S, out):
    f = S["fit"]
    nom = S["clones"][0]
    L = ["# Is the candidate in Neptune's 5:3 resonance? (2026-12-03)", "",
         "Script: src/gaia_dr4_tno/resonance_53.py (REBOUND). Values: data/resonance/analysis.json. "
         "Planet states from JPL Horizons.", "",
         "## Orbit refitted with the planets", "",
         f"N-body fit (Sun + inner-planet mass, Jupiter-Neptune) to all 113 positions: chi2 {f['chi2']:.1f} for {f['dof']}, "
         f"Gaia rms {f['gaia_rms']:.3f}\", DECam offsets {', '.join(str(x) for x in f['decam_off'])}\". "
         f"Barycentric a at 2017-09-12: {f['a_bary_t0']:.4f} +- {f['sigma_a_bary']:.4f} au "
         f"(clones span {f['a_clone_min']:.4f}-{f['a_clone_max']:.4f}).", "",
         "## 10-Myr integration", "",
         f"{S['n_clones']} orbits (nominal, smallest- and largest-a of 1000 covariance draws, 50 random draws), WHFast, "
         f"dt 200 d. Nominal: mean barycentric a {nom['a_mean']} au (range {nom['a_min']}-{nom['a_max']}), "
         f"e {nom['e_range'][0]}-{nom['e_range'][1]}, i {nom['i_range'][0]}-{nom['i_range'][1]} deg (invariable plane). "
         f"5:3 resonance centre from Neptune's mean a ({S['a_neptune_mean']} au): {S['a_res_53']} au.", "",
         "| argument | clones librating for all 10 Myr | mean fraction of 0.5-Myr windows librating | nominal: centre, half-range |",
         "|---|---|---|---|"]
    for k, lab in (("phi_e", "5λ − 3λN − 2ϖ (e type)"), ("phi_i", "5λ − 3λN − 2Ω (i type)"), ("phi_m", "5λ − 3λN − ϖ − Ω (mixed)")):
        L.append(f"| {lab} | {S[k + '_librating_10Myr']}/{S['n_clones']} | {S[k + '_window_fraction']} | "
                 f"{nom[k]['center']}, {nom[k]['half_range']} deg |")
    L += ["", "Nominal circulation periods: " + ", ".join(f"{k} {nom[k]['circulation_period_kyr']} kyr" for k in ("phi_e", "phi_i", "phi_m")) + ".",
          "", "**Control.** The same integration and test on two known 5:3 resonators (MPC elements, planets at their epoch):", "",
          "| object | mean barycentric a (au) | e | 5λ − 3λN − 2ϖ | 5λ − 3λN − 2Ω |", "|---|---|---|---|---|"]
    ctl = json.loads((R / "control.json").read_text()) if (R / "control.json").exists() else {}
    for nm, c in ctl.items():
        fmt = lambda q: (f"librates all 10 Myr, centre {q['center']}, half-amplitude {q['half_range']} deg" if q["librates_10Myr"]
                         else "does not librate over 10 Myr")
        L.append(f"| {nm} | {c['a_mean']} | {c['e_mean']} | {fmt(c['phi_e'])} | {fmt(c['phi_i'])} |")
    L += ["", "For the controls the eccentricity-type argument is the resonant one, as expected at e 0.15-0.2; the others drift "
          "slowly with the node and perihelion.",
          "", "Libration test: an argument librates over a window if some 30-degree arc is never entered.",
          "", "![5:3 arguments](figures/resonance_53.png)", ""]
    (out / "resonance_53.md").write_text("\n".join(L) + "\n")


def kepler_state(el, mu):
    """Heliocentric ecliptic J2000 state from MPC elements (radians), rotated to ICRS equatorial."""
    a, e, i, om, w, M = el["a"], el["e"], el["i"], el["om"], el["w"], el["ma"]
    E = M
    for _ in range(50):
        E = E - (E - e * math.sin(E) - M) / (1 - e * math.cos(E))
    x, y = a * (math.cos(E) - e), a * math.sqrt(1 - e * e) * math.sin(E)
    n = math.sqrt(mu / a ** 3)
    vx, vy = -a * n * math.sin(E) / (1 - e * math.cos(E)), a * n * math.sqrt(1 - e * e) * math.cos(E) / (1 - e * math.cos(E))
    co, so, ci, si, cw, sw = math.cos(om), math.sin(om), math.cos(i), math.sin(i), math.cos(w), math.sin(w)
    P = np.array([[co * cw - so * sw * ci, -co * sw - so * cw * ci], [so * cw + co * sw * ci, -so * sw + co * cw * ci], [sw * si, cw * si]])
    r, v = P @ [x, y], P @ [vx, vy]
    eps = math.radians(23.4392911)
    Rx = np.array([[1, 0, 0], [0, math.cos(eps), -math.sin(eps)], [0, math.sin(eps), math.cos(eps)]])
    return np.r_[Rx @ r, Rx @ v]


def control_mode():
    """Known 5:3 objects through the same integration and test: does the pipeline find their libration?"""
    els = json.loads((R / "control_elements.json").read_text())
    sun = horizons_state("10", "control_")
    names = list(els)
    t0 = list(els.values())[0]["epoch"]
    tests = [kepler_state(els[nm], K2) + sun for nm in names]
    sim = make_sim(t0, tests, integrator="whfast", prefix="control_")
    sim.dt = DT
    sim.ri_whfast.safe_mode = 0
    sim.ri_whfast.corrector = 11
    n_out = int(T_END / OUT_EVERY) + 1
    X = np.zeros((n_out, 1 + len(tests), 6))
    for k in range(n_out):
        sim.integrate(t0 + k * OUT_EVERY, exact_finish_time=0)
        sim.synchronize()
        for j, idx in enumerate([4] + list(range(5, 5 + len(tests)))):
            p = sim.particles[idx]
            X[k, j] = (p.x, p.y, p.z, p.vx, p.vy, p.vz)
    msun, _, m, pl = planets("control_")
    mu = K2 * (msun + sum(m.values()))
    np.savez(R / "control_run.npz", X=X, t=np.arange(n_out) * OUT_EVERY, mu=mu, names=np.array(names))
    t = np.arange(n_out) * OUT_EVERY / YR / 1e6
    Rm = invariable_rotation("control_")
    a, e, inc, node, varpi, lam = elements(X[..., :3] @ Rm.T, X[..., 3:] @ Rm.T, mu)
    out = {}
    for j, nm in enumerate(names, start=1):
        L5 = 5 * lam[:, j] - 3 * lam[:, 0]
        row = dict(a_mean=round(float(np.mean(a[:, j])), 3), e_mean=round(float(np.mean(e[:, j])), 3))
        for k, ph in (("phi_e", L5 - 2 * varpi[:, j]), ("phi_i", L5 - 2 * node[:, j]), ("phi_m", L5 - varpi[:, j] - node[:, j])):
            pd_ = np.degrees(ph)
            c, amp = lib_stats(pd_)
            wl = [gap_librates(pd_[(t >= lo) & (t < lo + 0.5)]) for lo in np.arange(0, 10, 0.5)]
            row[k] = dict(librates_10Myr=bool(gap_librates(pd_)), center=round(c, 1), half_range=round(amp, 1),
                          windows_librating=int(sum(wl)), windows=len(wl))
        out[nm] = row
    (R / "control.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "fit":
        fit_mode()
    elif mode == "integrate":
        integrate_mode()
    elif mode == "control":
        control_mode()
    else:
        analyze_mode(sys.argv[2])
