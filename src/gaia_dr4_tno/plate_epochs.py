#!/usr/bin/env python3
"""Where was the candidate in the photographic-plate era (1949-2012)? N-body positions with clones.

1. integrate (needs REBOUND): the N-body fit of resonance_53.py (state at t0 = 2017-09-21 TDB, giant planets from JPL
   Horizons) integrated back to 1949-01-01 and forward to 2027-01-01 with IAS15. Test particles: the 53 clones of ic.npz plus N_EXTRA more draws
   from the fit covariance. Barycentric positions every STEP days -> $GAIA_TNO_ROOT/plates/track_nbody.npz.
2. predict(jd_utc) (needs astropy): geocentric astrometric RA/Dec (light time iterated, the Earth from astropy's built-in
   ephemeris) of the nominal orbit and every clone; the spread of the clones gives the uncertainty.

    python plate_epochs.py integrate          (REBOUND env)
    python plate_epochs.py table              (astropy env: yearly positions, uncertainty, distance, V)
"""
import json, math, os, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("GAIA_TNO_ROOT", Path(__file__).resolve().parents[2] / "data"))
OUT = ROOT / "plates"
JD_START = 2432917.5            # 1949-01-01
JD_END = 2461406.5              # 2027-01-01
STEP = 2.0                      # d
N_EXTRA = 500
C_AU_DAY = 173.1446326846693
H_V, G_SLOPE = 4.21, 0.15       # reconfirm_size.md (DECam); HG slope assumed


def integrate():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import resonance_53 as RZ
    ic = np.load(RZ.R / "ic.npz")
    rng = np.random.default_rng(1949)
    extra = rng.multivariate_normal(ic["state"], ic["cov"], N_EXTRA)
    tests = np.r_[ic["tests"], extra]            # row 0 = nominal
    t0 = float(ic["t0"])
    t1 = time.time()
    parts = []
    for times in (np.arange(t0, JD_START - STEP, -STEP), np.arange(t0 + STEP, JD_END + STEP, STEP)):
        sim = RZ.make_sim(t0, tests, integrator="ias15")      # backward to 1949, then forward to 2027
        X = np.zeros((len(times), len(tests), 3))
        for k, t in enumerate(times):
            sim.integrate(float(t), exact_finish_time=1)
            for j in range(len(tests)):
                X[k, j] = sim.particles[5 + j].xyz
        parts.append((times, X))
    times = np.r_[parts[0][0][::-1], parts[1][0]]
    X = np.concatenate([parts[0][1][::-1], parts[1][1]])
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "track_nbody.npz", t_tdb=times, X=X, n_clone_fit=len(ic["tests"]))
    print(f"{len(times)} epochs x {len(tests)} particles, {time.time() - t1:.0f} s")


class Track:
    def __init__(self):
        d = np.load(OUT / "track_nbody.npz")
        self.t, self.X = d["t_tdb"], d["X"]

    def bary(self, t_tdb):
        """Barycentric positions (n_particles, 3) at t_tdb, cubic interpolation in the 2-d table."""
        k = int(np.clip(np.searchsorted(self.t, t_tdb) - 2, 0, len(self.t) - 4))
        tt = self.t[k:k + 4]
        w = np.array([np.prod([(t_tdb - tt[m]) / (tt[j] - tt[m]) for m in range(4) if m != j]) for j in range(4)])
        return np.tensordot(w, self.X[k:k + 4], axes=1)

    def radec(self, jd_utc):
        """Geocentric astrometric RA/Dec (deg) of all particles, distance from Earth and Sun (au) of the nominal."""
        from astropy.time import Time
        from astropy.coordinates import get_body_barycentric
        t = Time(jd_utc, format="jd", scale="utc")
        tdb = t.tdb.jd
        e = get_body_barycentric("earth", t.tdb, ephemeris="builtin")
        s = get_body_barycentric("sun", t.tdb, ephemeris="builtin")
        eb = np.array([e.x.to_value("au"), e.y.to_value("au"), e.z.to_value("au")])
        sb = np.array([s.x.to_value("au"), s.y.to_value("au"), s.z.to_value("au")])
        x = self.bary(tdb)
        for _ in range(3):                       # light time of the nominal orbit (clones differ by < 1 s)
            x = self.bary(tdb - float(np.linalg.norm(x[0] - eb)) / C_AU_DAY)
        v = x - eb
        u = v / np.linalg.norm(v, axis=1, keepdims=True)
        ra = np.degrees(np.arctan2(u[:, 1], u[:, 0])) % 360
        dec = np.degrees(np.arcsin(u[:, 2]))
        delta = float(np.linalg.norm(v[0]))
        r = float(np.linalg.norm(x[0] - sb))
        return ra, dec, delta, r, float(np.degrees(np.arccos(np.dot(x[0] - sb, x[0] - eb) / (r * delta))))


def v_mag(r, delta, alpha_deg):
    a = math.radians(alpha_deg)
    phi1 = math.exp(-3.33 * math.tan(a / 2) ** 0.63)
    phi2 = math.exp(-1.87 * math.tan(a / 2) ** 1.22)
    return H_V + 5 * math.log10(r * delta) - 2.5 * math.log10((1 - G_SLOPE) * phi1 + G_SLOPE * phi2)


def spread(ra, dec):
    """Offsets of the clones from the nominal (arcsec, east and north): max and 99th-percentile radius."""
    e = (ra - ra[0] + 540) % 360 - 180
    e = e * 3600 * math.cos(math.radians(dec[0]))
    n = (dec - dec[0]) * 3600
    rad = np.hypot(e, n)
    return float(np.percentile(rad, 99)), float(rad.max()), e, n


def table():
    from astropy.time import Time
    tr = Track()
    print("year   RA        Dec      r_au  delta  V     clone spread 99%/max (arcsec)")
    for y in list(range(1950, 2014, 3)) + [2013.3]:
        jd = Time(f"{int(y)}-01-01", scale="utc").jd + (y - int(y)) * 365.25
        ra, dec, delta, r, alpha = tr.radec(jd)
        p99, mx, _, _ = spread(ra, dec)
        print(f"{y:7.1f} {ra[0]:8.3f} {dec[0]:8.3f} {r:6.2f} {delta:6.2f} {v_mag(r, delta, alpha):5.2f}  {p99:6.1f} {mx:6.1f}")


HALF_FIELD = {"1": 3.1, "2": 3.1, "3": 3.1, "4": 2.6, "5": 3.1, "6": 3.1, "7": 3.1, "8": 3.1, "9": 3.1}   # deg


def plates(csv_path):
    """SuperCOSMOS survey plates (SSA Plate table, downloaded whole) that contain the candidate's predicted place.

    Plate centres are FK4/B1950 (or J2000 if equinox 2000); the field is a square of +-HALF_FIELD deg in the tangent plane
    aligned with that equinox's RA/Dec. Writes $GAIA_TNO_ROOT/plates/plates_covering.json."""
    import csv
    from astropy.coordinates import SkyCoord, FK4
    import astropy.units as u
    rows = [{k: v.strip() for k, v in r.items()} for r in csv.DictReader(open(csv_path))]
    rows = [r for r in rows if r["surveyID"] != "0"]
    tr = Track()
    out = []
    for r in rows:
        mjd = float(r["mjd"])
        if not (tr.t[0] - 2400000.5 + 2 < mjd < tr.t[-1] - 2400000.5 - 2):
            continue
        ra, dec, delta, rh, alpha = tr.radec(mjd + 2400000.5)
        eq = float(r["equinox"])
        frame = FK4(equinox="B1950") if eq < 1999 else "icrs"
        c0 = SkyCoord(float(r["raPnt"]) * u.deg, float(r["decPnt"]) * u.deg, frame=frame)
        p = SkyCoord(ra[0] * u.deg, dec[0] * u.deg, frame="icrs").transform_to(c0.frame)
        off = c0.spherical_offsets_to(p)
        xi, eta = off[0].deg, off[1].deg
        h = HALF_FIELD[r["surveyID"]]
        if abs(xi) > h + 0.2 or abs(eta) > h + 0.2:
            continue
        p99, mx, _, _ = spread(ra, dec)
        ra2, dec2, *_ = tr.radec(mjd + 2400000.5 + 1 / 24)
        rate = float(np.hypot(((ra2[0] - ra[0] + 540) % 360 - 180) * math.cos(math.radians(dec[0])), dec2[0] - dec[0]) * 3600)
        out.append(dict(plateID=int(r["plateID"]), survey=int(r["surveyID"]), field=int(r["fieldID"]),
                        emulsion=r["emulsion"], filter=r["filterID"], utdate=r["utDateObs"][:10], mjd=mjd,
                        exp_min=float(r["expLength"]), xi_deg=round(xi, 3), eta_deg=round(eta, 3),
                        inside=bool(abs(xi) <= h and abs(eta) <= h), ra=float(ra[0]), dec=float(dec[0]),
                        unc99_arcsec=round(p99, 1), unc_max_arcsec=round(mx, 1), rate_arcsec_h=round(rate, 2),
                        r_au=round(rh, 2), delta_au=round(delta, 2), V=round(v_mag(rh, delta, alpha), 2)))
    out.sort(key=lambda x: x["mjd"])
    (OUT / "plates_covering.json").write_text(json.dumps(out, indent=1))
    for x in out:
        print(f"{x['utdate']} survey {x['survey']} plate {x['plateID']:7d} {x['emulsion']:6s} {x['filter']:6s} "
              f"exp {x['exp_min']:5.0f} edge {'in ' if x['inside'] else 'EDGE'} xi {x['xi_deg']:+.2f} eta {x['eta_deg']:+.2f} "
              f"V {x['V']:.2f} unc99 {x['unc99_arcsec']:.1f}\" rate {x['rate_arcsec_h']:.2f}\"/h")


if __name__ == "__main__":
    {"integrate": integrate, "table": table, "plates": lambda: plates(sys.argv[2])}[sys.argv[1]]()
