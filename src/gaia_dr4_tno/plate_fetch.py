#!/usr/bin/env python3
"""Fetch SuperCOSMOS plate cutouts at the candidate's plate-epoch places, mixed with decoy tracks.

The candidate's place is never requested alone: every request belongs to one of 1 + N_DECOY TNO-like tracks (random
two-body orbits, a 38-48 au, e < 0.15, i < 45 deg), each requested at the SSA survey plates that cover it, in every
waveband available at that place. The order is shuffled and paced. Which track is real is kept locally only
($GAIA_TNO_ROOT/plates/sss/targets.json).

Inputs: $GAIA_TNO_ROOT/plates/plates_covering.json (plate_epochs.py plates) and plates/ssa/plates.csv (SSA Plate table).
Output: $GAIA_TNO_ROOT/plates/sss/NNN.fits.gz, NNN.tab, NNN.html, requests.json, targets.json.

    python plate_fetch.py plan
    python plate_fetch.py fetch
"""
import csv, json, math, os, random, re, sys, time, urllib.parse, urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("GAIA_TNO_ROOT", Path(__file__).resolve().parents[2] / "data"))
P = ROOT / "plates"
OUT = P / "sss"
N_DECOY = 7
SIZE = 5.0                      # arcmin
URL = "http://www-wfau.roe.ac.uk/sss/cgi-bin/pixel.cgi"
GM = 2.959122082855911e-4
EPS = math.radians(23.4392911)
HALF = {"1": 3.1, "2": 3.1, "3": 3.1, "4": 2.6, "5": 3.1, "6": 3.1, "7": 3.1, "8": 3.1, "9": 3.1}


def bands(dec):
    if dec > 2.0:
        return ["B", "F", "N", "A"]
    b = ["J", "R", "I"]
    if dec < -17.5:
        b.append("E")
    if -21.0 < dec < 3.0:
        b.append("P")
    return b


def kepler_radec(el, mjd, earth):
    """Geocentric RA/Dec (deg) of a two-body heliocentric orbit at times mjd; earth = heliocentric ICRS (n, 3) au."""
    a, e, i, node, peri, M0, mjd0 = el
    n = math.sqrt(GM / a ** 3)
    M = M0 + n * (mjd - mjd0)
    E = M.copy()
    for _ in range(30):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    xp, yp = a * (np.cos(E) - e), a * math.sqrt(1 - e * e) * np.sin(E)
    cO, sO, ci, si, cw, sw = math.cos(node), math.sin(node), math.cos(i), math.sin(i), math.cos(peri), math.sin(peri)
    x = (cO * cw - sO * sw * ci) * xp + (-cO * sw - sO * cw * ci) * yp
    y = (sO * cw + cO * sw * ci) * xp + (-sO * sw + cO * cw * ci) * yp
    z = (sw * si) * xp + (cw * si) * yp
    X = np.stack([x, y * math.cos(EPS) - z * math.sin(EPS), y * math.sin(EPS) + z * math.cos(EPS)], -1) - earth
    return np.degrees(np.arctan2(X[:, 1], X[:, 0])) % 360, np.degrees(np.arcsin(X[:, 2] / np.linalg.norm(X, axis=1)))


def plan():
    from astropy.time import Time
    from astropy.coordinates import get_body_barycentric, SkyCoord, FK4
    import astropy.units as u
    rows = [{k: v.strip() for k, v in r.items()} for r in csv.DictReader(open(P / "ssa" / "plates.csv"))]
    rows = [r for r in rows if r["surveyID"] != "0"]
    mjd = np.array([float(r["mjd"]) for r in rows])
    t = Time(mjd, format="mjd", scale="utc")
    eb, sb = get_body_barycentric("earth", t.tdb, ephemeris="builtin"), get_body_barycentric("sun", t.tdb, ephemeris="builtin")
    earth = np.stack([(eb.x - sb.x).to_value("au"), (eb.y - sb.y).to_value("au"), (eb.z - sb.z).to_value("au")], -1)
    cen = SkyCoord([float(r["raPnt"]) for r in rows] * u.deg, [float(r["decPnt"]) for r in rows] * u.deg,
                   frame=FK4(equinox="B1950")).icrs
    cen = SkyCoord(cen.ra, cen.dec, frame="icrs")
    half = np.array([HALF[r["surveyID"]] for r in rows])

    def covered(ra, dec):
        p = SkyCoord(ra * u.deg, dec * u.deg, frame="icrs")
        dra, ddec = cen.spherical_offsets_to(p)
        return np.flatnonzero((np.abs(dra.deg) <= half) & (np.abs(ddec.deg) <= half))

    real = json.loads((P / "plates_covering.json").read_text())
    tracks = [[dict(ra=x["ra"], dec=x["dec"], plate=x["plateID"], mjd=x["mjd"]) for x in real]]
    rng = np.random.default_rng(int(time.time()) % 100000)
    while len(tracks) < 1 + N_DECOY:
        el = (rng.uniform(38, 48), rng.uniform(0, 0.15), math.radians(rng.uniform(0, 45)),
              rng.uniform(0, 2 * math.pi), rng.uniform(0, 2 * math.pi), rng.uniform(0, 2 * math.pi), 58000.0)
        ra, dec = kepler_radec(el, mjd, earth)
        k = covered(ra, dec)
        if not (len(real) - 2 <= len(k) <= len(real) + 3):
            continue
        tracks.append([dict(ra=float(ra[j]), dec=float(dec[j]), plate=int(rows[j]["plateID"]), mjd=float(mjd[j])) for j in k])
    order = list(range(len(tracks)))
    random.SystemRandom().shuffle(order)          # the real track gets a random label
    reqs = []
    for lab, ti in enumerate(order):
        for p in tracks[ti]:
            for b in bands(p["dec"]):
                reqs.append(dict(track=lab, ra=p["ra"], dec=p["dec"], band=b, plate_wanted=p["plate"], mjd=p["mjd"]))
    random.SystemRandom().shuffle(reqs)
    for n, r in enumerate(reqs):
        r["n"] = n
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "requests.json").write_text(json.dumps(reqs, indent=0))
    (OUT / "targets.json").write_text(json.dumps({"real_track_label": order.index(0)}))
    print(len(tracks), "tracks,", len(reqs), "requests,", sum(len(x) for x in tracks), "plate places")


def sexa(ra, dec):
    h = ra / 15
    s = "-" if dec < 0 else "+"
    d = abs(dec)
    return (f"{int(h):02d} {int(h * 60 % 60):02d} {h * 3600 % 60:06.3f} "
            f"{s}{int(d):02d} {int(d * 60 % 60):02d} {d * 3600 % 60:05.2f}")


def fetch():
    reqs = json.loads((OUT / "requests.json").read_text())
    for r in reqs:
        f = OUT / f"{r['n']:03d}.html"
        if f.exists():
            continue
        data = urllib.parse.urlencode(dict(coords=sexa(r["ra"], r["dec"]), equinox="2", size=f"{SIZE:g}",
                                           waveband=r["band"], gif="0")).encode()
        try:
            html = urllib.request.urlopen(urllib.request.Request(URL, data=data), timeout=180).read().decode("latin-1")
        except Exception as ex:
            print(r["n"], "error", ex, flush=True)
            time.sleep(30)
            continue
        f.write_text(html)
        for ext in ("fits.gz", "tab"):
            m = re.search(r"href='(http[^']+\." + re.escape(ext) + ")'", html)
            if m:
                try:
                    (OUT / f"{r['n']:03d}.{ext}").write_bytes(urllib.request.urlopen(m.group(1), timeout=180).read())
                except Exception as ex:
                    print(r["n"], ext, "error", ex, flush=True)
        print(r["n"], r["band"], "ok" if (OUT / f"{r['n']:03d}.fits.gz").exists() else "no image", flush=True)
        time.sleep(random.uniform(3, 9))


if __name__ == "__main__":
    {"plan": plan, "fetch": fetch}[sys.argv[1]]()
