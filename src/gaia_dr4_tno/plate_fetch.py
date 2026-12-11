#!/usr/bin/env python3
"""Fetch SuperCOSMOS plate cutouts at the candidate's plate-epoch places.

The candidate's place on every SSA survey plate that covers it (plates_covering.json) is requested in every waveband
available at that place, so each place also gets the other-epoch plates of the same spot for comparison.

Inputs: $GAIA_TNO_ROOT/plates/plates_covering.json (plate_epochs.py plates).
Output: $GAIA_TNO_ROOT/plates/sss/NNN.fits.gz, NNN.tab, NNN.html, requests.json.

    python plate_fetch.py plan
    python plate_fetch.py fetch
"""
import json, os, random, re, sys, time, urllib.parse, urllib.request
from pathlib import Path

ROOT = Path(os.environ.get("GAIA_TNO_ROOT", Path(__file__).resolve().parents[2] / "data"))
P = ROOT / "plates"
OUT = P / "sss"
SIZE = 5.0                      # arcmin
URL = "http://www-wfau.roe.ac.uk/sss/cgi-bin/pixel.cgi"


def bands(dec):
    if dec > 2.0:
        return ["B", "F", "N", "A"]
    b = ["J", "R", "I"]
    if dec < -17.5:
        b.append("E")
    if -21.0 < dec < 3.0:
        b.append("P")
    return b


def plan():
    places = json.loads((P / "plates_covering.json").read_text())
    reqs = []
    for x in places:
        for b in bands(x["dec"]):
            reqs.append(dict(n=len(reqs), ra=x["ra"], dec=x["dec"], band=b, plate_wanted=x["plateID"], mjd=x["mjd"]))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "requests.json").write_text(json.dumps(reqs, indent=0))
    print(len(places), "plate places,", len(reqs), "requests")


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
