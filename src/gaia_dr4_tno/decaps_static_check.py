#!/usr/bin/env python3
"""Are the DECam detections static stars? DECaPS DR2 objects at the detection places, decoy-masked (2026-12-03).

All DECaPS objects in the nest4096 pixels (0.86') around each DECam detection (3x3 neighbourhoods), mixed with 3x as
many decoy pixels over the DECaPS footprint in one shuffled IN list (Data Lab TAP). Locally: objects within 1.5" of
each detection. A persistent object (seen over > 1 day) there means a static star; none, or only a short-lived one
from the detection's own night, means the detection is a mover.
"""
import json, os, random, sys, time, urllib.error, urllib.parse, urllib.request
from pathlib import Path
import numpy as np
import healpy as hp
import pandas as pd

D = str(Path(os.environ.get("GAIA_TNO_ROOT", Path(__file__).resolve().parents[2] / "data")) / "external") + "/"
rows = [r for r in json.load(open(D + "decam_check.json")) if r.get("ccd") and r.get("offset_arcsec", 9) < 1.0]
rng = random.Random(4097)
target = set()
for r in rows:
    p = hp.ang2pix(4096, r["pred_ra"], r["pred_dec"], lonlat=True, nest=True)
    target |= {int(p)} | {int(x) for x in hp.get_all_neighbours(4096, p, nest=True) if x >= 0}
rot = hp.rotator.Rotator(coord=["G", "C"])
decoys = set()
while len(decoys) < 3 * len(target):
    th, ph = rot(np.radians(90 - rng.uniform(-9, 9)), np.radians(rng.uniform(240, 365) % 360))
    p = int(hp.ang2pix(4096, th, ph, nest=True))
    if p not in target:
        decoys.add(p)
pix = list(target | decoys)
rng.shuffle(pix)
q = ("SELECT ra, dec, ndet, epochrange, epochmean, mean_mag_g, mean_mag_r, mean_mag_y, nest4096 FROM decaps_dr2.object "
     f"WHERE nest4096 IN ({', '.join(map(str, pix))})")
print(len(rows), "detections,", len(target), "target pixels,", len(decoys), "decoys", flush=True)
data = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": q}).encode()
try:
    res = urllib.request.urlopen(urllib.request.Request("https://datalab.noirlab.edu/tap/sync", data=data), timeout=1800).read()
except urllib.error.HTTPError as e:
    sys.exit(f"{e.code} {e.read().decode()[:2000]}")
open(D + "decaps2/tap_static.csv", "wb").write(res)
df = pd.read_csv(D + "decaps2/tap_static.csv")
print("objects returned:", len(df), flush=True)
out = []
for r in rows:
    a0, d0 = np.radians(r["pred_ra"]), np.radians(r["pred_dec"])
    a, d = np.radians(df.ra.values), np.radians(df.dec.values)
    s = np.degrees(np.arccos(np.clip(np.sin(d) * np.sin(d0) + np.cos(d) * np.cos(d0) * np.cos(a - a0), -1, 1))) * 3600
    k = np.flatnonzero(s < 1.5)
    near = [dict(sep=round(float(s[i]), 2), ndet=int(df.ndet.values[i]), epochrange_d=round(float(df.epochrange.values[i]), 3),
                 epochmean=round(float(df.epochmean.values[i]), 4), g=float(df.mean_mag_g.values[i]), r=float(df.mean_mag_r.values[i]))
            for i in k]
    static = any(n["epochrange_d"] > 1 for n in near)
    out.append(dict(utc=r["utc"], file=r["file"], band=r["band"], decaps_within_1p5=near, static_star_there=static))
    print(r["utc"], r["band"], "static star there" if static else "no persistent DECaPS object", near, flush=True)
json.dump(out, open(D + "decaps_static_check.json", "w"), indent=1)
