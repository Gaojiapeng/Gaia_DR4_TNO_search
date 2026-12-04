#!/usr/bin/env python3
"""DECaPS DR2 objects at the candidate's predicted places, queried without revealing them (2026-12-03).

The DECaPS2 band-merged table (NOIRLab Data Lab, decaps_dr2.object) is indexed by sky pixel (ring256, nside 256,
0.23 deg) but not by epoch. The query asks for short-lived objects (epochrange < 0.05 d) in the pixels around the
candidate's places at the DECaPS exposures (3x3 neighbourhoods) mixed with 3x as many decoy pixels spread over the
DECaPS footprint, in one shuffled IN list. Matching to the predicted places is done locally.
"""
import json, os, random, sys, time, urllib.error, urllib.parse, urllib.request
from pathlib import Path
import numpy as np
import healpy as hp
sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_candidate as PC
from tno_common import G

EXT = Path(os.environ.get("GAIA_TNO_ROOT", Path(__file__).resolve().parents[2] / "data")) / "external"
OUT = str(EXT / "decaps2" / "tap_short_lived.csv")
TAP = "https://datalab.noirlab.edu/tap"
from astropy.time import Time
_ce = json.load(open(EXT / "noirlab_decam_meta" / "candidate_exposures.json"))
EXPOSURES = [Time(c["dateobs_center"].rstrip("Z"), scale="utc").mjd for c in _ce if c["proposal"] in ("2016B-0279", "2018B-0271")]  # DECaPS
rng = random.Random(4096)

ob, _ = PC._candidate_full()
jd = np.array(EXPOSURES) + 2400000.5
pr, pd = PC._geocentric_path(ob, jd)
target = set()
for a, d in zip(np.ravel(pr), np.ravel(pd)):
    p = hp.ang2pix(256, a, d, lonlat=True)
    target |= {int(p)} | {int(x) for x in hp.get_all_neighbours(256, p) if x >= 0}
decoys = set()
while len(decoys) < 3 * len(target):
    l = rng.uniform(240, 365) % 360
    b = rng.uniform(-9, 9)
    c = hp.rotator.Rotator(coord=["G", "C"])
    th, ph = c(np.radians(90 - b), np.radians(l))
    p = int(hp.ang2pix(256, th, ph))
    if p not in target:
        decoys.add(p)
pix = list(target | decoys)
rng.shuffle(pix)
q = ("SELECT ra, dec, epochmean, epochrange, ndet, mean_mag_g, mean_mag_r, mean_mag_i, mean_mag_z, mean_mag_y, ring256 "
     f"FROM decaps_dr2.object WHERE ring256 IN ({', '.join(map(str, pix))}) AND epochrange < 0.05")
print(len(target), "target pixels,", len(decoys), "decoys", flush=True)
data = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": q}).encode()
t0 = time.time()
try:
    res = urllib.request.urlopen(urllib.request.Request(TAP + "/sync", data=data), timeout=1800).read()
except urllib.error.HTTPError as e:
    print(e.code, e.read().decode()[:3000])
    sys.exit(1)
open(OUT, "wb").write(res)
print(f"{len(res) / 1e6:.1f} MB in {time.time() - t0:.0f} s", flush=True)
json.dump(dict(target=sorted(target), decoys=sorted(decoys)), open(OUT.replace(".csv", "_pixels.json"), "w"))
print("written", OUT, flush=True)
