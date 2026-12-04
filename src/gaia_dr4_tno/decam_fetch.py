#!/usr/bin/env python3
"""Download the DECam exposures that could contain the candidate, hidden among decoys (2026-12-03).

Targets: candidate_exposures.json (decam_check selection from the date-only metadata harvest). For each target, 3
decoy exposures from the same night and programme where possible (else same programme, else same quarter), at least
5 deg from the candidate. Whole InstCal files are fetched by md5 through /api/retrieve/, in shuffled order, so the
archive sees ordinary whole-exposure downloads and no position. Which files are targets stays local (targets.json).
"""
import hashlib, json, glob, os, random, time, urllib.request
from pathlib import Path
import numpy as np

META = Path(os.environ.get("GAIA_TNO_ROOT", Path(__file__).resolve().parents[2] / "data")) / "external" / "noirlab_decam_meta"
OUT = Path(os.environ.get("GAIA_TNO_ROOT", Path(__file__).resolve().parents[2] / "data")) / "external" / "decam_images"
OUT.mkdir(parents=True, exist_ok=True)
rng = random.Random(20261203)

tg = [t for t in json.load(open(META / "candidate_exposures.json")) if t["public"]]
rows = []
for f in sorted(glob.glob(str(META / "20*.json"))):
    rows += json.load(open(f))
pub = [r for r in rows if (r["release_date"] or "9999") <= "2026-12-03" and r["ra_center"] is not None]
tmd5 = {t["md5sum"] for t in tg}

def far(r, t):
    a1, d1, a2, d2 = map(np.radians, (r["ra_center"], r["dec_center"], t["pred_ra"], t["pred_dec"]))
    return np.degrees(np.arccos(np.clip(np.sin(d1) * np.sin(d2) + np.cos(d1) * np.cos(d2) * np.cos(a1 - a2), -1, 1))) > 5

decoys = []
for t in tg:
    night = t["dateobs_center"][:10]
    pools = [[r for r in pub if r["proposal"] == t["proposal"] and r["dateobs_center"][:10] == night],
             [r for r in pub if r["proposal"] == t["proposal"]],
             [r for r in pub if r["dateobs_center"][:7] == t["dateobs_center"][:7]]]
    got = []
    for pool in pools:
        pool = [r for r in pool if r["md5sum"] not in tmd5 and far(r, t) and r["md5sum"] not in {d["md5sum"] for d in decoys + got}]
        rng.shuffle(pool)
        got += pool[:3 - len(got)]
        if len(got) == 3:
            break
    decoys += got

jobs = [(t["md5sum"], t["archive_filename"].rsplit("/", 1)[-1]) for t in tg] + \
       [(d["md5sum"], d["archive_filename"].rsplit("/", 1)[-1]) for d in decoys]
rng.shuffle(jobs)
(OUT / "targets.json").write_text(json.dumps([dict(md5=t["md5sum"], file=t["archive_filename"].rsplit("/", 1)[-1]) for t in tg], indent=1))
print(f"{len(tg)} targets, {len(decoys)} decoys", flush=True)
def fetch(job):
    md5, name = job
    f = OUT / name
    if f.exists() and hashlib.md5(f.read_bytes()).hexdigest() == md5:
        return
    for attempt in range(4):
        try:
            t0 = time.time()
            data = urllib.request.urlopen(f"https://astroarchive.noirlab.edu/api/retrieve/{md5}/", timeout=1800).read()
            if hashlib.md5(data).hexdigest() != md5:
                raise IOError("md5 mismatch")
            f.write_bytes(data)
            print(name, f"{len(data) / 1e6:.0f} MB {time.time() - t0:.0f} s", flush=True)
            return
        except Exception as e:  # noqa: BLE001
            print(name, "retry", e, flush=True)
            time.sleep(20 * (attempt + 1))


import concurrent.futures as cf
with cf.ThreadPoolExecutor(6) as ex:  # 6 streams; files are submitted in the shuffled order
    list(ex.map(fetch, jobs))
print("done", flush=True)
