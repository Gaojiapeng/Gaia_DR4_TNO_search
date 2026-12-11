#!/usr/bin/env python3
"""Download the DECam exposures that could contain the candidate (2026-12-03).

Exposures: candidate_exposures.json (decam_check selection from the date-only metadata harvest), public ones only.
Whole InstCal files are fetched by md5 through the NOIRLab Astro Data Archive's /api/retrieve/.
"""
import hashlib, json, os, time, urllib.request
from pathlib import Path

META = Path(os.environ.get("GAIA_TNO_ROOT", Path(__file__).resolve().parents[2] / "data")) / "external" / "noirlab_decam_meta"
OUT = Path(os.environ.get("GAIA_TNO_ROOT", Path(__file__).resolve().parents[2] / "data")) / "external" / "decam_images"
OUT.mkdir(parents=True, exist_ok=True)

tg = [t for t in json.load(open(META / "candidate_exposures.json")) if t["public"]]
jobs = [(t["md5sum"], t["archive_filename"].rsplit("/", 1)[-1]) for t in tg]
print(f"{len(jobs)} exposures", flush=True)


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
with cf.ThreadPoolExecutor(6) as ex:  # 6 streams
    list(ex.map(fetch, jobs))
print("done", flush=True)
