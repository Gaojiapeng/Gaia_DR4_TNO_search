#!/usr/bin/env python3
"""Harvest metadata of all DECam InstCal images in the NOIRLab Astro Data Archive, by date only (2026-12-03).

No position is sent: each request asks for every DECam instcal image in one quarter. The candidate's exposures are
selected locally afterwards (decam_check.py).
-> $GAIA_TNO_ROOT/external/noirlab_decam_meta/YYYYQn.json
"""
import json, os, sys, time, urllib.request
from pathlib import Path

OUT = Path(os.environ.get("GAIA_TNO_ROOT", Path(__file__).resolve().parents[2] / "data")) / "external" / "noirlab_decam_meta"
URL = "https://astroarchive.noirlab.edu/api/adv_search/find/?rectype=file&limit=2000000"
FIELDS = ["md5sum", "archive_filename", "dateobs_center", "ra_center", "dec_center", "ifilter", "exposure", "proposal",
          "release_date", "seeing"]
Q = [("01-01", "03-31"), ("04-01", "06-30"), ("07-01", "09-30"), ("10-01", "12-31")]

for yr in range(2012, 2027):
    for k, (a, b) in enumerate(Q):
        f = OUT / f"{yr}Q{k + 1}.json"
        if f.exists():
            continue
        body = json.dumps({"outfields": FIELDS, "search": [["instrument", "decam"], ["proc_type", "instcal"],
                                                           ["prod_type", "image"], ["caldat", f"{yr}-{a}", f"{yr}-{b}"]]})
        for attempt in range(5):
            try:
                req = urllib.request.Request(URL, data=body.encode(), headers={"Content-Type": "application/json"})
                t0 = time.time()
                data = json.loads(urllib.request.urlopen(req, timeout=900).read())
                break
            except Exception as e:  # noqa: BLE001
                print(yr, k + 1, "retry", e, flush=True)
                time.sleep(30 * (attempt + 1))
        else:
            sys.exit(f"failed {yr}Q{k + 1}")
        rows = [{c: r.get(c) for c in FIELDS} for r in data[1:]]
        f.write_text(json.dumps(rows))
        print(yr, k + 1, len(rows), f"{time.time() - t0:.0f} s", flush=True)
