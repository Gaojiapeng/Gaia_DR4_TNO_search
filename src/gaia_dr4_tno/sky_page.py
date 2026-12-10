#!/usr/bin/env python3
"""Data for the web page docs/index.html: how the search narrowed Gaia DR4's detections down to the candidate, drawn on
the sky.

  collect  (needs the large inputs: the preprocessing's per-file and per-region counts in $GAIA_DR4_ROOT/pass1/stats and
           pass2/stats, and this search's stats/, raw/ and tracklets/ in $GAIA_TNO_ROOT)
           -> data/sky_funnel.json: for each of the 768 sky regions (HEALPix nested nside 8, ~54 deg2) the detections
              at each stage (all with G 17.5-21, not catalogued, not stationary, unmasked and isolated, seed pairs,
              tracklets), each raw track of stage 2 at its anchor tracklet, and the catalogued-source detections per
              HEALPix nside-64 pixel (the page's background sky).
  build    (this repository alone) -> docs/sky_data.js (window.SKY = {...}): region outlines and counts, the raw tracks,
           the stage-3 fits that failed (the 2,000 objects.json keeps), the 40 objects with their paths over the
           mission, the candidate (106 Gaia detections, orbit, DECam detections), the Galactic plane and the ecliptic.

    python sky_page.py collect
    python sky_page.py build
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import glob
import json
import math
import os
from pathlib import Path

import numpy as np

import tno_common as C
from tno_common import G

REPO = Path(__file__).resolve().parents[2]
FUNNEL = REPO / "data" / "sky_funnel.json"
OUT_JS = REPO / "docs" / "sky_data.js"
N_PASSED = 83  # stage-3 fits that passed (the run log: "5516 raw tracks, 2664 fitted, 83 passed, 40 objects after
#               merging"); objects.json keeps the merged 40 and the first 2,000 failures, not the 83
MISSION_TCB = (1666.0, 3671.0)  # DR4: 2014-07-25 to 2020-01-20, TCB days since J2010


# ---------------------------------------------------------------------------------------------------- collect
def _p1_matched(files):
    s = np.zeros(12 * 64**2, np.int64)
    rows = unmatched = 0
    for f in files:
        z = np.load(f)
        s += z["hist"].reshape(12 * 64**2, -1).sum(1)  # matched detections per nside-64 nested pixel and G bin
        rows += int(z["rows"])
        unmatched += int(z["unmatched"])
    return s, rows, unmatched


def collect(workers):
    p1 = sorted(glob.glob(str(C.DR4ROOT / "pass1" / "stats" / "*.npz")))
    chunks = [p1[k::workers] for k in range(workers)]
    m64, rows, unm = np.zeros(12 * 64**2, np.int64), 0, 0
    with cf.ProcessPoolExecutor(workers) as ex:
        for s, r, u in ex.map(_p1_matched, chunks):
            m64 += s
            rows += r
            unm += u
    matched = m64.reshape(C.N_REGIONS, 64).sum(1)  # nested: an nside-8 pixel holds 64 consecutive nside-64 pixels
    reg = []
    for q in range(C.N_REGIONS):
        p2 = json.loads((C.DR4ROOT / "pass2" / "stats" / f"region_{q:03d}.json").read_text())
        st = json.loads((C.ROOT / "stats" / f"region_{q:03d}.json").read_text())
        reg.append(dict(region=q, all=int(matched[q]) + p2["rows"], uncatalogued=p2["rows"], moving=st["moving"],
                        kept=st["kept"], seeds=st["seeds"], tracklets=st["tracklets"]))
    # raw tracks of stage 2, as tno_verify.load_raw reads them, placed at their anchor tracklet
    tracks, cache = [], {}
    for f in sorted(glob.glob(str(C.ROOT / "raw" / "region_*.npz"))):
        if ".part" in f:
            continue
        z = np.load(f)
        for k in range(len(z["s"])):
            q, i = int(z["anchor_region"][k]), int(z["anchor_index"][k])
            if q not in cache:
                t = np.load(C.ROOT / "tracklets" / f"region_{q:03d}.npz")
                cache[q] = (t["tcb"], t["u"])
            ra, dec = G.vec_to_radec(cache[q][1][i])
            a, b = int(z["off"][k]), int(z["off"][k + 1])
            tracks.append(dict(region=int(Path(f).stem[7:10]), ra=round(float(ra), 3), dec=round(float(dec), 3),
                               tcb=round(float(cache[q][0][i]), 2), r_au=round(1 / float(z["s"][k]), 1),
                               tracklets=b - a))
    out = dict(totals=dict(all=rows, uncatalogued=unm, **{k: sum(r[k] for r in reg) for k in
                                                          ("moving", "kept", "seeds", "tracklets")}),
               regions=reg, raw_tracks=tracks, matched_nside64=m64.tolist(),
               notes="all = matched (pass-1 stats histograms) + unmatched (pass-2 rows) per region; G 17.5-21 with a "
                     "position; raw tracks at their anchor tracklet (RA, Dec in deg, TCB days since J2010); "
                     "matched_nside64: detections of catalogued sources per HEALPix nside-64 nested pixel")
    assert sum(r["all"] for r in reg) == rows and sum(r["uncatalogued"] for r in reg) == unm
    FUNNEL.write_text(json.dumps(out, separators=(",", ":")))
    print(json.dumps(out["totals"]), len(tracks), "raw tracks ->", FUNNEL)


# ------------------------------------------------------------------------------------------------------ build
def _rd(u, nd=3):
    ra, dec = G.vec_to_radec(np.asarray(u))
    return np.round(np.stack([ra, dec], -1), nd).tolist()


def _utc(tcb):
    from astropy.time import Time

    return Time(G.J2010 + np.asarray(tcb, float), format="jd", scale="tcb").utc


def _earth_bary(t_utc):
    from astropy.coordinates import get_body_barycentric

    e = get_body_barycentric("earth", t_utc.tdb, ephemeris="builtin")
    return np.stack([e.x.to_value("au"), e.y.to_value("au"), e.z.to_value("au")], -1)


def _lines():
    import astropy.units as u
    from astropy.coordinates import BarycentricMeanEcliptic, SkyCoord

    lon = np.linspace(0, 360, 361)
    gal = SkyCoord(l=lon * u.deg, b=np.zeros_like(lon) * u.deg, frame="galactic").icrs
    ecl = SkyCoord(lon=lon * u.deg, lat=np.zeros_like(lon) * u.deg, frame=BarycentricMeanEcliptic()).icrs
    gc = SkyCoord(l=0 * u.deg, b=0 * u.deg, frame="galactic").icrs
    pair = lambda c: np.round(np.stack([c.ra.deg, c.dec.deg], -1), 2).tolist()  # noqa: E731
    return dict(galactic=pair(gal), ecliptic=pair(ecl), gc=[round(gc.ra.deg, 3), round(gc.dec.deg, 3)])


FAIL_BITS = ("fewer than 6 visits", "arc under 0.9 yr", 'rms over 0.3"', "unbound orbit", "distance outside 25-200 au")


def _texture(m64, width=1024):
    """Equirectangular greyscale PNG (base64) of log10 catalogued-source detections per deg2 at nside 64 (RA 0 -> 360
    left to right, Dec +90 at the top): the faint sky behind the later steps of the page."""
    import base64
    import io

    import healpy as hp
    from PIL import Image

    h = width // 2
    ra = (np.arange(width) + 0.5) * 360 / width
    dec = 90 - (np.arange(h) + 0.5) * 180 / h
    rr, dd = np.meshgrid(ra, dec)
    d = np.asarray(m64, float)[hp.ang2pix(64, rr, dd, nest=True, lonlat=True)] / hp.nside2pixarea(64, degrees=True)
    pos = np.sort(d[d > 0])
    lo, hi = np.log10(pos[int(0.02 * len(pos))]), np.log10(pos[-1])
    t = np.clip((np.log10(np.maximum(d, 1e-9)) - lo) / (hi - lo), 0, 1)
    buf = io.BytesIO()
    Image.fromarray(np.round(255 * t).astype(np.uint8), mode="L").save(buf, format="PNG", optimize=True)
    return dict(png="data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(), lo=round(float(lo), 3),
                hi=round(float(hi), 3))


def _fail_reason(o):
    """Bit k set if condition FAIL_BITS[k] fails (tno_verify.verify_track's test: the same five conditions)."""
    bad = (o["visits"] < 6, o["arc_yr"] < 0.9, o["rms_arcsec"] > 0.3, o["a_au"] is None, not 25 <= o["r_au"] <= 200)
    return sum(1 << k for k, x in enumerate(bad) if x)


def _tracklet_inset(cand):
    """One of the candidate's linked tracklets (the visit with most linked detections), in arcsec and hours."""
    vis, lk = np.array(cand["visit"]), np.array(cand["in_linked"])
    best = max(set(vis[lk].tolist()), key=lambda v: int(((vis == v) & lk).sum()))
    m = np.flatnonzero((vis == best) & lk)
    ra, dec, t = np.array(cand["ra"])[m], np.array(cand["dec"])[m], np.array(cand["tcb"])[m]
    u = G.radec_to_vec(ra, dec)
    c = u.mean(0) / np.linalg.norm(u.mean(0))
    a0, d0 = G.vec_to_radec(c)
    e = np.array([-math.sin(math.radians(a0)), math.cos(math.radians(a0)), 0])
    n = np.cross(c, e)
    x, y = (u @ e) / (u @ c) * 206264.806, (u @ n) / (u @ c) * 206264.806
    o = np.argsort(t)
    return dict(utc=_utc(t[o[0]]).iso[:16], hours=np.round((t[o] - t[o[0]]) * 24, 2).tolist(),
                east=np.round(x[o], 2).tolist(), north=np.round(y[o], 2).tolist(),
                g=np.array(cand["g"])[m][o].round(2).tolist())


def build():
    import healpy as hp

    import tno_verify as V

    fun = json.loads(FUNNEL.read_text())
    obj = json.loads((C.ROOT / "objects.json").read_text())
    km = json.loads((C.ROOT / "known_match.json").read_text())
    cand = json.loads((C.ROOT / "candidate_full.json").read_text())
    gd = json.loads((C.ROOT / "candidate_gaia_decam_gdr4.json").read_text())
    size = json.loads((C.ROOT / "reconfirm_size.json").read_text())["summary"]
    chance = json.loads((REPO / "results" / "candidate_chance_test.json").read_text())

    # regions: outlines (4 points per side), centres, counts per stage
    pix = np.arange(C.N_REGIONS)
    b = hp.boundaries(C.NSIDE_REGION, pix, step=4, nest=True)  # (768, 3, 16)
    outlines = [_rd(b[q].T, 2) for q in pix]
    area = 4 * math.pi * (180 / math.pi) ** 2 / C.N_REGIONS
    stages = ("all", "uncatalogued", "moving", "kept", "tracklets")
    counts = {k: [r[k] for r in fun["regions"]] for k in stages}

    # the 40 objects: paths over the mission from Gaia, from their fitted orbits
    known = {round(o["t0_tcb"], 3): o for o in km["objects"]}
    tt = np.linspace(*MISSION_TCB, 220)
    objects = []
    for o in obj["objects"]:
        m = known[round(o["t0_tcb"], 3)]
        p, _ = V.predict(np.array(o["state"]), o["t0_tcb"], tt)
        objects.append(dict(name=m["known"], a=o["a_au"], e=o["e"], i=o["i_deg"], r=o["r_au"], g=o["g_med"],
                            visits=o["visits"], detections=o["detections"], arc=o["arc_yr"], rms=o["rms_arcsec"],
                            ra=round(o["ra_t0"], 3), dec=round(o["dec_t0"], 3), path=_rd(p)))
    failed = [dict(ra=round(o["ra_t0"], 3), dec=round(o["dec_t0"], 3), rms=o["rms_arcsec"], visits=o["visits"],
                   arc=o["arc_yr"], r=o["r_au"], a=o["a_au"], region=o["from_region"], why=_fail_reason(o))
              for o in obj["failed"]]
    gc = G.radec_to_vec(266.405, -28.936)  # the Galactic centre (l = b = 0)
    near_gc = int(sum(G.radec_to_vec(t["ra"], t["dec"]) @ gc > math.cos(math.radians(15)) for t in fun["raw_tracks"]))

    # recovery of known TNOs by predicted G
    rec = []
    for lo, hi in ((17.5, 20.0), (20.0, 20.5), (20.5, 21.0)):
        m = [x for x in km["known_list"] if lo <= x["g_pred"] < hi]
        rec.append(dict(lo=lo, hi=hi, known=len(m), recovered=sum(x["recovered"] for x in m)))

    # the candidate
    st_full, t0_full = np.array(cand["state"]), cand["t0_tcb"]
    a_c = V.elements(st_full)[0]
    per = 2 * math.pi * math.sqrt(a_c**3 / V.GM_TOT)
    x = V.propagate(st_full[:3], st_full[3:], np.linspace(0, per, 1441))
    orbit = _rd(x / np.linalg.norm(x, axis=1, keepdims=True), 3)  # one revolution, directions from the Sun (barycentre)
    gaia_arc = V.propagate(st_full[:3], st_full[3:], np.linspace(*MISSION_TCB, 80) - t0_full)
    gaia_arc = _rd(gaia_arc / np.linalg.norm(gaia_arc, axis=1, keepdims=True), 3)
    # 2013-2020 path as seen from the Earth (Gaia is 0.01 au from it: < 1' at 43 au) from the Gaia + DECam orbit
    gde = gd["gaia_decam"]
    st_gd, t0_gd = np.array(gde["state"]), gde["t0_tcb"]
    t_path = np.arange(1150.0, 3700.0, 2.0)  # 2013-02 to 2020-02
    utc = _utc(t_path)
    obs = _earth_bary(utc)
    tau = np.zeros_like(t_path)
    for _ in range(3):
        xp = V.propagate(st_gd[:3], st_gd[3:], t_path - tau - t0_gd)
        tau = np.linalg.norm(xp - obs, axis=1) / V.C_AU_DAY
    path = _rd(xp - obs, 4)
    years = [dict(year=int(y), k=int(np.argmin(np.abs(utc.decimalyear - y)))) for y in range(2014, 2021)]
    dets = [dict(ra=round(cand["ra"][k], 5), dec=round(cand["dec"][k], 5), utc=_utc(cand["tcb"][k]).iso[:16],
                 g=cand["g"][k], res=round(cand["residual"][k], 3), visit=cand["visit"][k], linked=cand["in_linked"][k])
            for k in range(len(cand["ra"]))]
    decam = [dict(utc=d["utc"][:16].replace("T", " "), band=d["band"], exp=d["exptime"], snr=d["snr"],
                  ra=round(d["ra"], 5), dec=round(d["dec"], 5), off=gde["decam_offsets"][k])
             for k, d in enumerate(gd["decam"])]
    c_obj = next(o for o in objects if o["name"] is None)

    tot = fun["totals"]
    SKY = dict(
        funnel=dict(all=tot["all"], uncatalogued=tot["uncatalogued"], moving=tot["moving"], kept=tot["kept"],
                    seeds=tot["seeds"], tracklets=tot["tracklets"], raw_tracks=obj["raw_tracks"],
                    fitted=obj["fitted"], passed=N_PASSED, objects=len(obj["objects"]),
                    known=sum(1 for o in objects if o["name"]), new=sum(1 for o in objects if not o["name"]),
                    raw_near_gc=near_gc, failed_kept=len(failed), failed_all=obj["fitted"] - N_PASSED),
        regions=dict(outline=outlines, area_deg2=round(area, 3), counts=counts),
        raw_tracks=[[t["ra"], t["dec"], t["region"], t["tracklets"], t["r_au"]] for t in fun["raw_tracks"]],
        texture=_texture(fun["matched_nside64"]), failed=failed, fail_bits=FAIL_BITS, objects=objects, recovery=rec, lines=_lines(),
        candidate=dict(elements=gde["elements"], r=c_obj["r"], period_yr=round(per / 365.25, 1),
                       g=c_obj["g"], summary=cand["summary"], orbit=orbit, gaia_arc=gaia_arc, path=path,
                       years=years, path_mission=[int(np.searchsorted(t_path, MISSION_TCB[0])),
                                                  int(np.searchsorted(t_path, MISSION_TCB[1]))],
                       detections=dets, decam=decam, tracklet=_tracklet_inset(cand),
                       H_V=size["H_V"], H_V_err=size["H_V_err"], D=size["D_hot_classical"],
                       chance=dict(n=chance["n_offsets"], rows=chance["rows_tested"], tol=0.25,
                                   real=chance["tol_0.25"]["real"], mean=chance["tol_0.25"]["moved_mean"],
                                   most=chance["tol_0.25"]["moved_max"], hist=chance["tol_0.25"]["moved_hist"])),
    )
    OUT_JS.parent.mkdir(exist_ok=True)
    OUT_JS.write_text("// written by src/gaia_dr4_tno/sky_page.py build; do not edit\nwindow.SKY = "
                      + json.dumps(SKY, separators=(",", ":")) + ";\n")
    print(f"{OUT_JS}: {OUT_JS.stat().st_size / 1e3:.0f} kB")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["collect", "build"])
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    a = ap.parse_args()
    collect(a.workers) if a.step == "collect" else build()


if __name__ == "__main__":
    main()
