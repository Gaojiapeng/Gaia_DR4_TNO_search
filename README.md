# A new trans-Neptunian object candidate from Gaia DR4

A search of Gaia DR4's on-board detection records for slow movers at 30-150 au, done on 2026-12-03. It found 40
objects with orbits over the mission: 39 known TNOs and one that is in no catalogue checked. Archival DECam images
recover that object on four nights, and photographic Schmidt plates on three more, back to 1954.

## Result

**The search**
- 40 objects found: 39 known (MPC), 1 new.
- Recovery of known TNOs: 17/17 at G < 20, 15/21 at G 20-20.5, 7/53 at G 20.5-21.

**The candidate**

| | |
|---|---|
| Gaia DR4 | 106 detections in 37 visits, 2014-10-01 to 2020-01-01, one orbit at 0.09" rms |
| DECam (archival) | 2013-04-21 r, 2018-08-01 Y, 2018-08-04 g + r, 2019-02-19 r; 0.01-0.11" from the Gaia + DECam orbit |
| Schmidt plates (archival) | POSS-I E 1954-02-10, ESO-R 1985-04-24, ESO-R 1987-02-26 (SuperCOSMOS scans): 0.8-2.7" from the place predicted by the 2013-2020 orbit (uncertainty 5-23"); arc 1954-2020 |
| Independent check | an orbit fitted to DECam alone predicts all 106 Gaia detections to 0.2" rms |
| Orbit | heliocentric osculating a 42.29 au, e 0.037, i 41.5 deg; barycentric a 42.01 au; distance ~43.5 au |
| Dynamics | not in Neptune's 5:3 resonance (all arguments circulate for 10 Myr, 53 clones): a hot classical |
| Brightness | g - r 0.83 +- 0.03; H_V 4.21 +- 0.13 (DECam), 4.12 +- 0.13 (Gaia, calibrated on the 39 known TNOs) |
| Size | ~650 km for the hot-classical median albedo (0.085); 440-1010 km over its 68 % range |
| Sky | southern Milky Way: Galactic latitude about +6 deg in 2014-2020, -5 to -7 deg in 2027 |

Not found in MPC Distant.txt, the JPL Small-Body Database, the MPC Isolated Tracklet File, Gaia DR4's own Solar
System tables, or the DECam RSI and "Vibe Discovery" candidate lists.

<p align="center">
  <img src="results/figures/new_tno_candidate.png" width="49%">
  <img src="results/figures/decam_orbit.png" width="49%">
</p>
<p align="center">
  <img src="results/figures/plates_orbit.png" width="90%">
</p>

Reports:
- [results/RESULTS.md](results/RESULTS.md): the 40 objects and the recovery of known TNOs.
- [results/candidate_positions_all.md](results/candidate_positions_all.md): every Gaia detection of the candidate
  (table: [candidate_positions_all.csv](results/candidate_positions_all.csv)).
- [results/orbit_gaia_decam_gdr4.md](results/orbit_gaia_decam_gdr4.md): the DECam positions and the Gaia + DECam
  orbit.
- [results/reconfirm_size.md](results/reconfirm_size.md): every position and magnitude, H and size.
- [results/resonance_53.md](results/resonance_53.md): the 5:3 resonance test.
- [results/plates.md](results/plates.md): the archival Schmidt plates: prediction, search with decoy tracks,
  detections and the orbit with them.
- [results/plates_dss.md](results/plates_dss.md): an independent check on the STScI DSS scans: the plate dates
  tested with known asteroids, the 1954 detection on the DSS scan of the same plate, and the 1996 plate at its
  corrected date.
- [results/figures/](results/figures/): the candidate, its DECam images, its place on the Gaia sky, its orbit in 3-D
  among the planets and the known Kuiper belt (`orbit_3d`), the plates (`plates_recovery`, `plates_orbit`), the
  resonance test, and a comparison with known TNOs.

**Web page:** [docs/index.html](docs/index.html) shows how the search narrowed 134 billion detections down to the
candidate, stage by stage, on an interactive sky sphere: what is left at each stage, the linked tracks, the orbit
fits, the 40 objects, the candidate's orbit and Gaia record, and the DECam recoveries. Open the file in a browser; it
needs no network access.

## Method

1. **Input.** Gaia DR4 on-board detections (`OnboardDetectionAfXp`) with on-board G 17.5-21. Removed: detections of
   catalogued sources and of anything seen at the same place on more than one date. Bright-star masks and same-transit
   neighbours are flagged. This preprocessing is done by a separate pipeline, not included here.
2. **Tracklets** (`tno_tracklets.py`). A body at 30-150 au moves 0.3-5"/h as Gaia sees it, so within one visit its
   motion is measurable. Detections within a visit are paired when their displacement fits such a body. A straight
   line is fitted to each group, giving a position and an angular velocity.
3. **Linking** (`tno_link.py`). Tracklets are linked over +-1 yr, with s = 1/r as the only distance parameter (no
   distance grid). At least 4 visits are required.
4. **Orbits** (`tno_verify.py`). A barycentric two-body orbit is fitted to each linked track and grown over the whole
   mission.
5. **Known or new** (`tno_known.py`). Each orbit is matched against MPC's distant-object orbits.
6. **Follow-up of the new object:**
   - all its Gaia detections and a chance test (`candidate_record.py`, `candidate_full_record.py`);
   - Gaia's own Solar System tables and the MPC Isolated Tracklet File (`gaia_sso_check.py`, `itf_check.py`);
   - archival DECam images and DECaPS catalogues: metadata, exposures and catalogue queries, then the detections
     (`decam_*.py`, `decaps_*.py`);
   - DECam astrometry re-reduced against Gaia DR4, and the Gaia + DECam orbit (`decam_astrometry_gaia.py`,
     `decam_orbit.py`);
   - photometry, H and size (`reconfirm_size.py`);
   - the 5:3 resonance test (`resonance_inputs.py`, `resonance_53.py`);
   - archival Schmidt plates: the orbit and 553 clones integrated back to 1949, SuperCOSMOS cutouts requested
     together with decoy tracks, single-epoch detections and an orbit refit (`plate_*.py`).

Each script's docstring gives its method, inputs and outputs.

## Layout

| path | contents |
|---|---|
| `src/gaia_dr4_tno/` | the search (steps 2-5), the follow-up (step 6) and the figure scripts; helpers `tno_common.py` (settings), `gdr4.py` (Gaia DR4 times, Gaia's orbit, sky geometry) and `mpc_orbits.py` (MPC orbit reader) |
| `results/` | reports and figures |
| `docs/` | the web page (`index.html`) and its data (`sky_data.js`, written by `sky_page.py build`) |
| `data/` | the search's small products and the candidate's data (see [data/README.md](data/README.md)) |
| `data/gaia_dr4_root/ephem/` | public inputs: Gaia's barycentric orbit (JPL Horizons) and MPC Distant.txt |

## Running it

Python 3.11 with the packages in [requirements.txt](requirements.txt). The resonance test and the plate-era
integration also need REBOUND. The
scripts read and write `data/` by default (or `$GAIA_TNO_ROOT`, with ephemerides in `$GAIA_DR4_ROOT`).

```bash
cd src/gaia_dr4_tno
```

**Runs from this repository alone:**
- `python tno_known.py`: known-or-new matching of the 40 objects, and `data/RESULTS.md`.
- `python decam_orbit.py OUT_DIR ../../data/decam_astrometry_gdr4.json`: the Gaia + DECam orbit fit.
- `python resonance_53.py fit`, then `integrate` (~3 min), `control` and `analyze OUT_DIR`: the 5:3 test.
- `python plot_candidate.py OUT_DIR` and `python plot_decam.py ../../data/external OUT_DIR`: figures.
- `python sky_page.py build`: the web page's data, `docs/sky_data.js`.
- `python plate_epochs.py integrate` (REBOUND, ~1 min), then `plate_measure.py measure`, `refit`,
  `plate_plot.py residuals`, `plot OUT_DIR` and `plate_measure.py figure OUT_DIR`: the plate detections, the refit and
  the figures (order and environments in [results/plates.md](results/plates.md)).

**Needs the large inputs** (not included):
- Steps 2-4 need the preprocessed Gaia DR4 detections (step 1).
- The DECam steps need the archival images (~22 GB, NOIRLab Astro Data Archive).
- `python sky_page.py collect` needs the per-region counts of the preprocessing and of steps 2-3; it writes
  `data/sky_funnel.json`, which is included.
- `python plate_check.py` needs the decoy tracks' cutouts as well; `plate_fetch.py fetch` downloads them again.

## Credits and disclosure

- **Author:** Jiapeng Gao, Georgia Tech, supervised by Gongjie Li. The search, the DECam and plate follow-up and this repository were done by the author.
- **Computing:** NERSC, under Qi Tang's allocation.
- **AI assistance:** the search, linking, orbit-fitting, photometry and analysis code was written and run with an AI
  coding assistant (Claude, Anthropic). The author reviewed the images, residuals and cross-checks.
- **Data:** ESA Gaia DR4. DECam data from the NOIRLab Astro Data Archive: programmes 2013A-0327 (PI Rest; observer
  A. Kunder), 2018B-0271 / DECaPS2 (PI Finkbeiner; observer C. Zucker), 2013A-9999 (PI Walker; observer A. Walker).
  Also the DECaPS DR2 catalogue (NOIRLab Astro Data Lab), the Minor Planet Center, and JPL Horizons and the JPL
  Small-Body Database. Plate data from the SuperCOSMOS Science Archive and the SuperCOSMOS Sky Surveys (Wide Field
  Astronomy Unit, University of Edinburgh): scans of the POSS-I (Palomar Observatory), ESO Schmidt and UK Schmidt
  plates.
