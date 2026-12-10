# The candidate on archival Schmidt plates

**The candidate shows up on three photographic plates: POSS-I E 1954-02-10, ESO-R 1985-04-24 and ESO-R 1987-02-26.**
Each detection lies within 0.8-2.7" of the place predicted by the 2013-2020 orbit. The prediction's uncertainty at
those dates is 5-23". The observed arc now runs from 1954 to 2020 (66 years).

Figures: [figures/plates_recovery.png](figures/plates_recovery.png) (image stamps) and
[figures/plates_orbit.png](figures/plates_orbit.png) (sky track and offsets). Numbers:
`data/plates/plate_detections.json` and `data/plates/fit_with_plates.json`.

<p align="center"><img src="figures/plates_orbit.png" width="95%"></p>

## Prediction

- **Orbit and clones.** The N-body fit of `resonance_53.py`, made from 106 Gaia and 7 DECam positions taken in
  2013-2020, was integrated back to 1949 and forward to 2027 with REBOUND IAS15 (`plate_epochs.py`).
  - The Sun carries the inner planets' masses; the four giant planets come from JPL Horizons.
  - Clones: the fit's 53 plus 500 drawn from its covariance.
- **Check.** The integration reproduces the DECam positions to 0.1".
- **Uncertainty** (99 % of the 553 clones): 25" in 1950, 9" in 1978, 5-6" in 1985-87.
- **Expected brightness:** V 20.6-20.8 throughout (r 43-44 au); R ~20.1, B_J ~21.4.

## Plates

The plate table of the SuperCOSMOS Science Archive (6,647 survey plates) was downloaded whole, and every plate was
tested against the prediction at its own time. Eight plates contain the predicted place:

| UT date | survey | notes |
|---|---|---|
| 1954-02-10 | POSS-I E | **detected** |
| 1978-04-28 | SERC-J | not served by the cutout service |
| 1983-02-15 | SERC-J | at the plate edge; not served |
| 1984-04-08 | ESO-R | at the plate edge; not served |
| 1985-04-24 | ESO-R | **detected** |
| 1987-02-26 | ESO-R | **detected** |
| 1991-04-11 | AAO-R | in a plate corner; not served |
| 1996-04-28 | SERC-I | not detected, as expected: I ~19.6 against a plate limit of ~19 |

The SuperCOSMOS Sky Survey cutout service picks the plate by position, not by date. That is why four of the eight
plates were not served. Checking them needs plate-specific access, which was not done.

## Search

**Cutouts** (`plate_fetch.py`)
- 265 requests for 5' cutouts, in every waveband available at each place.
- The candidate's places were never requested alone. They were mixed with 7 decoy tracks: random TNO-like orbits
  (a 38-48 au, e < 0.15, i < 45 deg) that the same plates cover about as well.
- Requests were shuffled and paced. Which track is real is recorded only in `data/plates/sss/targets.json`.

**Detection** (`plate_check.py`, `plate_measure.py`)
- On each target plate, the search looks at the plate's own detections (SuperCOSMOS image analysis) near the prediction.
- A detection counts only if no other-epoch plate of the same spot has a source within 2.5" of it. A real mover is on
  one plate only; a star is on all of them.

**Decoy control**
- The decoys went through the same steps, on 39 served plate places.
- None had a single-epoch source within 4" of its prediction. Six had one within the wider search radius (99 %
  uncertainty + half the trail + 2").

**Chance coincidence**
- Each plate's density of single-epoch sources was measured within 130" of the prediction.
- From that density: the chance of finding one as close as the detection.

### Time of the ESO plates

The SuperCOSMOS archive computes a plate's mid-exposure MJD from the logged date (taken as UT) and the logged sidereal
time. For the ESO Schmidt plates the logged date is the local date of the evening, so the true UT date is one day later:
the mid-exposure is one sidereal day (0.99727 d) after the archive's MJD.

This was found from the data. On both ESO plates, the only single-epoch source near the track sat +23.9 and +24.0 h
further along it, and 1.2-1.4" off it. Both detections fit with exactly this shift. The Palomar (POSS-I) plate needs
none.

## Detections

Offsets are measured minus predicted (2013-2020 orbit, corrected times), east and north. Magnitudes are SuperCOSMOS
R_1 (photographic R). a/b are the image's major and minor axes.

| UT date | survey, plate | emulsion / filter | exposure | predicted V | 99 % uncertainty | offset E, N | distance | R_1 | a/b | chance |
|---|---|---|---|---|---|---|---|---|---|---|
| 1954-02-10 | POSS-I E, 976 | 103a / E | 45 min | 20.61 | 22.5" | -0.29", +2.64" | 2.66" | 19.44 | 3.4" / 1.0" | 0.002 |
| 1985-04-24 | ESO-R, 6094 | IIIaF / RG630 | 120 min | 20.71 | 6.0" | +0.46", +1.01" | 1.11" | 20.01 | 2.4" / 1.4" | 0.0006 |
| 1987-02-26 | ESO-R, 6765 | IIIaF / RG630 | 120 min | 20.73 | 5.1" | +0.19", +0.82" | 0.84" | 19.97 | 2.8" / 1.1" | 0.0002 |

The ESO images are elongated. Over 120 minutes the object moves 5.5" (1985) and 5.2" (1987). The image major axes lie
at position angles 98 and 103 deg; the predicted motion is along 120 and 89 deg.

## Orbit with the plates

Refit with the three plate positions added (`plate_measure.py refit`; sigma 0.5" for ESO, 0.8" for POSS-I):

- Plate residuals: 0.76" (1954), 0.81" (1985), 0.49" (1987).
- Gaia rms 0.0916" before, 0.0920" after. DECam residuals unchanged (0.003-0.109").
- chi2 131.7 for 226 degrees of freedom (126.6 / 220 without the plates).
- Barycentric a 42.0131 +- 0.0003 au, unchanged.

## Running it

From `src/gaia_dr4_tno/`. REBOUND steps run in the resonance test's environment.

```bash
python plate_epochs.py integrate                        # REBOUND, ~1 min -> data/plates/track_nbody.npz (~190 MB, not included)
python plate_epochs.py plates ../../data/plates/ssa/plates.csv   # plates containing the predicted place
python plate_fetch.py plan                              # decoy tracks + requests (random: a new plan gives new decoys)
python plate_fetch.py fetch                             # network: SuperCOSMOS Sky Survey cutouts
python plate_check.py ../../data/plates/check           # target plates, single-epoch sources, decoy control
python plate_measure.py measure                         # detections, time shift, chance
python plate_measure.py refit                           # REBOUND: orbit with the plates
python plate_plot.py residuals                          # REBOUND
python plate_plot.py plot ../../results/figures
python plate_measure.py figure ../../results/figures
```

The repository holds the requests that were used (`data/plates/sss/requests.json`) and the 16 cutouts of the real
track. With those, `measure`, `refit`, `residuals` and both figures reproduce exactly. `plate_check.py` also needs the
decoy cutouts: `plate_fetch.py fetch` downloads them again from the same requests.
