# An independent check with the Digitized Sky Survey scans

The plate recovery in [plates.md](plates.md) used the SuperCOSMOS scans. The STScI Digitized Sky Survey (DSS) holds separate scans of many of the same plates. This check repeats the search on the DSS scans with the 2013-2020 orbit only (`plate_epochs.py integrate`), and tests the plate dates with known asteroids.

## Result

- **The 1954 date is right.** The DSS header dates POSS-I E976 to 1954-02-09, one day before the SuperCOSMOS date. On the plate, the trails of the known asteroids fall where they would be on **1954-02-10**: (2203) van Rhijn at z = 58 and (18361) 1990 VN6 at z = 15. None of the three asteroids predicted for 02-09 is there. The timing of the 1954 detection is therefore correct.
- **The DSS scan of E976 shows a faint source at the SuperCOSMOS 1954 detection.** Forced photometry in a 2″ aperture gives S/N 1.9, and the centroid is 0.85″ from the SuperCOSMOS position. The four other-epoch DSS plates show nothing at that place (S/N −2.4 to −0.3). Gaia stars of G 19–19.5 give S/N 5–8 on this scan, so the source is fainter than SuperCOSMOS's R₁ = 19.44 suggests, but it is closer to the predicted V 20.6. This is weak but independent support from a second scan of the same plate. The automatic 3σ source finder does not pick it up.
- **On the UK Schmidt plates, the SuperCOSMOS mid-exposure MJD is often one day early.** On every UK Schmidt plate along the track (50 plates: SERC-J, SERC-ER, SERC-I and AAO-R), the MJD falls one day before both the DSS date and SuperCOSMOS's own logged `utDateObs`, at the same time of day. On SERC-ER 12550, an ecliptic plate with the same discrepancy, the known asteroids confirm the DSS date: 3 of 3 trails are there at the DSS date (z = 33, 9, 9) and 0 of 5 at the SuperCOSMOS MJD. This appears to be the same one-day error that `plate_measure.py` already corrects on the ESO plates. It is not universal: on SERC-ER 14629 the MJD agrees with the DSS date.
- **As a result, the 1996 SERC-I 17073 plate was searched about 69″ from where the orbit puts the candidate.** The search in plates.md used the SuperCOSMOS MJD (1996-04-27 12:44 UT). The DSS date, 1996-04-28 12:44 UT, is the one the asteroid test supports. At the corrected time, the DSS scan has a 3σ single-epoch source 2.8″ from the prediction (chance 0.007; 6 per cent of decoy places have one this close). Its forced S/N is only 1.9, however, and the expected I ≈ 19.6 lies below the plate limit of about 19, so it is not a detection. The plates.md conclusion ("not detected, as expected") stands, but at the corrected time.
- **No new epochs.** The DSS serves only three plates at the predicted place: POSS-I O976 and E976 (1954) and SERC-I 17073 (1996). Like the SuperCOSMOS cutout service, it picks one plate per place and survey. It therefore does not reach the 1978 and 1983 SERC-J or the 1991 AAO-R plates, and it does not hold the ESO-R plates.

<p align="center"><img src="figures/plates_dss.png" width="100%"></p>

Top row: the DSS scan at each epoch's predicted place, at both candidate dates. Blue marks the 99 % clone radius and the predicted trail, green the SuperCOSMOS 1954 detection, and red the DSS single-epoch source nearest the prediction. Bottom row: an other-epoch DSS plate of the same place. Each stamp is 60″ square, with north up and east left.

## Plate times

The DSS header's `DATE-OBS` uses different conventions for different surveys. These were checked against the logged start LST in the SuperCOSMOS plate table, for every plate the two archives share along the track:

| survey | DSS clock field | check |
|---|---|---|
| POSS-I | start time in decimal hours ("09:68" = 9.68 h = 09:41 UT) | reproduces the logged start LST to 2–4 min on all 12 plates; the day differs on 3 (E238, E976, E1392) |
| UK Schmidt | mid-exposure, hh:mm | equals the time of day of SuperCOSMOS's mid-exposure MJD; the day differs on all 50 plates along the track |
| POSS-II, Quick V | not established | not needed here |

The asteroid test (`plate_date_check.py`) takes the known asteroids that IMCCE SkyBoT places within 0.45° of the prediction (V < 19) at each candidate date. For each one it compares the mean plate value along its predicted trail with the same box 30–45″ to either side. The result is expressed as z relative to 30 random places in a 60′ DSS cutout. JPL's sb_ident cannot be used for 1954, because its first-pass errors at that epoch are about 10⁶″.

| plate | date tested | known asteroids (V < 19) | trails present (z > 5) |
|---|---|---|---|
| POSS-I E976 | 1954-02-09 (DSS) | 3 | 0 |
| POSS-I E976 | **1954-02-10 (SuperCOSMOS)** | 2 | **2** |
| SERC-ER 12550 | **1988-04-20 (DSS)** | 3 | **3** |
| SERC-ER 12550 | 1988-04-19 (SuperCOSMOS MJD) | 5 | 0 |
| SERC-I 17073, SERC-I 14191 | both | 0 | no test possible |

## Search on the DSS scans

`plate_dss.py`, run in five steps:

1. **discover:** 1′ DSS header-only cutouts at the predicted place every 120 d from 1950 to 2005, in all eight DSS surveys (1,344 requests), found 103 distinct plates. A plate is kept if the DSS serves it at the place predicted for its own time.
2. **retime:** each kept plate is given its DSS time and, where SuperCOSMOS differs by a day, that time too.
3. **fetch:** 6′ cutouts of each kept plate and of every other DSS survey at the same place.
4. **measure:** DAOStarFinder (3σ) detects sources. The astrometry is tied to Gaia DR3 at the plate epoch with a linear fit, giving 0.25–0.27″ rms. A source counts as single-epoch if no Gaia DR3 source and no detection on another-epoch plate lies within 2.5″. The search radius is the 99 % clone radius plus half the trail plus 2″. Two hundred decoy places per plate give the empirical rate of chance matches.
5. **forced:** run with `plate_dss_check.py forced`; does the aperture photometry and centroid described above.

| plate | date (UT, mid) | predicted V | 99 % radius | trail | single-epoch sources per arcmin² | decoy hit rate | nearest single-epoch source |
|---|---|---|---|---|---|---|---|
| POSS-I O976 (103aO) | 1954-02-10 09:30 | 20.6 (B_J ≈ 21.4) | 22.5″ | 0.6″ | 1.1 | 52 % | 9.7″, chance 0.09 |
| POSS-I E976 (103aE) | 1954-02-10 10:03 | 20.6 | 22.5″ | 2.2″ | 1.0 | 44 % | 22″ (the SuperCOSMOS source is below the 3σ finder; forced S/N 1.9) |
| SERC-I 17073 (IVN) | 1996-04-28 12:44 | 20.7 (I ≈ 19.6) | 2.5″ | 4.3″ | 1.1 | 6 % | 2.8″, chance 0.007; forced S/N 1.9 |

The O976 plate was exposed about 30 minutes before E976. At the SuperCOSMOS E976 position it also gives forced S/N +1.9, but the candidate is expected to be below that plate's limit.

## Suggestions

- In `plate_measure.py`, treat the SuperCOSMOS MJD of the UK Schmidt plates the same way as the ESO plates. The `utDateObs` field, or the DSS date, gives the right day. This matters for any later search of the 1978/1983 SERC-J and 1991 AAO-R plates through plate-specific access. The predicted places in `plates_covering.json` for those plates are one day off (about 70″), although they still fall on the plates.
- Before any further plate is used, check its date with known asteroids (`plate_date_check.py`). That test needs only the plate and SkyBoT.

## Running it

From `src/gaia_dr4_tno/`, after `python plate_epochs.py integrate`:

```bash
python plate_dss.py discover        # network: ~1,350 DSS header requests (~15 min)
python plate_dss.py retime
python plate_dss.py fetch           # 6' cutouts (not committed: DSS images are CC BY-NC-SA 4.0; *.fits is ignored)
python plate_dss.py measure         # also queries Gaia DR3
python plate_dss_check.py forced
python plate_dss_check.py figure ../../results/figures
python plate_date_check.py          # SkyBoT; fetches 60' DSS cutouts
```

Python packages: numpy, scipy, astropy, astroquery, photutils, requests, matplotlib and reproject. The outputs are written to `data/plates/dss/`: `plates_dss.json`, `detections_dss.json`, `forced_dss.json` and `date_check.json`.
