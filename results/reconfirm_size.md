# Candidate reconfirmed with all its data; absolute magnitude and size (2026-12-03)

Script: src/gaia_dr4_tno/reconfirm_size.py. Values: data/reconfirm_size.json. DECaPS reference stars: data/external/decaps2/tap_static.csv.

## 1. Astrometry with every position

- **All positions** (106 Gaia + 7 DECam, including the one-detection Y night): chi2 129.5 for 220 degrees of freedom; Gaia rms 0.092" (largest 0.22"), DECam offsets 0.034, 0.023, 0.028, 0.032, 0.022, 0.064, 0.109". a = 42.2869 au, e = 0.03674, i = 41.5377 deg.
- **DECam alone** (7 positions, 4 nights, 2013-2019), started from states with the distance scaled by 0.6-1.4: every start converges to the same orbit, a = 42.2825 au, e = 0.03662, i = 41.5377 deg (chi2 15.69 for 8). It predicts the 106 Gaia detections (2014-2020), which it never saw, to 0.205" rms (largest 0.461").
- **Gaia alone** predicts the DECam positions to 0.083, 0.072, 0.020, 0.041, 0.035, 0.051, 0.125".
- **Each DECam night left out** of the full fit and predicted:

| night | offsets (") | predicted 1-sigma (") |
|---|---|---|
| 2013-04-21 | 0.066, 0.055 | 0.055 |
| 2018-08-01 | 0.032 | 0.016 |
| 2018-08-04 | 0.041, 0.029 | 0.017 |
| 2019-02-19 | 0.053, 0.120 | 0.026 |

The second 4-s frame of 2019-02-19 (S/N ~8) is the one weak point: 0.11-0.12" off, about 3 sigma with its own 0.035" error. The other five DECam positions are within 1.1 sigma.

## 2. Photometry

### DECam, against DECaPS DR2 stars (same camera and filters)

Aperture radius 0.8 FWHM; zero point from 100-200 isolated DECaPS stars (16-20.5 mag) on the same CCD within 110".

| UTC | band | exp (s) | mag | S/N | ref. stars (zp scatter) | Community Pipeline zp error | H (band) |
|---|---|---|---|---|---|---|---|
| 2013-04-21T01:58:49 | r | 100 | 20.315 +- 0.016 | 68.7 | 90 (0.010) | +0.10 | 3.870 |
| 2013-04-21T02:00:58 | r | 100 | 20.326 +- 0.015 | 74.0 | 94 (0.014) | +0.10 | 3.881 |
| 2018-08-01T23:31:07 | Y | 30 | 19.798 +- 0.086 | 12.6 | 160 (0.030) | +1.03 | 3.291 |
| 2018-08-04T23:58:06 | g | 96 | 21.217 +- 0.022 | 50.2 | 99 (0.007) | -0.78 | 4.708 |
| 2018-08-04T23:59:38 | r | 30 | 20.384 +- 0.024 | 44.8 | 117 (0.009) | +0.23 | 3.875 |
| 2019-02-19T08:25:50 | r | 4 | 20.593 +- 0.144 | 7.6 | 90 (0.018) | -0.00 | 4.081 |
| 2019-02-19T08:30:14 | r | 4 | 20.567 +- 0.135 | 8.0 | 96 (0.023) | +0.01 | 4.055 |

- Apertures of 0.6 and 1.0 FWHM give the same magnitudes to 0.01-0.03 (2013, 2018); the 4-s frames of 2019 vary by 0.25, as expected at S/N 8.
- The candidate's profile matches the stars' (Gaussian width ratio 0.96, 1.00, 0.99, 1.04 on the 2013 and 2018 g, r frames): a point source.
- **Independent check:** DECaPS's own catalogue measured the candidate on 2018-08-04 as g 21.21, r 20.39; here g 21.22, r 20.38.
- The earlier quick magnitudes used the Community Pipeline zero points, which are off by the amounts in the table (-0.78 for the 2018 g frame, +0.10 for the 2013 frames). That was the g 20.44 against 21.21 discrepancy.
- **Colour:** g - r = 0.83 +- 0.03 (2018-08-04, frames 1.5 min apart): red, like most TNOs.
- **Brightness over six years:** H_r = 2013-04-21 3.87/3.88, 2018-08-04 3.88, 2019-02-19 4.08/4.05. 2013 and 2018 agree to 0.01; 2019 is 0.2 fainter at S/N 8 (1.5 sigma per frame).

### Y night (2018-08-01)

DECaPS lists a two-detection object 0.24" from the Y detection (y 19.81, no g or r, detections 182 d apart). Forced photometry at that place on the 2018-08-04 frames, when the candidate had moved on: g S/N -1.6, r S/N -0.7. No star there. The catalogue entry is the candidate's own Y detection (measured here Y 19.80) merged with one unrelated detection. The Y position is the candidate.

### Gaia, calibrated on the 39 known TNOs of this search

- Candidate: 106 detections, median on-board G 20.422, r 43.539 au, Delta 42.997 au, phase 0.929-1.342 deg; H_G = 3.932 (scatter 0.134, known TNOs 0.113: no sign of a large lightcurve).
- Offset H_V(MPC) - H_G over the 39 known TNOs: median 0.11, scatter 0.165. It grows by 0.213 per mag towards faint G, as expected from detection (Eddington) bias, so the 21 within 0.25 mag of the candidate's G set it: 0.188 +- 0.123.
- **H_V (Gaia) = 4.12 +- 0.13** (all 39 calibrators: 4.042; trend: 4.109).

## 3. Absolute magnitude

- **H_V (DECam) = 4.21 +- 0.13**: H_r 3.878 + V - r from g - r (V = g - 0.59 (g - r) - 0.01, Jester et al. 2005). Error: statistical 0.017, phase law 0.114 (beta = 0.1 +- 0.1 mag/deg at alpha 1.139 deg), and an allowance of 0.05 for applying an SDSS relation to DECam bands and for an unknown lightcurve.
- Gaia gives 4.12 +- 0.13, 0.5 sigma from DECam: two instruments, two calibrations, one brightness.
- **Adopted H_V = 4.21 +- 0.13.**

## 4. Size

D = 1329 km / sqrt(p_V) x 10^(-H_V/5). There is no thermal measurement, so the albedo p_V is the main unknown. The orbit (a 42.3 au, e 0.04, i 41.5 deg) is dynamically hot; hot classical TNOs have median p_V 0.085, 68 % range 0.040-0.169 (Vilenius et al. 2014, TNOs are Cool X). It is not in Neptune's 5:3 resonance (resonance_53.md: barycentric a 42.03 au, 0.23 au inside it; every 5:3 argument circulates for 10 Myr), so it is a hot classical. The albedo range is a population prior, not a measurement of this object.

| p_V | D (km) | range from H_V error |
|---|---|---|
| 0.04 | 956 | 903-1013 |
| 0.085 | 656 | 619-695 |
| 0.1 | 605 | 571-641 |
| 0.15 | 494 | 466-523 |
| 0.169 | 465 | 439-493 |
| 0.25 | 383 | 361-405 |

**Diameter about 656 km for the hot-classical median albedo; 439-1013 km over its 68 % range and the H_V error.** The albedo, not the photometry, sets the range.
At 0.0209" it is unresolved in all of these images, as expected.
A thermal measurement (e.g. ALMA) or a stellar occultation would measure the diameter directly.

