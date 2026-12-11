# Data

Small products of the 2026-12-03 run. The scripts read and write this folder by default (or `$GAIA_TNO_ROOT`).
Large files are left out; the list at the end says how to regenerate them.

## Search and candidate

| file | what | written by |
|---|---|---|
| `RESULTS.md` | the 40 objects and the recovery of known TNOs | `tno_known.py` |
| `objects.json` | every raw track, fitted orbit and object of stages 3-4 | `tno_verify.py` |
| `known_match.json` | known-or-new matching and the recovery list | `tno_known.py` |
| `candidate_full.json` | the candidate's 106 Gaia detections (TCB, RA, Dec, on-board G, transit ids) and orbit | `candidate_full_record.py` |
| `candidate_gaia_decam.json`, `candidate_gaia_decam_gdr4.json` | Gaia + DECam orbit fits (DECam on the pipeline WCS / re-reduced against Gaia DR4), with covariances | `decam_orbit.py` |
| `decam_astrometry.json`, `decam_astrometry_gdr4.json` | DECam positions (pipeline WCS / re-reduced against Gaia DR4) | `decam_orbit.py`, `decam_astrometry_gaia.py` |
| `reconfirm_size.json` | all-data astrometry checks, DECam and Gaia photometry, H and sizes | `reconfirm_size.py` |
| `sky_funnel.json` | for the web page: detections per sky region at each stage (all with G 17.5-21, not catalogued, not stationary, unmasked and isolated, seed pairs, tracklets; HEALPix nside 8), the 5,516 raw tracks at their anchor tracklets, and catalogued-source detections per nside-64 pixel | `sky_page.py collect` |

## external/

| file | what |
|---|---|
| `decam_check.json` | which DECam exposures cover the predicted place, and what is there |
| `decam_stamps.npz` | image stamps around each detection (for the figures) |
| `decaps_static_check.json` | DECaPS DR2 objects near each DECam detection |
| `decaps2/tap_static.csv` | DECaPS DR2 objects in the queried HEALPix pixels (the targets' 3x3 blocks and decoys); photometric reference stars |
| `decaps2/tap_short_lived_pixels.json` | which queried pixels were targets and which decoys |
| `noirlab_decam_meta/candidate_exposures.json` | archive metadata of the candidate exposures |

## resonance/

| file | what |
|---|---|
| `obs.npz` | all 113 observations (times, observer positions, directions, errors) and the two-body state |
| `horizons_*.json`, `control_horizons_*.json` | Sun and giant-planet barycentric states from JPL Horizons (epoch of the fit; epoch of the MPC elements of the controls) |
| `control_elements.json` | MPC elements of the two known 5:3 resonators used as controls |
| `ic.npz`, `fit.json` | the N-body refit and the 53 clones |
| `analysis.json`, `control.json` | the 10-Myr results |

## plates/

| file | what | written by |
|---|---|---|
| `ssa/plates.csv`, `ssa/survey.csv` | SuperCOSMOS Science Archive Plate and Survey tables, downloaded whole | SSA SQL interface |
| `plates_covering.json` | the 8 survey plates that contain the candidate's predicted place, with prediction, uncertainty and expected V | `plate_epochs.py plates` |
| `sss/requests.json` | the 265 cutout requests (real track mixed with 7 decoy tracks, shuffled) | `plate_fetch.py plan` |
| `sss/targets.json` | which track label is the real one | `plate_fetch.py plan` |
| `sss/NNN.fits.gz` | the 16 cutouts of the real track (target and other-epoch plates); headers carry plate, time and the plate's own detections | `plate_fetch.py fetch` |
| `check/plates_check.json` | per track place: the plate served, single-epoch sources near the prediction, comparisons (real and decoys) | `plate_check.py` |
| `plate_detections.json` | the candidate's plate detections: corrected time, position, offsets, magnitude, shape, chance | `plate_measure.py measure` |
| `obs_plates.npz` | the plate positions as observations for the refit | `plate_measure.py measure` |
| `fit_with_plates.json` | the N-body orbit refitted with the plates, residuals before and after | `plate_measure.py refit` |
| `residuals.npz` | offsets of every observation from the 2013-2020 orbit and from the refit (for the figure) | `plate_plot.py residuals` |
| `dss/plates_dss.json` | DSS plates that contain the predicted place and are served there, with DSS and SuperCOSMOS times and predictions | `plate_dss.py discover`, `retime` |
| `dss/detections_dss.json` | the search on the DSS scans: astrometric tie, single-epoch sources, decoy rate, nearest source | `plate_dss.py measure` |
| `dss/forced_dss.json` | forced photometry and centroid at the SuperCOSMOS 1954 detection and the 1996 DSS source, on every DSS epoch | `plate_dss_check.py forced` |
| `dss/date_check.json` | known-asteroid test of the plate dates (DSS vs SuperCOSMOS) | `plate_date_check.py` |

## gaia_dr4_root/ephem/

Public inputs (the default `GAIA_DR4_ROOT`):
- `gaia_bary_2014.txt` ... `gaia_bary_2019.txt`: Gaia's barycentric orbit, from JPL Horizons.
- `Distant.txt`: MPC orbits of distant objects, downloaded 2026-12-03.

## Not included

| file | size | how to regenerate |
|---|---|---|
| `resonance/run.npz` | 104 MB | `resonance_53.py integrate` (~3 min) |
| `resonance/control_run.npz` | 6 MB | `resonance_53.py control` |
| `plates/track_nbody.npz` | ~190 MB | `plate_epochs.py integrate` (REBOUND, ~1 min) |
| `plates/sss/` decoy cutouts (247 of 263) | 29 MB | `plate_fetch.py fetch` (from `sss/requests.json`) |
| `plates/dss/*.fits` (DSS cutouts; CC BY-NC-SA 4.0) | 87 MB | `plate_dss.py fetch`, `plate_date_check.py` |
| `external/decaps2/tap_short_lived.csv` | 105 MB | `decaps_tap_check.py` (a decoy-masked DECaPS query) |
| `external/decam_images/` | ~22 GB | `decam_fetch.py` (NOIRLab archive; targets mixed with decoys) |
| `external/mpc_itf_*`, `external/noirlab_decam_meta/<quarter>.json` | large | `itf_check.py`, `decam_meta_harvest.py` |
| `raw/`, `tracklets/`, `stats/` | large | stages 1-2 (`tno_tracklets.py`, `tno_link.py`) |
| Gaia DR4 bulk tables and the preprocessed detections | TB | Gaia DR4 archive; preprocessing not included |
