# Is the candidate in Neptune's 5:3 resonance? (2026-12-03)

Script: src/gaia_dr4_tno/resonance_53.py (REBOUND). Values: data/resonance/analysis.json. Planet states from JPL Horizons.

## Orbit refitted with the planets

N-body fit (Sun + inner-planet mass, Jupiter-Neptune) to all 113 positions: chi2 126.6 for 220, Gaia rms 0.092", DECam offsets 0.021, 0.01, 0.025, 0.034, 0.024, 0.064, 0.109". Barycentric a at 2017-09-12: 42.0131 +- 0.0003 au (clones span 42.0122-42.0143).

## 10-Myr integration

53 orbits (nominal, smallest- and largest-a of 1000 covariance draws, 50 random draws), WHFast, dt 200 d. Nominal: mean barycentric a 42.0292 au (range 42.004-42.056), e 0.0369-0.0513, i 42.3-42.51 deg (invariable plane). 5:3 resonance centre from Neptune's mean a (30.0648 au): 42.2628 au.

| argument | clones librating for all 10 Myr | mean fraction of 0.5-Myr windows librating | nominal: centre, half-range |
|---|---|---|---|
| 5λ − 3λN − 2ϖ (e type) | 0/53 | 0.0 | 288.1, 180.0 deg |
| 5λ − 3λN − 2Ω (i type) | 0/53 | 0.0 | 0.4, 180.0 deg |
| 5λ − 3λN − ϖ − Ω (mixed) | 0/53 | 0.0 | 291.5, 180.0 deg |

Nominal circulation periods: phi_e 6.4 kyr, phi_i 6.4 kyr, phi_m 6.4 kyr.

**Control.** The same integration and test on two known 5:3 resonators (MPC elements, planets at their epoch):

| object | mean barycentric a (au) | e | 5λ − 3λN − 2ϖ | 5λ − 3λN − 2Ω |
|---|---|---|---|---|
| (126154) 2001 YH140 | 42.272 | 0.148 | librates all 10 Myr, centre 180.0, half-amplitude 89.2 deg | does not librate over 10 Myr |
| (15809) 1994 JS | 42.271 | 0.205 | librates all 10 Myr, centre 180.1, half-amplitude 62.4 deg | does not librate over 10 Myr |

For the controls the eccentricity-type argument is the resonant one, as expected at e 0.15-0.2; the others drift slowly with the node and perihelion.

Libration test: an argument librates over a window if some 30-degree arc is never entered.

![5:3 arguments](figures/resonance_53.png)

