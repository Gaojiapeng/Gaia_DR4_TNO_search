"""Shared settings of the Gaia DR4 search for new trans-Neptunian objects at 30-150 au (2026-12-03).

It reads preprocessed products of Gaia DR4's OnboardDetectionAfXp (read-only; made by a separate preprocessing
pipeline that is not part of this repository):
- pass-2 moving tables (detections with on-board G 17.5-21 not matched to the catalogue and not stationary),
- pass-3 bright-star masks (Gaia catalogue + Yale Bright Star Catalogue),
- pass-3b isolation (separation to the nearest moving detection of the same transit),
and writes everything of its own under $GAIA_TNO_ROOT.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import gdr4 as G  # Gaia DR4 times, Gaia's orbit and sky geometry (gdr4.py)

HERE = Path(__file__).resolve().parent

DR4ROOT = G.ROOT
ROOT = Path(os.environ.get("GAIA_TNO_ROOT", HERE.parents[1] / "data"))
P2 = Path(os.environ.get("GAIA_PASS2", DR4ROOT / "pass2"))
P3 = Path(os.environ.get("GAIA_PASS3", DR4ROOT / "pass3"))
ISO = Path(os.environ.get("GAIA_ISO", P3 / "isolation"))
NSIDE_REGION = 8
N_REGIONS = 12 * NSIDE_REGION**2
R_MIN, R_MAX = 30.0, 150.0  # au: barycentric distances searched
D_ISO = 3.0  # arcsec: detections with another moving detection of the same transit this close are not used
GM_SUN = 2.959122082855911e-4  # au^3/day^2
AU_ARCSEC = 206264.806


def omega_max(r):
    """Escape-speed angular rate at barycentric distance r (au), arcsec/yr."""
    return math.sqrt(2 * GM_SUN / r) * 365.25 / r * AU_ARCSEC
