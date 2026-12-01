#!/usr/bin/env python3
"""The contract of the full-mass redshift-space f(R) recovery tests, run with the PT-based velocity emulators.

What is kept from the first redshift-space campaign (analysis/fr_recovery_20261108_v1): the targets (F5 and F6 fiducial HOD
catalogues, strict halos, realisations 6-100), the nine parameters with their prior box and truth, the data vector (xi_0 and
xi_2 on the legacy 28 bins 5-100 Mpc/h, plus n_g), the streaming model (one NIG per two-halo pair type, the one-halo terms in
closed form, the line-of-sight rule that follows the one-halo cusp).

What is new:
  halo side     the released PT-based emulators only: xi_hh_nbar_pt (pair density), vel_nbar_pt_m40_m22_m04 (the eight moments
                about zero of the density-threshold pairs on the 59 shells, with the continuation to sparser samples), hmf;
  mass range    no upper mass cut. Window "full": hosts from 10^12.5, halos
                populated at their own masses, the theory in 0.05-dex bins up to the mass at lg n = -7.38 (10^15 at the
                fiducials; the emulators' continuation, tested to lg n = -6.031 only), then one open bin to 10^15.48 that carries
                the moments and clustering of the sample at lg n = -7.38; below the densest trained sample (lg n = -2.905,
                10^12.53-12.59 at the fiducials) the bins carry that sample's moments and clustering.
  Window "v1"   the window of the first campaign (12.8 <= lg M < 14.0, 12 bins of 0.1 dex, every halo at its bin centre): kept
                only to test the new theory against that campaign's stored targets.

Nothing here imports from another analysis folder.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA, FIGS, SHARDS, TABLES, LOGS = HERE / "data", HERE / "figs", HERE / "shards", HERE / "tables", HERE / "logs"
V1 = ROOT / "analysis" / "fr_recovery_20261108_v1"          # the first campaign (its targets and covariance, for the check)

GRAVITY = "fRn1"
REDSHIFT = 0.25

# ---------------------------------------------------------------- parameters (as the first campaign)
PARAMETER_NAMES = ("Omega_m", "h", "S_8", "n_s", "logf_R0", "logMcut", "logM1", "sigma", "alpha")
N_COSMOLOGY = 5
BOUNDS = {"Omega_m": (0.285, 0.335), "h": (0.655, 0.700), "S_8": (0.790, 0.865), "n_s": (0.952, 0.978),
          "logf_R0": (-6.75, -4.50), "logMcut": (13.05, 13.40), "logM1": (13.65, 14.15), "sigma": (0.12, 0.28),
          "alpha": (0.80, 1.20)}
TRUTH_COSMO = {"Omega_m": 0.3089, "h": 0.6774, "S_8": 0.827914, "n_s": 0.9667}
TRUTH_HOD = {"logMcut": 13.20, "logM1": 13.90, "sigma": 0.20, "alpha": 1.0}
SUITES = {"F5": {"imodel": 0, "logf_R0": -5.0}, "F6": {"imodel": -1, "logf_R0": -6.0}}

# ---------------------------------------------------------------- galaxies (as every HOD test of this project)
SIGMA_C_KMS, SIGMA_S_KMS = 30.0, 250.0        # the galaxies' own velocity dispersions per component
PROFILE = ("duffy08", "200m")                 # NFW satellites

# ---------------------------------------------------------------- data vector (the legacy 28 bins, 5-100 Mpc/h)
S_EDGES = np.array([5.0, 5.612310241546866, 6.299605249474366, 7.071067811865476, 7.937005259840998, 8.908987181403395,
                    10.0, 11.224620483093734, 12.599210498948734, 14.142135623730951, 15.874010519682,
                    17.817974362806783, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 55.0, 60.0, 65.0, 70.0, 75.0, 80.0,
                    85.0, 90.0, 95.0, 100.0])
N_BINS = S_EDGES.size - 1
TARGET_BOXES = tuple(range(6, 101))
BOX_SIZE = 1024.0
ABACUS_BOX = 500.0
NG_RELATIVE_ERROR = 0.05

# ---------------------------------------------------------------- mass windows
LOGM_TAIL = 15.48        # upper edge of the open bin (the mass function's last mass with halos)
LGN_EXT = -7.38          # sparsest sample the velocity emulators serve
LGN_TESTED = -6.031      # sparsest sample their continuation was tested at
EXT_MIN_WIDTH = 0.025    # an edge closer than this to the trained edge or to the last sample is dropped
WINDOWS = {
    "full": {"logm_min": 12.5, "logm_max": None, "dlgm": 0.05, "weighting": "cumulative-quadrature", "population": "own-mass"},
    "v1": {"logm_min": 12.8, "logm_max": 14.0, "dlgm": 0.1, "weighting": "cell-constant", "population": "bin-centre"},
}
#: the occupation at the floor is cut on purpose, in catalogue and theory alike
SUPPORT_OCCUPANCY_TOLERANCE = 1.0
QUADRATURE_POINTS, ONE_HALO_QUADRATURE_POINTS = 64, 48
UNSUPPORTED_CELLS = "drop-with-budget"

# ---------------------------------------------------------------- the streaming integral (the first campaign's rule)
RULE = ("reference", 96, "theta")
MOMENTS = ("m10", "c20", "c02", "c30", "c12", "c40", "c22", "c04")
RAW8 = ("m10", "m20", "m02", "m30", "m12", "m40", "m22", "m04")


def truth(suite: str) -> dict:
    return {**TRUTH_COSMO, "logf_R0": SUITES[suite]["logf_R0"], **TRUTH_HOD}


def truth_vector(suite: str) -> np.ndarray:
    t = truth(suite)
    return np.array([t[k] for k in PARAMETER_NAMES], float)


def bounds_array() -> np.ndarray:
    return np.array([BOUNDS[k] for k in PARAMETER_NAMES], float)


def hod_dict(vector) -> dict:
    v = dict(zip(PARAMETER_NAMES, np.asarray(vector, float)))
    return {"logMcut": float(v["logMcut"]), "sigma": float(v["sigma"]), "logM1": float(v["logM1"]),
            "alpha": float(v["alpha"]), "kappa": 1.0}


def theta5(vector) -> list[float]:
    """The cosmology in the emulators' key order (Omega_m, h, n_s, S_8, logf_R0)."""
    v = dict(zip(PARAMETER_NAMES, np.asarray(vector, float)))
    return [float(v["Omega_m"]), float(v["h"]), float(v["n_s"]), float(v["S_8"]), float(v["logf_R0"])]


def central(m: dict) -> dict:
    """The eight moments about zero -> m10 and the central moments (c04 = m04: the transverse mean is zero)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        m10, c20 = m["m10"], m["m20"] - m["m10"] ** 2
        return {"m10": m10, "c20": c20, "c02": m["m02"],
                "c30": m["m30"] - 3.0 * m10 * c20 - m10 ** 3, "c12": m["m12"] - m10 * m["m02"],
                "c40": m["m40"] - 4.0 * m10 * m["m30"] + 6.0 * m10 ** 2 * m["m20"] - 3.0 * m10 ** 4,
                "c22": m["m22"] - 2.0 * m10 * m["m12"] + m10 ** 2 * m["m02"], "c04": m["m04"]}
