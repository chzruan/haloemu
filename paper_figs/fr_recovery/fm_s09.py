#!/usr/bin/env python3
"""The data vector pushed down to s_min = 0.9 Mpc/h, in mixed bins: logarithmic in s on small scales, linear on large scales.

Binning: the legacy 28 bins are already mixed, logarithmic (0.05 dex) from 5 to 20 Mpc/h and linear (5 Mpc/h) from 20 to 100.
The extension continues the logarithmic part downwards with the same step: 15 new bins from 5 x 10^-0.75 = 0.889 to 5 Mpc/h.
The full vector has 43 bins per multipole: 27 logarithmic bins from 0.889 to 20 Mpc/h, 16 linear bins from 20 to 100 Mpc/h.

Everything of this extension lives under s09/ (targets, covariance, the theory on the 15 new bins, the 43-bin dataset,
surrogates, chains, figures); the 5-100 Mpc/h campaign and its files are not changed. The theory is computed on the 15 new bins
only and joined to the existing rows of the 28 bins (same design, same code).
"""
import numpy as np

import fm_contract as F

LARGE_EDGES = F.S_EDGES.copy()                                   # the legacy 28 bins, 5-100 Mpc/h
SMALL_EDGES = 5.0 * 10.0 ** (-0.05 * np.arange(15, -1, -1.0))    # 15 bins, 0.889-5 Mpc/h
SMALL_EDGES[-1] = 5.0
ALL_EDGES = np.concatenate([SMALL_EDGES[:-1], LARGE_EDGES])      # 43 bins
N_SMALL, N_LARGE, N_ALL = SMALL_EDGES.size - 1, LARGE_EDGES.size - 1, ALL_EDGES.size - 1
ROOT = F.HERE / "s09"


def use(edges):
    """Give the contract these separation bins, in this process (fm_eval, measure_target, the surrogate and sampler read them)."""
    import sys
    F.S_EDGES, F.N_BINS = np.asarray(edges, float), int(len(edges) - 1)
    fr = sys.modules.get("fr_contract")
    if fr is not None:
        fr.S_EDGES, fr.N_BINS = F.S_EDGES, F.N_BINS


def folder(label=None):
    """s09/ for the F5 / F6 design (and model 2, which uses it); s09/models/<label>/ for a model with its own prior box."""
    import fm_models as M
    if label is None or M.inside_prior(label):
        return ROOT
    return ROOT / "models" / label


def join(small, large):
    """[..., 2, 15] and [..., 2, 28] -> [..., 2, 43]"""
    return np.concatenate([np.asarray(small, float), np.asarray(large, float)], axis=-1)
