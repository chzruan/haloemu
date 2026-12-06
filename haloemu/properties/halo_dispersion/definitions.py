"""Definitions of the halo velocity-dispersion emulator ``halo_dispersion`` (z = 0.25).

Quantity
--------
For every halo of a BDM catalogue,

    x = (Vrms / sqrt 3) / V_ref(Mtot),      V_ref^2 = G Mtot / R_200m,

with ``Vrms`` the 3-D rms velocity of the halo's bound particles as written by
the finder, ``Mtot`` the project's mass column, and ``R_200m`` the physical
radius that encloses 200 times the mean matter density for that mass and that
model's Omega_m.  ``V_ref`` is a yardstick computed from the mass alone; it
takes the plain M^(1/3) trend out so that the emulated quantities are slow
functions of mass.

In each bin of log10 Mtot the emulated quantities are

    median  = the median of x,
    scatter = half of ln(84th percentile / 16th percentile) of x.
"""
from __future__ import annotations

import numpy as np

REDSHIFT = 0.25
SCALE_FACTOR = 1.0 / (1.0 + REDSHIFT)
G_NEWTON = 4.30091e-9                 # Mpc (km/s)^2 / Msun
RHO_CRIT = 2.77536627e11              # h^2 Msun / Mpc^3
DELTA_REF = 200.0                     # times the mean matter density

LOGM_MIN, LOGM_MAX, DLOGM = 12.4, 15.0, 0.1
EDGES = np.round(LOGM_MIN + DLOGM * np.arange(int(round((LOGM_MAX - LOGM_MIN) / DLOGM)) + 1), 6)
CENTRES = 0.5 * (EDGES[:-1] + EDGES[1:])
N_BINS = CENTRES.size

#: the z = 0.25 training cosmologies of the project: the design and the supplement, never 65-67
TRAINING_MODELS = tuple(range(1, 65)) + tuple(range(68, 73))
DESIGN_BOXES = (1, 2, 3, 4, 5)
MIN_HALOES = 30                                                # fewer haloes in a bin: no value

TARGETS = ("median", "scatter")
KEYS = {"LCDM": ("Omega_m", "h", "n_s", "S_8"), "fRn1": ("Omega_m", "h", "n_s", "S_8", "logf_R0")}


def v_ref(mass, omega_m):
    """Circular velocity [km/s] at R_200m for ``mass`` [Msun/h] at z = 0.25."""
    r_comoving = (3.0 * mass / (4.0 * np.pi * DELTA_REF * omega_m * RHO_CRIT)) ** (1.0 / 3.0)   # Mpc/h
    return np.sqrt(G_NEWTON * mass / (r_comoving * SCALE_FACTOR))


def bin_statistics(x, log10m):
    """Per mass bin: number, 16th, 50th and 84th percentile of x, <x^2>/median^2, <x^4>/<x^2>^2."""
    out = np.full((N_BINS, 6), np.nan)
    index = (np.digitize(log10m, EDGES) - 1).astype(np.int8)
    order = np.argsort(index, kind="stable")          # radix sort for one-byte integers
    index, x = index[order], x[order]
    starts = np.searchsorted(index, np.arange(N_BINS + 1))
    for b in range(N_BINS):
        values = x[starts[b]:starts[b + 1]]
        out[b, 0] = values.size
        if values.size >= MIN_HALOES:
            p16, p50, p84 = np.percentile(values, [15.8655, 50.0, 84.1345])
            mean2 = np.mean(values ** 2)
            out[b, 1:] = p16, p50, p84, mean2 / p50 ** 2, np.mean(values ** 4) / mean2 ** 2
    return out


def targets(stats):
    """ln median, its error, ln scatter, its error from an array ``[..., bin, 6]`` of :func:`bin_statistics`.

    Errors are the large-sample ones of sample percentiles for a lognormal
    distribution: 1.2533 s / sqrt N for the logarithm of the median and
    0.962 / sqrt N for the logarithm of the scatter s.
    """
    n, p16, p50, p84 = (stats[..., j] for j in range(4))
    with np.errstate(invalid="ignore", divide="ignore"):
        scatter = 0.5 * np.log(p84 / p16)
        ln_median, ln_scatter = np.log(p50), np.log(scatter)
        return ln_median, 1.2533 * scatter / np.sqrt(n), ln_scatter, 0.962 / np.sqrt(n)
