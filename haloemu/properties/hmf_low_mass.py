"""Low-mass extrapolation of the LCDM cumulative mass function (user's decision of 2026-12-17).

Below the lowest trained threshold M_j (10^12.5 Msun/h) the differential mass
function returns smoothly from the emulator to the Tinker et al. (2008)
formula of :mod:`haloemu.properties.hmf_reference`,

    dn/dM = q_j^(M / M_j) * (dn/dM)_T08,

with q_j the emulator over the formula at M_j, and the cumulative abundance
follows by adding up haloes, n(>=M) = n_emu(>=M_j) + integral of dn from M to
M_j. n(>=M) is continuous at M_j in value and in slope (so dn/dM has no step),
rises towards low mass, and nothing changes at or above M_j. The departure
from the formula, ln q_j, shrinks in proportion to the mass; there is no
fitted number. The lower limit, 10^11 Msun/h, is that of the calibration of
the formula (Tinker et al. 2008: 10^11 to 10^15 Msun/h for virial masses at
z = 0).

Version 1 of the rule (the formula added without q_j) left a step in dn/dM at
M_j and was replaced the same day (user: the curves must be smooth). The slope
of dn/dM still changes at M_j, as it does at every trained threshold, where the
emulator is joined by a monotone interpolant that is continuous in slope only.

This is an extrapolation that no measurement of this suite tests: haloes
below about 650 particles (10^12.84 Msun/h at the fiducial cosmology) are
not reliably counted in the simulations. It is served on request only
(``extrapolate="low"`` or ``"both"``), for LCDM at z = 0 and z = 0.25.
``extrapolate=True`` keeps its earlier meaning (the high-mass side only).
The rule lives in the code; the emulator files are unchanged.
"""

from __future__ import annotations

import numpy as np

import haloemu.properties.hmf_reference as hmf_reference

LOW_MASS_EXTRAPOLATION = {
    "version": 2,
    "quantity": "n(>=M) of LCDM below the lowest trained threshold M_j",
    "min_log10M": 11.0,
    "rule": "dn/dM = q_j^(M/M_j) (dn/dM)_T08 below M_j, n(>=M) by adding up haloes from M_j down; q_j is the "
            "emulator over the Tinker et al. (2008) formula of haloemu.properties.hmf_reference in dn/dM at M_j",
    "fitted_numbers": 0,
    "reference_version": 1,
}
#: the formula is tabulated from slightly below the served range, so that its end point does not enter
_TABLE_MARGIN = 0.1

#: accepted strings -> (low side, high side)
SIDES = {"low": (True, False), "high": (False, True), "both": (True, True)}


def split_sides(extrapolate):
    """``(low, rest)``: whether the low side is asked for, and the argument for the other masses.

    ``None``, ``False`` and ``True`` pass through with ``low=False`` (``True``
    is the high-mass side only, as before this module existed).
    """
    if not isinstance(extrapolate, str):
        return False, extrapolate
    if extrapolate not in SIDES:
        raise ValueError(f'extrapolate is None, False, True, "low", "high" or "both", not {extrapolate!r}')
    low, high = SIDES[extrapolate]
    return low, high


class LowMassCurve:
    """The extrapolation for one cosmology, joined in value and slope at ``join``.

    ``slope_at_join`` is d ln n(>=M) / d log10 M of the emulated curve there.
    """

    def __init__(self, theta, redshift, join, abundance_at_join, slope_at_join):
        from scipy.interpolate import CubicHermiteSpline, CubicSpline

        if hmf_reference.REFERENCE["version"] != LOW_MASS_EXTRAPOLATION["reference_version"]:
            raise ValueError("the low-mass extrapolation was defined with another version of the reference")
        self.low, self.join = LOW_MASS_EXTRAPOLATION["min_log10M"], float(join)
        self.at_join = float(abundance_at_join)
        table, cumulative = hmf_reference.reference_curve(theta, redshift, self.low - _TABLE_MARGIN)
        near = table <= self.join + 1.0
        ln_reference = CubicSpline(table[near], np.log(cumulative[near]))
        ln_slope = ln_reference.derivative()

        def formula(x):                                          # dn / dlog10 M of the formula
            return -np.exp(ln_reference(x)) * ln_slope(x)

        self.ratio_at_join = -self.at_join * float(slope_at_join) / float(formula(self.join))
        if not (np.isfinite(self.ratio_at_join) and self.ratio_at_join > 0):
            raise ValueError("the mass function cannot be extrapolated: no positive dn/dM at the join")

        def density(x):
            return formula(x) * self.ratio_at_join ** (10.0 ** (x - self.join))

        cells = int(round((self.join - self.low) / hmf_reference.MASS_STEP))
        grid = np.linspace(self.low, self.join, cells + 1)
        nodes, weights = np.polynomial.legendre.leggauss(4)
        half = 0.5 * np.diff(grid)
        points = 0.5 * (grid[1:] + grid[:-1])[:, None] + half[:, None] * nodes
        haloes = half * (density(points) @ weights)
        abundance = self.at_join + np.append(np.cumsum(haloes[::-1])[::-1], 0.0)
        self._ln_abundance = CubicHermiteSpline(grid, np.log(abundance), -density(grid) / abundance)

    def abundance(self, log10m):
        """n(>=M) for ``min_log10M`` <= log10 M <= ``join``."""
        return np.exp(self._ln_abundance(log10m))

    def mass(self, abundance):
        """The mass at which n(>=M) equals ``abundance`` (scalar, between the two ends)."""
        from scipy.optimize import brentq

        if abundance <= self.abundance(self.join):
            return self.join
        if abundance >= self.abundance(self.low):
            return self.low
        target = np.log(abundance)
        return brentq(lambda x: float(self._ln_abundance(x)) - target, self.low, self.join, xtol=1.0e-12)
