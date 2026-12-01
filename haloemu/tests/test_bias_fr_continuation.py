"""The screened continuation of the f(R) cumulative bias above the trained
edge (served since 2026-10-09; analysis/bias_fr_continuation_20261008_v1).

Checks, on the released fRn1 and LCDM b_cum emulators at z = 0.25:
the public reach is 10^15 in both gravities; the f(R) continuation is
continuous at the edge, finite and non-decreasing; the two entry points
(``predict_mass`` and ``extend_bcum`` on the trained table) agree; the
continuation is the LCDM continuation times the screened ratio normalised
at the edge; and at the F5 fiducial the ratio to the LCDM emulator rises
towards one (the measured paired ratio rises from 0.94 to 0.98 between
10^14 and 10^14.8).
"""

import numpy as np
import pytest

from haloemu.properties.bias_cumulative.extrapolate import (
    MAX_EXTRAPOLATED_LOG10M, extend_bcum, max_extrapolated_log10m,
    screened_bias_ratio)
from haloemu.registry import Registry

Z = 0.25
THETA_F5 = np.array([0.3089, 0.6774, 0.9667, 0.827914, -5.0])
THETA_F6 = np.array([0.3089, 0.6774, 0.9667, 0.827914, -6.0])
KEYS5 = ("Omega_m", "h", "n_s", "S_8", "logf_R0")


@pytest.fixture(scope="module")
def registry():
    return Registry()


def test_public_reach_is_the_same_in_both_gravities():
    assert max_extrapolated_log10m(KEYS5, 14.0) == MAX_EXTRAPOLATED_LOG10M
    assert max_extrapolated_log10m(KEYS5[:4], 14.0) == MAX_EXTRAPOLATED_LOG10M


@pytest.mark.parametrize("theta", [THETA_F5, THETA_F6])
def test_fr_continuation_is_continuous_finite_and_monotone(registry, theta):
    emu = registry.load("b_cum", "fRn1", Z)
    x = np.round(np.arange(13.5, MAX_EXTRAPOLATED_LOG10M + 1e-9, 0.01), 2)
    b = np.asarray(emu.predict_mass(theta, x)).ravel()
    assert np.all(np.isfinite(b)) and np.all(b > 0)
    assert np.all(np.diff(b) >= -1e-9)
    # no step at the edge beyond the local slope (about 1 per cent per 0.01 dex)
    steps = np.abs(np.diff(np.log(b)))
    assert steps.max() < 0.03
    with pytest.raises(ValueError):
        emu.predict_mass(theta, np.array([MAX_EXTRAPOLATED_LOG10M + 0.1]))


def test_the_two_entry_points_agree(registry):
    emu = registry.load("b_cum", "fRn1", Z)
    thr = np.asarray(emu.thresholds, dtype=np.float64)
    table = np.asarray(emu.predict(THETA_F5[None, :]))[0]
    grid = np.array([14.0, 14.3, 14.6, 15.0])
    a = np.asarray(emu.predict_mass(THETA_F5, grid)).ravel()
    e = np.asarray(extend_bcum(thr, table, THETA_F5, emu.theta_keys, Z, grid))
    assert np.allclose(a, e, rtol=1e-12, atol=0.0)


def test_fr_continuation_is_lcdm_continuation_times_screened_ratio(registry):
    fr = registry.load("b_cum", "fRn1", Z)
    lcdm = registry.load("b_cum", "LCDM", Z)
    edge = float(np.max(fr.thresholds))
    grid = np.array([edge, 14.3, 14.6, 14.9])
    b_fr = np.asarray(fr.predict_mass(THETA_F5, grid)).ravel()
    b_l = np.asarray(lcdm.predict_mass(THETA_F5[:4], grid)).ravel()
    ratio = screened_bias_ratio(THETA_F5, KEYS5, Z, grid)
    expected = b_l / b_l[0] * ratio / ratio[0] * b_fr[0]
    assert np.allclose(b_fr, expected, rtol=1e-10)
    # the f(R)/LCDM ratio rises towards one above the edge at F5
    r = b_fr / b_l
    assert r[0] < 0.96 and np.all(np.diff(r) > 0) and r[-1] > r[0] + 0.03
    # and is flat at F6, whose screening mass lies below the edge
    b6 = np.asarray(fr.predict_mass(THETA_F6, grid)).ravel()
    r6 = b6 / b_l
    assert np.all(np.abs(r6 / r6[0] - 1.0) < 0.01)
