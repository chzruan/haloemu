"""Tests for the linear f(R) growth and screening-ratio machinery."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from haloemu.properties.hmf_extrap import fr_growth as fg  # noqa: E402
from haloemu.properties.hmf_extrap import ratio as rt  # noqa: E402

ON_COSMA = os.path.isdir(
    "<data>/degrace_pilot/gravity_LCDM")
OUT_ROOT = "<data>/degrace_pilot/hmf"


# --- growth solver --------------------------------------------------------

def test_k_to_zero_recovers_lcdm_growth():
    g = fg.growth_ratio(0.3089, 1e-5, np.array([1e-6]),
                        (0.3, 0.6, 1.0))
    assert np.allclose(g, 1.0, atol=1e-5)


def test_high_k_eds_growth_exponent():
    p = fg.eds_high_k_exponent()
    assert p == pytest.approx(fg.EDS_HIGH_K_EXPONENT, abs=2e-3)


def test_growth_ratio_ordering_in_k_and_fr0():
    k = np.array([0.05, 0.5, 5.0])
    g5 = fg.growth_ratio(0.3089, 1e-5, k, (1.0,)).ravel()
    g6 = fg.growth_ratio(0.3089, 1e-6, k, (1.0,)).ravel()
    assert np.all(np.diff(g5) > 0)        # enhancement grows with k
    assert np.all(g5 >= g6)               # and with |f_R0|
    assert np.all(g5 >= 1.0) and g5[2] < 1.4


def test_scalaron_compton_wavelength_f5():
    lam = 1.0 / np.sqrt(fg.scalaron_mass2(1.0, 0.3089, 1e-5))
    assert 5.0 < lam < 12.0               # ~8 Mpc/h for F5, n=1


def test_scalaron_mass_grows_to_early_times():
    m2 = fg.scalaron_mass2(np.array([0.1, 0.5, 1.0]), 0.3, 1e-5)
    assert np.all(np.diff(m2) < 0)


# --- epsilon tables on a synthetic spectrum -------------------------------

class _FakeSpectrum:
    k = np.geomspace(1e-4, 100.0, 500)
    power = 1e4 * k / (1.0 + (k / 0.02) ** 3)


def test_epsilon_tables_shape_and_limits():
    lg = np.linspace(11.0, 16.0, 51)
    out = fg.epsilon_lin_tables(_FakeSpectrum, 0.3089, 1e-5,
                                {0.25: 0.79755}, lg)
    eps = out[0.25]["eps_lin"]
    assert eps.shape == lg.shape
    assert np.all(eps > 0.0) and np.all(eps < 0.2)
    assert eps[0] > eps[-1]               # small haloes feel more boost
    out6 = fg.epsilon_lin_tables(_FakeSpectrum, 0.3089, 1e-6,
                                 {0.25: 0.79755}, lg)
    assert np.all(out6[0.25]["eps_lin"] < eps)
    # derivative is negative (epsilon falls with mass) and finite
    d = out[0.25]["dln1pe_lin_dlnm"]
    assert np.all(np.isfinite(d)) and np.median(d) < 0


# --- screening model ------------------------------------------------------

def _fake_model(alpha_grid_eps=0.05):
    from haloemu.tests.test_hmf_extrap_measure import _synthetic_table
    table = _synthetic_table()
    lg = table.log10m
    eps_table = {"log10m": lg,
                 "eps_lin": alpha_grid_eps * np.exp(-(lg - 9.0) / 3.0),
                 "dln1pe_lin_dlnm": np.gradient(
                     np.log1p(alpha_grid_eps
                              * np.exp(-(lg - 9.0) / 3.0)),
                     lg * np.log(10.0))}
    return rt.ScreeningRatio(table, 0.25, 300.0, eps_table)


def test_screening_limits():
    model = _fake_model()
    # fully screened: alpha = 0 => R = 1 everywhere
    lnr0 = model.ln_r(np.linspace(11, 16, 20), np.array([0.0, 13.0,
                                                         2.0]))
    assert np.allclose(lnr0, 0.0, atol=1e-12)
    # high mass far above M_s: screened => R -> 1
    lnr = model.ln_r(np.array([16.5]), np.array([1.0, 12.0, 2.0]))
    assert abs(lnr[0]) < 5e-3
    # unscreened, positive eps => enhancement at the high-nu end
    lnr_hi = model.ln_r(np.array([15.0]), np.array([1.0, 16.0, 2.0]))
    assert lnr_hi[0] > 0.0


def test_screening_fit_recovers_truth_gaussian():
    model = _fake_model()
    rng = np.random.default_rng(2)
    edges = np.arange(12.5, 15.01, 0.1)
    centres = 0.5 * (edges[:-1] + edges[1:])

    class _Data:
        pass
    data = _Data()
    data.edges = edges
    data.arrays_logm = np.linspace(edges[:-1], edges[1:], 11).T
    data.arrays_a = np.ones((1, centres.size, 11))
    data.arrays_nu = model.table.nu(data.arrays_logm, 0.25)[None]
    truth = np.array([1.2, 13.8, 1.8])
    r_true = model.bin_average(data, truth)
    err = np.full(centres.size, 0.004)
    pair = {"ratio": r_true * np.exp(err * rng.standard_normal(
        centres.size)), "err": err * r_true}
    fit = rt.fit_screening_gaussian(model, data, pair)
    r_fit = model.bin_average(data, np.asarray(fit["params"]))
    assert np.allclose(r_fit, r_true, atol=0.01)
    assert fit["chi2"] / fit["dof"] < 3.0


def test_bump_ratio_limits_and_fit():
    from haloemu.tests.test_hmf_extrap_measure import _synthetic_table
    table = _synthetic_table()
    model = rt.BumpRatio(table, 0.25)
    lg = np.linspace(11.0, 16.5, 40)
    # beta > 2 forces ln R -> 0 at high nu
    lnr = model.ln_r(lg, np.array([0.2, 2.0, 4.0]))
    assert abs(lnr[-1]) < abs(lnr[len(lg) // 2])
    assert np.all(np.isfinite(lnr))
    # A = 0 => R = 1 exactly
    assert np.allclose(model.ln_r(lg, np.array([0.0, 3.0, 3.0])), 0.0)
    # fit recovery through the shared Gaussian route
    edges = np.arange(12.5, 15.01, 0.1)
    centres = 0.5 * (edges[:-1] + edges[1:])

    class _Data:
        pass
    data = _Data()
    data.edges = edges
    data.arrays_logm = np.linspace(edges[:-1], edges[1:], 11).T
    data.arrays_a = np.ones((1, centres.size, 11))
    data.arrays_nu = table.nu(data.arrays_logm, 0.25)[None]
    truth = np.array([0.08, 4.0, 3.0])
    r_true = model.bin_average(data, truth)
    pair = {"ratio": r_true, "err": 0.004 * r_true}
    fit = rt.fit_screening_gaussian(model, data, pair)
    assert np.allclose(model.bin_average(data, np.asarray(
        fit["params"])), r_true, atol=0.01)


# --- on-COSMA integration -------------------------------------------------

@pytest.mark.skipif(not ON_COSMA, reason="DEGRACE data not available")
def test_epsilon_on_real_node_and_nu_fr():
    from haloemu.properties.hmf_extrap import measure
    from haloemu.properties.hmf_extrap import sigma as hs
    if not os.path.isfile(os.path.join(OUT_ROOT, "sigma",
                                       "design_m01.h5")):
        pytest.skip("sigma tables not built")
    table = measure.SigmaTable("design_m01", OUT_ROOT)
    spectrum = hs.load_node_power(hs.resolve_node("design_m01"))
    out = fg.epsilon_lin_tables(spectrum, table.omega_m, 1e-5,
                                {0.25: 1.0 / (1.0
                                              + table.z_exact(0.25))},
                                table.log10m[::40])
    eps = out[0.25]["eps_lin"]
    assert np.all(eps >= 0) and np.all(eps < 0.3)
    nu_f = fg.nu_fr(table, 0.25, np.interp(table.log10m,
                                           table.log10m[::40], eps),
                    table.log10m)
    nu_g = table.nu(table.log10m, 0.25)
    assert np.all(nu_f <= nu_g + 1e-12)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
