"""Tests for the hmf_extrap reference forms, likelihood, and ratio."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from haloemu.properties.hmf_extrap import forms  # noqa: E402
from haloemu.properties.hmf_extrap import likelihood as lk  # noqa: E402
from haloemu.properties.hmf_extrap import ratio as rt  # noqa: E402

ON_COSMA = os.path.isdir(
    "<data>/degrace_pilot/gravity_LCDM")
OUT_ROOT = "<data>/degrace_pilot/hmf"


# --- forms ----------------------------------------------------------------

def test_tinker08_published_row_delta200():
    p = forms.tinker08_params(200.0, z=0.0)
    assert p["A"] == pytest.approx(0.186, abs=1e-12)
    assert p["a"] == pytest.approx(1.47, abs=1e-12)
    assert p["b"] == pytest.approx(2.57, abs=1e-12)
    assert p["c"] == pytest.approx(1.19, abs=1e-12)


def test_tinker08_z_evolution_and_range_guard():
    p0 = forms.tinker08_params(200.0, z=0.0)
    p1 = forms.tinker08_params(200.0, z=0.25)
    assert p1["A"] == pytest.approx(p0["A"] * 1.25 ** -0.14)
    assert p1["a"] == pytest.approx(p0["a"] * 1.25 ** -0.06)
    assert p1["c"] == p0["c"]
    alpha = 10.0 ** (-((0.75 / np.log10(200.0 / 75.0)) ** 1.2))
    assert p1["b"] == pytest.approx(p0["b"] * 1.25 ** -alpha)
    # evolution freezes above z = 2.5 (paper's cap)
    assert forms.tinker08_params(200.0, 2.5) \
        == forms.tinker08_params(200.0, 4.0)
    with pytest.raises(ValueError, match="outside the supported"):
        forms.tinker08_params(100.0)


def test_sheth_tormen_hand_value():
    # nu = 1 (sigma = delta_c): f = 0.3222 sqrt(2*0.707/pi)
    #     * (1 + 0.707^-0.3) * exp(-0.707/2)
    expected = (0.3222 * np.sqrt(2 * 0.707 / np.pi)
                * (1 + 0.707 ** -0.3) * np.exp(-0.707 / 2))
    assert forms.sheth_tormen_f(1.686) == pytest.approx(expected,
                                                        rel=1e-12)


def test_bryan_norman_eds_limit():
    assert forms.bryan_norman_delta_mean(0.0, 1.0) \
        == pytest.approx(18 * np.pi**2)
    # high z approaches the EdS value for any Omega_m
    assert forms.bryan_norman_delta_mean(20.0, 0.3) \
        == pytest.approx(18 * np.pi**2, rel=0.02)


def test_forms_against_colossus():
    colossus = pytest.importorskip("colossus")  # noqa: F841
    from colossus.cosmology import cosmology
    from colossus.lss import mass_function
    cosmology.setCosmology("hmfx_test", flat=True, H0=67.74, Om0=0.3089,
                           Ob0=0.0224 / 0.6774**2, sigma8=0.8159,
                           ns=0.9667)
    sigma = np.array([0.5, 0.7, 1.0, 1.6, 2.5])
    # exact agreement at table Delta rows (both codes hit the raw table)
    for delta in (200.0, 400.0, 800.0):
        ours = forms.tinker08_f(sigma, delta, z=0.25)
        theirs = np.array([mass_function.massFunction(
            s, 0.25, mdef=f"{int(delta)}m", model="tinker08",
            q_in="sigma", q_out="f") for s in sigma])
        assert np.allclose(ours, theirs, rtol=1e-10)
    # between rows the codes differ by construction: we spline in
    # log10(Delta) (the paper's own code), colossus interpolates
    # linearly in Delta — a known ~2% methodological difference
    ours = forms.tinker08_f(sigma, 263.0, z=0.25)
    theirs = np.array([mass_function.massFunction(
        s, 0.25, mdef="263m", model="tinker08", q_in="sigma",
        q_out="f") for s in sigma])
    assert np.allclose(ours, theirs, rtol=0.03)
    # Despali16: our defaults are the paper's universal virial fit
    assert forms.DESPALI16_VIR == {"A": 0.3298, "a": 0.7663,
                                   "p": 0.2579}
    theirs_d = np.array([mass_function.massFunction(
        s, 0.0, mdef="vir", model="despali16", q_in="sigma",
        q_out="f") for s in sigma])
    # colossus uses their x-polynomial coefficient set at x=0 plus an
    # Omega-dependent delta_c; reconstruct it exactly to prove the
    # difference from our (paper-headline, constant-delta_c) choice is
    # fully attributed
    from colossus.lss import peaks
    dc = peaks.collapseOverdensity(corrections=True, z=0.0)
    nu_p = 0.7665 * (dc / sigma) ** 2
    recon = (2.0 * 0.3292 * np.sqrt(nu_p / 2.0 / np.pi)
             * np.exp(-0.5 * nu_p) * (1.0 + nu_p ** -0.2488))
    assert np.allclose(recon, theirs_d, rtol=2e-3)
    # and the two parameterizations stay within ~8% over 0.5 < nu < 3.4
    assert np.allclose(forms.despali16_f(sigma), theirs_d, rtol=0.08)


# --- likelihood on synthetic data ----------------------------------------

def _synthetic_fit_data(true_params=(0.1, 0.05, -0.02), amp=2e4,
                        seed=3):
    n_bins, k = 24, 11
    nu_edges = np.linspace(1.0, 3.4, n_bins + 1)
    nu_samples = np.linspace(nu_edges[:-1], nu_edges[1:], k).T
    arrays_nu = nu_samples[None, :, :]
    arrays_a = np.full((1, n_bins, k), amp / k)
    scaling = lk.QuadraticLnR(float(nu_samples.mean()), 1.0)
    data = lk.FitData.__new__(lk.FitData)
    data.edges = np.linspace(13.0, 13.0 + 0.1 * n_bins, n_bins + 1)
    data.arrays_a = arrays_a
    data.arrays_nu = arrays_nu
    data.nu_centres = nu_samples.mean(axis=1)
    data.sigma_variant = "ensemble"
    data.mu_ref = arrays_a.sum(axis=(0, 2))
    data.label, data.z_label = "synthetic", 0.25
    data.pred_arrays = {14.5: (arrays_a[:, -3:], arrays_nu[:, -3:])}
    rng = np.random.default_rng(seed)
    mu_true = lk.expected_counts(data, scaling.bound(
        np.asarray(true_params)))
    data.counts_by_box = rng.poisson(mu_true)[None, :]
    data.counts = data.counts_by_box[0]
    return data, scaling, np.asarray(true_params)


def test_neg_log_likelihood_and_deviance_at_truth():
    data, scaling, p_true = _synthetic_fit_data()
    mu = lk.expected_counts(data, scaling.bound(p_true))
    nll = lk.neg_log_likelihood(data, scaling.bound(p_true))
    by_hand = float(np.sum(mu) - np.sum(data.counts * np.log(mu)))
    assert nll == pytest.approx(by_hand)
    dev = lk.deviance(data, lambda nu: np.zeros_like(np.asarray(nu)))
    assert np.isfinite(dev["deviance"]) and dev["deviance"] > 0


def test_fit_parametric_recovers_truth():
    data, _, p_true = _synthetic_fit_data()
    fit = lk.fit_parametric(data)
    assert fit["converged"]
    # the fit uses its own data-range scaling; compare ln R curves
    nu = np.linspace(1.2, 3.2, 15)
    scaling_true = lk.QuadraticLnR(float(data.arrays_nu.mean()), 1.0)
    lnr_true = scaling_true(nu, p_true)
    lnr_fit = fit["scaling"](nu, fit["params"])
    assert np.allclose(lnr_fit, lnr_true, atol=0.02)
    assert np.all(np.isfinite(fit["cov"]))
    assert fit["deviance"] / fit["dof"] < 2.0
    pred = lk.predicted_ngt(data, fit["scaling"].bound(fit["params"]),
                            14.5)
    assert pred > 0


def test_quadratic_scaling_guard():
    with pytest.raises(ValueError, match="dnu"):
        lk.QuadraticLnR(2.0, 0.0)


# --- GP ratio -------------------------------------------------------------

def test_gp_reverts_to_reference_far_from_data():
    data, scaling, _ = _synthetic_fit_data(true_params=(0.15, 0.0, 0.0))
    fit = rt.fit_gp(data)
    mean_near, _ = rt.gp_predict(fit, np.array([2.0]))
    mean_far, cov_far = rt.gp_predict(fit, np.array([40.0]))
    assert abs(mean_near[0] - 0.15) < 0.05      # follows the data
    assert abs(mean_far[0]) < 1e-6              # reverts to ln R = 0
    assert np.sqrt(cov_far[0, 0]) == pytest.approx(fit["amp"], rel=1e-3)


def test_gp_point_callable_and_draws_shapes():
    data, _, _ = _synthetic_fit_data()
    fit = rt.fit_gp(data)
    nu = np.linspace(1.0, 4.0, 30)
    lnr = rt.lnr_point(fit)(nu)
    assert lnr.shape == nu.shape
    # the mean-only path matches the full path and handles large,
    # arbitrarily shaped inputs without building an (n, n) covariance
    mean_full, _ = rt.gp_predict(fit, nu)
    assert np.allclose(lnr, mean_full)
    big = np.linspace(1.0, 4.0, 200_000).reshape(100, 2000)
    assert rt.lnr_point(fit)(big).shape == (100, 2000)
    draws = rt._lnr_draws(fit, nu, 50, seed=1)
    assert draws.shape == (50, 30)
    assert np.allclose(draws.mean(axis=0), lnr, atol=0.1)


def test_pull_statistic():
    assert rt.pull(100.0, 100.0) == 0.0
    assert rt.pull(100.0, 80.0) == pytest.approx(2.0)
    assert np.isnan(rt.pull(0.0, 5.0))


# --- on-COSMA integration -------------------------------------------------

needs_fits_inputs = pytest.mark.skipif(
    not (ON_COSMA and os.path.isfile(os.path.join(
        OUT_ROOT, "sigma", "design_m01.h5"))),
    reason="sigma tables / measurements not built")


@needs_fits_inputs
def test_build_fit_data_design_m01():
    data = lk.build_fit_data("LCDM", 1, 0.25, out_root=OUT_ROOT)
    assert data.edges[0] >= np.log10(data.n_min * data.m_p) - 1e-9
    assert data.edges[-1] == pytest.approx(16.0)
    assert data.counts_by_box.shape[0] == 5
    # the reference must be the right order of magnitude
    total_ref = data.mu_ref.sum()
    assert 0.3 < data.counts.sum() / total_ref < 3.0
    sub = data.restrict(14.0)
    assert sub.edges[-1] <= 14.0 + 1e-9
    assert sub.counts.size < data.counts.size


@needs_fits_inputs
def test_full_battery_smoke_design_m01():
    data = lk.build_fit_data("LCDM", 1, 0.25, out_root=OUT_ROOT)
    fit_p = lk.fit_parametric(data)
    assert fit_p["converged"]
    # deviance/dof stays >> 1 by construction (0.1% Poisson errors at
    # the low-mass bins vs a few-% reference); just require sanity
    assert np.isfinite(fit_p["deviance"]) and fit_p["dof"] > 5
    fit_g = rt.fit_gp(data)
    prod = rt.predictive_products(fit_g, data.table, 0.25,
                                  data.delta_vir, n_draws=60)
    ngt = prod["n_gt"]["median"]
    assert np.all(np.diff(ngt) <= 0)            # cumulative decreases
    assert np.all(prod["n_gt"]["p84"] >= prod["n_gt"]["p16"])
    # the truncated fit produces a finite held-out prediction; HOW WELL
    # it extrapolates is the truncation test's science question, not a
    # code invariant (the quadratic can fail by large factors — that is
    # a recordable outcome, e.g. design_m01)
    sub = data.restrict(14.0)
    fit_t = lk.fit_parametric(sub)
    pred = lk.predicted_ngt(data, fit_t["scaling"].bound(
        fit_t["params"]), 14.5)
    assert np.isfinite(pred) and pred > 0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
