"""Seed-paired difference emulator: projection, pairing, fit, composition."""

from copy import deepcopy

import numpy as np
import pytest

from haloemu.core.bundle import TrainingBundle
from haloemu.core.theta import standardize
from haloemu.properties.env_bias import difference as module
from haloemu.properties.env_bias.data import (
    DATA_CONTRACT, FRN1_THETA_KEYS, MEASUREMENTS, N_MASS, N_QUARTILES, N_REQUIRED_TARGETS,
    N_TARGETS, THETA_KEYS,
)
from haloemu.properties.env_bias.model import build_emulator

PATTERN = np.tile([-1.5, -0.5, 0.2, 1.8], N_MASS)
N_BOX = 5


def _bundle(gravity, n=12, seed=11, shared_phase=True):
    """Synthetic designs; the fRn1 one adds a log|f_R0|-dependent shift to the LCDM truth."""
    rng = np.random.default_rng(seed)
    keys = THETA_KEYS if gravity == "LCDM" else FRN1_THETA_KEYS
    base = np.random.default_rng(1).uniform(-1, 1, (n, 4))          # same theta4 in both gravities
    X = base if gravity == "LCDM" else np.column_stack([base, np.random.default_rng(2).uniform(-7, -4, n)])
    truth = 1 + (1 + .3 * X[:, :1]) * PATTERN
    if gravity == "fRn1":
        truth = truth + 0.05 * (X[:, 4:5] + 5.5) * np.tile([-1, -.3, .3, 1], N_MASS)
    common = np.random.default_rng(99).normal(0, 0.015, (1, N_BOX, N_TARGETS))   # pattern shared by every design
    own = rng.normal(0, 0.008, (n, N_BOX, N_TARGETS))
    factors = (common if shared_phase else 0) + own
    factors -= factors.mean(axis=1, keepdims=True)
    Y = truth + factors.sum(axis=1) / np.sqrt(N_BOX)
    Yerr = np.sqrt((factors ** 2).sum(axis=1))
    Ycov = np.einsum("nbi,nbj->nij", factors, factors)
    Xn, mu, std = standardize(X, keys)
    meta = {"support_notes": [], "data_contract": deepcopy(DATA_CONTRACT), "mass_bin_count": N_MASS,
            "gravity": gravity, "source": {"parquet_sha256": f"{gravity}-synthetic"},
            "measurement_covariance": {"iboxes": list(range(1, N_BOX + 1))}, "anchors": {}}
    return TrainingBundle(X=X, Xn=Xn, x_mean=mu, x_std=std, Y=Y, Yerr=Yerr,
                          coord=np.arange(N_TARGETS, dtype=float), theta_keys=keys,
                          imodels=np.arange(1, n + 1), meta=meta, Ycov=Ycov, noise_factors=factors)


def test_projection_removes_the_quartile_mean_and_is_idempotent():
    rng = np.random.default_rng(0)
    mean = rng.normal(size=(3, N_TARGETS))
    a = rng.normal(size=(3, N_TARGETS, 6))
    cov = np.einsum("nik,njk->nij", a, a)
    pm, pc = module.project_additive(mean, cov)
    assert np.allclose(pm.reshape(3, N_MASS, N_QUARTILES).mean(axis=2), 0, atol=1e-13)
    assert np.allclose(module.project_additive(pm, pc)[0], pm)
    assert np.allclose(pc, pc.swapaxes(1, 2))
    assert np.linalg.eigvalsh(pc).min() > -1e-10
    # a vector already on the constraint is unchanged
    assert np.allclose(module.project_additive(pm, pc)[1], pc)


def test_difference_bundle_pairs_box_by_box():
    lcdm, frn1 = _bundle("LCDM"), _bundle("fRn1", seed=12)
    paired = module.difference_bundle(lcdm, frn1)
    assert np.allclose(paired.Y, frn1.Y - lcdm.Y)
    g = frn1.noise_factors - lcdm.noise_factors
    assert np.allclose(paired.Yerr, np.sqrt((g ** 2).sum(axis=1)))
    assert np.allclose(np.diagonal(paired.Ycov, axis1=1, axis2=2), paired.Yerr ** 2)
    assert paired.theta_keys == FRN1_THETA_KEYS and paired.X.shape[1] == 5
    # the shared pattern cancels: paired errors below the unpaired ones
    unpaired = np.sqrt((frn1.noise_factors ** 2).sum(1) + (lcdm.noise_factors ** 2).sum(1))
    assert np.median(paired.Yerr / unpaired) < 0.8
    assert "difference" in paired.meta and paired.meta["difference"]["paired_error_median"] < paired.meta["difference"]["unpaired_error_median"]


def test_difference_bundle_refuses_misaligned_inputs():
    lcdm, frn1 = _bundle("LCDM"), _bundle("fRn1")
    shifted = TrainingBundle(**{**frn1.__dict__, "imodels": frn1.imodels + 1})
    with pytest.raises(ValueError, match="same designs"):
        module.difference_bundle(lcdm, shifted)
    moved = TrainingBundle(**{**frn1.__dict__, "X": frn1.X + 1e-6})
    with pytest.raises(ValueError, match="exactly"):
        module.difference_bundle(lcdm, moved)


def test_fit_predict_and_composition():
    lcdm, frn1 = _bundle("LCDM"), _bundle("fRn1", seed=13)
    paired = module.difference_bundle(lcdm, frn1)
    difference = module.build_difference_emulator(paired, n_restarts=2)
    assert isinstance(difference.model, module.EnvironmentDifferenceModel)
    mean, var = difference.predict(frn1.X[:3], return_var=True)
    assert mean.shape == (3, N_TARGETS) and np.all(var >= 0)
    assert np.allclose(mean.reshape(3, N_MASS, N_QUARTILES).mean(axis=2), 0, atol=1e-12)
    cov = difference.predict_cov(frn1.X[:2])
    assert np.allclose(cov, cov.swapaxes(1, 2))
    lcdm_art = build_emulator(lcdm, n_restarts=2)
    composed = module.EnvironmentCompositionArtifact(lcdm_art, difference)
    m, v = composed.predict(frn1.X[:3], return_var=True)
    ml, vl = lcdm_art.predict(frn1.X[:3, :4], return_var=True)
    assert np.allclose(m, ml + mean) and np.allclose(v, vl + var)
    assert np.allclose(m.reshape(3, N_MASS, N_QUARTILES).mean(axis=2), 1, atol=1e-10)
    assert composed.meta["composition"]["formula"].startswith("rho_q^fR")
    with pytest.raises(ValueError, match="design box"):
        composed.predict(np.array([[0, 0, 0, 0, -2.0]]))
    with pytest.raises(ValueError, match="shared-seed"):
        module.build_difference_emulator(paired, n_restarts=2, shared_noise=True)


def test_compose_loo_adds_folds_and_checks_order():
    a = {"prediction": np.ones((4, N_TARGETS)), "variance": np.full((4, N_TARGETS), .1)}
    b = {"prediction": np.full((4, N_TARGETS), .5), "variance": np.full((4, N_TARGETS), .2)}
    out = module.compose_loo(a, b, imodels=[1, 2, 3, 4], lcdm_imodels=[1, 2, 3, 4])
    assert np.allclose(out["prediction"], 1.5) and np.allclose(out["variance"], .3)
    with pytest.raises(ValueError, match="same designs"):
        module.compose_loo(a, b, imodels=[1, 2, 3, 4], lcdm_imodels=[4, 3, 2, 1])


real_exports = pytest.mark.skipif(
    not all(path.exists() for path in MEASUREMENTS.values()),
    reason="strict 2026-10-03 halocat exports are not available on this filesystem")


@real_exports
def test_real_paired_difference_is_quieter_than_the_unpaired_one():
    from haloemu.properties.env_bias.data import DESIGN_IMODELS, load_training_data

    lcdm = load_training_data("LCDM", imodels=list(DESIGN_IMODELS))
    frn1 = load_training_data("fRn1", imodels=list(DESIGN_IMODELS))
    paired = module.difference_bundle(lcdm, frn1)
    required = slice(0, N_REQUIRED_TARGETS)
    assert np.isfinite(paired.Y[:, required]).all() and np.isfinite(paired.Yerr[:, required]).all()
    unpaired = np.sqrt((frn1.noise_factors ** 2).sum(1) + (lcdm.noise_factors ** 2).sum(1))
    assert np.nanmedian(paired.Yerr[:, required] / unpaired[:, required]) < 0.7
    closure = paired.Y.reshape(len(paired.Y), N_MASS, N_QUARTILES).mean(axis=2)
    assert np.nanmax(abs(closure)) < 0.01


# --- Shared-phase term of the error budget (2026-10-06) -----------------------

def test_shared_phase_covariance_matches_the_common_mode_fraction():
    from haloemu.properties.env_bias.acceptance import common_mode_fraction
    from haloemu.properties.env_bias.shared_phase import shared_phase_covariance, shared_phase_sigma

    lcdm = _bundle("LCDM", n=40)
    covariance = shared_phase_covariance(lcdm.noise_factors)
    assert covariance.shape == (N_TARGETS, N_TARGETS) and np.allclose(covariance, covariance.T)
    assert np.linalg.eigvalsh(covariance).min() > -1e-12
    assert np.linalg.matrix_rank(covariance, tol=1e-10) <= N_BOX
    expected = common_mode_fraction(lcdm.noise_factors) * np.mean(lcdm.Yerr ** 2, axis=0)
    assert np.allclose(np.diag(covariance), expected)
    assert np.allclose(shared_phase_sigma(lcdm.noise_factors) ** 2, expected)
    # independent phases: the term is a small fraction of the measurement variance
    free = _bundle("LCDM", n=40, shared_phase=False)
    assert np.all(np.diag(shared_phase_covariance(free.noise_factors)) < 0.15 * np.mean(free.Yerr ** 2, axis=0))
    with pytest.raises(ValueError):
        shared_phase_covariance(lcdm.Yerr)


def test_emulators_add_the_shared_phase_term_once():
    from haloemu.properties.env_bias.shared_phase import attach_shared_phase

    lcdm, frn1 = _bundle("LCDM"), _bundle("fRn1", seed=13)
    lcdm_art = build_emulator(lcdm, n_restarts=2)
    X4 = lcdm.X[:3]
    mean0, var0 = lcdm_art.predict(X4, return_var=True)
    cov0 = lcdm_art.predict_cov(X4)
    attach_shared_phase(lcdm_art, lcdm)
    term = np.diag(lcdm_art.shared_phase_covariance)
    assert np.all(term > 0) and lcdm_art.meta["shared_phase"]["n_designs"] == len(lcdm.X)
    mean1, var1 = lcdm_art.predict(X4, return_var=True)
    assert np.allclose(mean1, mean0) and np.allclose(var1, var0 + term)
    assert np.allclose(lcdm_art.predict(X4, return_var=True, shared_phase=False)[1], var0)
    assert np.allclose(lcdm_art.predict_cov(X4), cov0 + lcdm_art.shared_phase_covariance)
    assert np.allclose(lcdm_art.predict_cov(X4, shared_phase=False), cov0)
    assert np.allclose(lcdm_art.predict(X4), mean0)                       # means never change

    paired = module.difference_bundle(lcdm, frn1)
    difference = module.build_difference_emulator(paired, n_restarts=2)
    composed = module.EnvironmentCompositionArtifact(lcdm_art, difference)
    X5 = frn1.X[:3]
    # the embedded LCDM emulator carries a term, the composition none yet: nothing is added
    _, latent = composed.predict(X5, return_var=True)
    assert np.allclose(latent, var0 + difference.predict(X5, return_var=True)[1])
    attach_shared_phase(composed, frn1)
    own = np.diag(composed.shared_phase_covariance)
    assert np.allclose(composed.predict(X5, return_var=True)[1], latent + own)
    assert np.allclose(composed.predict(X5, return_var=True, shared_phase=False)[1], latent)
    assert np.allclose(composed.predict_cov(X5) - composed.predict_cov(X5, shared_phase=False),
                       composed.shared_phase_covariance[None])
    with pytest.raises(ValueError, match="design rows"):
        anchor_like = TrainingBundle(**{**frn1.__dict__, "imodels": frn1.imodels - 1})
        attach_shared_phase(composed, anchor_like)


def test_difference_inflation_recovers_a_known_excess_and_is_added_once():
    from haloemu.properties.env_bias.difference import (
        attach_difference_inflation, difference_inflation_from_loo,
    )
    from haloemu.properties.env_bias.shared_phase import attach_shared_phase

    rng = np.random.default_rng(31)
    n, required = 400, 7 * N_QUARTILES
    sem = rng.uniform(0.01, 0.02, (n, N_TARGETS))
    truth_sigma = np.tile([0.017, 0.011, 0.011, 0.019], N_MASS)
    residual = rng.normal(0, np.sqrt(truth_sigma ** 2 + sem ** 2))
    inflation, per_q = difference_inflation_from_loo(residual, np.zeros_like(residual), sem, required_targets=required)
    assert inflation.shape == (N_TARGETS,) and np.all(inflation >= 0)
    assert all(abs(per_q[f"E{q + 1}"] - truth_sigma[q]) < 0.003 for q in range(N_QUARTILES))
    assert np.allclose(inflation.reshape(N_MASS, N_QUARTILES), inflation.reshape(N_MASS, N_QUARTILES)[0])  # every bin of a quartile

    lcdm, frn1 = _bundle("LCDM"), _bundle("fRn1", seed=13)
    lcdm_art = build_emulator(lcdm, n_restarts=2)
    difference = module.build_difference_emulator(module.difference_bundle(lcdm, frn1), n_restarts=2)
    composed = module.EnvironmentCompositionArtifact(lcdm_art, difference)
    X5 = frn1.X[:2]
    _, before = composed.predict(X5, return_var=True)
    cov_before = composed.predict_cov(X5)
    attach_difference_inflation(composed, inflation, per_q, source="synthetic")
    _, after = composed.predict(X5, return_var=True)
    assert np.allclose(after, before + inflation[None])
    assert np.allclose(composed.predict_cov(X5), cov_before + np.diag(inflation)[None])
    attach_shared_phase(composed, frn1)
    _, both = composed.predict(X5, return_var=True)
    assert np.allclose(both, before + inflation[None] + np.diag(composed.shared_phase_covariance)[None])
    assert np.allclose(composed.predict(X5, return_var=True, shared_phase=False)[1], before + inflation[None])
    assert composed.meta["difference_inflation"]["sigma_per_quartile"] == per_q
    with pytest.raises(ValueError, match="one non-negative variance"):
        attach_difference_inflation(composed, -inflation, per_q, source="x")
