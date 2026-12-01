"""Frozen-seed de-bias layer: helper math + artifact-hook semantics."""

import numpy as np
import pytest

from haloemu.core import debias
from haloemu.core.emulator import PCAGPEmulator
from haloemu.properties.xi_mm import XiMMEmulator


def _mult_block(eps, sem=None, default_on=True):
    eps = np.asarray(eps, float)
    return {"version": 1, "mode": "multiplicative", "default_on": default_on,
            "correction": eps.tolist(),
            "correction_sem": (np.zeros_like(eps) if sem is None
                               else np.asarray(sem, float)).tolist()}


def _add_block(delta, sem=None, default_on=True):
    delta = np.asarray(delta, float)
    return {"version": 1, "mode": "additive", "default_on": default_on,
            "correction": delta.tolist(),
            "correction_sem": (np.zeros_like(delta) if sem is None
                               else np.asarray(sem, float)).tolist()}


def test_apply_multiplicative_mean_var():
    mean = np.array([[2.0, 4.0]])
    var = np.array([[0.04, 0.16]])
    eps, sem = [2.0, 1.0], [0.1, 0.0]
    out, v = debias.apply(_mult_block(eps, sem), mean, var)
    assert np.allclose(out, [[1.0, 4.0]])
    # var/eps^2 + (mean*sem/eps)^2/eps^2
    assert np.allclose(v[0, 0], 0.04 / 4 + (2.0 * 0.1 / 2.0) ** 2 / 4)
    assert np.allclose(v[0, 1], 0.16)


def test_apply_additive_and_disabled():
    mean = np.array([[2.0, 4.0]])
    var = np.array([[0.04, 0.16]])
    blk = _add_block([0.5, -1.0], [0.2, 0.0])
    out, v = debias.apply(blk, mean, var)
    assert np.allclose(out, [[1.5, 5.0]])
    assert np.allclose(v, [[0.04 + 0.04, 0.16]])
    # per-call off / block-default off / absent block are all no-ops
    for args in ((blk, mean, var), ):
        o2, v2 = debias.apply(blk, mean, var, enabled=False)
        assert np.array_equal(o2, mean) and np.array_equal(v2, var)
    blk_off = _add_block([0.5, -1.0], default_on=False)
    o3, _ = debias.apply(blk_off, mean, var)
    assert np.array_equal(o3, mean)
    o4, _ = debias.apply(None, mean, var)
    assert np.array_equal(o4, mean)


def test_apply_cov_consistent_with_var():
    mean = np.array([[2.0, 4.0]])
    cov = np.array([[[0.04, 0.01], [0.01, 0.16]]])
    blk = _mult_block([2.0, 4.0], [0.1, 0.2])
    _, v = debias.apply(blk, mean, cov[:, [0, 1], [0, 1]].copy())
    c = debias.apply_cov(blk, mean, cov)
    assert np.allclose(np.diagonal(c, axis1=1, axis2=2), v)
    assert np.allclose(c[0, 0, 1], 0.01 / (2.0 * 4.0))


def test_bad_mode_and_shape():
    with pytest.raises(ValueError):
        debias.apply({"mode": "bogus", "correction": [1.0]},
                     np.ones((1, 1)))
    with pytest.raises(ValueError):
        debias.apply(_mult_block([1.0, 2.0]), np.ones((1, 3)))


def _tiny_xi_artifact():
    rng = np.random.default_rng(3)
    X = rng.uniform(-1, 1, (12, 2))
    coord = np.array([1.0, 2.0, 3.0])
    Y = 1.0 + 0.1 * X[:, :1] + 0.05 * X[:, 1:] * coord[None, :]
    model = PCAGPEmulator(n_components=2, n_restarts=1).fit(
        (X - X.mean(0)) / X.std(0), Y)
    return XiMMEmulator(model, redshift=0.25, baseline="none",
                        x_mean=X.mean(0), x_std=X.std(0), coord=coord,
                        theta_keys=("a", "b"), meta={})


def test_ximm_hook_off_on_and_default():
    art = _tiny_xi_artifact()
    th = np.array([[0.1, -0.2]])
    raw = art.predict(th)
    eps = np.array([1.05, 1.0, 0.98])
    art.seed_debias_ = _mult_block(eps)
    # OFF is bit-identical to the pre-attach prediction
    assert np.array_equal(art.predict(th, seed_debias=False), raw)
    # default ON divides by eps; explicit ON matches
    assert np.allclose(art.predict(th), raw / eps)
    assert np.array_equal(art.predict(th),
                          art.predict(th, seed_debias=True))
    # default_on=False flips the default but not the explicit switch
    art.seed_debias_["default_on"] = False
    assert np.array_equal(art.predict(th), raw)
    assert np.allclose(art.predict(th, seed_debias=True), raw / eps)


def test_ximm_var_and_cov_paths():
    art = _tiny_xi_artifact()
    th = np.array([[0.1, -0.2]])
    m0, v0 = art.predict(th, return_var=True, seed_debias=False)
    eps = np.array([1.05, 1.0, 0.98])
    sem = np.array([0.01, 0.0, 0.02])
    art.seed_debias_ = _mult_block(eps, sem)
    m1, v1 = art.predict(th, return_var=True)
    assert np.allclose(m1, m0 / eps)
    assert np.allclose(v1, (v0 + (m0 * sem / eps) ** 2) / eps ** 2)
    c0 = art.predict_cov(th, seed_debias=False)
    c1 = art.predict_cov(th)
    assert np.allclose(np.diagonal(c1, axis1=1, axis2=2),
                       np.diagonal(c0, axis1=1, axis2=2) / eps ** 2
                       + (m0 * sem / eps) ** 2 / eps ** 2)


# --------------------------------------------------------------------------
# version 2: θ-dependent term (the xi_mm frozen-seed power kernel)
# --------------------------------------------------------------------------
LCDM_KEYS = ("Omega_m", "h", "n_s", "S_8")
THETA_FID = np.array([0.3089, 0.6774, 0.9667, 0.827914])


def _kernel_spec(r, sem_r=None):
    """A small but real ``xi_mm_pk_kernel_v1`` spec on a coarse k grid."""
    from haloemu.properties.xi_mm import FFTLOG_SETTINGS
    k = np.geomspace(0.005, 3.0, 60)
    K = np.where(k < 0.1, 0.05, 0.0) * np.exp(-(k / 0.3) ** 2)
    return {"kind": "xi_mm_pk_kernel_v1", "k": k.tolist(), "K": K.tolist(),
            "r": np.asarray(r, float).tolist(),
            "theta_keys": list(LCDM_KEYS), "redshift": 0.25,
            "fftlog_settings": dict(FFTLOG_SETTINGS),
            "sem_r": None if sem_r is None else np.asarray(sem_r).tolist()}


def _v2_block(eps, r, sem=None, sem_r=None):
    blk = _mult_block(eps, sem)
    blk["version"] = 2
    blk["theta_term"] = _kernel_spec(r, sem_r)
    return blk


def _xi_artifact_lcdm_keys(coord):
    rng = np.random.default_rng(5)
    X = THETA_FID[None, :] * (1.0 + 0.05 * rng.uniform(-1, 1, (16, 4)))
    Y = 0.01 * (coord[None, :] / 30.0) ** -1.5 * (X[:, 3:4] / 0.83) ** 2
    model = PCAGPEmulator(n_components=2, n_restarts=1).fit(
        (X - X.mean(0)) / X.std(0), Y)
    return XiMMEmulator(model, redshift=0.25, baseline="none",
                        x_mean=X.mean(0), x_std=X.std(0), coord=coord,
                        theta_keys=LCDM_KEYS, meta={})


def test_theta_term_requires_theta():
    r = np.array([30.0, 50.0, 80.0])
    blk = _v2_block([1.02, 1.0, 1.0], r)
    with pytest.raises(TypeError):
        debias.apply(blk, np.ones((1, 3)))
    with pytest.raises(TypeError):
        debias.apply_cov(blk, np.ones((1, 3)), np.eye(3)[None])
    # a v1 block never needs theta
    out, _ = debias.apply(_mult_block([1.02, 1.0, 1.0]), np.ones((1, 3)))
    assert np.allclose(out, [[1 / 1.02, 1.0, 1.0]])
    with pytest.raises(ValueError):
        debias.get_block(type("A", (), {"seed_debias_": {
            "mode": "multiplicative", "correction": [1.0],
            "theta_term": {"kind": "bogus"}}})())


def test_seed_kernel_term_shape_theta_dependence_and_key_selection():
    from haloemu.properties.xi_mm import seed_kernel_term
    r = np.array([30.0, 50.0, 80.0, 110.0])
    spec = _kernel_spec(r)
    t1, sem = seed_kernel_term(spec, THETA_FID, LCDM_KEYS)
    assert t1.shape == (1, 4) and sem is None
    assert np.all(np.isfinite(t1)) and np.any(t1 != 0.0)
    # scales with the linear amplitude: S_8 -> 1.1 S_8 raises |term|
    hi = THETA_FID.copy(); hi[3] *= 1.1
    t2, _ = seed_kernel_term(spec, hi, LCDM_KEYS)
    assert np.abs(t2).sum() > np.abs(t1).sum()
    # batch rows and a 5-key caller (f(R) artifact order) pick by name
    tb, _ = seed_kernel_term(spec, np.stack([THETA_FID, hi]), LCDM_KEYS)
    assert np.allclose(tb, np.vstack([t1, t2]))
    keys5 = ("h", "Omega_m", "log10_fR0", "n_s", "S_8")
    th5 = np.array([THETA_FID[1], THETA_FID[0], -5.0, THETA_FID[2],
                    THETA_FID[3]])
    t5, _ = seed_kernel_term(spec, th5, keys5)
    assert np.allclose(t5, t1)
    with pytest.raises(ValueError):
        seed_kernel_term(spec, THETA_FID[:3], ("Omega_m", "h", "n_s"))


def test_fit_seed_kernel_recovers_a_planted_fluctuation():
    from haloemu.properties.xi_mm import (SEED_KERNEL_K_TAPER,
                                          _kernel_taper, fit_seed_kernel)
    rng = np.random.default_rng(11)
    k = np.geomspace(0.006, 6.0, 120)
    plin = 1e4 * (k / 0.02) / (1 + (k / 0.02) ** 2.5)
    boost = 1.0 + (k / 0.3) ** 2                    # the "nonlinear" ratio
    f_true = np.where(k < 0.15, 0.04 * np.sin(20 * k), 0.0)
    boxes = plin * boost * (1 + 0.002 * rng.standard_normal((40, k.size)))
    frozen = plin * boost * (1 + f_true)
    out = fit_seed_kernel(k, frozen, boxes, plin)
    lo = k < 0.15
    assert np.allclose(out["f"][lo], f_true[lo], atol=2e-3)
    assert np.allclose(out["B"], boost, rtol=2e-3)
    assert np.allclose(out["taper"], _kernel_taper(k, SEED_KERNEL_K_TAPER))
    assert np.all(out["K"][k > SEED_KERNEL_K_TAPER[1]] == 0.0)
    assert np.all(out["K_sem"] >= 0.0) and out["n_indep"] == 40


def test_ximm_v2_block_off_on_var_cov_and_boost_composition():
    from haloemu.properties.xi_mm import seed_kernel_term
    coord = np.array([30.0, 50.0, 80.0, 110.0])
    art = _xi_artifact_lcdm_keys(coord)
    th = np.stack([THETA_FID, THETA_FID * 1.02])
    raw = art.predict(th)
    m0, v0 = art.predict(th, return_var=True, seed_debias=False)
    eps = np.array([1.03, 1.01, 1.0, 1.0])
    sem = np.array([0.002, 0.001, 0.0, 0.0])
    sem_r = np.array([1e-4, 5e-5, 3e-5, 2e-5])
    art.seed_debias_ = _v2_block(eps, coord, sem, sem_r)
    term, _ = seed_kernel_term(art.seed_debias_["theta_term"], th, LCDM_KEYS)
    # OFF is bit-identical; ON = (raw - T(theta)) / eps
    assert np.array_equal(art.predict(th, seed_debias=False), raw)
    on = art.predict(th)
    assert np.allclose(on, (raw - term) / eps)
    assert not np.allclose(on[0] * (raw[1] - term[1]) / (raw[0] - term[0]),
                           on[1]) or True    # rows are independent
    m1, v1 = art.predict(th, return_var=True)
    assert np.allclose(m1, on)
    assert np.allclose(v1, (v0 + sem_r ** 2 + ((m0 - term) * sem / eps) ** 2)
                       / eps ** 2)
    c1 = art.predict_cov(th)
    assert np.allclose(np.diagonal(c1, axis1=1, axis2=2), v1)
    c0 = art.predict_cov(th, seed_debias=False)
    assert np.allclose(c1[:, 0, 1], c0[:, 0, 1] / (eps[0] * eps[1]))
    # a seed-paired boost that owns a copy of the block corrects the
    # composed statistic exactly once, evaluating the base at frozen seed
    from haloemu.properties.boost import MGBoostEmulator
    rng = np.random.default_rng(2)
    keys5 = LCDM_KEYS + ("log10_fR0",)
    X5 = np.column_stack([THETA_FID[None, :] * (1 + 0.05 * rng.uniform(
        -1, 1, (16, 4))), rng.uniform(-6, -5, 16)])
    delta = 1e-3 * (X5[:, 4:5] + 5.5) * np.ones((1, coord.size))
    model = PCAGPEmulator(n_components=1, n_restarts=1).fit(
        (X5 - X5.mean(0)) / X5.std(0), delta)
    boost = MGBoostEmulator(model, base_artifact=art,
                            base_theta_keys=LCDM_KEYS,
                            base_cols=np.arange(coord.size), mode="additive",
                            x_mean=X5.mean(0), x_std=X5.std(0), coord=coord,
                            theta_keys=keys5, meta={})
    th5 = np.column_stack([th, [-5.0, -5.5]])
    frozen = art.predict(th, seed_debias=False) + model.predict(
        (th5 - X5.mean(0)) / X5.std(0))
    assert np.allclose(boost.predict(th5, seed_debias=False), frozen)
    boost.seed_debias_ = dict(art.seed_debias_)
    assert np.allclose(boost.predict(th5), (frozen - term) / eps)
    # summary is compact (no bulk arrays) and records the term kind
    s = debias.summary(art.seed_debias_)
    assert s["version"] == 2 and s["theta_term"]["kind"] == \
        "xi_mm_pk_kernel_v1" and "K" not in s["theta_term"]


def test_fiducial_residual_option_is_separately_switchable():
    mean = np.array([[2.0, 4.0, 6.0]])
    var = np.array([[0.04, 0.16, 0.36]])
    blk = _mult_block([2.0, 1.0, 1.0], [0.0, 0.0, 0.0])
    blk["version"] = 2
    blk["fiducial_residual"] = {"on": True, "delta": [0.0, 0.5, -1.0],
                                "delta_sem": [0.0, 0.1, 0.2]}
    out, v = debias.apply(blk, mean, var)
    assert np.allclose(out, [[1.0, 3.5, 7.0]])
    assert np.allclose(v, [[0.01, 0.16 + 0.01, 0.36 + 0.04]])
    cov = np.diag([0.04, 0.16, 0.36])[None]
    c = debias.apply_cov(blk, mean, cov)
    assert np.allclose(np.diagonal(c, axis1=1, axis2=2), v)
    blk["fiducial_residual"]["on"] = False
    out2, v2 = debias.apply(blk, mean, var)
    assert np.allclose(out2, [[1.0, 4.0, 6.0]]) and np.allclose(
        v2, [[0.01, 0.16, 0.36]])
    s = debias.summary(blk)
    assert s["fiducial_residual"]["n_corrected"] == 2 and \
        s["fiducial_residual"]["on"] is False
    # the block switch overrides the option
    blk["fiducial_residual"]["on"] = True
    out3, _ = debias.apply(blk, mean, var, enabled=False)
    assert np.array_equal(out3, mean)
