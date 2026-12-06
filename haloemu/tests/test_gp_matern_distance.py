"""The Matern kernels of GPRegressor are on the Euclidean distance; old saved objects keep the L1 form."""
import pickle

import numpy as np

from haloemu.core.gp import KERNEL_BUILD, GPRegressor, _base_kernel


def _design(n=40, d=4, seed=3):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    y = np.sin(X[:, 0]) + 0.3 * X[:, 1] ** 2 + 0.01 * rng.normal(size=n)
    return X, y


def _matern52(a, b):
    r = np.sqrt(5.0) * np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))
    return (1.0 + r + r * r / 3.0) * np.exp(-r)


def test_matern_kernels_use_the_euclidean_distance_and_are_valid():
    X, _ = _design()
    scaled = X / np.array([6.0, 30.0, 30.0, 30.0])           # long length scales: where the L1 form fails
    k52 = np.asarray(_base_kernel(0)(scaled, scaled))
    assert np.allclose(k52, _matern52(scaled, scaled), rtol=0, atol=1e-12)
    for kid in (0, 1, 2):
        assert np.linalg.eigvalsh(np.asarray(_base_kernel(kid)(scaled, scaled))).min() > -1e-10
    assert np.linalg.eigvalsh(np.asarray(_base_kernel(3)(scaled, scaled))).min() < -1e-3   # the old form is not valid


def test_fit_and_prediction_agree_with_the_closed_form():
    X, y = _design()
    yerr = np.full(len(y), 0.01)
    gp = GPRegressor(kernel="matern52", n_restarts=2).fit(X, y, yerr)
    p = {k: np.asarray(v, dtype=np.float64) for k, v in gp.params_.items()}
    ell, amp2 = np.exp(p["log_ell"]), np.exp(2 * p["log_amp"])
    cov = amp2 * _matern52(X / ell, X / ell) + np.diag(yerr ** 2 + gp.jitter_floor ** 2 + np.exp(2 * p["log_jitter"]))
    query = X[:5] + 0.1
    expected = p["mean0"] + amp2 * _matern52(query / ell, X / ell) @ np.linalg.solve(cov, y - p["mean0"])
    assert np.allclose(gp.predict(query, return_var=False), expected, rtol=1e-8, atol=1e-10)
    assert gp._kernel_build == KERNEL_BUILD


def test_objects_saved_before_the_change_keep_the_l1_form():
    X, y = _design()
    old = GPRegressor(kernel="matern52_l1", n_restarts=2).fit(X, y, np.full(len(y), 0.01))
    expected = old.predict(X[:5] + 0.1, return_var=False)
    state = old.__getstate__()
    state.pop("_kernel_build")                                # an object saved before 2026-12-06 looked like this
    state["kernel"], state["_kid"] = "matern52", 0
    loaded = GPRegressor.__new__(GPRegressor)
    loaded.__setstate__(state)
    assert loaded.kernel == "matern52_l1" and loaded._kid == 3
    assert np.array_equal(loaded.predict(X[:5] + 0.1, return_var=False), expected)
    again = pickle.loads(pickle.dumps(loaded))                # and it stays so when saved again
    assert again.kernel == "matern52_l1"
    assert np.array_equal(again.predict(X[:5] + 0.1, return_var=False), expected)


def test_new_objects_and_squared_exponential_are_untouched_by_loading():
    X, y = _design()
    for kernel in ("matern52", "expsquared"):
        gp = GPRegressor(kernel=kernel, n_restarts=1).fit(X, y, np.full(len(y), 0.01))
        loaded = pickle.loads(pickle.dumps(gp))
        assert loaded.kernel == kernel
        assert np.array_equal(loaded.predict(X[:5], return_var=False), gp.predict(X[:5], return_var=False))
    old_state = GPRegressor(kernel="expsquared", n_restarts=1).fit(X, y).__getstate__()
    old_state.pop("_kernel_build")
    loaded = GPRegressor.__new__(GPRegressor)
    loaded.__setstate__(old_state)
    assert loaded.kernel == "expsquared" and loaded._kid == 2
