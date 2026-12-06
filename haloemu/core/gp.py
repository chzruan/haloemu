"""Single-output Gaussian-process regressor built on tinygp.

A thin wrapper around :class:`tinygp.GaussianProcess` exposing a scikit-style
``fit`` / ``predict`` for one scalar target as a function of standardized
cosmology parameters θ.

Model
-----
- **Kernel** (``kernel=``): ARD ``amp**2 * K`` with per-dimension length scales
  ``ell``; ``K`` ∈ {Matérn-5/2, Matérn-3/2, squared-exponential}, all on the
  ordinary (Euclidean) distance of the scaled inputs.

  Until 2026-12-06 the two Matérn kernels were built with tinygp's default
  distance, the sum of absolute differences (L1). A Matérn function of that
  distance is not a valid covariance in more than one dimension: fits stayed
  valid only through short length scales and a large fitted jitter, and were
  several times less accurate (``analysis/gp_kernel_distance_check_20261206_v1``).
  No released emulator used them. The old form remains available as
  ``"matern52_l1"`` / ``"matern32_l1"`` only so that objects saved before that
  date keep giving the numbers they gave: a saved ``GPRegressor`` without the
  marker ``_kernel_build`` and with a Matérn kernel is loaded as its ``_l1``
  form (:meth:`GPRegressor.__setstate__`). Do not use the ``_l1`` forms for
  new fits.
- **Mean** (``mean=``): a constant, or an affine (``linear``) function of θ.
- **Noise**: per-point diagonal ``yerr**2 + jitter**2``, or an opt-in dense
  covariance of the observations. The dense covariance replaces the SEM
  diagonal; only numerical and fitted jitter are added to it.

Hyperparameters are fit by maximizing the marginal likelihood with
``scipy.optimize.minimize`` (L-BFGS-B) on ``jax.value_and_grad`` of the
negative log probability, with a few deterministic restarts.
"""

from __future__ import annotations

import os
import warnings

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # noqa: E402 — before jax import

from functools import partial  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from tinygp import GaussianProcess, kernels, noise  # noqa: E402
from tinygp.kernels.distance import L1Distance, L2Distance  # noqa: E402

jax.config.update("jax_enable_x64", True)

KERNELS = {"matern52": 0, "matern32": 1, "expsquared": 2,
           "matern52_l1": 3, "matern32_l1": 4}
#: the Matérn kernels as they were built before 2026-12-06 (see the module docstring)
LEGACY_L1 = {"matern52": "matern52_l1", "matern32": "matern32_l1"}
#: stored in every new GPRegressor; objects saved before the Matérn kernels
#: moved to the Euclidean distance do not carry it
KERNEL_BUILD = 2
MEANS = {"constant": 0, "linear": 1}

#: Opt-in XLA compilation of the predict path.
#:
#: Caching the built GP (always on, see :meth:`GPRegressor._predictor`) is
#: bitwise identical to the historical rebuild-per-call path and ~4x faster.
#: Compiling the conditioning on top is ~150x faster again, but XLA
#: reassociates the reductions: a single GP moves by ~1e-15 relative, and
#: a composed xi_hh prediction — where the D-surface interpolation and the
#: mixed difference amplify it — by ~7e-11 (both measured). That is seven
#: orders of magnitude below the suite's quoted accuracy, yet enough to
#: break bit-exact reproduction of published numbers, so it is off by
#: default. Set ``HALOEMU_GP_JIT=1`` or ``GPRegressor.use_jit = True``
#: when throughput matters more: xi_hh goes 0.66 s -> 0.06 s.
USE_JIT = os.environ.get("HALOEMU_GP_JIT", "0").lower() not in ("0", "",
                                                               "false", "no")


def _base_kernel(kid):
    if kid == 0:
        return kernels.Matern52(distance=L2Distance())
    if kid == 1:
        return kernels.Matern32(distance=L2Distance())
    if kid == 3:
        return kernels.Matern52(distance=L1Distance())
    if kid == 4:
        return kernels.Matern32(distance=L1Distance())
    return kernels.ExpSquared()


def _unpack(flat, d, mean_id):
    """Split a flat hyperparameter vector into the GP parameter dict.

    Layout: ``[log_amp, log_ell(d), log_jitter, mean0, (w(d) if linear)]``.
    """
    p = {
        "log_amp": flat[0],
        "log_ell": flat[1:1 + d],
        "log_jitter": flat[1 + d],
        "mean0": flat[2 + d],
    }
    if mean_id == 1:
        p["w"] = flat[3 + d:3 + 2 * d]
    return p


def _flat_size(d, mean_id):
    return (3 + d) if mean_id == 0 else (3 + 2 * d)


def _pack(params, d, mean_id):
    """Inverse of :func:`_unpack`, accepting arrays from a fitted GP."""
    parts = [[float(np.asarray(params["log_amp"]))],
             np.asarray(params["log_ell"], dtype=np.float64).reshape(d),
             [float(np.asarray(params["log_jitter"]))],
             [float(np.asarray(params["mean0"]))]]
    if mean_id == 1:
        parts.append(np.asarray(params["w"], dtype=np.float64).reshape(d))
    return np.concatenate(parts).astype(np.float64)


def _fractional_sequence(index, dimension):
    """Small deterministic low-discrepancy sequence in ``[0, 1)``."""
    alpha = np.sqrt(np.asarray(
        [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53],
        dtype=np.float64))
    if dimension > alpha.size:
        alpha = np.sqrt(np.arange(2, dimension + 18, dtype=np.float64))
    return np.mod(0.5 + (index + 1) * alpha[:dimension], 1.0)


def _build_gp(params, X, yerr, kid, mean_id, jitter_floor, *, observation_cov=None):
    amp = jnp.exp(params["log_amp"])
    ell = jnp.exp(params["log_ell"])
    jitter = jnp.exp(params["log_jitter"])
    kernel = amp ** 2 * _base_kernel(kid)
    Xs = X / ell
    # noise = per-point SEM (+) a hard jitter FLOOR (+) the fitted jitter, all
    # in quadrature. The floor bounds the noise from below so a GP cannot drive
    # its fitted jitter to ~0 and interpolate noisy coefficients (the
    # under-regularized high-PCA-mode failure on the fRn1 xi_hh D-surface). At
    # the default floor (1e-6) the term is ~1e-12 -> a no-op that leaves the
    # optimizer trajectory and every existing artifact unchanged.
    diag = yerr ** 2 + jitter_floor ** 2 + jitter ** 2
    if mean_id == 0:
        mean = params["mean0"]
    else:
        w = params["w"]
        mean = lambda x: params["mean0"] + jnp.dot(x, w)  # noqa: E731
    if observation_cov is None:
        return GaussianProcess(kernel, Xs, diag=diag, mean=mean)
    # observation_cov already contains the complete measurement variance.
    # Adding yerr**2 here would count its diagonal a second time.
    dense = observation_cov + jnp.eye(X.shape[0]) * (jitter_floor ** 2 + jitter ** 2)
    return GaussianProcess(kernel, Xs, noise=noise.Dense(dense), mean=mean)


@partial(jax.jit, static_argnums=(4, 5, 6))
def _loss_and_grad(flat, X, y, yerr, d, kid, mean_id, jitter_floor,
                   observation_cov=None):
    """Negative log marginal likelihood and gradient w.r.t. ``flat``.

    JIT-compiled once per ``(shapes, d, kernel, mean)`` — reused across bins
    and LOO folds so refitting does not retrace. ``jitter_floor`` is a traced
    (non-static) arg so distinct floors do not force recompilation.
    """
    def loss(f):
        gp = _build_gp(_unpack(f, d, mean_id), X, yerr, kid, mean_id,
                       jitter_floor, observation_cov=observation_cov)
        return -gp.log_probability(y)
    return jax.value_and_grad(loss)(flat)


def _validate_observation_covariance(covariance, n, yerr):
    """Validate supplied mean covariance without inverting a singular matrix."""
    covariance = np.asarray(covariance, dtype=np.float64)
    if covariance.shape != (n, n) or not np.isfinite(covariance).all():
        raise ValueError(f"observation_cov must be a finite {(n, n)} matrix")
    scale = max(float(np.max(abs(covariance))), np.finfo(np.float64).tiny)
    tolerance = 1e-10 * scale
    if not np.allclose(covariance, covariance.T, rtol=0, atol=tolerance):
        raise ValueError("observation_cov must be symmetric")
    covariance = (covariance + covariance.T) / 2
    if np.linalg.eigvalsh(covariance)[0] < -tolerance:
        raise ValueError("observation_cov must be positive semidefinite")
    diagonal = np.maximum(np.diag(covariance), 0.)
    if yerr is None:
        yerr = np.sqrt(diagonal)
    else:
        yerr = np.asarray(yerr, dtype=np.float64)
        if yerr.shape != (n,) or not np.isfinite(yerr).all() or np.any(yerr < 0):
            raise ValueError("yerr must be finite, nonnegative and match observation_cov")
        if not np.allclose(yerr ** 2, diagonal, rtol=1e-8, atol=1e-12 * scale):
            raise ValueError("yerr**2 does not match observation_cov diagonal")
    return covariance.copy(), yerr


class GPRegressor:
    """Fit one tinygp GP: standardized θ ``(N, d)`` → scalar target ``(N,)``.

    Parameters
    ----------
    kernel : {"matern52", "matern32", "expsquared"}
        On the Euclidean distance. ("matern52_l1", "matern32_l1": the invalid
        form used before 2026-12-06, kept for old saved objects only.)
    mean : {"constant", "linear"}
    n_restarts : int
        Deterministic optimizer restarts (best marginal likelihood wins).
    jitter_floor : float
        Lower bound on the fitted jitter, for numerical stability.
    """

    def __init__(self, *, kernel: str = "matern52", mean: str = "constant",
                 n_restarts: int = 4, jitter_floor: float = 1e-6):
        if kernel not in KERNELS:
            raise ValueError(f"unknown kernel {kernel!r}")
        if mean not in MEANS:
            raise ValueError(f"unknown mean {mean!r}")
        self.kernel = kernel
        self.mean = mean
        self._kid = KERNELS[kernel]
        self._mid = MEANS[mean]
        self._kernel_build = KERNEL_BUILD
        self.n_restarts = int(n_restarts)
        self.jitter_floor = float(jitter_floor)
        if self.n_restarts < 1:
            raise ValueError("n_restarts must be at least one")
        if not np.isfinite(self.jitter_floor) or self.jitter_floor < 0.0:
            raise ValueError("jitter_floor must be finite and non-negative")
        self.params_ = None
        #: set by fit(): False when every restart diverged and the model fell
        #: back to its initial guess. Absent on pre-2026-08 pickles — read it
        #: with ``getattr(gp, "converged_", None)``.
        self.converged_ = None
        self.n_diverged_restarts_ = None
        self.restart_initial_points_ = None
        self.optimizer_bounds_ = None
        self._X = None
        self._y = None
        self._yerr = None
        self.observation_cov_ = None

    def fit(self, X, y, yerr=None, *, initial_params=None, observation_cov=None):
        """Fit a scalar GP, optionally with covariance between observations.

        ``observation_cov`` contains the covariance of measured means, not
        per-realisation scatter. Its diagonal must agree with ``yerr**2``
        when both are supplied; omitted SEMs are derived from the covariance.
        Kernel and mean hyperparameters are fitted by the same suite engine.
        """
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n, d = X.shape
        if observation_cov is not None:
            observation_cov, yerr = _validate_observation_covariance(observation_cov, n, yerr)
        if yerr is None:
            yerr = np.zeros(n, dtype=np.float64)
        yerr = np.asarray(yerr, dtype=np.float64)

        Xj, yj, yerrj = jnp.asarray(X), jnp.asarray(y), jnp.asarray(yerr)
        y_scale = float(np.std(y)) or 1.0
        jit0 = max(self.jitter_floor, 0.05 * y_scale)
        mean0 = float(np.mean(y))
        kid, mid = self._kid, self._mid
        jf = jnp.asarray(self.jitter_floor)
        observation_cov_j = None if observation_cov is None else jnp.asarray(observation_cov)

        def fun(x):
            if observation_cov_j is None:
                v, g = _loss_and_grad(jnp.asarray(x), Xj, yj, yerrj, d, kid, mid, jf)
            else:
                v, g = _loss_and_grad(jnp.asarray(x), Xj, yj, yerrj, d, kid, mid,
                                      jf, observation_cov_j)
            return float(v), np.asarray(g, dtype=np.float64)

        # Standardized coordinates make the length-scale limits meaningful:
        # below 0.03 the kernel is point-like; above 30 it is nearly constant.
        tiny = np.finfo(np.float64).tiny
        amp_lo = max(y_scale * 1.0e-4, tiny)
        amp_hi = max(y_scale * 1.0e4, amp_lo * 10.0)
        jit_lo = max(self.jitter_floor * 1.0e-6,
                     y_scale * 1.0e-10, tiny)
        jit_hi = max(y_scale * 10.0, self.jitter_floor * 10.0,
                     jit_lo * 10.0)
        bounds = [(np.log(amp_lo), np.log(amp_hi))]
        bounds.extend([(np.log(0.03), np.log(30.0))] * d)
        bounds.append((np.log(jit_lo), np.log(jit_hi)))
        bounds.append((None, None))
        if mid == 1:
            bounds.extend([(None, None)] * d)

        warm = None
        if initial_params is not None:
            source = (initial_params.params_
                      if isinstance(initial_params, GPRegressor)
                      else initial_params)
            if source is None:
                raise ValueError("initial_params comes from an unfitted GP")
            warm = _pack(source, d, mid)
            for j, (lo, hi) in enumerate(bounds):
                if lo is not None:
                    warm[j] = max(warm[j], lo)
                if hi is not None:
                    warm[j] = min(warm[j], hi)

        starts = []
        best = None
        x0_first = None
        n_diverged = 0
        for r in range(self.n_restarts):
            if r == 0 and warm is not None:
                x0 = warm.copy()
            elif r == 0:
                parts = [[np.log(y_scale)], np.zeros(d),
                         [np.log(jit0)], [mean0]]
                if mid == 1:
                    parts.append(np.zeros(d))
                x0 = np.concatenate(parts).astype(np.float64)
            else:
                # Independent low-discrepancy perturbations explore the
                # intrinsically d+2 dimensional covariance basin.
                u = _fractional_sequence(r - 1, d + 2)
                log_ell = np.log(0.1) + u[:d] * np.log(100.0)
                log_amp = (np.log(y_scale)
                           + (2.0 * u[d] - 1.0) * np.log(4.0))
                log_jit = (np.log(jit0)
                           + (2.0 * u[d + 1] - 1.0) * np.log(10.0))
                parts = [[log_amp], log_ell, [log_jit], [mean0]]
                if mid == 1:
                    parts.append(np.zeros(d))
                x0 = np.concatenate(parts).astype(np.float64)
                for j, (lo, hi) in enumerate(bounds):
                    if lo is not None:
                        x0[j] = max(x0[j], lo)
                    if hi is not None:
                        x0[j] = min(x0[j], hi)
            starts.append(x0.copy())
            if x0_first is None:
                x0_first = x0
            res = minimize(fun, x0, jac=True, method="L-BFGS-B",
                           bounds=bounds)
            x = np.asarray(res.x, dtype=np.float64)
            if not (np.isfinite(res.fun) and np.isfinite(x).all()):
                n_diverged += 1
                continue
            if best is None or res.fun < best[0]:
                best = (float(res.fun), x)
        self.restart_initial_points_ = np.stack(starts)
        self.optimizer_bounds_ = tuple(bounds)
        self.converged_ = best is not None
        self.n_diverged_restarts_ = n_diverged
        if best is None:
            # every restart diverged (degenerate / pure-noise target): fall
            # back to the deterministic initial guess — finite, and its
            # conservative jitter makes the GP revert toward its mean. Say
            # so: an unconverged GP is otherwise indistinguishable from a
            # fitted one, and the only other trace is ``_nll = inf``.
            warnings.warn(
                f"GPRegressor: all {self.n_restarts} restarts diverged "
                f"(kernel={self.kernel}, mean={self.mean}, N={n}, d={d}); "
                f"falling back to the deterministic initial guess. This GP "
                f"reverts toward its mean — its predictions are not a fit. "
                f"Check the target for NaN/inf or zero variance.",
                RuntimeWarning, stacklevel=2)
            best = (float("inf"), x0_first)

        self.params_ = {k: np.asarray(v)
                        for k, v in _unpack(best[1], d, mid).items()}
        self._X, self._y, self._yerr = X, y, yerr
        self.observation_cov_ = observation_cov
        self._nll = best[0]
        self.__dict__.pop("_pred_fn", None)      # refit invalidates the cache
        return self

    #: per-instance override of the module-level :data:`USE_JIT` (None =
    #: follow the module default). Class attribute, so old pickles inherit it.
    use_jit = None

    def _predictor(self):
        """``(mean, var)`` evaluator with the training Cholesky already built.

        :func:`_build_gp` factorises the (N, N) training kernel in its
        constructor, and predict() used to rebuild it on every call — an
        O(N^3) factorisation per prediction, per output bin or PCA
        component, which is where essentially all of the suite's prediction
        time went (126 of these per xi_hh evaluation). Building it once and
        keeping it is bitwise identical and ~4x faster; :data:`USE_JIT`
        compiles the conditioning for ~150x more at ~1e-15 relative drift.

        Not pickled (see :meth:`__getstate__`) — rebuilt lazily on first
        use after a load, so existing artifacts gain this for free.
        """
        fn = self.__dict__.get("_pred_fn")
        if fn is not None:
            return fn
        params = {k: jnp.asarray(v) for k, v in self.params_.items()}
        observation_cov = getattr(self, "observation_cov_", None)
        gp = _build_gp(params, jnp.asarray(self._X), jnp.asarray(self._yerr),
                       self._kid, self._mid, jnp.asarray(self.jitter_floor),
                       observation_cov=None if observation_cov is None else jnp.asarray(observation_cov))
        ell = jnp.exp(params["log_ell"])
        y = jnp.asarray(self._y)

        def raw(Q):
            # tinygp's default query diagonal is sqrt(machine epsilon).
            # Keep that historical path unchanged for existing artifacts;
            # dense-noise models explicitly return latent covariance.
            cond = gp.condition(y, Q / ell) if observation_cov is None else gp.condition(y, Q / ell, diag=0.)
            return cond.gp.loc, cond.gp.variance

        use = USE_JIT if self.use_jit is None else bool(self.use_jit)
        fn = jax.jit(raw) if use else raw
        self._pred_fn = fn
        return fn

    def __getstate__(self):
        """Drop the cached predictor: jax closures are not picklable, and
        the factorisation is cheap to rebuild on demand."""
        state = dict(self.__dict__)
        state.pop("_pred_fn", None)
        return state

    def __setstate__(self, state):
        """Objects saved before 2026-12-06 carry no ``_kernel_build``; their
        Matérn kernels were fitted on the L1 distance and are loaded as the
        ``_l1`` form, so that they predict what they predicted then."""
        state = dict(state)
        if "_kernel_build" not in state:
            legacy = LEGACY_L1.get(state.get("kernel"))
            if legacy is not None:
                state["kernel"], state["_kid"] = legacy, KERNELS[legacy]
            state["_kernel_build"] = 1
        self.__dict__.update(state)

    def predict(self, Xstar, *, return_var: bool = True):
        """Predict at ``Xstar`` ``(M, d)``. Returns ``mean`` or ``(mean, var)``."""
        if self.params_ is None:
            raise RuntimeError("GPRegressor.predict called before fit")
        Xstar = np.atleast_2d(np.asarray(Xstar, dtype=np.float64))
        mean, var = self._predictor()(jnp.asarray(Xstar))
        mean = np.asarray(mean, dtype=np.float64)
        if not return_var:
            return mean
        return mean, np.asarray(var, dtype=np.float64)
