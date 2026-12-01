"""Curve emulators sharing a ``fit`` / ``predict`` / ``save`` / ``load`` API.

Property-agnostic over a target matrix ``Y (N, Nc)`` — N design points by Nc
output-coordinate bins (mass thresholds for b(>M), r bins for ξ(r), k bins for
P(k), …):

- :class:`PerBinGPEmulator` — one independent :class:`~.gp.GPRegressor` per
  output column.
- :class:`PCAGPEmulator` — subtract the mean curve, (optionally noise-weighted)
  PCA the residuals, and fit one GP per retained component.

Both accept ablation knobs:

- ``kernel`` ∈ {matern52, matern32, expsquared} and ``mean`` ∈ {constant,
  linear} (passed through to every GP),
- ``log_transform`` — fit in log space (positivity + multiplicative errors);
  the SEM maps as ``sem/Y`` and predictions are exponentiated back,
- (PCA only) ``weighted`` — noise-weight the SVD columns by ``1/median(SEM)`` so
  noisy columns do not tilt the eigen-curves.

Inputs are standardized θ ``(N, d)`` and target ``Y (N, Nc)`` with optional
per-point noise ``Yerr (N, Nc)``. PCA fits can additionally receive
``Ybox (N, B, Nc)`` or covariance-of-the-mean ``Ycov (N, Nc, Nc)`` to
retain cross-column measurement covariance. Both engines also accept
``noise_factors (N, B, Nc)`` whose common factor axis is aligned across
designs; this retains dense cross-design noise within each scalar GP.
Independent PCA mode GPs still omit between-mode noise covariance.
``predict`` returns ``(M, Nc)``
(and an optional predictive variance of the same shape).
"""

from __future__ import annotations

import numpy as np

from . import memo
from .artifact import ArtifactIO
from .gp import GPRegressor


def _resolve_transform(log_transform, transform):
    """Back-compat resolver: explicit ``transform`` wins, else the bool.

    Returns one of ``"none"``/``"log"``/``"arcsinh"``. Existing callers that
    only set ``log_transform`` keep their behaviour (``transform=None``).
    """
    if transform is not None:
        t = str(transform)
        if t not in ("none", "log", "arcsinh", "sqrt"):
            raise ValueError(f"unknown transform {t!r}")
        return t
    return "log" if log_transform else "none"


def _fit_scale(Y, transform):
    """Per-column scale for arcsinh (the |Y| below which it is ~linear).

    Robust: median |Y| per column, falling back to std then 1. ``None`` for
    transforms that need no scale.
    """
    if transform != "arcsinh":
        return None
    s = np.median(np.abs(Y), axis=0)
    std = np.std(Y, axis=0)
    s = np.where(s > 0, s, np.where(std > 0, std, 1.0))
    return s


def _inst_transform(obj):
    """Transform of a (possibly pre-arcsinh-era pickled) emulator instance.

    Old artifacts were pickled before ``transform_`` existed; fall back to
    deriving it from the legacy ``log_transform`` bool so they still predict.
    """
    t = getattr(obj, "transform_", None)
    if t is not None:
        return t
    return _resolve_transform(getattr(obj, "log_transform", False),
                              getattr(obj, "transform", None))


def _inst_scale(obj):
    return getattr(obj, "transform_scale_", None)


def _require_positive(Y, transform):
    """Reject a target matrix the transform cannot represent.

    Without this the failure surfaces far from its cause: a single
    non-positive entry turns into NaN, which reaches the PCA as
    ``LinAlgError: SVD did not converge`` or leaves one per-bin GP quietly
    predicting NaN — neither of which names the offending entry.
    """
    bad = ~(np.isfinite(Y) & (Y > 0.0))
    if not bad.any():
        return
    idx = tuple(int(a[0]) for a in np.nonzero(bad))
    raise ValueError(
        f"transform={transform!r} needs a finite, strictly positive target; "
        f"{int(bad.sum())} of {Y.size} entries fail, first at index {idx} "
        f"(design point, output column) with value {float(Y[idx]):.6g}")


def _to_work(Y, Yerr, transform, scale=None):
    """Map (Y, sem) to the GP working space (delta-method error scaling)."""
    if transform == "log":
        _require_positive(Y, transform)
        return np.log(Y), Yerr / Y
    if transform == "arcsinh":
        return np.arcsinh(Y / scale), Yerr / np.sqrt(scale ** 2 + Y ** 2)
    if transform == "sqrt":                       # positive Y only
        _require_positive(Y, transform)
        rt = np.sqrt(Y)
        return rt, Yerr / (2.0 * rt)
    if transform == "none":
        return Y, Yerr
    raise ValueError(f"unknown transform {transform!r}")


def _values_to_work(Y, transform, scale=None):
    """Transform possibly-NaN per-box values while preserving missingness."""
    values = np.asarray(Y, dtype=np.float64)
    finite = np.isfinite(values)
    bad = finite & (values <= 0.0)
    if transform in ("log", "sqrt") and bad.any():
        idx = tuple(int(a[0]) for a in np.nonzero(bad))
        raise ValueError(
            f"transform={transform!r} needs positive per-box values; "
            f"first invalid finite value at {idx} is {float(values[idx]):.6g}"
        )
    if transform == "log":
        return np.log(values)
    if transform == "arcsinh":
        return np.arcsinh(values / scale)
    if transform == "sqrt":
        return np.sqrt(values)
    if transform == "none":
        return values
    raise ValueError(f"unknown transform {transform!r}")


def _work_derivative(Y, transform, scale=None):
    """Derivative ``d(work)/dY`` for covariance propagation."""
    if transform == "none":
        return np.ones_like(Y)
    if transform == "log":
        return 1.0 / Y
    if transform == "arcsinh":
        return 1.0 / np.sqrt(scale ** 2 + Y ** 2)
    if transform == "sqrt":
        return 1.0 / (2.0 * np.sqrt(Y))
    raise ValueError(f"unknown transform {transform!r}")


def _prepare_noise_factors(Y, Yerr, factors):
    """Validate target-unit mean-noise factors and their marginal SEMs.

    The factors must already include ensemble-mean normalization, for
    example J(b_box-b_mean)/sqrt(B(B-1)). The factor axis must mean the
    same physical noise realization across all training rows. This helper
    cannot establish seed identities; that remains the data-layer contract.
    """
    factors = np.asarray(factors, dtype=np.float64)
    if factors.ndim != 3 or factors.shape[0] != len(Y) or factors.shape[2] != Y.shape[1] or factors.shape[1] < 1:
        raise ValueError("noise_factors must have shape (N, B, Nc) with B >= 1")
    if not np.isfinite(factors).all():
        raise ValueError("noise_factors must be finite on retained training targets")
    variance = np.sum(factors ** 2, axis=1)
    if Yerr is None:
        Yerr = np.sqrt(variance)
    else:
        Yerr = np.asarray(Yerr, dtype=np.float64)
        if Yerr.shape != Y.shape or not np.isfinite(Yerr).all() or np.any(Yerr < 0):
            raise ValueError("Yerr must be finite, nonnegative and match noise_factors")
        scale = max(float(np.max(variance)), np.finfo(np.float64).tiny)
        if not np.allclose(Yerr ** 2, variance, rtol=1e-8, atol=1e-12 * scale):
            raise ValueError("Yerr**2 does not match noise_factors marginal variance")
    return factors, Yerr


def _jacobian(mean_w, transform, scale=None):
    """``dY/dw`` at the working-space mean — the delta-method factor.

    Used by the covariance map (:meth:`PCAGPEmulator.predict_cov`); the
    variance map uses :func:`_jacobian_sq`, which is the same quantity
    squared but written without a sqrt round-trip so neither path loses a
    unit in the last place. Both are exhaustive over the same transforms,
    so a new one fails loudly instead of silently leaving the result in
    working space (the bug this pair replaces: ``predict_cov`` had no
    ``sqrt`` branch and returned sqrt-space covariance).
    """
    if transform == "none":
        return np.ones_like(mean_w)
    if transform == "log":
        return np.exp(mean_w)
    if transform == "arcsinh":                    # scale*cosh(w)
        return np.sqrt(scale ** 2 + (scale * np.sinh(mean_w)) ** 2)
    if transform == "sqrt":
        return 2.0 * mean_w
    raise ValueError(f"unknown transform {transform!r}")


def _jacobian_sq(mean_w, transform, scale=None):
    """``(dY/dw)**2`` — :func:`_jacobian` squared, evaluated exactly."""
    if transform == "none":
        return np.ones_like(mean_w)
    if transform == "log":
        return np.exp(mean_w) ** 2
    if transform == "arcsinh":
        return scale ** 2 + (scale * np.sinh(mean_w)) ** 2
    if transform == "sqrt":
        return 4.0 * mean_w ** 2
    raise ValueError(f"unknown transform {transform!r}")


def _from_work(mean_w, var_w, transform, scale=None):
    """Map a working-space (mean, var) back via the delta method.

    For the log transform the reported central value is exp(mean_w): the
    lognormal median if working-space uncertainty is Gaussian. It is
    intentionally not the lognormal mean exp(mean_w + var_w / 2); the
    returned variance is the local delta-method variance around that median.
    """
    if transform == "log":
        mean = np.exp(mean_w)
    elif transform == "arcsinh":
        mean = scale * np.sinh(mean_w)
    elif transform == "sqrt":
        mean = mean_w ** 2
    elif transform == "none":
        mean = mean_w
    else:
        raise ValueError(f"unknown transform {transform!r}")
    return mean, _jacobian_sq(mean_w, transform, scale) * var_w


class PerBinGPEmulator(ArtifactIO):
    """One GP per output column."""

    def __init__(self, *, kernel: str = "matern52", mean: str = "constant",
                 log_transform: bool = False, n_restarts: int = 4,
                 transform: str | None = None):
        self.kernel = kernel
        self.mean = mean
        self.log_transform = bool(log_transform)
        self.transform = transform
        self.transform_ = _resolve_transform(log_transform, transform)
        self.transform_scale_ = None
        self.n_restarts = int(n_restarts)
        self.gps_ = None
        self.n_t_ = None

    def fit(self, Xn, Y, Yerr=None, *, warm_start=None, noise_factors=None):
        Xn = np.asarray(Xn, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64)
        n, nt = Y.shape
        if noise_factors is not None:
            noise_factors, Yerr = _prepare_noise_factors(Y, Yerr, noise_factors)
        if Yerr is None:
            Yerr = np.zeros_like(Y)
        self.transform_scale_ = _fit_scale(Y, self.transform_)
        Yw, Ew = _to_work(Y, np.asarray(Yerr, dtype=np.float64),
                          self.transform_, self.transform_scale_)
        factors_w = None if noise_factors is None else (
            noise_factors * _work_derivative(Y, self.transform_, self.transform_scale_)[:, None, :])
        self.noise_factors_ = factors_w
        self.gps_ = []
        for j in range(nt):
            gp = GPRegressor(kernel=self.kernel, mean=self.mean,
                             n_restarts=self.n_restarts)
            initial = (warm_start.gps_[j]
                       if warm_start is not None
                       and getattr(warm_start, "gps_", None) is not None
                       and j < len(warm_start.gps_) else None)
            fit_kw = {} if factors_w is None else {
                "observation_cov": factors_w[:, :, j] @ factors_w[:, :, j].T}
            gp.fit(Xn, Yw[:, j], Ew[:, j], initial_params=initial, **fit_kw)
            self.gps_.append(gp)
        self.n_t_ = nt
        return self

    def predict(self, Xn, *, return_var: bool = False):
        Xn = np.atleast_2d(np.asarray(Xn, dtype=np.float64))
        mw = np.empty((Xn.shape[0], self.n_t_))
        vw = np.empty_like(mw)
        for j, gp in enumerate(self.gps_):
            m, v = gp.predict(Xn, return_var=True)
            mw[:, j] = m
            vw[:, j] = v
        mean, var = _from_work(mw, vw, _inst_transform(self),
                               _inst_scale(self))
        return (mean, var) if return_var else mean

    def predict_cov(self, Xn):
        """Return the model's diagonal covariance ``(m, Nc, Nc)``.

        This is not a calibrated covariance for a smooth physical curve:
        independent per-bin GPs contain no cross-bin measurement or model
        covariance, so a curve-level chi-square built from it is overconfident.
        Prefer a PCA curve artifact when cross-column covariance is required.
        """
        _, var = self.predict(Xn, return_var=True)
        return np.stack([np.diag(v) for v in np.atleast_2d(var)])


class PCAGPEmulator(ArtifactIO):
    """Mean curve + (optionally weighted) PCA of residuals + one GP per mode.

    Parameters
    ----------
    var_target : float
        Keep the fewest leading components whose cumulative singular-value
        energy reaches this fraction.
    n_components : int, optional
        Fixed component count (overrides ``var_target``).
    kernel, mean : see :class:`~.gp.GPRegressor`.
    log_transform : bool
        PCA the residuals of ``log Y`` instead of ``Y``.
    weighted : bool
        Noise-weight the SVD by ``1/median(SEM)`` per output column.
    """

    def __init__(self, *, var_target: float = 0.999,
                 n_components: int | None = None, kernel: str = "matern52",
                 mean: str = "constant", log_transform: bool = False,
                 weighted: bool = False, n_restarts: int = 4,
                 jitter_floor_frac: float = 0.0, transform: str | None = None):
        self.var_target = float(var_target)
        self.n_components = n_components
        self.kernel = kernel
        self.mean = mean
        self.log_transform = bool(log_transform)
        #: target-space transform: "none"/"log"/"arcsinh"/"sqrt". arcsinh
        #: compresses the dynamic range of signed quantities (high-order
        #: velocity moments) that cross zero, where log is invalid; sqrt is
        #: a milder positive-only compression (e.g. the small-r D-surface).
        #: None -> derive from log_transform (back-compat). Per-column
        #: arcsinh scale fit at fit().
        self.transform = transform
        self.transform_ = _resolve_transform(log_transform, transform)
        self.transform_scale_ = None
        self.weighted = bool(weighted)
        self.n_restarts = int(n_restarts)
        #: per-component GP jitter floor = jitter_floor_frac * std(coeff_k),
        #: i.e. a coefficient-scale-relative lower bound on the noise so high
        #: PCA modes cannot interpolate their noisy coefficients. 0.0 (default)
        #: leaves the GP at its 1e-6 floor -> a no-op for every existing
        #: artifact. Opt-in (e.g. 0.05) regularizes under-fit D-surfaces.
        self.jitter_floor_frac = float(jitter_floor_frac)
        self.mean_curve_ = None
        self.components_ = None       # (k, Nc) eigen-curves in weighted space
        self.weights_ = None          # (Nc,) column weights
        self.var_explained_ = None
        self.gps_ = None
        self.n_t_ = None
        self.coeff_error_model_ = None
        self.coeff_error_covariance_ratio_ = None

    def fit(self, Xn, Y, Yerr=None, *, Ybox=None, Ycov=None,
            warm_start=None, noise_factors=None):
        Xn = np.asarray(Xn, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64)
        n, nt = Y.shape
        if sum(value is not None for value in (Ybox, Ycov, noise_factors)) > 1:
            raise ValueError("pass at most one of Ybox, Ycov and noise_factors")
        if noise_factors is not None:
            noise_factors, Yerr = _prepare_noise_factors(Y, Yerr, noise_factors)
        if Yerr is None:
            Yerr = np.zeros_like(Y)
        self.transform_scale_ = _fit_scale(Y, self.transform_)
        Yw, Ew = _to_work(Y, np.asarray(Yerr, dtype=np.float64),
                          self.transform_, self.transform_scale_)

        mu = Yw.mean(axis=0)                     # (Nc,)
        R = Yw - mu                              # (N, Nc)

        if self.weighted:
            noise = np.median(Ew, axis=0)
            noise = np.where(noise > 0, noise, np.median(noise[noise > 0])
                             if np.any(noise > 0) else 1.0)
            w = 1.0 / noise
        else:
            w = np.ones(nt)

        Rw = R * w[None, :]
        U, S, Vt = np.linalg.svd(Rw, full_matrices=False)
        energy = S ** 2
        cum = np.cumsum(energy) / np.sum(energy)
        if self.n_components is not None:
            k = int(self.n_components)
        else:
            k = int(np.searchsorted(cum, self.var_target) + 1)
        k = max(1, min(k, S.size))

        phi = Vt[:k]                             # (k, Nc) weighted space
        coeffs = Rw @ phi.T                      # (N, k)
        Eww = Ew * w[None, :]                    # weighted working SEM
        coeff_var_diag = (Eww ** 2) @ (phi.T ** 2)  # independent-column model
        self.coeff_noise_factors_ = None
        if noise_factors is not None:
            jac = _work_derivative(Y, self.transform_, self.transform_scale_)
            psi = phi * w[None, :]
            factors_w = noise_factors * jac[:, None, :]
            self.coeff_noise_factors_ = factors_w @ psi.T
            coeff_var = np.sum(self.coeff_noise_factors_ ** 2, axis=1)
            self.coeff_error_model_ = "shared-design-noise-factors"
        elif Ybox is not None:
            boxes = np.asarray(Ybox, dtype=np.float64)
            if boxes.ndim != 3 or boxes.shape[0] != n \
                    or boxes.shape[2] != nt:
                raise ValueError(
                    f"Ybox must have shape (N, B, Nc)=({n}, B, {nt}); "
                    f"got {boxes.shape}"
                )
            # Validate transform support on the actual realisations, then
            # project their cluster influences. This retains same-seed
            # cross-column covariance and handles column-dependent missing
            # boxes without materialising an Nc-by-Nc covariance.
            _values_to_work(
                boxes, self.transform_,
                None if self.transform_scale_ is None
                else self.transform_scale_[None, None, :],
            )
            finite = np.isfinite(boxes)
            n_col = finite.sum(axis=1)
            if np.any(n_col < 2):
                idx = tuple(int(a[0]) for a in np.nonzero(n_col < 2))
                raise ValueError(
                    "Ybox needs at least two finite realisations per retained "
                    f"column; first failure at {idx} has n={int(n_col[idx])}"
                )
            safe = np.where(finite, boxes, 0.0)
            box_mean = safe.sum(axis=1) / n_col
            jac = _work_derivative(Y, self.transform_,
                                   self.transform_scale_)
            influence_columns = np.where(
                finite,
                (boxes - box_mean[:, None, :])
                * jac[:, None, :] / n_col[:, None, :],
                0.0,
            )
            psi = phi * w[None, :]
            influence_coeff = influence_columns @ psi.T
            n_active = np.any(finite, axis=2).sum(axis=1)
            correction = n_active / (n_active - 1.0)
            coeff_var = (correction[:, None]
                         * np.sum(influence_coeff ** 2, axis=1))
            self.coeff_error_model_ = "empirical-across-box-covariance"
        elif Ycov is not None:
            cov = np.asarray(Ycov, dtype=np.float64)
            if cov.shape != (n, nt, nt):
                raise ValueError(
                    f"Ycov must have shape {(n, nt, nt)}; got {cov.shape}"
                )
            if not np.all(np.isfinite(cov)):
                raise ValueError("Ycov contains non-finite entries")
            jac = _work_derivative(Y, self.transform_,
                                   self.transform_scale_)
            cov_w = cov * jac[:, :, None] * jac[:, None, :]
            psi = phi * w[None, :]
            coeff_var = np.einsum("ki,nij,kj->nk", psi, cov_w, psi,
                                  optimize=True)
            self.coeff_error_model_ = "supplied-cross-column-covariance"
        else:
            coeff_var = coeff_var_diag
            self.coeff_error_model_ = "diagonal-column-errors"
        tolerance = 1.0e-12 * np.maximum(
            1.0, np.max(np.abs(coeff_var), axis=1, keepdims=True))
        if np.any(~np.isfinite(coeff_var) | (coeff_var < -tolerance)):
            raise ValueError("projected PCA error covariance is invalid")
        coeff_var = np.maximum(coeff_var, 0.0)
        coeff_err = np.sqrt(coeff_var)
        with np.errstate(divide="ignore", invalid="ignore"):
            self.coeff_error_covariance_ratio_ = np.divide(
                coeff_var, coeff_var_diag,
                out=np.full_like(coeff_var, np.nan),
                where=coeff_var_diag > 0.0,
            )

        self.gps_ = []
        for kk in range(k):
            jf = max(1e-6, self.jitter_floor_frac
                     * float(np.std(coeffs[:, kk])))
            gp = GPRegressor(kernel=self.kernel, mean=self.mean,
                             n_restarts=self.n_restarts, jitter_floor=jf)
            initial = (warm_start.gps_[kk]
                       if warm_start is not None
                       and getattr(warm_start, "gps_", None) is not None
                       and kk < len(warm_start.gps_) else None)
            fit_kw = {} if self.coeff_noise_factors_ is None else {
                "observation_cov": self.coeff_noise_factors_[:, :, kk] @ self.coeff_noise_factors_[:, :, kk].T}
            gp.fit(Xn, coeffs[:, kk], coeff_err[:, kk],
                   initial_params=initial, **fit_kw)
            self.gps_.append(gp)

        self.mean_curve_ = mu
        self.components_ = phi
        self.weights_ = w
        self.var_explained_ = cum[:k]
        self.n_t_ = nt
        return self

    def _coeffs(self, Xn):
        """Per-component GP mean & variance: ``c (m,k)``, ``cv (m,k)``."""
        Xn = np.atleast_2d(np.asarray(Xn, dtype=np.float64))
        k = len(self.gps_)
        c = np.empty((Xn.shape[0], k))
        cv = np.empty_like(c)
        for kk, gp in enumerate(self.gps_):
            cm, cvar = gp.predict(Xn, return_var=True)
            c[:, kk] = cm
            cv[:, kk] = cvar
        return c, cv

    def predict(self, Xn, *, return_var: bool = False):
        c, cv = self._coeffs(Xn)
        w = self.weights_
        mean_w = self.mean_curve_[None, :] + (c @ self.components_) / w[None, :]
        var_w = (cv @ (self.components_ ** 2)) / (w[None, :] ** 2)
        mean, var = _from_work(mean_w, var_w, _inst_transform(self),
                               _inst_scale(self))
        return (mean, var) if return_var else mean

    def predict_cov(self, Xn):
        """Full cross-column predictive covariance ``(m, Nc, Nc)``.

        Components are independent, so in working space
        ``Cov = Ψᵀ diag(cv) Ψ`` with ``Ψ = Φ / w`` (rank ≤ n_components). A
        transformed target is mapped back by the delta method with the same
        Jacobian the variance path uses (:func:`_jacobian`),
        ``Cov_Y = diag(dY/dw) Cov_w diag(dY/dw)`` — so ``predict_cov``'s
        diagonal always agrees with ``predict(return_var=True)``.
        """
        c, cv = self._coeffs(Xn)
        w = self.weights_
        psi = self.components_ / w[None, :]                # (k, Nc)
        mean_w = self.mean_curve_[None, :] + (c @ self.components_) / w[None, :]
        tr, sc = _inst_transform(self), _inst_scale(self)
        out = []
        for i in range(c.shape[0]):
            cov_w = (psi.T * cv[i]) @ psi                  # (Nc, Nc)
            b = _jacobian(mean_w[i], tr, sc)               # dY/dw
            out.append((b[:, None] * b[None, :]) * cov_w)
        return np.stack(out)


class SavedEmulator(ArtifactIO):
    """Deployable artifact: predict a property curve from *raw* cosmology θ.

    Bundles a trained model with the θ-standardization stats and the output
    coordinate grid (``coord`` with a ``coord_name`` such as ``"log10M"``,
    ``"r"`` or ``"k"``), so callers pass physical parameters and get the curve
    back. ``theta_keys`` records the expected column order.

    ``thresholds`` survives as a read-only alias of ``coord`` (and as an
    accepted constructor keyword) for backward compatibility with the
    b(>M)-era ``emulator_b_eff`` API; pickles from that era are migrated on
    load by :meth:`__setstate__`.
    """

    def __init__(self, model, *, x_mean, x_std, coord=None,
                 coord_name: str = "log10M", theta_keys, meta,
                 thresholds=None):
        if coord is None:
            coord = thresholds                  # legacy keyword
        if coord is None:
            raise TypeError(
                "SavedEmulator requires coord= (or legacy thresholds=)")
        self.model = model
        self.x_mean = np.asarray(x_mean, dtype=np.float64)
        self.x_std = np.asarray(x_std, dtype=np.float64)
        self.coord = np.asarray(coord, dtype=np.float64)
        self.coord_name = str(coord_name)
        self.theta_keys = tuple(theta_keys)
        self.meta = dict(meta)

    @property
    def thresholds(self):
        """Legacy alias for ``coord`` (the b(>M) threshold grid)."""
        return self.coord

    def __setstate__(self, state):
        # migrate emulator_b_eff-era pickles (instance attribute `thresholds`)
        if "coord" not in state and "thresholds" in state:
            state = dict(state)
            state["coord"] = state.pop("thresholds")
            state.setdefault("coord_name", "log10M")
        self.__dict__.update(state)

    @memo.memoized
    def predict(self, theta, *, return_var: bool = False,
                seed_debias: bool | None = None):
        """Predict the curve for raw θ ``(d,)`` or ``(M, d)``.

        θ is validated against :attr:`theta_keys` (:mod:`haloemu.core.theta`),
        so a mapping ``{"Omega_m": ..., ...}`` is accepted and a permuted or
        wrong-width vector is rejected by name rather than emulated.

        ``seed_debias`` applies this artifact's frozen-seed block when it
        carries one (:mod:`haloemu.core.debias`); ``None`` follows the
        block's ``default_on``. Subclasses that compose further terms — an
        analytic baseline, a cross-gravity boost — ask this method for the
        UNCORRECTED value with ``seed_debias=False`` and apply the block
        themselves at the end, so the correction acts exactly once on the
        delivered statistic.
        """
        from . import debias, theta as theta_mod
        X = theta_mod.as_matrix(theta, self.theta_keys)
        Xn = (X - self.x_mean) / self.x_std
        block = debias.get_block(self)
        if return_var:
            mean, var = self.model.predict(Xn, return_var=True)
            return debias.apply(block, mean, var, enabled=seed_debias)
        mean, _ = debias.apply(block, self.model.predict(Xn),
                               enabled=seed_debias)
        return mean

    def predict_cov(self, theta, *, seed_debias: bool | None = None):
        """Full cross-column predictive covariance ``(m, Nc, Nc)`` for raw θ."""
        from . import debias, theta as theta_mod
        X = theta_mod.as_matrix(theta, self.theta_keys)
        Xn = (X - self.x_mean) / self.x_std
        cov = self.model.predict_cov(Xn)
        block = debias.get_block(self)
        if debias.is_enabled(block, seed_debias):
            cov = debias.apply_cov(block, self.predict(theta,
                                                       seed_debias=False),
                                   cov, enabled=True)
        return cov
