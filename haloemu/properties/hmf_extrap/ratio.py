r"""Anchored-ratio models and posterior-predictive products (spec §4).

Two implementations of R(ν), compared by the truncation test (§5.1):

(a) parametric — ln R quadratic in scaled ν, Poisson likelihood on all
    bins including zeros (fitted in :mod:`.likelihood`);
(b) GP — ln R(ν) ~ GP(0, k_SE), Gaussian errors 1/√N on bins with
    N ≥ 10. Beyond the data the posterior reverts to R = 1 (the
    reference) — the intended extrapolation behaviour.

Both produce posterior-predictive dn/dlnM and n(>M) on the product
grid (log10M 11–16 at 0.02 dex) with 16/84 bands, by drawing ln R
curves (Laplace MVN of the quadratic's parameters; the GP posterior)
and pushing every draw through the same reference.
"""

from __future__ import annotations

import numpy as np

from . import forms
from .likelihood import FitData, predicted_ngt
from .measure import SigmaTable

PRODUCT_LOG10M = 11.0 + 0.02 * np.arange(251)      # spec §6 grid
GP_MIN_COUNT = 10
GP_AMP_GRID = (0.05, 0.1, 0.2, 0.4, 0.6)
GP_ELL_GRID = (0.3, 0.5, 1.0, 2.0, 3.0)
N_DRAWS = 300
UPPER_LOG10M = 16.5


# --- variant (b): GP on ln R ---------------------------------------------

def gp_regress(nu: np.ndarray, y: np.ndarray, err: np.ndarray) -> dict:
    """SE-kernel GP regression with grid-ML hyperparameters.

    The shared core behind the ΛCDM anchored-ratio GP and the f(R)
    residual GP (screening-form mean). Returns the fit dict that
    :func:`gp_predict` / :func:`gp_mean_lnr` consume.
    """
    nu = np.asarray(nu, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    err = np.asarray(err, dtype=np.float64)
    if nu.size < 3:
        raise ValueError("fewer than 3 points for the GP regression")
    best = None
    for amp in GP_AMP_GRID:
        for ell in GP_ELL_GRID:
            k_mat = amp**2 * np.exp(-0.5 * ((nu[:, None] - nu[None, :])
                                            / ell) ** 2)
            cov = k_mat + np.diag(err**2)
            try:
                chol = np.linalg.cholesky(cov)
            except np.linalg.LinAlgError:
                continue
            alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, y))
            log_ml = (-0.5 * float(y @ alpha)
                      - float(np.log(np.diag(chol)).sum())
                      - 0.5 * y.size * np.log(2 * np.pi))
            if best is None or log_ml > best["log_ml"]:
                best = {"amp": amp, "ell": ell, "log_ml": log_ml,
                        "chol": chol, "alpha": alpha}
    if best is None:
        raise RuntimeError("no GP hyperparameter choice was solvable")
    return {"kind": "gp", "nu": nu, "y": y, "err": err,
            "amp": best["amp"], "ell": best["ell"],
            "log_ml": best["log_ml"], "chol": best["chol"],
            "alpha": best["alpha"], "n_bins": int(nu.size)}


def fit_gp(data: FitData) -> dict:
    """GP regression of ln R̂_i = ln(N_i/μ_ref,i), σ_i = 1/√N_i."""
    keep = data.counts >= GP_MIN_COUNT
    if keep.sum() < 3:
        raise ValueError(f"{data.label} z={data.z_label}: fewer than 3 "
                         f"bins with N >= {GP_MIN_COUNT}")
    fit = gp_regress(data.nu_centres[keep],
                     np.log(data.counts[keep] / data.mu_ref[keep]),
                     1.0 / np.sqrt(data.counts[keep]))
    fit["sigma_variant"] = data.sigma_variant
    return fit


def gp_predict(fit: dict, nu_targets: np.ndarray, *,
               with_cov: bool = True):
    """Posterior mean (and covariance) of ln R at the target ν.

    The covariance is a dense (n, n) matrix — request it only for
    modest target grids. The mean-only path is O(n · n_data) and safe
    for the flattened bin-integration arrays (a 35k-target call built a
    10 GB covariance and OOM-killed the first sweep job, 2026-09-02).
    """
    nu_t = np.asarray(nu_targets, dtype=np.float64)
    k_star = fit["amp"]**2 * np.exp(
        -0.5 * ((nu_t[:, None] - fit["nu"][None, :]) / fit["ell"]) ** 2)
    mean = k_star @ fit["alpha"]
    if not with_cov:
        return mean, None
    v = np.linalg.solve(fit["chol"], k_star.T)
    k_tt = fit["amp"]**2 * np.exp(
        -0.5 * ((nu_t[:, None] - nu_t[None, :]) / fit["ell"]) ** 2)
    cov = k_tt - v.T @ v
    return mean, cov


def gp_mean_lnr(fit: dict):
    """ln R(ν) callable at the GP posterior mean (any input shape)."""
    def ln_r(nu):
        nu_arr = np.asarray(nu, dtype=np.float64)
        mean, _ = gp_predict(fit, nu_arr.reshape(-1), with_cov=False)
        return mean.reshape(nu_arr.shape)
    return ln_r


# --- draw-based predictive machinery --------------------------------------

def _lnr_draws(fit: dict, nu_grid: np.ndarray, n_draws: int,
               seed: int) -> np.ndarray:
    """(n_draws, n_grid) samples of ln R at the grid ν."""
    rng = np.random.default_rng(seed)
    if fit["kind"] == "parametric":
        scaling = fit["scaling"]
        cov = fit["cov"]
        if not np.all(np.isfinite(cov)):
            draws_p = np.repeat(fit["params"][None, :], n_draws, axis=0)
        else:
            draws_p = rng.multivariate_normal(fit["params"], cov,
                                              size=n_draws,
                                              method="svd")
        x = (nu_grid[None, :] - scaling.nu_bar) / scaling.dnu
        return (draws_p[:, [0]] + draws_p[:, [1]] * x
                + draws_p[:, [2]] * x**2)
    if fit["kind"] == "gp":
        mean, cov = gp_predict(fit, nu_grid)
        jitter = 1e-10 * np.eye(nu_grid.size)
        chol = np.linalg.cholesky(cov + jitter)
        z = rng.standard_normal((n_draws, nu_grid.size))
        return mean[None, :] + z @ chol.T
    raise ValueError(f"unknown fit kind {fit['kind']!r}")


def lnr_point(fit: dict):
    """The point-estimate ln R(ν) callable (MAP / GP posterior mean)."""
    if fit["kind"] == "parametric":
        return fit["scaling"].bound(fit["params"])
    return gp_mean_lnr(fit)


def predictive_products(fit: dict, table: SigmaTable, z_label: float,
                        delta_vir: float, *,
                        serve_variant: str | None = None,
                        n_draws: int = N_DRAWS, seed: int = 5,
                        form: str = "tinker08") -> dict:
    """dn/dlnM and n(>M) median + 16/84 on the product grid (spec §6)."""
    if serve_variant is None:
        serve_variant = ("ensemble" if fit["sigma_variant"] == "ensemble"
                         else "realised_mean")
    step = 0.01
    fine = np.arange(PRODUCT_LOG10M[0],
                     UPPER_LOG10M + step / 2, step)
    ref = forms.reference_dndlnm(table, z_label, delta_mean=delta_vir,
                                 form=form, variant=serve_variant,
                                 log10m=fine)
    nu_fine = table.nu(fine, z_label, serve_variant)
    draws = _lnr_draws(fit, nu_fine, n_draws, seed)
    dnd = ref[None, :] * np.exp(draws)              # (draws, nfine)
    lnm = fine * np.log(10.0)
    seg = 0.5 * (dnd[:, 1:] + dnd[:, :-1]) * np.diff(lnm)[None, :]
    ngt = np.concatenate(
        [seg[:, ::-1].cumsum(axis=1)[:, ::-1],
         np.zeros((dnd.shape[0], 1))], axis=1)
    out_idx = np.round((PRODUCT_LOG10M - fine[0]) / step).astype(int)
    q = (16, 50, 84)
    dnd_q = np.percentile(dnd[:, out_idx], q, axis=0)
    ngt_q = np.percentile(ngt[:, out_idx], q, axis=0)
    return {"log10M": PRODUCT_LOG10M.copy(),
            "dndlnM": {"p16": dnd_q[0], "median": dnd_q[1],
                       "p84": dnd_q[2]},
            "n_gt": {"p16": ngt_q[0], "median": ngt_q[1],
                     "p84": ngt_q[2]},
            "serve_variant": serve_variant, "kind": fit["kind"],
            "n_draws": int(n_draws)}


def truncation_prediction(fit: dict, data: FitData,
                          threshold: float) -> dict:
    """Point prediction + pull ingredients for N(> 10^threshold)."""
    pred = predicted_ngt(data, lnr_point(fit), threshold)
    return {"threshold": threshold, "pred": pred}


def pull(pred: float, measured: float) -> float:
    """(pred − meas)/√pred, the spec-§5.1 statistic."""
    if pred <= 0:
        return np.nan
    return (pred - measured) / np.sqrt(pred)


# --- f(R) screening ratio (spec §4, f(R) block) ---------------------------

SCREEN_BOUNDS = ((0.0, 2.0), (11.0, 16.0), (0.5, 4.0))   # α, log10Ms, β
SCREEN_STARTS = tuple(
    (alpha, log_ms, 1.5)
    for alpha in (0.3, 1.0) for log_ms in (12.5, 14.0, 15.5))
BUMP_BOUNDS = ((-0.5, 1.0), (0.5, 20.0), (2.05, 8.0))    # A, ν_s, β
BUMP_STARTS = ((0.05, 3.0, 3.0), (0.2, 3.0, 3.0), (0.05, 8.0, 2.5),
               (0.2, 8.0, 2.5), (0.02, 15.0, 3.0), (0.4, 5.0, 4.0))


class _RatioModel:
    """Shared bin-averaging for the f(R) ratio models."""

    bounds: tuple = ()
    starts: tuple = ()

    def ln_r(self, log10m, params) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def bin_average(self, data, params, ln_r_gr=None) -> np.ndarray:
        """R̄ per analysis bin, weighted by the GR-product integrand."""
        if ln_r_gr is None:
            weights = data.arrays_a.sum(axis=0)
        else:
            weights = (data.arrays_a
                       * np.exp(ln_r_gr(data.arrays_nu))).sum(axis=0)
        r_fine = np.exp(self.ln_r(data.arrays_logm, params))
        return (weights * r_fine).sum(axis=1) / weights.sum(axis=1)


class ScreeningRatio(_RatioModel):
    """R_fR(M) = f(ν_eff)|dlnν/dlnM − dln(1+ε)/dlnM| / (f(ν)|dlnν/dlnM|).

    ν_eff = ν/(1+ε), ε = α ε_lin(M) S(M), S = 1/(1+(M/M_s)^β). The
    multiplicity shape carrier is the node's Tinker08 reference (the
    same anchor as the ΛCDM product); ν is always ν_GR on the ensemble
    σ table. ε_lin and its analytic mass derivative come from
    :mod:`.fr_growth`.
    """

    bounds = SCREEN_BOUNDS
    starts = SCREEN_STARTS

    def __init__(self, table, z_label: float, delta_vir: float,
                 eps_table: dict):
        from . import forms

        self.table, self.z_label = table, float(z_label)
        self.delta_vir = float(delta_vir)
        self.log10m = np.asarray(eps_table["log10m"], dtype=np.float64)
        self.eps_lin = np.asarray(eps_table["eps_lin"],
                                  dtype=np.float64)
        self.dln1pe_lin = np.asarray(eps_table["dln1pe_lin_dlnm"],
                                     dtype=np.float64)
        self.sigma_z = (table.sigma0(self.log10m, "ensemble")
                        * table.growth(z_label))
        self.dlnnu_dlnm = -table.dln_sigma_dlnm(self.log10m, "ensemble")
        self.z_exact = table.z_exact(z_label)
        self._f = lambda sig: forms.tinker08_f(sig, self.delta_vir,
                                               self.z_exact)
        self.f_nu = self._f(self.sigma_z)

    def _interp(self, arr, log10m):
        return np.interp(np.asarray(log10m, dtype=np.float64),
                         self.log10m, arr)

    def ln_r(self, log10m, params) -> np.ndarray:
        """ln R_fR at the requested masses (any shape)."""
        alpha, log_ms, beta = params
        lg = np.asarray(log10m, dtype=np.float64)
        eps_l = self._interp(self.eps_lin, lg)
        deps_l = self._interp(self.dln1pe_lin, lg) \
            * (1.0 + eps_l)                       # dε_lin/dlnM
        x = 10.0 ** (beta * (lg - log_ms))
        s = 1.0 / (1.0 + x)
        ds_dlnm = -beta * x * s**2
        eps = alpha * eps_l * s
        deps_dlnm = alpha * (deps_l * s + eps_l * ds_dlnm)
        dln1pe = deps_dlnm / (1.0 + eps)
        sigma = self._interp(self.sigma_z, lg)
        dlnnu = self._interp(self.dlnnu_dlnm, lg)
        f_num = self._f(sigma * (1.0 + eps))
        f_den = self._f(sigma)
        jac = np.abs(dlnnu - dln1pe) / np.abs(dlnnu)
        with np.errstate(divide="ignore"):
            out = np.log(f_num / f_den * jac)
        return out


class BumpRatio(_RatioModel):
    """Fallback bump form (spec §4): ln R = A ν² / [1 + (ν/ν_s)^β].

    A direct parameterization in ν_GR with no screening physics; β > 2
    guarantees ln R → 0 at high ν. Used only where the screening form
    fails the ratio truncation test.
    """

    bounds = BUMP_BOUNDS
    starts = BUMP_STARTS

    def __init__(self, table, z_label: float):
        self.table, self.z_label = table, float(z_label)

    def ln_r(self, log10m, params) -> np.ndarray:
        amp, nu_s, beta = params
        nu = self.table.nu(np.asarray(log10m, dtype=np.float64),
                           self.z_label, "ensemble")
        return amp * nu**2 / (1.0 + (nu / nu_s) ** beta)


def _screen_minimize(objective, *, bounds=SCREEN_BOUNDS,
                     starts=SCREEN_STARTS) -> dict:
    from scipy.optimize import minimize

    best = None
    for start in starts:
        res = minimize(objective, np.asarray(start, dtype=np.float64),
                       method="L-BFGS-B", bounds=bounds)
        if best is None or res.fun < best.fun:
            best = res
    params = best.x
    at_bound = [bool(np.isclose(p, b[0]) or np.isclose(p, b[1]))
                for p, b in zip(params, bounds)]
    h = 1e-4
    hess = np.empty((3, 3))
    for i in range(3):
        for j in range(i, 3):
            pp = params.copy(); pp[i] += h; pp[j] += h
            pm = params.copy(); pm[i] += h; pm[j] -= h
            mp = params.copy(); mp[i] -= h; mp[j] += h
            mm = params.copy(); mm[i] -= h; mm[j] -= h
            hess[i, j] = hess[j, i] = (objective(pp) - objective(pm)
                                       - objective(mp) + objective(mm)
                                       ) / (4 * h * h)
    try:
        cov = np.linalg.inv(hess)
        if np.any(np.diag(cov) <= 0):
            raise np.linalg.LinAlgError
    except np.linalg.LinAlgError:
        cov = np.full((3, 3), np.nan)
    return {"params": params, "cov": cov, "nll": float(best.fun),
            "converged": bool(best.success), "at_bound": at_bound}


def fit_screening_gaussian(model: ScreeningRatio, data_gr, pair: dict,
                           *, hi_edge: float | None = None) -> dict:
    """Gaussian likelihood on ln R̂ with the jackknife(+floor) errors.

    ``pair`` is :func:`..measure.paired_count_ratio` output on the same
    analysis bins as ``data_gr``.
    """
    keep = np.isfinite(pair["ratio"]) & (pair["ratio"] > 0) \
        & np.isfinite(pair["err"]) & (pair["err"] > 0)
    if hi_edge is not None:
        keep &= data_gr.edges[1:] <= hi_edge + 1e-9
    if keep.sum() < 4:
        raise ValueError("fewer than 4 usable ratio bins")
    y = np.log(pair["ratio"][keep])
    err = pair["err"][keep] / pair["ratio"][keep]
    idx = np.nonzero(keep)[0]

    def objective(params):
        r_bar = model.bin_average(data_gr, params)[idx]
        return float(0.5 * np.sum(((np.log(r_bar) - y) / err) ** 2))

    fit = _screen_minimize(objective, bounds=model.bounds,
                           starts=model.starts)
    fit.update({"kind": "screen_gaussian", "n_bins": int(keep.sum()),
                "chi2": 2.0 * fit["nll"], "dof": int(keep.sum()) - 3})
    return fit


def fit_screening_poisson(model: ScreeningRatio, data_gr, ln_r_gr,
                          counts_fr, *,
                          hi_edge: float | None = None) -> dict:
    """Poisson likelihood on the f(R) counts: μ_fR = R̄ · μ^{GR model}."""
    counts_fr = np.asarray(counts_fr, dtype=np.float64)
    if counts_fr.shape != data_gr.counts.shape:
        raise ValueError("fR counts do not match the GR analysis bins")
    weights = data_gr.arrays_a * np.exp(ln_r_gr(data_gr.arrays_nu))
    keep = np.ones(data_gr.counts.size, dtype=bool)
    if hi_edge is not None:
        keep = data_gr.edges[1:] <= hi_edge + 1e-9
    w_keep = weights[:, keep]
    logm_keep = data_gr.arrays_logm[keep]
    n_keep = counts_fr[keep]

    def objective(params):
        r_fine = np.exp(model.ln_r(logm_keep, params))
        mu = (w_keep * r_fine[None, :, :]).sum(axis=(0, 2))
        if np.any(~np.isfinite(mu)) or np.any(mu <= 0):
            return np.inf
        return float(np.sum(mu) - np.sum(n_keep * np.log(mu)))

    fit = _screen_minimize(objective, bounds=model.bounds,
                           starts=model.starts)
    mu = (weights * np.exp(model.ln_r(data_gr.arrays_logm,
                                      fit["params"]))[None, :, :]
          ).sum(axis=(0, 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(counts_fr > 0,
                        counts_fr * np.log(counts_fr / mu), 0.0)
    fit.update({"kind": "screen_poisson",
                "deviance": 2.0 * float(np.sum((mu - counts_fr + term)
                                               [keep])),
                "dof": int(keep.sum()) - 3, "mu": mu})
    return fit


def screening_draws(model: _RatioModel, fit: dict, log10m,
                    n_draws: int = N_DRAWS, seed: int = 7) -> np.ndarray:
    """(n_draws, n_m) samples of ln R_fR from the Laplace posterior."""
    rng = np.random.default_rng(seed)
    lg = np.asarray(log10m, dtype=np.float64)
    if not np.all(np.isfinite(fit["cov"])):
        return np.repeat(model.ln_r(lg, fit["params"])[None, :],
                         n_draws, axis=0)
    draws = rng.multivariate_normal(fit["params"], fit["cov"],
                                    size=n_draws, method="svd")
    draws = np.clip(draws, [b[0] for b in model.bounds],
                    [b[1] for b in model.bounds])
    return np.array([model.ln_r(lg, p) for p in draws])
