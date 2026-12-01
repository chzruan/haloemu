r"""Bin-integrated Poisson likelihood for the anchored ratio (spec §3).

The model for one (node, z) is dn/dlnM = n_ref(M) · R(ν(M)) with the
reference of :mod:`.forms` evaluated on the same σ tables as the data.
Expected counts are exact bin integrals on the σ-table fine grid —
never bin-centre evaluations — pooled over realisations:

    μ_i = Σ_r V ∫_bin n_ref,r(M) R(ν_r(M)) dlnM .

σ variants: "realised" (default; per-box σ from the measured IC power)
or "ensemble" (one box-corrected σ for all boxes; spec §3 requires a
sample-variance check then). Inference: MAP via scipy + Laplace
covariance; emcee optionally for final products.
"""

from __future__ import annotations

import numpy as np

from . import forms
from .measure import (ANALYSIS_DLOG10M, FINE_DLOG10M, SigmaTable,
                      fine_edges, measurement_path, read_measurement,
                      rebin_counts, sigma_label)

FIT_HI_EDGE = 16.0               # zeros up to 1e16 are data (spec §2)
PARAM_BOUNDS = (-3.0, 3.0)       # |ln R| ≤ 3 — a generous box


class FitData:
    """Everything one (gravity, node, z, σ-variant) fit needs."""

    def __init__(self, *, gravity, imodel, z_label, label, table, edges,
                 counts_by_box, arrays_a, arrays_nu, arrays_logm,
                 nu_centres, delta_vir, m_p, sigma_variant, n_min,
                 iboxes, pred_arrays):
        self.gravity, self.imodel = gravity, imodel
        self.z_label, self.label = z_label, label
        self.table: SigmaTable = table
        self.edges = edges                       # analysis edges (cut..16)
        self.counts_by_box = counts_by_box       # (B, nbin)
        self.counts = counts_by_box.sum(axis=0)  # pooled (Poisson-exact)
        self.arrays_a = arrays_a                 # (R, nbin, k) V·w·n_ref
        self.arrays_nu = arrays_nu               # (R, nbin, k) ν samples
        self.arrays_logm = arrays_logm           # (nbin, k) log10M samples
        self.nu_centres = nu_centres             # (nbin,)
        self.delta_vir, self.m_p = delta_vir, m_p
        self.sigma_variant, self.n_min = sigma_variant, n_min
        self.iboxes = iboxes
        self.pred_arrays = pred_arrays           # {">X": (A, NU)} wide bins
        self.mu_ref = arrays_a.sum(axis=(0, 2))  # μ at R ≡ 1

    def restrict(self, hi_edge: float) -> "FitData":
        """A view keeping analysis bins with UPPER edge ≤ hi_edge."""
        keep = self.edges[1:] <= hi_edge + 1e-9
        if not np.any(keep):
            raise ValueError(f"no bins below {hi_edge}")
        n_keep = int(keep.sum())
        clone = FitData.__new__(FitData)
        clone.__dict__.update(self.__dict__)
        clone.edges = self.edges[:n_keep + 1]
        clone.counts_by_box = self.counts_by_box[:, :n_keep]
        clone.counts = self.counts[:n_keep]
        clone.arrays_a = self.arrays_a[:, :n_keep]
        clone.arrays_nu = self.arrays_nu[:, :n_keep]
        clone.arrays_logm = self.arrays_logm[:n_keep]
        clone.nu_centres = self.nu_centres[:n_keep]
        clone.mu_ref = self.mu_ref[:n_keep]
        return clone


def _integral_grid(table: SigmaTable, lo: float, hi: float):
    """Fine sample points and per-bin trapezoid weights in lnM."""
    n_bins = int(round((hi - lo) / ANALYSIS_DLOG10M))
    factor = int(round(ANALYSIS_DLOG10M / FINE_DLOG10M))
    points = lo + FINE_DLOG10M * np.arange(n_bins * factor + 1)
    idx = np.arange(n_bins)[:, None] * factor + np.arange(factor + 1)
    weights = np.full(factor + 1, FINE_DLOG10M * np.log(10.0))
    weights[[0, -1]] *= 0.5
    return points, idx, weights


def build_fit_data(gravity: str, imodel: int, z_label: float, *,
                   out_root: str, sigma_variant: str = "realised",
                   n_min: int = 200, form: str = "tinker08",
                   iboxes=None,
                   pred_thresholds=(14.5, 15.0)) -> FitData:
    """Assemble counts, reference integrals and ν samples for one fit."""
    from halocat import config as C

    label = sigma_label(gravity, imodel)
    table = SigmaTable(label, out_root)
    if iboxes is None:
        iboxes = (list(C.IBOXES_FIDUCIAL) if imodel <= 0
                  else list(C.IBOXES))

    counts_fine, m_ps, deltas = [], [], []
    for ibox in iboxes:
        data = read_measurement(
            measurement_path(out_root, gravity, imodel, ibox))
        rec = data["per_z"][float(z_label)]
        counts_fine.append(rec["counts"])
        m_ps.append(rec["m_p"])
        deltas.append(rec["delta_vir_mean"])
    m_p = float(np.mean(m_ps))
    delta_vir = float(np.mean(deltas))
    if np.ptp(deltas) > 1e-3 * delta_vir:
        raise ValueError(f"{label} z={z_label}: Delta_vir differs "
                         "across boxes")

    grid = fine_edges()[::int(round(ANALYSIS_DLOG10M / FINE_DLOG10M))]
    cut = 10.0**grid >= n_min * m_p
    lo_edge = float(grid[np.argmax(cut)])
    _, coarse = rebin_counts(np.asarray(counts_fine))
    lo_idx = int(round((lo_edge - grid[0]) / ANALYSIS_DLOG10M))
    hi_idx = int(round((FIT_HI_EDGE - grid[0]) / ANALYSIS_DLOG10M))
    edges = grid[lo_idx:hi_idx + 1]
    counts_by_box = coarse[:, lo_idx:hi_idx]

    points, idx, weights = _integral_grid(table, lo_edge, FIT_HI_EDGE)
    if sigma_variant == "realised":
        per_box = [(b, "realised") for b in iboxes]
        centre_variant, centre_ibox = "realised_mean", None
    elif sigma_variant == "ensemble":
        per_box = [(None, "ensemble")]
        centre_variant, centre_ibox = "ensemble", None
    else:
        raise ValueError(f"unknown sigma_variant {sigma_variant!r}")

    arrays_a, arrays_nu, pred = [], [], {}
    for thr in pred_thresholds:
        pred[thr] = ([], [])
    for ibox, variant in per_box:
        ref = forms.reference_dndlnm(table, z_label,
                                     delta_mean=delta_vir, form=form,
                                     variant=variant, ibox=ibox,
                                     log10m=points)
        nu = table.nu(points, z_label, variant, ibox)
        arrays_a.append(table.volume * weights[None, :] * ref[idx])
        arrays_nu.append(nu[idx])
        for thr in pred_thresholds:
            p_pts = thr + FINE_DLOG10M * np.arange(
                int(round((16.5 - thr) / FINE_DLOG10M)) + 1)
            w = np.full(p_pts.size, FINE_DLOG10M * np.log(10.0))
            w[[0, -1]] *= 0.5
            ref_p = forms.reference_dndlnm(table, z_label,
                                           delta_mean=delta_vir,
                                           form=form, variant=variant,
                                           ibox=ibox, log10m=p_pts)
            pred[thr][0].append(table.volume * w * ref_p)
            pred[thr][1].append(table.nu(p_pts, z_label, variant, ibox))
    arrays_a = np.asarray(arrays_a)
    arrays_nu = np.asarray(arrays_nu)
    if sigma_variant == "ensemble":
        arrays_a = arrays_a * len(iboxes)      # B identical boxes
        for thr in pred_thresholds:
            pred[thr][0][0] *= len(iboxes)
    pred_arrays = {thr: (np.asarray(a), np.asarray(nu_))
                   for thr, (a, nu_) in pred.items()}

    centres = 0.5 * (edges[:-1] + edges[1:])
    return FitData(
        gravity=gravity, imodel=imodel, z_label=z_label, label=label,
        table=table, edges=edges, counts_by_box=counts_by_box,
        arrays_a=arrays_a, arrays_nu=arrays_nu,
        arrays_logm=points[idx],
        nu_centres=table.nu(centres, z_label, centre_variant,
                            centre_ibox),
        delta_vir=delta_vir, m_p=m_p, sigma_variant=sigma_variant,
        n_min=n_min, iboxes=list(iboxes), pred_arrays=pred_arrays)


# --- Poisson machinery ----------------------------------------------------

def expected_counts(data: FitData, ln_r_of_nu) -> np.ndarray:
    """μ_i under a ln R(ν) callable (exact bin integrals)."""
    return np.sum(data.arrays_a * np.exp(ln_r_of_nu(data.arrays_nu)),
                  axis=(0, 2))


def predicted_ngt(data: FitData, ln_r_of_nu, threshold: float) -> float:
    """Model N(> 10^threshold) pooled over the realisations."""
    a, nu = data.pred_arrays[threshold]
    return float(np.sum(a * np.exp(ln_r_of_nu(nu))))


def neg_log_likelihood(data: FitData, ln_r_of_nu) -> float:
    mu = expected_counts(data, ln_r_of_nu)
    if np.any(~np.isfinite(mu)) or np.any(mu <= 0.0):
        return np.inf
    return float(np.sum(mu) - np.sum(data.counts * np.log(mu)))


def deviance(data: FitData, ln_r_of_nu) -> dict:
    """Poisson deviance vs its dof (χ²/dof analogue; spec §3 check)."""
    mu = expected_counts(data, ln_r_of_nu)
    n = data.counts
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(n > 0, n * np.log(n / mu), 0.0)
    dev = 2.0 * float(np.sum(mu - n + term))
    return {"deviance": dev, "n_bins": int(n.size)}


class QuadraticLnR:
    """ln R(ν) = r0 + r1 x + r2 x², x = (ν − ν̄)/Δν (spec §4a)."""

    def __init__(self, nu_bar: float, dnu: float):
        if dnu <= 0:
            raise ValueError("dnu must be positive")
        self.nu_bar, self.dnu = float(nu_bar), float(dnu)

    @classmethod
    def from_data(cls, data: FitData) -> "QuadraticLnR":
        nu = data.nu_centres
        return cls(float(nu.mean()), float(np.ptp(nu)) / 2.0 or 1.0)

    def __call__(self, nu, params):
        x = (np.asarray(nu, dtype=np.float64) - self.nu_bar) / self.dnu
        return params[0] + params[1] * x + params[2] * x**2

    def bound(self, params):
        return lambda nu: self(nu, params)


def fit_parametric(data: FitData) -> dict:
    """MAP + Laplace covariance for the quadratic ratio (spec §4a)."""
    from scipy.optimize import minimize

    scaling = QuadraticLnR.from_data(data)
    with np.errstate(divide="ignore"):
        r0 = float(np.log(max(data.counts.sum(), 1.0)
                          / data.mu_ref.sum()))
    x0 = np.array([np.clip(r0, *PARAM_BOUNDS), 0.0, 0.0])

    def nll(p):
        return neg_log_likelihood(data, scaling.bound(p))

    res = minimize(nll, x0, method="L-BFGS-B",
                   bounds=[PARAM_BOUNDS] * 3)
    params = res.x

    h = 1e-4
    hess = np.empty((3, 3))
    for i in range(3):
        for j in range(i, 3):
            pp = params.copy(); pp[i] += h; pp[j] += h; fpp = nll(pp)
            pm = params.copy(); pm[i] += h; pm[j] -= h; fpm = nll(pm)
            mp = params.copy(); mp[i] -= h; mp[j] += h; fmp = nll(mp)
            mm = params.copy(); mm[i] -= h; mm[j] -= h; fmm = nll(mm)
            hess[i, j] = hess[j, i] = (fpp - fpm - fmp + fmm) / (4 * h * h)
    try:
        cov = np.linalg.inv(hess)
        if np.any(np.diag(cov) <= 0):
            raise np.linalg.LinAlgError
    except np.linalg.LinAlgError:
        cov = np.full((3, 3), np.nan)

    dev = deviance(data, scaling.bound(params))
    return {"params": params, "cov": cov, "scaling": scaling,
            "converged": bool(res.success), "nll": float(res.fun),
            "deviance": dev["deviance"],
            "dof": dev["n_bins"] - 3, "kind": "parametric",
            "sigma_variant": data.sigma_variant}


def sample_emcee(data: FitData, fit: dict, *, n_walkers: int = 32,
                 n_steps: int = 2000, seed: int = 11) -> dict:
    """emcee posterior for the quadratic ratio; autocorrelation checked."""
    import emcee

    scaling = fit["scaling"]

    def log_prob(p):
        if np.any(p < PARAM_BOUNDS[0]) or np.any(p > PARAM_BOUNDS[1]):
            return -np.inf
        return -neg_log_likelihood(data, scaling.bound(p))

    rng = np.random.default_rng(seed)
    scale = np.sqrt(np.clip(np.diag(fit["cov"]), 1e-8, None))
    p0 = fit["params"] + 0.5 * scale * rng.standard_normal((n_walkers,
                                                            3))
    sampler = emcee.EnsembleSampler(n_walkers, 3, log_prob)
    sampler.run_mcmc(np.clip(p0, *PARAM_BOUNDS), n_steps,
                     progress=False)
    try:
        tau = sampler.get_autocorr_time(quiet=True)
    except Exception:                                 # noqa: BLE001
        tau = np.full(3, np.nan)
    burn = int(4 * np.nanmax(tau)) if np.all(np.isfinite(tau)) \
        else n_steps // 4
    chain = sampler.get_chain(discard=burn, thin=max(
        int(np.nanmax(tau) / 2) if np.all(np.isfinite(tau)) else 1, 1),
        flat=True)
    return {"chain": chain, "tau": tau, "burn": burn,
            "acceptance": float(np.mean(sampler.acceptance_fraction))}
