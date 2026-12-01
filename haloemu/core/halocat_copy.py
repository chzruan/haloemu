"""Two pieces of halocat that predictions need, copied so that haloemu predicts without halocat.

halocat (the simulation-catalogue package these emulators were trained with) is not public. Prediction uses
only these two pieces of it:

- ``halocat/velocity_grids.py`` (sha256 7dcc544756e7d48af9ce4acee43f39b2539ed160782887d3e936b3879b213a53): the halo-exclusion edge of the
  density-threshold velocity emulators (``RC_OVER_RVIR``, ``R_MIN_OVER_RC``) and the Bryan & Norman (1998)
  virial radius ``r_vir_bryan_norman``;
- ``halocat/xi_mm_io.py`` (sha256 1072c94b94929c0421d3363c54ee43765928080d56ea27e171c4983da34f91c4): ``pk_to_xi_mm``, the P(k) -> xi(r) transform of the
  seed correction of ``xi_mm`` at z = 0 (needs ``mcfit``).

Copied verbatim from halocat commit ff1edce; nothing else is changed.
"""

from __future__ import annotations

import warnings

import numpy as np

# ---- from halocat/velocity_grids.py

#: the exclusion edge (user rule 2026-11-21): r_c = RC_OVER_RVIR * R_vir(M_cut of the heavier member), and a cell is
#: masked when its lower edge is below R_MIN_OVER_RC * r_c
RC_OVER_RVIR = 0.96

R_MIN_OVER_RC = 0.95

#: the redshift of R_vir (every grid59 product is at z = 0.25)
R_VIR_REDSHIFT = 0.25

#: rho_crit / h^2 in (Msun/h) / (Mpc/h)^3 as used by the scratch derivation (``rc_cross.r_vir``)
RHO_CRIT_H2 = 2.775e11

def r_vir_bryan_norman(log10_mass, omega_m: float, z: float = R_VIR_REDSHIFT):
    """Comoving virial radius (Mpc/h) of ``10**log10_mass`` Msun/h with the Bryan & Norman (1998) overdensity
    Delta_vir(z) = 18 pi^2 + 82 x - 39 x^2 (x = Omega_m(z) - 1), relative to the mean matter density (flat LCDM
    background; the formula of the scratch derivation ``rc_cross.r_vir``)."""
    a3 = (1.0 + float(z)) ** 3
    om = float(omega_m)
    omz = om * a3 / (om * a3 + 1.0 - om)
    x = omz - 1.0
    delta_m = (18.0 * np.pi ** 2 + 82.0 * x - 39.0 * x ** 2) / omz
    return (3.0 * 10.0 ** np.asarray(log10_mass, dtype=np.float64) / (4.0 * np.pi * delta_m * RHO_CRIT_H2 * om)) ** (1.0 / 3.0)



# ---- from halocat/xi_mm_io.py

def _pad_and_damp_pk(kg: np.ndarray, pg: np.ndarray,
                     lnk: np.ndarray, lnp: np.ndarray,
                     *, n_k: int, pad_decades: float,
                     lowk_fit_frac: float, highk_fit_frac: float,
                     highk_damp_mult: float
                     ) -> tuple[np.ndarray, np.ndarray]:
    """Power-law-pad the log-uniform (kg, pg) grid both sides.

    The low-/high-k power-law slopes are fit by least squares over the
    lowest / highest ``*_fit_frac`` fraction of the (truncated) measured
    band — *not* a 2-point finite difference — then both ends are
    extended by ``pad_decades`` decades in log10 k, with a Gaussian damp
    on the high-k extension only (``k_damp = kg[-1]*highk_damp_mult``).

    Mirrors ``_powerlaw_pad_transform`` in
    ``scripts/study_pk2xi_convergence.py`` (the validated reference).

    Parameters
    ----------
    kg, pg : (n_log_grid,) float64
        Log-uniform resampled measured band (k and P).
    lnk, lnp : (n_k,) float64
        ``log`` of the masked input (k, P) used for the slope windows.
    n_k : int
        Number of masked input points (``lnk.size``).
    """
    lo_n = max(4, int(lowk_fit_frac * n_k))
    hi_n = max(4, int(highk_fit_frac * n_k))
    n_low = np.polyfit(lnk[:lo_n], lnp[:lo_n], 1)[0]
    n_high = np.polyfit(lnk[-hi_n:], lnp[-hi_n:], 1)[0]

    dlnk = np.log(kg[1] / kg[0])
    k_left = np.exp(np.arange(np.log(kg[0]) - pad_decades * np.log(10.0),
                              np.log(kg[0]), dlnk))
    k_right = np.exp(np.arange(np.log(kg[-1]) + dlnk,
                               np.log(kg[-1]) + pad_decades * np.log(10.0),
                               dlnk))
    p_left = pg[0] * (k_left / kg[0]) ** n_low
    p_right = pg[-1] * (k_right / kg[-1]) ** n_high
    # Gaussian damp on the high-k extension only.
    k_damp = kg[-1] * float(highk_damp_mult)
    p_right *= np.exp(-((k_right / k_damp) ** 2))

    return (np.concatenate([k_left, kg, k_right]),
            np.concatenate([p_left, pg, p_right]))

def pk_to_xi_mm(k_in: np.ndarray, pk_in: np.ndarray, r_out: np.ndarray,
                *,
                pk_k_max: float = 6.0,
                n_log_grid: int = 2000,
                pad_decades: float = 3.0,
                lowk_fit_frac: float = 0.15,
                highk_fit_frac: float = 0.15,
                highk_damp_mult: float = 4.0,
                r_min_pad: float = 0.05,
                r_max_pad: float = 200.0,
                smooth_xi: bool = False) -> np.ndarray:
    """Hankel-transform an input P(k) onto a user-chosen r-grid.

    Pipeline (mirrors ``_powerlaw_pad_transform`` in
    ``scripts/study_pk2xi_convergence.py``, the validated reference):

      1. Mask to ``(k_in>0) & (pk_in>0) & (k_in <= pk_k_max)`` —
         truncating below the aliasing/shot-noise-contaminated GLAM
         Nyquist region. Require ≥ 8 surviving points;
      2. Log-uniform resample the surviving band onto ``n_log_grid``
         points;
      3. Fit the low-/high-k power-law slopes by least squares over the
         lowest/highest ``lowk_fit_frac`` / ``highk_fit_frac`` of the
         masked points, power-law-extend both ends by ``pad_decades``
         decades, Gaussian-damp the high-k extension with
         ``k_damp = k[-1]*highk_damp_mult``;
      4. Apply :class:`mcfit.P2xi` with ``lowring=True``;
      5. Restrict to ``r ∈ [r_min_pad, r_max_pad]`` and spline-interpolate
         ``r²ξ`` onto ``r_out``;
      6. Optionally apply a Savitzky–Golay smoothing window
         (``window_length=11, polyorder=3``) on the result —
         off by default (matches the legacy ``smooth_xi=False`` choice
         in ``legacy/cosma/xi_mm.py``).

    Parameters
    ----------
    k_in, pk_in : array_like
        Input wavenumbers (h/Mpc) and power values ((Mpc/h)^3). Must be
        positive and strictly increasing in ``k_in``.
    r_out : array_like
        Evaluation grid for ξ_mm (Mpc/h). Strictly positive.
    pk_k_max : float, default 6.0
        Transform-level truncation (h/Mpc): P(k) is masked to
        ``k <= pk_k_max`` *before* the transform. Distinct from the
        storage-level ``k_max`` that ``PkMMLoader`` applies when parsing
        ``PowerDM.log`` (cached P_mm keeps its full k-range).
    n_log_grid : int, default 2000
        Number of log-k samples for the pre-FFT resample.
    pad_decades : float, default 3.0
        Decades of power-law extension on each side (in log10 k).
    lowk_fit_frac, highk_fit_frac : float, default 0.15
        Fraction of masked points used for the low-/high-k windowed
        least-squares slope fit (a minimum of 4 points each).
    highk_damp_mult : float, default 4.0
        Gaussian damp on the high-k extension uses
        ``k_damp = k[-1] * highk_damp_mult``.
    r_min_pad, r_max_pad : float, default (0.05, 200.0)
        Spline support window in r (Mpc/h). The mcfit raw output covers
        a much wider range; values outside this window are usually
        contaminated by the padding endpoints.
    smooth_xi : bool, default False
        Apply Savitzky–Golay smoothing on the splined output.

    Returns
    -------
    xi_out : (len(r_out),) ndarray
        ξ_mm evaluated at ``r_out``.
    """
    # Lazy imports so that ``halocat.xi_mm_io`` can be imported without
    # mcfit / scipy installed (only the transform needs them).
    import mcfit
    from scipy.interpolate import InterpolatedUnivariateSpline
    from scipy.signal import savgol_filter

    k_in = np.asarray(k_in, dtype=np.float64)
    pk_in = np.asarray(pk_in, dtype=np.float64)
    r_out = np.asarray(r_out, dtype=np.float64)
    if k_in.ndim != 1 or pk_in.shape != k_in.shape:
        raise ValueError(
            f"k_in / pk_in must be 1-D with matching shape; got "
            f"{k_in.shape} and {pk_in.shape}"
        )
    if not np.all(np.diff(k_in) > 0):
        raise ValueError("k_in must be strictly increasing")
    if r_out.ndim != 1 or r_out.size < 1:
        raise ValueError(f"r_out must be 1-D non-empty; got {r_out.shape}")

    # Step 1: mask + k_max truncation
    mask_in = (k_in > 0) & (pk_in > 0) & (k_in <= float(pk_k_max))
    k = k_in[mask_in]
    pk = pk_in[mask_in]
    if k.size < 8:
        raise ValueError(
            f"need at least 8 k samples with k<=pk_k_max; got {k.size}"
        )

    lnk, lnp = np.log(k), np.log(pk)

    # Step 2: log-uniform resample of the masked band
    kg = np.logspace(np.log10(k[0]), np.log10(k[-1]), int(n_log_grid))
    pg = np.exp(np.interp(np.log(kg), lnk, lnp))

    # Step 3: windowed power-law pad + Gaussian damp on the high-k end
    k_pad, pk_pad = _pad_and_damp_pk(
        kg, pg, lnk, lnp, n_k=k.size,
        pad_decades=pad_decades,
        lowk_fit_frac=lowk_fit_frac,
        highk_fit_frac=highk_fit_frac,
        highk_damp_mult=highk_damp_mult,
    )

    # Step 4: mcfit (spherical Bessel l=0 by default)
    with warnings.catch_warnings():
        # mcfit emits a JAX-backend hint and an "input must be log-spaced"
        # warning even when the input is log-spaced (it's an internal
        # check based on first three points — ours always passes by
        # construction). Silence both — they're not actionable.
        warnings.filterwarnings("ignore", message="use backend")
        warnings.filterwarnings("ignore", message="input must be log-spaced")
        r_raw, xi_raw = mcfit.P2xi(k_pad, lowring=True)(pk_pad, extrap=False)

    # Step 5: spline r²ξ on the trusted-r support window
    mask = (r_raw >= r_min_pad) & (r_raw <= r_max_pad)
    if mask.sum() < 4:
        raise RuntimeError(
            f"mcfit produced too few support points in "
            f"[{r_min_pad}, {r_max_pad}] Mpc/h "
            f"(got {int(mask.sum())}); widen r_min_pad / r_max_pad"
        )
    spline = InterpolatedUnivariateSpline(r_raw[mask],
                                           r_raw[mask] ** 2 * xi_raw[mask],
                                           k=3)
    r2xi_out = spline(r_out)

    # Step 6: optional smoothing
    if smooth_xi:
        if r_out.size < 11:
            raise ValueError(
                f"smooth_xi=True requires r_out.size >= 11 "
                f"(savgol window_length); got {r_out.size}"
            )
        r2xi_out = savgol_filter(r2xi_out, window_length=11, polyorder=3)

    return r2xi_out / r_out ** 2

