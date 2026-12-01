"""Guarded high-mass continuation of cumulative bias ``b(>M)``.

The emulator is trained up to ``logM_max`` (14.0 by default — higher
cumulative thresholds are too shot-noise-dominated to measure cleanly). For
LCDM, predictions above that cap use an *empirical cumulative-bias
continuation* in the basis of the Tinker et al. (2010) differential-bias
formula. This is deliberately not called the Tinker prediction for ``b(>M)``:
a literal cumulative Tinker prediction would require an HMF-weighted integral
of differential bias. The basis normalizations are fitted non-negatively and
the anchored continuation is accepted only when it stays finite, positive,
and monotone. Otherwise a local positive power-law continuation in peak
height is used. A parameter schema containing ``logf_R0`` is modified
gravity; without measured screening information, its public support ends at
the trained edge and this continuation is not exposed.

The Tinker form and frozen shape parameters follow
``freyja/emulators/halo_linear_bias.py::fit_tinker_halo_bias``; here
ν = δ_c/σ(M) is taken from this package's own peak-height pipeline
(:mod:`.peak_height`) so it is consistent with the way the emulator was
trained, rather than re-deriving σ(M) with a different convention.

In-range target masses use shape-preserving interpolation. The narrow lower
consumer margin is continued with a positive local power law in peak height,
and supported LCDM high masses use the guarded Tinker-basis continuation.
"""

from __future__ import annotations

import numpy as np

from .peak_height import nu_matrix_theta

DELTA_C = 1.686
# Frozen Tinker-2010 shape parameters (freyja TINKER_FIXED_PARAMS).
TINKER_FIXED = {"a": 0.132, "b": 1.5, "c": 2.4}
#: Public ceiling of the empirical high-mass continuation, both gravities.
#: LCDM: the Tinker (2010) form fitted to the emulated curve, validated on
#: the 100 fiducial realisations (within the noise to 10^14.25, 1.4 per
#: cent low over 10^14.55-14.85). fRn1 (served since 2026-10-09, screened
#: scheme since the same day): the LCDM emulator's continuation at the
#: GR background parameters, times the f(R)/LCDM ratio of the two trained
#: emulators at the edge, times the ratio of the Tinker (2010) bias
#: (Tinker 2008 weighted) at the screened peak height to that at the LCDM
#: peak height, normalised at the edge (:func:`screened_bias_ratio`). The
#: screened peak height is the one of the released f(R) mass-function
#: reference (Li & Hu 2011 form; haloemu.properties.hmf_fr_reference) with
#: the screening numbers of the fRn1 mass-function fit of 2026-10-03, stored in
#: the metadata of b_cum/fRn1 (they do not follow later mass-function retrains).
#: Against the 100 realisations of the F5 and F6 fiducials it is low by
#: 0.5 and 0.9 per cent (F5) and 0.9 and 2.0 per cent (F6) over
#: 10^14.05-14.5 and 10^14.55-14.9 (analysis/bias_fr_continuation_20261008_v1).
MAX_EXTRAPOLATED_LOG10M = 15.0
#: Existing differential-bin consumers require the edge at log10M=12.5.
MIN_EXTRAPOLATED_LOG10M = 12.5


def max_extrapolated_log10m(theta_keys, trained_max):
    """Return the public upper mass limit: the same continuation ceiling in
    every gravity (``theta_keys`` is kept for the callers' signature).

    Until 2026-10-09 a parameter schema containing logf_R0 ended its public
    reach at the trained edge; the fixed-density chain always evaluated the
    continuation to 15.0 internally.
    """
    del theta_keys
    return max(float(trained_max), MAX_EXTRAPOLATED_LOG10M)


# ---------------------------------------------------------------------------
# The screened f(R) scheme
# ---------------------------------------------------------------------------
_SCREENED_GRID_STEP = 0.02
_SCREENED_GRID = (12.5, 15.5)
_cache: dict = {}


def _lcdm_bcum(z):
    """The released LCDM cumulative-bias emulator at redshift ``z``."""
    key = ("lcdm_bcum", round(float(z), 4))
    if key not in _cache:
        from haloemu.registry import Registry
        _cache[key] = Registry().load("b_cum", "LCDM", float(z))
    return _cache[key]


#: the metadata block of ``b_cum/fRn1`` that holds the screening numbers of the continuation
SCREENING_BLOCK = "screened_continuation_screening_numbers"


def screening_numbers(z):
    """The five screening numbers (log10 M_0, p, q, beta, A) of the screened
    f(R) continuation at redshift ``z``.

    They are the numbers the continuation was released and validated with
    (those of the fRn1 mass-function fit of 2026-10-03), stored in the
    metadata of ``b_cum/fRn1`` itself; the continuation does not follow later
    retrains of the fRn1 mass function (decision D1.5 of 2026-10-24). A
    ``b_cum/fRn1`` metadata file without the block is refused.
    """
    key = ("screening", round(float(z), 4))
    if key not in _cache:
        import json
        from haloemu.registry import meta_path
        with open(meta_path("b_cum", "fRn1", float(z)), "r") as fh:
            meta = json.load(fh)
        block = meta.get(SCREENING_BLOCK)
        if not isinstance(block, dict) or "values" not in block:
            raise RuntimeError(f"b_cum/fRn1 at z={float(z):g} stores no screening numbers ({SCREENING_BLOCK}); the "
                               "screened f(R) continuation is not served without them")
        values = block["values"]
        if len(values) != 5 or not np.all(np.isfinite(values)):
            raise RuntimeError(f"b_cum/fRn1 at z={float(z):g}: the stored screening numbers are not five finite numbers")
        _cache[key] = tuple(float(v) for v in values)
    return _cache[key]


def _tinker10_universal(nu):
    """Tinker et al. (2010) bias at Delta = 200 (mean density)."""
    y = np.log10(200.0)
    A = 1.0 + 0.24 * y * np.exp(-(4.0 / y) ** 4)
    a = 0.44 * y - 0.88
    B, b = 0.183, 1.5
    C = 0.019 + 0.107 * y + 0.19 * np.exp(-(4.0 / y) ** 4)
    c = 2.4
    return tinker10_bias(nu, A, a, B, b, C, c)


def _cumulative_tinker_bias(table, sigma):
    """b(>M) from the Tinker (2010) bias weighted by the Tinker (2008)
    multiplicity, on the grid of a mass-function reference table."""
    from haloemu.properties import hmf_reference as ref
    om = float(table.theta[0])
    slope = -np.gradient(np.log(sigma), np.log(table.mass))
    dndlnm = ref.tinker08_multiplicity(sigma, om, table.z) * ref.RHO_CRIT * om / table.mass * slope
    bias = _tinker10_universal(DELTA_C / sigma)
    lnm = np.log(table.mass)
    out = np.empty(table.grid.size)
    for i in range(table.grid.size - 1):
        out[i] = np.trapezoid((dndlnm * bias)[i:], lnm[i:]) / np.trapezoid(dndlnm[i:], lnm[i:])
    out[-1] = bias[-1]
    return out


def screened_bias_ratio(theta, theta_keys, z, log10M):
    """b_fR(>M) / b_LCDM(>M) of the screened peak height at ``log10M``.

    The variance interpolates between the linear f(R) value (unscreened)
    and the LCDM value (screened) across the chameleon threshold mass, as
    in Li & Hu (2011): sigma_eff = sigma_LCDM [1 + A eps(M) S(M)],
    S = 1 / (1 + (M / M_th)^beta), with the screening numbers stored with
    b_cum/fRn1 (:func:`screening_numbers`); the bias is the Tinker (2010)
    form weighted by the Tinker (2008) multiplicity. Cached per cosmology.
    """
    theta = np.asarray(theta, dtype=np.float64).reshape(-1)
    keys = tuple(theta_keys)
    order = [keys.index(k) for k in ("Omega_m", "h", "n_s", "S_8", "logf_R0")]
    th5 = theta[order]
    key = ("ratio", tuple(np.round(th5, 12)), round(float(z), 4))
    if key not in _cache:
        from haloemu.properties import hmf_fr_reference as fr
        scr = screening_numbers(z)
        grid = np.round(np.arange(_SCREENED_GRID[0], _SCREENED_GRID[1] + 1e-9, _SCREENED_GRID_STEP), 2)
        table = fr.ReferenceTable(th5, float(z), grid)
        factor = scr[4] / (1.0 + 10.0 ** (scr[3] * (table.grid - float(table.threshold_mass(scr)))))
        ratio = (_cumulative_tinker_bias(table, table.sigma_lcdm * (1.0 + table.eps * factor))
                 / _cumulative_tinker_bias(table, table.sigma_lcdm))
        if len(_cache) > 64:
            _cache.clear()
        _cache[key] = (table.grid, ratio)
    g, r = _cache[key]
    return np.interp(np.asarray(log10M, dtype=np.float64), g, r)


def _screened_high_tail(thr, b_thr, theta, theta_keys, z, Mt, max_mass):
    """The f(R) continuation above the trained edge ``thr[-1]``: the LCDM
    emulator's continuation at the GR background parameters, times the
    f(R)/LCDM ratio at the edge, times the screened ratio normalised at
    the edge. Continuous at the edge by construction."""
    keys = tuple(theta_keys)
    theta = np.asarray(theta, dtype=np.float64).reshape(-1)
    lcdm = _lcdm_bcum(z)
    th4 = np.asarray([theta[keys.index(k)] for k in lcdm.theta_keys], dtype=np.float64)
    masses = np.concatenate([[float(thr[-1])], np.asarray(Mt, dtype=np.float64)])
    base = np.asarray(lcdm.predict_mass(th4, masses, max_log10m=max_mass), dtype=np.float64)
    if not np.all(np.isfinite(base)) or not np.all(base > 0):
        raise RuntimeError("the LCDM continuation of the screened f(R) scheme is not finite")
    ratio = screened_bias_ratio(theta, keys, z, masses)
    return float(b_thr[-1]) * (base[1:] / base[0]) * (ratio[1:] / ratio[0])


def tinker10_bias(nu, A, a, B, b, C, c):
    """Tinker et al. (2010) halo bias as a function of peak height ν."""
    term1 = 1.0 - A * nu ** a / (nu ** a + DELTA_C ** a)
    return term1 + B * nu ** b + C * nu ** c


def fit_tinker_ABC(nu, bias, p0=(1.0, 0.183, 0.265)):
    """Fit non-negative Tinker-basis normalizations ``(A, B, C)``.

    With the shape exponents frozen the model is linear in ``(A, B, C)``;
    bounded linear least squares is therefore better conditioned than an
    unconstrained nonlinear fit and cannot introduce a negative high-ν
    coefficient. ``p0`` remains in the signature for compatibility.
    """
    del p0
    from scipy.optimize import lsq_linear
    a, b, c = TINKER_FIXED["a"], TINKER_FIXED["b"], TINKER_FIXED["c"]
    nu = np.asarray(nu, dtype=np.float64)
    bias = np.asarray(bias, dtype=np.float64)
    if (nu.ndim != 1 or bias.shape != nu.shape or nu.size < 3
            or not np.all(np.isfinite(nu)) or not np.all(nu > 0)
            or not np.all(np.isfinite(bias)) or not np.all(bias > 0)):
        raise ValueError("Tinker-basis fit needs >=3 finite positive samples")
    design = np.column_stack((
        -nu ** a / (nu ** a + DELTA_C ** a),
        nu ** b,
        nu ** c,
    ))
    result = lsq_linear(design, bias - 1.0, bounds=(0.0, np.inf),
                        lsmr_tol="auto")
    if not result.success or not np.all(np.isfinite(result.x)):
        raise RuntimeError(f"bounded Tinker-basis fit failed: {result.message}")
    return np.asarray(result.x, dtype=np.float64)


def _powerlaw_tail(nu_meas, bias, nu_target):
    """Positive monotone fallback anchored at the upper trained edge."""
    n_fit = min(6, len(nu_meas))
    x = np.log(np.asarray(nu_meas[-n_fit:]) / nu_meas[-1])
    y = np.log(np.asarray(bias[-n_fit:]) / bias[-1])
    denominator = float(np.dot(x, x))
    gamma = 0.0 if denominator <= 0 else float(np.dot(x, y) / denominator)
    gamma = float(np.clip(gamma, 0.0, 8.0))
    ratio = np.asarray(nu_target, dtype=np.float64) / float(nu_meas[-1])
    return float(bias[-1]) * ratio ** gamma


def _powerlaw_lower_margin(nu_meas, bias, nu_target):
    """Positive monotone local continuation below the first trained node."""
    n_fit = min(6, len(nu_meas))
    x = np.log(np.asarray(nu_meas[:n_fit]) / nu_meas[0])
    y = np.log(np.asarray(bias[:n_fit]) / bias[0])
    denominator = float(np.dot(x, x))
    gamma = 0.0 if denominator <= 0 else float(np.dot(x, y) / denominator)
    gamma = float(np.clip(gamma, 0.0, 8.0))
    ratio = np.asarray(nu_target, dtype=np.float64) / float(nu_meas[0])
    return float(bias[0]) * ratio ** gamma


def _guarded_high_tail(nu_meas, bias, nu_target, nu_limit, *, anchor=True):
    """Return a positive monotone anchored tail and fit diagnostics."""
    popt = None
    try:
        popt = fit_tinker_ABC(nu_meas, bias)
        A, B, C = popt
        a, b, c = TINKER_FIXED["a"], TINKER_FIXED["b"], TINKER_FIXED["c"]
        edge_raw = float(tinker10_bias(
            nu_meas[-1], A, a, B, b, C, c))
        if not np.isfinite(edge_raw) or edge_raw <= 1e-12:
            raise FloatingPointError("invalid Tinker-basis anchor")
        scale = float(bias[-1]) / edge_raw if anchor else 1.0
        upper = max(float(nu_limit), float(np.max(nu_target)))
        check_nu = np.geomspace(float(nu_meas[-1]), upper, 256)
        check = scale * tinker10_bias(check_nu, A, a, B, b, C, c)
        tolerance = 1e-10 * max(1.0, float(np.max(np.abs(check))))
        growth_envelope = check[0] * (check_nu / check_nu[0]) ** 8.0
        if (not np.all(np.isfinite(check)) or not np.all(check > 0)
                or np.any(np.diff(check) < -tolerance)
                or np.any(check > growth_envelope * (1.0 + 1e-10))):
            raise FloatingPointError("Tinker-basis tail is not physical")
        values = scale * tinker10_bias(
            np.asarray(nu_target), A, a, B, b, C, c)
        return values, tuple(float(value) for value in popt), "tinker_basis"
    except (ValueError, RuntimeError, FloatingPointError):
        values = _powerlaw_tail(nu_meas, bias, nu_target)
        return values, (None if popt is None else
                        tuple(float(value) for value in popt)), "powerlaw_fallback"


def extend_bcum(thr, b_thr, theta, theta_keys, redshift, x_target, *,
                anchor=True, max_log10m=None):
    """Extend a raw b(>x) vector to ``x_target`` (PCHIP + guarded tail).

    Same logic as :func:`predict_with_extrapolation` but
    operating on an explicit ``(thr, b_thr)`` table — used to push individual
    Monte-Carlo draws of b(>x) through the high-mass extension.

    ``max_log10m=None`` applies the public per-gravity ceiling
    (:func:`max_extrapolated_log10m`). An explicit value evaluates the
    continuation under that frozen ceiling instead — for in-suite
    compositions whose trained companions were calibrated against a
    specific ceiling, never for user-facing mass requests."""
    thr = np.asarray(thr, dtype=np.float64)
    b_thr = np.asarray(b_thr, dtype=np.float64)
    Mt = np.atleast_1d(np.asarray(x_target, dtype=np.float64))
    if Mt.ndim != 1:
        raise ValueError("target log10M values must be one-dimensional")
    if (thr.ndim != 1 or b_thr.shape != thr.shape or thr.size < 3
            or not np.all(np.isfinite(thr)) or np.any(np.diff(thr) <= 0)
            or not np.all(np.isfinite(b_thr)) or not np.all(b_thr > 0)):
        raise ValueError(
            "bias table must be finite, positive, and increasing in mass"
        )
    if not np.all(np.isfinite(Mt)):
        raise ValueError("target log10M values must be finite")
    lo, hi = thr[0], thr[-1]
    max_mass = (max_extrapolated_log10m(theta_keys, hi)
                if max_log10m is None else float(max_log10m))
    if np.any(Mt < MIN_EXTRAPOLATED_LOG10M - 1e-12):
        raise ValueError(
            f"low-mass continuation is limited to log10M>="
            f"{MIN_EXTRAPOLATED_LOG10M:g}"
        )
    if np.any(Mt > max_mass + 1e-12):
        raise ValueError(
            "high-mass continuation is limited to "
            f"log10M<={max_mass:g} for this gravity")
    out = np.empty_like(Mt)
    below = Mt < lo
    if below.any():
        nu_meas = nu_matrix_theta(theta, theta_keys, thr, redshift)[0]
        nu_t = nu_matrix_theta(theta, theta_keys, Mt[below], redshift)[0]
        out[below] = _powerlaw_lower_margin(nu_meas, b_thr, nu_t)
    inr = (Mt >= lo) & (Mt <= hi)
    if inr.any():
        from scipy.interpolate import PchipInterpolator
        out[inr] = PchipInterpolator(thr, b_thr)(Mt[inr])
    above = Mt > hi
    if above.any():
        if "logf_R0" in tuple(theta_keys):
            out[above] = _screened_high_tail(
                thr, b_thr, theta, theta_keys, redshift, Mt[above], max_mass)
        else:
            nu_meas = nu_matrix_theta(theta, theta_keys, thr, redshift)[0]
            nu_t = nu_matrix_theta(theta, theta_keys, Mt[above], redshift)[0]
            nu_limit = nu_matrix_theta(
                theta, theta_keys, [max_mass], redshift)[0, 0]
            out[above], _, _ = _guarded_high_tail(
                nu_meas, b_thr, nu_t, nu_limit, anchor=anchor)
    return out


def _redshift_of(emu):
    z = getattr(emu, "redshift_", None)
    if z is None:
        z = emu.meta.get("redshift")
    return float(z)


def predict_with_extrapolation(emu, theta, log10M_target, *, anchor=True,
                               return_parts=False, max_log10m=None):
    """Predict b(>M) at arbitrary supported mass thresholds.

    Parameters
    ----------
    emu : object with ``.predict(theta) -> (1, Nt)``, ``.thresholds`` (Nt,),
        ``.theta_keys`` and a redshift (``.redshift_`` or ``meta['redshift']``).
        Either :class:`~.peak_emulator.PeakHeightEmulator` or
        :class:`haloemu.core.emulator.SavedEmulator`.
    theta : raw cosmology θ in ``emu.theta_keys`` order, shape ``(d,)`` or
        ``(n_cosmology, d)``.
    log10M_target : array of target log10(M / [M⊙/h]) thresholds.
    anchor : bool
        Rescale the high-mass continuation to match the emulator exactly at
        the trained edge. The public default is continuous.
    return_parts : bool
        Also return fit, branch, and support-mask diagnostics.
    max_log10m : float or None
        ``None`` applies the public per-gravity ceiling
        (:func:`max_extrapolated_log10m`). An explicit value evaluates the
        continuation under that frozen ceiling instead — reserved for
        in-suite compositions whose trained companions were calibrated
        against a specific ceiling (the fixed-number-density bias chain
        froze 15.0 at its 2026-08-14 release), never for user-facing mass
        requests.

    Returns
    -------
    b : (n_target,) or (n_cosmology, n_target) predicted bias. ``log10M``
        inside the trained range uses PCHIP, the narrow lower support margin
        uses a positive local peak-height power law, and higher masses use the
        guarded continuation. A
        one-dimensional ``theta`` preserves the historical return shape.
    """
    theta = np.asarray(theta, dtype=np.float64)
    if theta.ndim == 2:
        if theta.shape[0] == 0:
            raise ValueError("theta batch must contain at least one cosmology")
        if theta.shape[0] == 1:
            # Historical behavior flattened a one-row matrix and returned a
            # one-dimensional curve. Preserve that compatibility while adding
            # true batching for two or more cosmologies.
            return predict_with_extrapolation(
                emu, theta[0], log10M_target, anchor=anchor,
                return_parts=return_parts, max_log10m=max_log10m)
        rows = [predict_with_extrapolation(
            emu, row, log10M_target, anchor=anchor,
            return_parts=return_parts, max_log10m=max_log10m)
            for row in theta]
        if return_parts:
            values, parts = zip(*rows)
            return np.stack(values), {
                "tinker_ABC": [part["tinker_ABC"] for part in parts],
                "tail_model": [part["tail_model"] for part in parts],
                "in_range": parts[0]["in_range"],
                "below_continued": parts[0]["below_continued"],
            }
        return np.stack(rows)
    if theta.ndim != 1:
        raise ValueError(
            "theta must have shape (n_parameters,) or "
            "(n_cosmology, n_parameters)")
    if theta.size != len(emu.theta_keys) or not np.all(np.isfinite(theta)):
        raise ValueError(
            f"theta must contain {len(emu.theta_keys)} finite parameters")
    Mt = np.atleast_1d(np.asarray(log10M_target, dtype=np.float64))
    if Mt.ndim != 1:
        raise ValueError("target log10M values must be one-dimensional")
    thr = np.asarray(emu.thresholds, dtype=np.float64)
    if not np.all(np.isfinite(Mt)):
        raise ValueError("target log10M values must be finite")
    z = _redshift_of(emu)

    b_grid = np.asarray(emu.predict(theta))[0]           # (Nt,) on thr
    if (thr.ndim != 1 or b_grid.shape != thr.shape or thr.size < 3
            or not np.all(np.isfinite(thr)) or np.any(np.diff(thr) <= 0)
            or not np.all(np.isfinite(b_grid)) or not np.all(b_grid > 0)):
        raise ValueError("emulator mass grid/bias must be finite and positive")
    lo, hi = thr[0], thr[-1]
    max_mass = (max_extrapolated_log10m(emu.theta_keys, hi)
                if max_log10m is None else float(max_log10m))
    if np.any(Mt < MIN_EXTRAPOLATED_LOG10M - 1e-12):
        raise ValueError(
            f"low-mass continuation is limited to log10M>="
            f"{MIN_EXTRAPOLATED_LOG10M:g}"
        )
    if np.any(Mt > max_mass + 1e-12):
        raise ValueError(
            "high-mass continuation is limited to "
            f"log10M<={max_mass:g} for this gravity")
    below = Mt < lo
    in_range = (Mt >= lo) & (Mt <= hi)
    out = np.empty_like(Mt)
    if below.any():
        nu_meas = nu_matrix_theta(theta, emu.theta_keys, thr, z)[0]
        nu_tgt = nu_matrix_theta(theta, emu.theta_keys, Mt[below], z)[0]
        out[below] = _powerlaw_lower_margin(nu_meas, b_grid, nu_tgt)

    if in_range.any():
        try:
            from scipy.interpolate import PchipInterpolator
            out[in_range] = PchipInterpolator(thr, b_grid)(Mt[in_range])
        except Exception:                                # noqa: BLE001
            out[in_range] = np.interp(Mt[in_range], thr, b_grid)

    popt = None
    tail_model = None
    above = Mt > hi
    if above.any():
        if "logf_R0" in tuple(emu.theta_keys):
            out[above] = _screened_high_tail(
                thr, b_grid, theta, emu.theta_keys, z, Mt[above], max_mass)
            tail_model = "lcdm_continuation_times_screened_ratio"
        else:
            nu_meas = nu_matrix_theta(theta, emu.theta_keys, thr, z)[0]
            nu_tgt = nu_matrix_theta(theta, emu.theta_keys, Mt[above], z)[0]
            nu_limit = nu_matrix_theta(
                theta, emu.theta_keys, [max_mass], z)[0, 0]
            out[above], popt, tail_model = _guarded_high_tail(
                nu_meas, b_grid, nu_tgt, nu_limit, anchor=anchor)

    if return_parts:
        return out, {
            "tinker_ABC": popt,
            "tail_model": tail_model,
            "in_range": in_range,
            "below_continued": below,
        }
    return out
