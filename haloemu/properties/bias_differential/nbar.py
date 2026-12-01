"""Cumulative number density n̄(>log10M; θ) for the b_diff inversion.

**Default source: the in-suite strict ``hmf`` artifact** (registry key
``hmf/<gravity>/z<z>``), adopted by user instruction on 2026-09-09.
Strict abundances delegate to the artifact's guarded mass prediction and
remain within its retained native support. No Schechter tail is added to a
cleaned HMF. n̄ is treated as deterministic/noiseless; only its *shape* enters
b(x) (a constant rescaling cancels in dB/dn̄). The earlier freyja→HMF swap
comparison describes historical raw artifacts, not this strict adoption.

For an explicitly retained historical raw artifact, log10 n̄(>x) is interpolated with a
monotone PCHIP. Above the trained cap (12.5–14.7 at z=0.25, set by the
min-count trim), the tail is extended with the **generalised Schechter
form** used in Section 4.1.3 of Ruan et al. (2026),

``n(>M) = phi_* (M/M1)^(-alpha) exp[-(M/M2)^beta]``.

The redundant normalisation parameters are replaced by the emulated abundance
at the cap and ``q0=(M0/M2)^beta``. This gives an exactly continuous tail,

``n(>M)/n(>M0) = (M/M0)^(-alpha)
                  exp{-q0[(M/M0)^beta - 1]}``,

whose positive shape parameters enforce a decreasing, exponentially steepening
rare-halo tail. The shape is fitted in log abundance to the complete trusted
HMF grid; no extrapolated point enters the fit. The fixed 0.5-dex extension is
flagged ``extrapolated`` by the driver.

``source="freyja"`` keeps the previous external route available for
cross-checks only (freyja expects θ = ``[Om0, h, S8, ns]``; reordered here).
"""

from __future__ import annotations

import os
import sys
import threading

import numpy as np

from haloemu.core import memo

FREYJA_ROOT = os.environ.get(
    "FREYJA_ROOT", "<data>/freyja_codex/freyja")

#: minimum number of trusted points required for the Schechter-shape fit
#: (kept under its historical name for analysis-script compatibility)
TAIL_FIT_POINTS = 6
#: fixed, artifact-level supported extension beyond the trained upper edge
MAX_HMF_TAIL_SPAN_LOG10M = 0.5
#: v1 used freyja; v2 used the in-suite HMF with a quadratic log tail;
#: v3 replaces that tail with the anchored generalised Schechter form;
#: v4 delegates strict/exact bounded artifacts without adding a raw tail.
NBAR_ROUTE_VERSION = 4

_LN10 = np.log(10.0)
_SCHECHTER_LOWER = np.array([0.0, np.log(1.0e-4), 0.02])
_SCHECHTER_UPPER = np.array([5.0, np.log(100.0), 4.0])
_SCHECHTER_START = np.array([1.0, np.log(1.0), 0.5])

_TAIL_CACHE_LOCK = threading.RLock()
_TAIL_CACHE_ATTR = "_haloemu_hmf_tail_validation"

_HMF_ARTIFACTS: dict = {}
_FREYJA = None


def _bounded_hmf_cleaning(art):
    """Return a cleaned route only when its bounded contract is explicit."""
    meta = getattr(art, "meta", {})
    label = meta.get("default_cleaning", meta.get("cleaning"))
    if label in ("strict", "exact"):
        if meta.get("bounded_log10M_upper_inclusive") != 15.5:
            raise ValueError("cleaned HMF requires an explicit bounded estimator")
        if not callable(getattr(art, "predict_mass", None)):
            raise ValueError("cleaned HMF requires guarded mass prediction")
        return label
    return None


def _validate_hmf_tail_artifact(art):
    """Validate and cache the request-independent HMF tail contract."""
    cleaning = _bounded_hmf_cleaning(art)
    if cleaning is not None:
        grid = np.asarray(art.coord, dtype=np.float64)
        if grid.ndim != 1 or grid.size < 2 or not np.isfinite(grid).all() or np.any(np.diff(grid) <= 0):
            raise ValueError("bounded HMF coordinate must be finite and increasing")
        return {"route_version": NBAR_ROUTE_VERSION, "route": "bounded-native",
                "tail_model_version": None, "grid": grid.copy(),
                "trained_max": float(grid[-1]), "tail_max": float(grid[-1]),
                "cleaning": cleaning, "bounded": True, "curves": {}}
    with _TAIL_CACHE_LOCK:
        cached = getattr(art, _TAIL_CACHE_ATTR, None)
        if (cached is not None
                and cached.get("route_version") == NBAR_ROUTE_VERSION):
            return cached
        grid = np.asarray(art.coord, dtype=np.float64)
        if (grid.ndim != 1 or grid.size < TAIL_FIT_POINTS
                or not np.all(np.isfinite(grid))
                or np.any(np.diff(grid) <= 0.0)):
            raise ValueError(
                "hmf artifact coordinate must be finite, increasing, and "
                f"contain at least {TAIL_FIT_POINTS} points"
            )
        spec = {
            "route_version": NBAR_ROUTE_VERSION,
            "route": "historical-schechter",
            "tail_model_version": 3,
            "grid": grid.copy(),
            "trained_max": float(grid[-1]),
            "tail_max": float(grid[-1] + MAX_HMF_TAIL_SPAN_LOG10M),
            "curves": {},
        }
        try:
            setattr(art, _TAIL_CACHE_ATTR, spec)
        except (AttributeError, TypeError):
            pass
        return spec


def _log10_schechter_anchored(log10m, log10m0, log10n0, parameters):
    """Anchored form equivalent to Eq. (45) of Ruan et al. (2026).

    ``parameters = (alpha, log_q0, beta)`` and ``q0=(M0/M2)^beta``.
    Working with ``log_q0`` keeps the characteristic cutoff scale positive.
    """
    alpha, log_q0, beta = np.asarray(parameters, dtype=np.float64)
    dx = np.asarray(log10m, dtype=np.float64) - float(log10m0)
    q0 = np.exp(log_q0)
    cutoff_change = q0 * np.expm1(_LN10 * beta * dx) / _LN10
    return float(log10n0) - alpha * dx - cutoff_change


def _tail_parameters(art, spec, logn):
    """Fit/cache one curve's Schechter shape and validate its fixed span."""
    grid = spec["grid"]
    logn = np.asarray(logn, dtype=np.float64)
    key = logn.tobytes()
    with _TAIL_CACHE_LOCK:
        verdict = spec["curves"].get(key)
    if verdict is None:
        error = None
        parameters = np.full(3, np.nan, dtype=np.float64)
        if logn.shape != grid.shape or not np.all(np.isfinite(logn)):
            error = "hmf artifact log abundance must be finite on its grid"
        else:
            from scipy.optimize import least_squares

            log10m0 = float(grid[-1])
            log10n0 = float(logn[-1])

            def residual(candidate):
                return _log10_schechter_anchored(
                    grid, log10m0, log10n0, candidate
                ) - logn

            # The positive-parameter objective has one recovered basin over
            # all 262 released design/fiducial curves (LCDM/fRn1, z=0/0.25).
            # A six-start audit changed the supported tail by <4e-8 dex, so a
            # single deterministic start avoids inference-time overhead.
            result = least_squares(
                residual,
                _SCHECHTER_START,
                bounds=(_SCHECHTER_LOWER, _SCHECHTER_UPPER),
                max_nfev=10_000,
                ftol=1.0e-11,
                xtol=1.0e-11,
                gtol=1.0e-11,
            )
            if not result.success:
                error = "generalised-Schechter HMF tail fit did not converge"
            else:
                parameters = np.asarray(result.x, dtype=np.float64)
                sample = np.linspace(log10m0, spec["tail_max"], 65)
                log_tail = _log10_schechter_anchored(
                    sample, log10m0, log10n0, parameters
                )
                alpha, log_q0, beta = parameters
                slope = -alpha - np.exp(log_q0) * beta * np.exp(
                    _LN10 * beta * (sample - log10m0)
                )
                if (not np.all(np.isfinite(parameters))
                        or not np.all(np.isfinite(log_tail))
                        or not np.all(np.isfinite(slope))
                        or np.any(slope >= 0.0)
                        or np.any(np.diff(log_tail) >= 0.0)):
                    error = (
                        "generalised-Schechter HMF tail is not finite and "
                        "strictly decreasing across its fixed "
                        f"{MAX_HMF_TAIL_SPAN_LOG10M:g}-dex support"
                    )
        verdict = (parameters, error)
        with _TAIL_CACHE_LOCK:
            spec["curves"][key] = verdict
    parameters, error = verdict
    if error is not None:
        raise ValueError(error)
    return np.asarray(parameters, dtype=np.float64)

# ---------------------------------------------------------------------------
# in-suite hmf route (default)
# ---------------------------------------------------------------------------


def _hmf_artifact(gravity: str, redshift: float):
    key = (gravity, round(float(redshift), 4))
    if key not in _HMF_ARTIFACTS:
        from haloemu.registry import Registry
        artifact = Registry().load("hmf", gravity, redshift)
        _validate_hmf_tail_artifact(artifact)
        _HMF_ARTIFACTS[key] = artifact
    return _HMF_ARTIFACTS[key]


@memo.memoized
def nbar_from_hmf_artifact(art, theta, log10M):
    """n̄ from a loaded HMF, respecting its cleaning and mass-support contract.

    Strict/exact artifacts serve only their guarded native mass interval.
    Historical raw artifacts retain their validated tail continuation.
    ``theta`` follows the artifact's ``theta_keys`` order.
    """
    x = np.atleast_1d(np.asarray(log10M, dtype=np.float64))
    spec = _validate_hmf_tail_artifact(art)
    if spec.get("bounded"):
        values = np.asarray(art.predict_mass(
            theta, x, cleaning=spec["cleaning"], extrapolate=False), dtype=np.float64)
        if values.size != x.size:
            raise ValueError("nbar requires exactly one cosmology")
        return values.reshape(x.shape)
    grid = spec["grid"]
    n_grid = np.asarray(art.predict(theta), dtype=np.float64)[0]
    if not np.all(np.isfinite(n_grid) & (n_grid > 0.0)):
        raise ValueError("hmf artifact predicted non-finite or non-positive n(>M)")
    logn = np.log10(n_grid)

    lo, hi = grid[0], grid[-1]
    if x.max() > spec["tail_max"] + 1e-9:
        raise ValueError(
            f"requested log10M={x.max():.3f} above the fixed HMF tail "
            f"support [{lo:.2f}, {spec['tail_max']:.2f}]"
        )
    if x.min() < lo - 1e-9:
        raise ValueError(
            f"requested log10M={x.min():.3f} below the hmf artifact "
            f"support [{lo:.2f}, {hi:.2f}]")

    from scipy.interpolate import PchipInterpolator
    interp = PchipInterpolator(grid, logn)

    out = np.empty_like(x)
    inr = x <= hi + 1e-9
    out[inr] = interp(np.clip(x[inr], lo, hi))

    oor = ~inr
    if oor.any():
        # Fit lazily, but validate at the fixed endpoint rather than at the
        # largest value in this particular request. The verdict is then
        # cached for every later request of the same predicted curve.
        parameters = _tail_parameters(art, spec, logn)
        out[oor] = _log10_schechter_anchored(
            x[oor], hi, logn[-1], parameters
        )

    return 10.0 ** out


# ---------------------------------------------------------------------------
# freyja route (cross-check only)
# ---------------------------------------------------------------------------


def _freyja_emulator():
    global _FREYJA
    if _FREYJA is None:
        if FREYJA_ROOT not in sys.path:
            sys.path.insert(0, FREYJA_ROOT)
        from freyja.emulators.halo_mass_function import HMFEmulator
        _FREYJA = HMFEmulator()
    return _FREYJA


def _nbar_freyja(theta, theta_keys, log10M):
    """freyja's cumulative HMF (z=0.25 checkpoint only) — cross-checks."""
    vals = np.asarray(theta, dtype=np.float64).reshape(-1)
    d = {k: float(v) for k, v in zip(theta_keys, vals)}
    cp = np.array([d["Omega_m"], d["h"], d["S_8"], d["n_s"]], dtype=np.float64)
    return np.asarray(_freyja_emulator().cumulative_hmf(
        cp, np.asarray(log10M, dtype=np.float64)), dtype=np.float64)


# ---------------------------------------------------------------------------
# public entry point
# ---------------------------------------------------------------------------


def nbar_cumulative(theta, theta_keys, log10M, *, gravity: str,
                    redshift: float, source: str = "hmf",
                    hmf_artifact=None):
    """n̄(>log10M; θ) in ``(Mpc/h)^-3``. ``theta`` raw, in ``theta_keys`` order.

    ``source="hmf"`` (default): the in-suite registry artifact for
    ``(gravity, redshift)`` — pass ``hmf_artifact`` to supply it directly
    (the registry's derived-dispatch does this); otherwise it is loaded
    (and cached) from the default registry.
    ``source="freyja"``: the legacy external route, for cross-checks.
    """
    if source == "freyja":
        return _nbar_freyja(theta, theta_keys, log10M)
    if source != "hmf":
        raise ValueError(f"unknown nbar source {source!r}")
    art = hmf_artifact if hmf_artifact is not None else _hmf_artifact(
        gravity, redshift)
    if tuple(art.theta_keys) != tuple(theta_keys):
        raise ValueError(
            f"theta_keys mismatch: caller {tuple(theta_keys)} vs hmf "
            f"artifact {tuple(art.theta_keys)}")
    return nbar_from_hmf_artifact(art, theta, log10M)
