"""Frozen-seed de-bias: an opt-out calibration layer applied at predict time.

The 64-model design re-uses the same five IC seeds, so every emulator
trained on the design means inherits one coherent cosmic-variance
realisation (the "frozen-seed offset", ~1-4 per cent at low k / large r,
invisible to design-internal gates). The 100-box fiducial suites measure
that offset directly; a per-column correction calibrated on the
independent-seed boxes removes it (validated split-sample 2026-07-02:
xi_mm [30,60] window hold-out 3.3 -> 0.5 per cent with cross-gravity
transfer; velocity moments hold-out chi 2.0-3.0 -> 0.77-1.25).

Deployment contract
-------------------
- The correction lives on the artifact object as ``seed_debias_`` (a plain
  dict, also mirrored into ``meta.json``); artifacts without the attribute
  are untouched no-ops, so old pickles and un-calibrated properties are
  bit-identical.
- It is applied at the END of the concrete artifact's ``predict`` — after
  any analytic baseline or cross-gravity boost composition — so it acts
  exactly once, on the delivered statistic.
- A cross-gravity boost therefore evaluates its embedded base artifact
  through :func:`call_frozen_seed`, never ``base.predict`` directly: the
  base contributes its FROZEN-SEED value and only the composed statistic
  is corrected. Calling the base plainly would apply the correction twice
  whenever the base carries a block of its own.
- ``predict(..., seed_debias=None)`` follows the block's ``default_on``;
  ``True``/``False`` override per call. Design-internal gate harnesses,
  which compare against frozen-seed measurements, must pass ``False``.

Block schema (``seed_debias_``)::

    {"version": 1|2, "mode": "multiplicative"|"additive",
     "correction": [Nc floats],      # eps (divide) | delta (subtract)
     "correction_sem": [Nc floats],  # calibration-noise 1-sigma
     "default_on": bool, "date": "...", "calibration": "...",
     "validation": {...}, "note": "...",
     "theta_term": {"kind": "...", ...}}   # version 2 only, optional

Version 2 (2026-09-04) adds an optional θ-DEPENDENT additive term that
is subtracted BEFORE the per-column correction: ``mean -> (mean -
T(θ)) / eps``. The per-column vector cannot carry a frozen-seed offset
whose size and shape change with cosmology — the large-scale ξ_mm
offset is one (it is a fixed set of phases imprinted on P_lin(k; θ),
so its r-space image scales and shifts with θ; a fixed vector was
wrong by up to ±60 per cent of itself at the design edges). The term
is evaluated by a registered kind (``_THETA_TERM_KINDS``) from the
spec stored in the block, so the block stays a plain, serialisable
dict; callers that own such a block must pass ``theta`` and
``theta_keys`` to :func:`apply` / :func:`apply_cov`, and a block that
needs them is refused rather than silently served half-corrected.

Error propagation: multiplicative Var[m/e] ~ (Var_m + (m sem/e)^2)/e^2;
additive Var[m-d] ~ Var_m + sem_d^2 (the delta method, calibration noise
treated as independent of the GP variance). A θ-term's calibration
noise ``sem_T`` (per column) enters as ``Var_m + sem_T^2`` before the
per-column step.
"""

from __future__ import annotations

import inspect

import numpy as np

_MODES = ("multiplicative", "additive")

#: θ-dependent term evaluators, ``kind -> (module, function)``; resolved
#: lazily so this module never imports a property. Each function takes
#: ``(spec, theta, theta_keys)`` and returns ``(term (m, Nc), sem (Nc,) |
#: None)`` — ``theta`` in the CALLER's key order, ``spec`` the block's
#: ``theta_term`` dict.
_THETA_TERM_KINDS = {
    "xi_mm_pk_kernel_v1": ("haloemu.properties.xi_mm", "seed_kernel_term"),
}


def get_block(obj):
    """The artifact's seed-debias block, or None (no-op) if absent."""
    block = getattr(obj, "seed_debias_", None)
    if block is None:
        return None
    mode = block.get("mode")
    if mode not in _MODES:
        raise ValueError(f"seed_debias_ block has unknown mode {mode!r}")
    spec = block.get("theta_term")
    if spec is not None and spec.get("kind") not in _THETA_TERM_KINDS:
        raise ValueError(
            f"seed_debias_ block has unknown theta_term kind "
            f"{spec.get('kind')!r}")
    return block


def has_theta_term(block) -> bool:
    """Whether the block carries a θ-dependent term (version 2)."""
    return block is not None and block.get("theta_term") is not None


def theta_term(block, theta, theta_keys):
    """Evaluate the block's θ-dependent term: ``(term (m, Nc), sem)``.

    Returns ``(None, None)`` when the block has no such term. Raises
    ``TypeError`` when it has one and the caller supplied no θ — the
    per-column step alone would serve a half-corrected statistic.
    """
    spec = None if block is None else block.get("theta_term")
    if spec is None:
        return None, None
    if theta is None or theta_keys is None:
        raise TypeError(
            "seed_debias block carries a theta_term but the caller passed "
            "no theta/theta_keys; every artifact that owns a version-2 "
            "block must forward them to debias.apply/apply_cov")
    kind = spec.get("kind")
    try:
        mod_name, fn_name = _THETA_TERM_KINDS[kind]
    except KeyError:
        raise ValueError(f"unknown seed_debias theta_term kind {kind!r}")
    import importlib
    fn = getattr(importlib.import_module(mod_name), fn_name)
    term, sem = fn(spec, theta, tuple(theta_keys))
    term = np.atleast_2d(np.asarray(term, dtype=np.float64))
    if sem is not None:
        sem = np.nan_to_num(np.asarray(sem, dtype=np.float64), nan=0.0)
    return term, sem


def is_enabled(block, enabled=None) -> bool:
    """Resolve the per-call switch against the block default."""
    if block is None:
        return False
    return bool(block.get("default_on", True)) if enabled is None \
        else bool(enabled)


def _accepts_seed_debias(fn) -> bool:
    """Whether ``fn`` takes a ``seed_debias`` keyword (or ``**kwargs``)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):          # unintrospectable callable
        return False
    if "seed_debias" in sig.parameters:
        return True
    return any(p.kind is inspect.Parameter.VAR_KEYWORD
               for p in sig.parameters.values())


def call_frozen_seed(artifact, method: str, *args, **kw):
    """Call ``artifact.<method>`` on the FROZEN-SEED convention.

    The single place a cross-gravity boost is allowed to evaluate its base
    artifact. Boost GPs are trained on seed-paired columns, so the
    composition must reproduce the frozen-seed target of the base gravity;
    the composing artifact's OWN block then corrects the delivered
    statistic exactly once, as the module contract above requires. A base
    that de-biased itself here would be corrected twice — up to the block's
    ``max_abs_correction`` on the base term.

    Artifacts with no block are called unchanged. An artifact that carries
    a block but cannot be told to skip it is refused rather than silently
    double-corrected.
    """
    fn = getattr(artifact, method)
    if _accepts_seed_debias(fn):
        return fn(*args, seed_debias=False, **kw)
    if get_block(artifact) is not None:
        raise TypeError(
            f"{type(artifact).__name__}.{method}() carries a seed_debias "
            f"block but does not accept seed_debias=; composing it would "
            f"apply the frozen-seed correction twice")
    return fn(*args, **kw)


def _arrays(block):
    c = np.asarray(block["correction"], dtype=np.float64)
    s = np.nan_to_num(np.asarray(block.get("correction_sem", 0.0),
                                 dtype=np.float64), nan=0.0)
    return c, np.broadcast_to(s, c.shape)


def _subtract_theta_term(block, mean, var, theta, theta_keys):
    """Apply the version-2 θ-term (if any) to ``mean``/``var``."""
    term, tsem = theta_term(block, theta, theta_keys)
    if term is None:
        return mean, var
    if term.shape[-1] != mean.shape[-1]:
        raise ValueError(
            f"seed_debias theta_term has {term.shape[-1]} columns; "
            f"prediction has {mean.shape[-1]}")
    if term.shape[0] not in (1, mean.shape[0]):
        raise ValueError(
            f"seed_debias theta_term rows ({term.shape[0]}) do not match "
            f"the prediction rows ({mean.shape[0]})")
    mean = mean - term
    if var is not None and tsem is not None:
        var = np.asarray(var, dtype=np.float64) + tsem ** 2
    return mean, var


def apply(block, mean, var=None, *, enabled=None, theta=None,
          theta_keys=None):
    """De-bias a flat prediction ``mean (m, Nc)`` (+ optional ``var``).

    Returns ``(mean, var)`` unchanged when the block is absent/disabled.
    ``theta``/``theta_keys`` (the caller's raw θ and its key order) are
    required by, and only by, blocks carrying a ``theta_term``.
    """
    if not is_enabled(block, enabled):
        return mean, var
    if block["mode"] not in _MODES:
        raise ValueError(f"seed_debias block has unknown mode "
                         f"{block['mode']!r}")
    c, s = _arrays(block)
    mean = np.asarray(mean, dtype=np.float64)
    flat = mean.ndim == 1                  # callers pass (Nc,) or (m, Nc)
    mean = np.atleast_2d(mean)
    if c.shape[0] != mean.shape[-1]:
        raise ValueError(
            f"seed_debias correction has {c.shape[0]} columns; "
            f"prediction has {mean.shape[-1]}")
    if var is not None:
        var = np.atleast_2d(np.asarray(var, dtype=np.float64))
    mean, var = _subtract_theta_term(block, mean, var, theta, theta_keys)
    if block["mode"] == "multiplicative":
        out = mean / c
        if var is not None:
            var = (var + (mean * s / c) ** 2) / c ** 2
    else:
        out = mean - c
        if var is not None:
            var = var + s ** 2
    d, ds = _residual(block)
    if d is not None:
        out = out - d
        if var is not None:
            var = var + ds ** 2
    if flat:
        out = out[0]
        var = None if var is None else var[0]
    return out, var


def _residual(block):
    """The optional ``fiducial_residual`` field: ``(delta, delta_sem)`` per
    column when present and switched on, else ``(None, None)``.

    Version-2 option (2026-09-04, evaluated, NOT deployed by default): a
    θ-independent additive vector subtracted AFTER the per-column step,
    calibrated as the smoothed residual of the corrected emulator against
    the 95-box fiducial mean where the multiplicative step is inactive.
    It matches the fiducial realisation rather than a seed effect, so it
    is kept separately switchable (``"on"``) and documented as such.
    """
    fr = None if block is None else block.get("fiducial_residual")
    if fr is None or not bool(fr.get("on", True)):
        return None, None
    d = np.asarray(fr["delta"], dtype=np.float64)
    ds = np.nan_to_num(np.asarray(fr.get("delta_sem", 0.0), dtype=np.float64),
                       nan=0.0)
    return d, np.broadcast_to(ds, d.shape)


def apply_cov(block, mean, cov, *, enabled=None, theta=None,
              theta_keys=None):
    """De-bias a full covariance ``(m, Nc, Nc)`` consistently with `apply`.

    Multiplicative: Cov -> Cov / outer(eps, eps) plus the (diagonal)
    calibration-noise term; additive: Cov + diag(sem^2). ``mean`` is the
    UNCORRECTED prediction (the multiplicative noise term needs it); a
    θ-term's calibration noise is added to the diagonal first.
    """
    if not is_enabled(block, enabled):
        return cov
    c, s = _arrays(block)
    cov = np.array(cov, dtype=np.float64, copy=True)
    mean = np.atleast_2d(np.asarray(mean, dtype=np.float64))
    term, tsem = theta_term(block, theta, theta_keys)
    ii = np.arange(c.shape[0])
    if term is not None:
        mean = mean - term
        if tsem is not None:
            cov[:, ii, ii] += tsem ** 2
    if block["mode"] == "multiplicative":
        out = cov / (c[None, :, None] * c[None, None, :])
        diag = (mean * s / c) ** 2 / c ** 2                  # (m, Nc)
    else:
        out = cov
        diag = np.broadcast_to(s ** 2, mean.shape)
    out[:, ii, ii] += diag
    d, ds = _residual(block)
    if d is not None:
        out[:, ii, ii] += ds ** 2
    return out


def summary(block) -> dict:
    """Compact block summary for meta.json / manifest (no bulk arrays)."""
    if block is None:
        return {}
    c, s = _arrays(block)
    off = np.abs(c - 1.0) if block["mode"] == "multiplicative" \
        else np.abs(c)
    out = {"version": int(block.get("version", 1)),
           "mode": block["mode"], "default_on": block["default_on"],
           "date": block.get("date"), "calibration": block.get("calibration"),
           "n_columns": int(c.size),
           "n_corrected": int(np.count_nonzero(off > 0)),
           "max_abs_correction": float(off.max()),
           "median_sem": float(np.median(s[s > 0])) if np.any(s > 0)
           else 0.0,
           "validation": block.get("validation", {}),
           "note": block.get("note", "")}
    spec = block.get("theta_term")
    if spec is not None:
        # compact: the bulk arrays stay in the block, not the manifest
        out["theta_term"] = {
            k: v for k, v in spec.items()
            if not isinstance(v, (list, tuple, np.ndarray))}
        out["theta_term"]["n_k"] = int(len(spec.get("k", ())))
    fr = block.get("fiducial_residual")
    if fr is not None:
        d = np.asarray(fr["delta"], dtype=np.float64)
        out["fiducial_residual"] = {
            k: v for k, v in fr.items()
            if not isinstance(v, (list, tuple, np.ndarray))}
        out["fiducial_residual"]["n_corrected"] = int(np.count_nonzero(d))
        out["fiducial_residual"]["max_abs_delta"] = float(np.abs(d).max())
    return out
