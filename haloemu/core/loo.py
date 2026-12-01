"""Corner-excluded leave-one-out: the suite's accuracy harness.

Corners of the design are poor *test* points — holding one out forces the
emulator to extrapolate outside the training box, inflating the error in a way
that says nothing about interpolation quality. They stay in the training set
of every fold and are simply never scored. The metric the suite quotes is the
interior-LOO fractional-error RMS.
"""

from __future__ import annotations

import inspect
import time
from collections.abc import Mapping

import numpy as np


def corner_indices(Xn, *, mode: str = "radius", radius: float = 2.5):
    """Indices of 'corner of parameter space' design points in standardized θ.

    Modes
    -----
    ``"extreme"``
        Any design that attains the min or max of *any* single θ dimension —
        i.e. the points that pin the bounding box faces (the literal corners,
        such as the all-extreme model 1).
    ``"radius"``
        Designs whose Euclidean distance from the (standardized) centroid
        exceeds ``radius``.
    ``"none"``
        Empty set (plain leave-one-out).
    """
    Xn = np.asarray(Xn, dtype=np.float64)
    if mode == "none":
        return np.array([], dtype=int)
    if mode == "radius":
        r = np.linalg.norm(Xn, axis=1)
        return np.where(r > radius)[0]
    if mode == "extreme":
        idx: set[int] = set()
        for j in range(Xn.shape[1]):
            idx.add(int(np.argmin(Xn[:, j])))
            idx.add(int(np.argmax(Xn[:, j])))
        return np.array(sorted(idx), dtype=int)
    raise ValueError(f"unknown corner mode {mode!r}")


def loo_predict(make_emulator, Xn, Y, Yerr, *, test_idx=None,
                Ybox=None, Ycov=None, noise_factors=None, warm_start: bool = True,
                response_blind: bool = False,
                return_var: bool = False, fold_callback=None,
                extra_fit_data=None,
                label="", logger=print):
    """Leave-one-out predictions over ``test_idx``. Returns ``pred (N, Nc)``.

    Only the rows in ``test_idx`` are held out and predicted; every other
    design point (e.g. parameter-space corners) stays in the training set for
    all folds, and its prediction row is left NaN (never scored).
    ``make_emulator`` is a zero-arg factory returning a fresh emulator.

    ``return_var=True`` returns ``(pred, var)`` from the same fitted folds.
    The emulator must support ``predict(..., return_var=True)``. Optional
    ``fold_callback(i, emulator)`` receives each fitted fold after prediction,
    for audits of preprocessing and optimizer state. To learn theta scaling
    inside each fold, pass raw theta as ``Xn`` and a factory whose ``fit``
    standardizes its training rows (and whose ``predict`` takes raw theta).

    ``response_blind=True`` removes the one channel through which a
    held-out response could influence its own fold: the warm start
    taken from a preliminary all-rows fit. In this mode every fitted
    quantity — basis, weights, likelihood, and every optimizer
    starting point — derives from the fold's training rows only (the
    remaining starting points are deterministic functions of the
    training data). Explicit opt-in; the default keeps the historical
    behaviour of existing campaigns.

    ``extra_fit_data`` maps explicit fit keyword names to arrays aligned on
    the design-row axis. They are sliced before fitting, allowing auxiliary
    noise estimation without exposing the held cosmology's measurements.
    """
    n, nt = Y.shape
    test_idx = list(range(n)) if test_idx is None else list(test_idx)
    pred = np.full_like(Y, np.nan)
    var = np.full_like(Y, np.nan) if return_var else None
    probe = make_emulator()
    fit_parameters = inspect.signature(probe.fit).parameters
    supports_warm = bool(warm_start and not response_blind
                         and "warm_start" in fit_parameters)
    supports_boxes = bool(Ybox is not None and "Ybox" in fit_parameters)
    supports_covariance = bool(Ycov is not None and "Ycov" in fit_parameters)
    supports_factors = bool(noise_factors is not None and "noise_factors" in fit_parameters)
    if Ycov is not None and not supports_covariance:
        raise TypeError("emulator.fit must accept Ycov when measurement covariance is supplied")
    if noise_factors is not None and not supports_factors:
        raise TypeError("emulator.fit must accept noise_factors when shared noise is supplied")
    if Ybox is not None and Ycov is not None:
        raise ValueError("pass at most one of Ybox and Ycov")
    if extra_fit_data is not None and not isinstance(extra_fit_data, Mapping):
        raise TypeError("extra_fit_data must be a mapping of row-aligned fit arrays")
    extras = {}
    for name, values in (extra_fit_data or {}).items():
        if name in ("X", "Xn", "Y", "Yerr", "Ybox", "Ycov", "noise_factors", "warm_start"):
            raise ValueError(f"extra_fit_data cannot override {name}")
        if name not in fit_parameters:
            raise TypeError(f"emulator.fit must explicitly accept auxiliary field {name}")
        values = np.asarray(values)
        if values.ndim == 0 or len(values) != n:
            raise ValueError(f"auxiliary field {name} must align with the {n} design rows")
        extras[name] = values
    full = None
    if supports_warm:
        fit_kw = {"Ybox": Ybox} if supports_boxes else {}
        if supports_covariance:
            fit_kw["Ycov"] = Ycov
        if supports_factors:
            fit_kw["noise_factors"] = noise_factors
        fit_kw.update(extras)
        full = probe.fit(Xn, Y, Yerr, **fit_kw)

    t0 = time.time()
    for c, i in enumerate(test_idx):
        tr = np.ones(n, dtype=bool)
        tr[i] = False
        emu = make_emulator()
        fit_kw = {"warm_start": full} if supports_warm else {}
        if supports_boxes:
            fit_kw["Ybox"] = np.asarray(Ybox)[tr]
        if supports_covariance:
            fit_kw["Ycov"] = np.asarray(Ycov)[tr]
        if supports_factors:
            fit_kw["noise_factors"] = np.asarray(noise_factors)[tr]
        fit_kw.update({name: values[tr] for name, values in extras.items()})
        emu.fit(Xn[tr], Y[tr], Yerr[tr], **fit_kw)
        if return_var:
            m, v = emu.predict(Xn[i:i + 1], return_var=True)
            pred[i], var[i] = m[0], v[0]
        else:
            pred[i] = emu.predict(Xn[i:i + 1])[0]
        if fold_callback is not None:
            fold_callback(i, emu)
        if (c + 1) % 8 == 0 or c == len(test_idx) - 1:
            logger(f"[loo:{label}] {c + 1}/{len(test_idx)} folds "
                   f"({time.time() - t0:.1f}s)")
    return (pred, var) if return_var else pred


def metrics(pred, Y):
    """Fractional-error metrics over the scored (non-NaN) LOO rows."""
    e = pred / Y - 1.0                       # NaN on un-tested rows
    finite = np.isfinite(e)
    ev = e[finite]
    return {
        "rms": float(np.sqrt(np.mean(ev ** 2))),
        "median_abs": float(np.median(np.abs(ev))),
        "max_abs": float(np.max(np.abs(ev))),
        # per-column RMS over tested design points only
        "rms_per_threshold": np.sqrt(np.nanmean(e ** 2, axis=0)),  # (Nc,)
        "frac_err": e,
        "n_tested": int(np.isfinite(e[:, 0]).sum()),
    }
