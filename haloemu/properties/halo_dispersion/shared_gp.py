"""Gaussian processes for the mass bins of one quantity, with the length scales shared by all bins.

Model: for every mass bin a Matern-5/2 process over the standardised cosmological parameters, on the
ordinary (Euclidean) distance, with one length scale per parameter.  All bins of a quantity use the same
length scales, chosen to maximise the summed marginal likelihood of all bins; each bin keeps its own
amplitude, extra scatter and constant mean (the mean by generalised least squares).

Why not ``haloemu.core.gp.GPRegressor``: it fits every bin's length scales on their own.  Sharing them
matters in the highest bins, where few haloes make a bin's own scales uncertain.  (Version 1 of this
emulator used ``GPRegressor`` when its Matern kernels were still on tinygp's default distance, the sum of
absolute differences, which is not a valid covariance in several dimensions; that was corrected in
``haloemu.core.gp`` on 2026-12-06.)

Fit: alternate between the shared length scales (bins' amplitudes fixed) and the bins' amplitudes and
extra scatters (length scales fixed).  Once that has settled, every bin is also refitted from a set of
fixed starting points, and the alternation goes on until it settles again.

Plain numpy and scipy: a prediction is a few matrix products.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize

SQRT5 = np.sqrt(5.0)
ELL_BOUNDS = (np.log(0.03), np.log(30.0))          # in standard deviations of each parameter, as in haloemu
FLOOR = 1.0e-6
#: starting points of a bin's (ln amplitude, ln extra scatter), relative to ln of the spread of its targets
COLD_STARTS = ((0.0, np.log(0.1)), (0.0, np.log(0.01)), (0.0, np.log(1.0e-3)),
               (np.log(3.0), np.log(0.1)), (np.log(3.0), np.log(1.0e-3)), (np.log(0.3), np.log(0.3)))


def matern52(a, b):
    """Matern-5/2 kernel of unit amplitude between rows of ``a`` and ``b`` (already divided by the length scales)."""
    d2 = np.zeros((len(a), len(b)))
    for j in range(a.shape[1]):
        d2 += (a[:, j, None] - b[None, :, j]) ** 2
    r = SQRT5 * np.sqrt(d2)
    return (1.0 + r + r * r / 3.0) * np.exp(-r)


def _solve(k0, y, yerr, log_amp, log_jitter):
    c = np.exp(2.0 * log_amp) * k0
    c[np.diag_indices_from(c)] += yerr ** 2 + np.exp(2.0 * log_jitter) + FLOOR ** 2
    factor = cho_factor(c, lower=True)
    ones = np.ones_like(y)
    ci_y, ci_1 = cho_solve(factor, y), cho_solve(factor, ones)
    denom = ones @ ci_1
    mean = (ones @ ci_y) / denom
    alpha = ci_y - mean * ci_1
    nll = 0.5 * (y - mean) @ alpha + np.log(np.diag(factor[0])).sum() + 0.5 * len(y) * np.log(2.0 * np.pi)
    return nll, {"alpha": alpha, "mean": float(mean), "log_amp": float(log_amp), "log_jitter": float(log_jitter),
                 "factor": factor[0], "ci_one": ci_1, "denom": float(denom)}


def fit_bin(k0, y, yerr, start=None, cold=True):
    """Amplitude and extra scatter of one bin for a given unit kernel matrix.  Returns (nll, log_amp, log_jitter).

    Starts from ``start`` (if given) and, with ``cold``, from the fixed points ``COLD_STARTS``; the best wins.
    """
    sd = float(np.std(y)) or 1.0
    bounds = [(np.log(1e-3 * sd), np.log(1e2 * sd)), (np.log(FLOOR), np.log(10.0 * sd))]
    starts = [] if start is None else [tuple(start)]
    if cold or start is None:
        starts += [(np.log(sd) + a, np.log(sd) + j) for a, j in COLD_STARTS]

    def loss(p):
        try:
            return _solve(k0, y, yerr, p[0], p[1])[0]
        except np.linalg.LinAlgError:
            return 1.0e30

    best = None
    for p0 in starts:
        res = minimize(loss, np.clip(p0, [b[0] for b in bounds], [b[1] for b in bounds]), method="L-BFGS-B", bounds=bounds)
        if best is None or res.fun < best.fun - 1e-9:
            best = res
    return float(best.fun), float(best.x[0]), float(best.x[1])


class SharedScaleGP:
    """All mass bins of one quantity: ``fit(Xn, Y, Yerr)`` with ``Y`` (cosmologies, bins); NaN = no value."""

    def __init__(self, log_ell=None):
        self.log_ell = None if log_ell is None else np.asarray(log_ell, dtype=np.float64)
        self.bins = None

    @staticmethod
    def _rows(Y, Yerr, b):
        return np.isfinite(Y[:, b]) & np.isfinite(Yerr[:, b])

    def _fit_bins(self, Xn, Y, Yerr, log_ell, warm=None, cold=True):
        scaled, total, state = Xn / np.exp(log_ell), 0.0, []
        for b in range(Y.shape[1]):
            rows = self._rows(Y, Yerr, b)
            k0 = matern52(scaled[rows], scaled[rows])
            nll, la, lj = fit_bin(k0, Y[rows, b], Yerr[rows, b], None if warm is None else warm[b], cold)
            total += nll
            state.append((la, lj))
        return total, state

    def _nll_fixed(self, Xn, Y, Yerr, log_ell, hyper):
        """Summed negative log likelihood for given amplitudes and extra scatters of the bins."""
        scaled, total = Xn / np.exp(log_ell), 0.0
        for b, (la, lj) in enumerate(hyper):
            rows = self._rows(Y, Yerr, b)
            try:
                total += _solve(matern52(scaled[rows], scaled[rows]), Y[rows, b], Yerr[rows, b], la, lj)[0]
            except np.linalg.LinAlgError:
                return 1.0e30
        return total

    def _build(self, Xn, Y, Yerr, hyper, keep=None):
        scaled, bins = Xn / np.exp(self.log_ell), []
        for b, (la, lj) in enumerate(hyper):
            rows = self._rows(Y, Yerr, b) if keep is None else self._rows(Y, Yerr, b) & keep
            part = _solve(matern52(scaled[rows], scaled[rows]), Y[rows, b], Yerr[rows, b], la, lj)[1]
            part.update(X=scaled[rows], rows=rows)
            bins.append(part)
        return bins

    def fit(self, Xn, Y, Yerr, *, warm=None, rounds=40, tolerance=0.05, refine=True):
        """Fit the shared length scales and the bins' amplitudes and extra scatters.

        ``refine=False`` stops at the first settling of the alternation (bins refitted from their previous
        values only); with ``refine`` the bins are then also refitted from ``COLD_STARTS`` until it settles again.
        """
        Xn, Y, Yerr = (np.asarray(v, dtype=np.float64) for v in (Xn, Y, Yerr))
        if self.log_ell is None:
            self.log_ell = np.zeros(Xn.shape[1])
        total, hyper = self._fit_bins(Xn, Y, Yerr, self.log_ell, warm, cold=warm is None)
        self.history_, settled = [total], False
        for _ in range(rounds):
            res = minimize(lambda le: self._nll_fixed(Xn, Y, Yerr, le, hyper), self.log_ell, method="Nelder-Mead",
                           bounds=[ELL_BOUNDS] * Xn.shape[1], options={"xatol": 0.005, "fatol": 0.005, "maxfev": 400})
            self.log_ell = np.asarray(res.x)
            total, hyper = self._fit_bins(Xn, Y, Yerr, self.log_ell, hyper, cold=settled)
            self.history_.append(total)
            if self.history_[-2] - total < tolerance:
                if settled or not refine:
                    break
                settled = True
        self.nll_ = total
        self.bins = self._build(Xn, Y, Yerr, hyper)
        return self

    def refit_without(self, Xn, Y, Yerr, i):
        """The same hyperparameters with cosmology ``i`` taken out: mean and variance at ``Xn[i]`` for every bin."""
        other = SharedScaleGP(self.log_ell)
        other.bins = other._build(Xn, Y, Yerr, self.hyper(), keep=np.arange(len(Xn)) != i)
        mean, var = other.predict(Xn[i])
        return mean[0], var[0]

    def hyper(self):
        return [(b["log_amp"], b["log_jitter"]) for b in self.bins]

    def predict(self, Xn):
        """Mean and variance ``(rows, bins)``.

        The variance is that of the process, including the uncertainty of its constant mean, plus the bin's
        fitted extra scatter squared: the spread of the training values about a smooth dependence on cosmology,
        which the process cannot predict.
        """
        query = np.atleast_2d(np.asarray(Xn, dtype=np.float64)) / np.exp(self.log_ell)
        mean, var = np.empty((len(query), len(self.bins))), np.empty((len(query), len(self.bins)))
        for b, part in enumerate(self.bins):
            amp2 = np.exp(2.0 * part["log_amp"])
            cross = amp2 * matern52(query, part["X"])
            mean[:, b] = part["mean"] + cross @ part["alpha"]
            half = solve_triangular(part["factor"], cross.T, lower=True)
            latent = np.clip(amp2 - np.sum(half ** 2, axis=0), 0.0, None) + (1.0 - cross @ part["ci_one"]) ** 2 / part["denom"]
            var[:, b] = latent + np.exp(2.0 * part["log_jitter"])
        return mean, var
