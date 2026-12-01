"""The fRn1/LCDM mass-function ratio emulated with the mass in units of the screening mass.

The measured ratio ``B = n_fR(>=M) / n_LCDM(>=M)`` has a peak that sits at a
fixed distance below the screening mass ``M_th`` of the analytical reference
(:mod:`haloemu.properties.hmf_fr_reference`) in every cosmology, so the peak
travels through the mass range as the field strength changes. With the mass
measured in units of ``M_th`` it stands still. Each cosmology then covers a
different window of ``M / M_th``, which rules out eigen-curves on a common
mass grid; the quotient ``B / B_ref`` is therefore emulated by one Gaussian
process over six inputs,

    (Omega_m, h, n_s, S_8, log10 |f_R0|, m),      m = log10(M / M_th),

with ``M_th = M_0 (|f_R(z)| / 1e-5)^p (Omega_m / 0.3)^q`` from the screening
numbers of the reference. All trained thresholds of all cosmologies are the
training points (1472 for 64 cosmologies and 23 thresholds).

:class:`ScreeningMassGP` has the interface of the eigen-curve model it
replaces (``predict(Xn)`` on the trained thresholds for standardised
cosmologies), so the emulator class, the router, the continuation in mass and
the low-mass continuation of the ratio are unchanged.

Noise of a training point: its five-box error plus a fitted extra scatter.
Correlations between the thresholds of one cosmology are ignored.
"""

from __future__ import annotations

import numpy as np

from haloemu.core.gp import GPRegressor
import haloemu.properties.hmf_fr_reference as hmf_fr_reference
from haloemu.properties.hmf_ratio import CONTINUATION_MAX_LOG10M, HMFScreenedRatioEmulator

#: recorded in the emulator metadata; the released numbers depend on it
MASS_GP = {
    "version": 1,
    "module": "haloemu.properties.hmf_fr_mass_gp",
    "emulated_quantity": "[n_fR(>=M) / n_LCDM(>=M)] / B_ref, not its logarithm",
    "inputs": ["Omega_m", "h", "n_s", "S_8", "logf_R0", "mass coordinate"],
    "mass_coordinate": "log10(M / M_th), M_th the screening mass of the f(R) reference",
    "standardisation": "cosmology: mean and standard deviation over the training cosmologies; "
                       "mass coordinate: over the training points",
    "kernel": "squared exponential, one length scale per input; constant mean",
    "noise": "five-box error of each point plus a fitted extra scatter; thresholds treated as independent",
}
COORDINATES = ("log", "linear")


def screening_mass(theta, redshift, screening):
    """log10 of the screening mass M_th [Msun/h] for rows ``theta = (Omega_m, h, n_s, S_8, logf_R0)``."""
    out = []
    for row in np.atleast_2d(np.asarray(theta, dtype=np.float64)):      # row by row: the same for any batch
        om, logf = float(row[0]), float(row[4])
        field = hmf_fr_reference.background_field(om, 10.0 ** logf, float(redshift))
        out.append(screening[0] + screening[1] * (np.log10(field) + 5.0) + screening[2] * np.log10(om / 0.3))
    return np.asarray(out, dtype=np.float64)


class ScreeningMassGP:
    """One Gaussian process for ``B / B_ref`` over the cosmology and the mass in units of M_th."""

    def __init__(self, *, coord, redshift, screening, theta_mean, theta_std, coordinate="log",
                 kernel="expsquared", mean="constant", n_restarts=10, jitter_floor=1.0e-6):
        if coordinate not in COORDINATES:
            raise ValueError(f"the mass coordinate is one of {COORDINATES}")
        self.coord = np.asarray(coord, dtype=np.float64).copy()
        self.redshift = float(redshift)
        self.screening = tuple(float(v) for v in screening)
        if len(self.screening) != hmf_fr_reference.N_SCREENING:
            raise ValueError("the screening numbers are (log10 M_0, p, q, beta, A)")
        self.theta_mean = np.asarray(theta_mean, dtype=np.float64).copy()
        self.theta_std = np.asarray(theta_std, dtype=np.float64).copy()
        self.coordinate = coordinate
        self.gp = GPRegressor(kernel=kernel, mean=mean, n_restarts=n_restarts, jitter_floor=jitter_floor)
        self.mass_mean = self.mass_std = None

    @property
    def gps_(self):
        """The fitted Gaussian processes (one), as the eigen-curve model lists them."""
        return [self.gp]

    def mass_coordinate(self, Xn, log10m=None):
        """The mass coordinate of the thresholds (or of ``log10m``), shape ``(m, N)``, before standardisation."""
        theta = np.atleast_2d(np.asarray(Xn, dtype=np.float64)) * self.theta_std + self.theta_mean
        masses = self.coord if log10m is None else np.asarray(log10m, dtype=np.float64)
        value = masses[None, :] - screening_mass(theta, self.redshift, self.screening)[:, None]
        return 10.0 ** value if self.coordinate == "linear" else value

    def _inputs(self, Xn, log10m=None):
        Xn = np.atleast_2d(np.asarray(Xn, dtype=np.float64))
        mass = (self.mass_coordinate(Xn, log10m) - self.mass_mean) / self.mass_std
        rows = np.repeat(Xn, mass.shape[1], axis=0)
        return np.column_stack([rows, mass.reshape(-1)])

    def fit(self, Xn, Y, Yerr):
        """Fit to the quotient ``Y`` ``(n, Nc)`` at standardised cosmologies ``Xn`` ``(n, 5)``."""
        Xn, Y, Yerr = (np.asarray(v, dtype=np.float64) for v in (Xn, Y, Yerr))
        if Y.shape != (len(Xn), self.coord.size) or Yerr.shape != Y.shape:
            raise ValueError("targets must be (cosmologies, thresholds)")
        if not (np.isfinite(Y).all() and np.isfinite(Yerr).all() and (Yerr >= 0).all()):
            raise ValueError("targets and errors must be finite; errors must not be negative")
        mass = self.mass_coordinate(Xn)
        self.mass_mean, self.mass_std = float(mass.mean()), float(mass.std())
        self.gp.fit(self._inputs(Xn), Y.reshape(-1), Yerr.reshape(-1))
        self.__dict__.pop("_solved", None)
        return self

    def _solver(self):
        """Cholesky factor of the training covariance and the weights of the mean (built once, not stored).

        The fitted model is the one of :class:`haloemu.core.gp.GPRegressor`
        (squared-exponential kernel, constant mean, noise = error^2 +
        floor^2 + fitted scatter^2); it is evaluated here in numpy because
        conditioning 1472 points through the generic path takes 0.5 s per
        cosmology.
        """
        built = self.__dict__.get("_solved")
        if built is None:
            from scipy.linalg import cho_solve, cholesky

            gp = self.gp
            if gp.kernel != "expsquared" or gp.mean != "constant":
                raise ValueError("the numpy evaluation covers the squared-exponential kernel with a constant mean")
            ell = np.exp(np.asarray(gp.params_["log_ell"], dtype=np.float64))
            amp2 = float(np.exp(2.0 * np.asarray(gp.params_["log_amp"])))
            scatter2 = float(np.exp(2.0 * np.asarray(gp.params_["log_jitter"])))
            mean0 = float(np.asarray(gp.params_["mean0"]))
            scaled = gp._X / ell
            covariance = amp2 * np.exp(-0.5 * self._squared_distance(scaled, scaled))
            covariance[np.diag_indices_from(covariance)] += gp._yerr ** 2 + gp.jitter_floor ** 2 + scatter2
            factor = cholesky(covariance, lower=True)
            built = (ell, amp2, mean0, scaled, factor, cho_solve((factor, True), gp._y - mean0))
            self._solved = built
        return built

    @staticmethod
    def _squared_distance(a, b):
        """Sum of squared differences, input by input (no expansion of the square: the variance needs the digits)."""
        out = np.zeros((len(a), len(b)))
        for j in range(a.shape[1]):
            out += (a[:, j, None] - b[None, :, j]) ** 2
        return out

    def quotient_at(self, row, log10m):
        """The mean of the process at arbitrary masses for one standardised cosmology (used above the trained masses)."""
        ell, amp2, mean0, scaled, factor, weights = self._solver()
        query = self._inputs(row, log10m) / ell
        return mean0 + amp2 * np.exp(-0.5 * self._squared_distance(query, scaled)) @ weights

    def _conditional(self, row):
        """Mean and covariance of the quotient at the thresholds of one standardised cosmology."""
        from scipy.linalg import solve_triangular

        ell, amp2, mean0, scaled, factor, weights = self._solver()
        query = self._inputs(row) / ell
        cross = amp2 * np.exp(-0.5 * self._squared_distance(query, scaled))
        half = solve_triangular(factor, cross.T, lower=True)
        return mean0 + cross @ weights, amp2 * np.exp(-0.5 * self._squared_distance(query, query)) - half.T @ half

    def predict(self, Xn, *, return_var: bool = False):
        """The quotient on the trained thresholds, ``(m, Nc)``."""
        results = [self._conditional(row) for row in np.atleast_2d(np.asarray(Xn, dtype=np.float64))]
        mean = np.stack([m for m, _ in results])
        if not return_var:
            return mean
        return mean, np.stack([np.clip(np.diagonal(c), 0.0, None) for _, c in results])

    def predict_cov(self, Xn):
        """Covariance of the quotient between the thresholds of each cosmology, ``(m, Nc, Nc)``."""
        return np.stack([self._conditional(row)[1] for row in np.atleast_2d(np.asarray(Xn, dtype=np.float64))])

    def length_scales(self):
        """Fitted length scales, in standard deviations of each input."""
        return [float(v) for v in np.exp(np.asarray(self.gp.params_["log_ell"]))]

    def __getstate__(self):
        state = dict(self.__dict__)
        state.pop("_solved", None)                  # the factorisation is rebuilt on demand
        return state


class HMFScreenedMassGPEmulator(HMFScreenedRatioEmulator):
    """fRn1 cumulative mass function: quotient to the screening reference from :class:`ScreeningMassGP`.

    The prediction is ``(B / B_ref) * B_ref * n_LCDM`` as in the parent class;
    only the model of the quotient differs.
    """

    def __init__(self, model, **kw):
        super().__init__(model, **kw)
        if not isinstance(model, ScreeningMassGP):
            raise ValueError("the model must be the Gaussian process over the mass in units of the screening mass")
        if (model.screening != self.screening or model.redshift != self.redshift
                or not np.array_equal(model.coord, self.coord)
                or not np.array_equal(model.theta_mean, self.x_mean)
                or not np.array_equal(model.theta_std, self.x_std)):
            raise ValueError("the Gaussian process and the emulator differ in screening numbers, redshift, "
                             "thresholds or standardisation")
        self.mass_gp = dict(MASS_GP)
        if model.coordinate != "log":                 # comparison runs only; the released emulator uses the logarithm
            self.mass_gp["mass_coordinate"] = "M / M_th, M_th the screening mass of the f(R) reference"

    def _high_mass_ratio(self, row, emulated):
        """(grid, B) from the highest trained threshold to the continuation limit: the process continued in mass.

        B(M) = Q(theta, log10 M/M_th) B_ref(M) on the 0.02-dex grid, with the
        reference evaluated on the grid of the trained thresholds so that the
        first node is the emulated ratio itself. Floored at one, or at the
        emulated ratio at the highest trained threshold if that is lower
        (``RATIO_HIGH_MASS_CONTINUATION`` version 2): beyond the trained
        range of the mass coordinate the process returns to its mean, which
        is below one, and in Hu-Sawicki f(R) the abundance is never below
        the LCDM one.
        """
        step, low, cap = 0.02, float(self.coord[0]), float(self.coord[-1])
        grid = np.round(low + step * np.arange(int(round((CONTINUATION_MAX_LOG10M - low) / step)) + 1), 8)
        start = int(round((cap - low) / step))
        row = np.asarray(row, dtype=np.float64)                  # the cosmology itself, not standardised
        reference = hmf_fr_reference.ReferenceTable(row, self.redshift, grid).ratio(self.screening)[start:]
        quotient = self.model.quotient_at((row - self.x_mean) / self.x_std, grid[start:])
        continued = np.maximum(quotient * reference, min(1.0, float(emulated[-1])))
        continued[0] = emulated[-1]
        if not (np.isfinite(continued).all() and (continued > 0).all()):
            raise ValueError("the continued ratio to LCDM must be finite and positive")
        return grid[start:], continued
