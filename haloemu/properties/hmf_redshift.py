"""Halo mass function at any redshift between 0.25 and 1.00 (LCDM and fRn1; user's request of 2026-12-17).

    reg.predict_mass("hmf", "fRn1", 0.6, theta, [13.0, 14.0])                       # (h/Mpc)^3
    reg.predict_mass("hmf", "LCDM", 0.6, theta, [11.0, 15.0], extrapolate="both")

``z`` is the true redshift: 0.5 means z = 0.5. Redshifts within 0.005 of 0.25 (and 0) are served by the emulators
released there, unchanged.

**Between the trained redshifts.** Emulators exist at z = 0.2538 (the released ``hmf`` at 0.25) and at 0.5054, 0.7482 and
0.9990 (``hmf_node`` at the labels 0.50, 0.75, 1.00). At fixed mass, with q = n / n_T08 (Tinker et al. 2008, same
cosmology and redshift),

    ln n(theta, a) = ln n_T08(theta, a) + ln q_fid(a) + D(theta, a),      D = ln q(theta, a) - ln q_fid(a),

D is interpolated in the scale factor a with the cubic through the four trained redshifts, and q_fid is the LCDM fiducial
run (boxes 6-100) at ten snapshots, with a cubic spline in a (``hmf_node/fiducial_run.json``). At a trained redshift the
result is the emulator itself, at z = 0.2538 the released one with its own extrapolation. No fitted number.

**Masses**: 10^12.5 to 10^14.2 Msun/h, trained at all four redshifts. Beyond them on request, with the rules of z = 0.25
applied at each trained redshift and then interpolated in redshift like the rest:

- ``extrapolate="high"`` (or ``True``), to 10^15.3: from the highest trained mass of each redshift (14.7, 14.5, 14.4,
  14.2) the ratio to the formula is held, the slope of ln n carried over the first 0.2 dex; fRn1: times n_fR / n_LCDM
  from its own process, never below one (or the emulated ratio at the highest trained mass, if lower);
- ``extrapolate="low"``, to 10^11: dn/dM returns to the formula as q_j^(M / 10^12.5), n by adding up haloes; fRn1: times
  n_fR / n_LCDM with the Li & Hu (2011) form. No measurement tests it;
- ``extrapolate="both"``.

What q_fid adds between the trained redshifts (below 1 per cent) is held beyond 12.5 and 14.2, joined in slope.

**The formula here** continues the tables of Tinker et al. (2008) linearly in log overdensity below 200, where
:mod:`haloemu.properties.hmf_reference` holds them fixed: the virial overdensity falls below 200 near z = 1 for Omega_m
above about 0.33, and holding the tables puts a bend in the redshift dependence. The emulators keep the formula they
were trained with, and the extrapolation at z = 0.2538 the formula at the label 0.25, as released.

**Near z = 0.255.** Up to there the released emulator answers for every z with its data of z = 0.2538; from there on the
true redshift counts, so n changes by 0.2 to 0.6 per cent at 10^12.5-10^14.2 across z = 0.255, up to 2 at 10^15.3.
"""

from __future__ import annotations

import hashlib
import json
import os

import numpy as np
from scipy.interpolate import CubicHermiteSpline, CubicSpline, PchipInterpolator

from haloemu.core.theta import as_matrix, normalize
from haloemu.properties import hmf_reference
from haloemu.properties.base import TrainedProperty
from haloemu.properties.hmf_low_mass import split_sides

NODE_PROPERTY = "hmf_node"
#: label -> exact redshift of the trained emulators
NODES = {0.25: 0.2538, 0.50: 0.505389, 0.75: 0.748191, 1.00: 0.998961}
Z_RANGE = (0.25, 1.00)
THETA_KEYS = {"LCDM": ("Omega_m", "h", "n_s", "S_8"), "fRn1": ("Omega_m", "h", "n_s", "S_8", "logf_R0")}
LOG10M = np.round(12.5 + 0.1 * np.arange(18), 8)
LOW_MASS, HIGH_MASS, JOIN_WIDTH = 11.0, 15.3, 0.2
FIDUCIAL = (0.3089, 0.6774, 0.9667, 0.827914)
FIDUCIAL_FILE = "fiducial_run.json"
FIDUCIAL_SHA256 = "f94505ec0a4c54499636c8dbd2107b1f8b15d260194732f0cdef3ca0349e20f1"


# ---------------------------------------------------------------- the formula

def _continued(table):
    """A Tinker et al. (2008) parameter with one more point, at overdensity 150, on the line through its first two."""
    x = hmf_reference._T08_DELTA
    return np.append(table[0] + (table[1] - table[0]) * (np.log10(150.0) - x[0]) / (x[1] - x[0]), table)


_DELTA = np.append(np.log10(150.0), hmf_reference._T08_DELTA)
_TABLES = tuple(_continued(t) for t in (hmf_reference._T08_A, hmf_reference._T08_a, hmf_reference._T08_b,
                                        hmf_reference._T08_c))


def formula_curve(theta, z, low):
    """(grid, n_T08(>=M)) from ``low`` to 10^15.5: ``hmf_reference.reference_curve`` with the continued tables."""
    theta = np.asarray(theta, dtype=np.float64)[:4]
    om, step = float(theta[0]), hmf_reference.MASS_STEP
    grid = low + step * np.arange(int(round((hmf_reference.LOG10M_UPPER - low) / step)) + 1)
    mass = 10.0 ** grid
    sigma = hmf_reference.sigma_of_mass(mass, theta, z)
    om_z = om * (1.0 + z) ** 3 / (om * (1.0 + z) ** 3 + 1.0 - om)
    log_delta = np.log10((18.0 * np.pi ** 2 + 82.0 * (om_z - 1.0) - 39.0 * (om_z - 1.0) ** 2) / om_z)
    amp, a, b, c = (np.interp(log_delta, _DELTA, t) for t in _TABLES)
    alpha = 10.0 ** (-(0.75 / (log_delta - np.log10(75.0))) ** 1.2)
    amp, a, b = amp * (1.0 + z) ** -0.14, a * (1.0 + z) ** -0.06, b * (1.0 + z) ** -alpha
    f = amp * ((sigma / b) ** -a + 1.0) * np.exp(-c / sigma ** 2)
    density = f * hmf_reference.RHO_CRIT * om / mass * -np.gradient(np.log(sigma), np.log(mass))
    haloes = 0.5 * (density[1:] + density[:-1]) * np.log(10.0) * step
    return grid, np.append(np.cumsum(haloes[::-1])[::-1], 0.0)


def ln_formula(theta, z):
    """ln n_T08(>=M) as a function of log10 M from 11.0 (tabulated from 10.9: its end point does not enter)."""
    grid, n = formula_curve(theta, z, LOW_MASS - 0.1)
    return CubicSpline(grid[:-1], np.log(n[:-1]))


# ---------------------------------------------------------------- one trained redshift

class NodeCurve:
    """ln n(>=M) of one cosmology at one trained redshift, from 10^11 to 10^15.3."""

    def __init__(self, coord, n, formula, ratio=None, lcdm=None):
        """``n`` on the trained thresholds; fRn1: ``ratio(log10M)`` = n_fR / n_LCDM, and the LCDM curve."""
        self.formula, self.ratio, self.lcdm = formula, ratio, lcdm
        self.trained = PchipInterpolator(coord, np.log(n))
        self.join, self.cap = float(coord[0]), float(coord[-1])
        h = 1.0e-4
        held = self._held(np.array([self.cap, self.cap + h]))
        self.offset = np.log(n[-1]) - held[0]
        self.step = float(self.trained.derivative()(self.cap)) - (held[1] - held[0]) / h
        self.low = self._low(n[0]) if lcdm is None else None

    def _held(self, x):
        """The formula, for fRn1 times the ratio to LCDM."""
        return self.formula(x) + (0.0 if self.ratio is None else np.log(self.ratio(x)))

    def _low(self, at_join):
        """The rule of :mod:`haloemu.properties.hmf_low_mass` with the formula of this module."""
        def density(x):                                                      # dn / dlog10 M of the formula
            return -np.exp(self.formula(x)) * self.formula(x, 1)

        q = -at_join * float(self.trained.derivative()(self.join)) / float(density(self.join))
        if not (np.isfinite(q) and q > 0):
            raise ValueError("the mass function cannot be extrapolated: no positive dn/dM at the join")
        grid = np.linspace(LOW_MASS, self.join, int(round((self.join - LOW_MASS) / hmf_reference.MASS_STEP)) + 1)
        nodes, weight = np.polynomial.legendre.leggauss(4)
        half = 0.5 * np.diff(grid)
        x = 0.5 * (grid[1:] + grid[:-1])[:, None] + half[:, None] * nodes

        def served(x):
            return density(x) * q ** (10.0 ** (x - self.join))

        total = at_join + np.append(np.cumsum((half * (served(x) @ weight))[::-1])[::-1], 0.0)
        return CubicHermiteSpline(grid, np.log(total), -served(grid) / total)

    def __call__(self, x):
        out = np.empty(x.size)
        below, above = x < self.join, x > self.cap
        inside = ~(below | above)
        out[inside] = self.trained(x[inside])
        if above.any():
            t = np.clip((x[above] - self.cap) / JOIN_WIDTH, 0.0, 1.0)
            out[above] = self._held(x[above]) + self.offset + self.step * JOIN_WIDTH * t * (1.0 - t) ** 2
        if below.any():
            out[below] = (self.low(x[below]) if self.lcdm is None
                          else self.lcdm(x[below]) + np.log(self.ratio(x[below])))
        return out


# ---------------------------------------------------------------- all redshifts

def read_fiducial_run(root):
    """Scale factors and mean n(>=M) of the LCDM fiducial run (boxes 6-100) from the emulator folder."""
    path = os.path.join(root, NODE_PROPERTY, FIDUCIAL_FILE)
    with open(path, "rb") as f:
        payload = f.read()
    if hashlib.sha256(payload).hexdigest() != FIDUCIAL_SHA256:
        raise ValueError(f"{path} does not match its recorded checksum")
    table = json.loads(payload)
    if not np.allclose(table["log10M"], LOG10M, rtol=0.0, atol=1.0e-9):
        raise ValueError(f"{path} has other mass thresholds")
    return np.array(table["scale_factor"]), np.array(table["n_gt_M"])


class RedshiftInterpolator:
    """The four trained redshifts of both gravities and the fiducial run; shared by all redshifts."""

    def __init__(self, registry, leave_out_snapshot=None):
        self.emulators = {}
        for label in NODES:
            for gravity in THETA_KEYS:
                if label == 0.25:
                    router = registry.load("hmf", gravity, label)
                    self.emulators[gravity, label] = (router.strict, router._high_mass_rule())
                else:
                    self.emulators[gravity, label] = (registry.load(NODE_PROPERTY, gravity, label), "rule")
        for (gravity, label), (art, _) in self.emulators.items():
            if not np.allclose(np.asarray(art.coord)[:LOG10M.size], LOG10M, rtol=0.0, atol=1.0e-9):
                raise ValueError(f"the {gravity} emulator at {label} has other mass thresholds")
            if label != 0.25 and not np.isclose(art.redshift, NODES[label], rtol=0.0, atol=1.0e-6):
                raise ValueError(f"the {gravity} emulator at {label} has another redshift")
        self.a = np.array([1.0 / (1.0 + z) for z in NODES.values()])
        a, n = read_fiducial_run(registry.root)
        use = np.ones(a.size, bool)
        if leave_out_snapshot is not None:                                  # tests only
            use[int(np.argmin(np.abs(1.0 / a - 1.0 - leave_out_snapshot)))] = False
        ln_q = np.array([np.log(row) - ln_formula(FIDUCIAL, 1.0 / x - 1.0)(LOG10M) for x, row in zip(a, n)])
        order = np.argsort(a[use])
        self.ln_q_fiducial = CubicSpline(a[use][order], ln_q[use][order])
        self.bounds = {}
        for gravity in THETA_KEYS:
            limits = np.array([self.emulators[gravity, label][0].meta["theta_bounds"] for label in NODES])
            self.bounds[gravity] = (limits[:, 0].max(axis=0), limits[:, 1].min(axis=0))
        self._kept = {}

    def __getstate__(self):
        return {**self.__dict__, "_kept": {}}                               # rebuilt on demand

    def check_theta(self, gravity, theta):
        rows = as_matrix(theta, THETA_KEYS[gravity])
        low, high = self.bounds[gravity]
        if np.any(rows < low - 1.0e-12) or np.any(rows > high + 1.0e-12):
            raise ValueError("theta outside the trained parameter domain of the mass function")
        return rows

    def node_curves(self, gravity, row):
        """[(curve, formula)] at the four trained redshifts; the last cosmology of each gravity is kept."""
        key = tuple(row)
        kept = self._kept.get(gravity)
        if kept is None or kept[0] != key:
            out = []
            for label, z in NODES.items():
                formula, curve = ln_formula(row, z), None
                own = formula if label != 0.25 else ln_formula(row, label)  # the release extrapolates with its label
                for g in ("LCDM",) if gravity == "LCDM" else ("LCDM", "fRn1"):
                    art, rule = self.emulators[g, label]
                    theta, ratio = row[:len(THETA_KEYS[g])], None
                    if g == "fRn1":
                        def ratio(x, art=art, theta=theta, rule=rule):
                            return np.ravel(art.ratio_to_lcdm_mass(theta, x, extrapolate=True, high_mass=rule))
                    curve = NodeCurve(np.asarray(art.coord, dtype=np.float64), np.asarray(art.predict(theta[None]))[0],
                                      own, ratio, curve)
                out.append((curve, formula))
            kept = self._kept[gravity] = (key, out)
        return kept[1]

    def ln_abundance(self, gravity, z, row, x):
        """ln n(>=M) of one cosmology at log10 masses ``x`` (no check of the ranges)."""
        a = 1.0 / (1.0 + z)
        weights = np.array([np.prod([(a - other) / (own - other) for other in self.a if other != own]) for own in self.a])
        # ln q_fid(a) minus its own interpolation through the four trained redshifts: zero at those
        rest = PchipInterpolator(LOG10M, self.ln_q_fiducial(a) - weights @ self.ln_q_fiducial(self.a))
        inner = np.clip(x, LOG10M[0], LOG10M[-1])
        t = np.clip(np.abs(x - inner) / JOIN_WIDTH, 0.0, 1.0)
        out = ln_formula(row, z)(x) + rest(inner) + rest(inner, 1) * np.sign(x - inner) * JOIN_WIDTH * t * (1.0 - t) ** 2
        for weight, (curve, formula) in zip(weights, self.node_curves(gravity, row)):
            out = out + weight * (curve(x) - formula(x))
        return out


class HMFAtRedshift:
    """The mass function at one redshift between 0.25 and 1.00; what ``Registry.load("hmf", gravity, z)`` returns there."""

    coord_name = "log10M"

    def __init__(self, interpolator, gravity, z):
        if gravity not in THETA_KEYS:
            raise ValueError(f"the mass function between the trained redshifts is for {tuple(THETA_KEYS)}, not {gravity!r}")
        if not served_redshift(z):
            raise ValueError(f"the mass function is served from z = {Z_RANGE[0]} to {Z_RANGE[1]}")
        self._shared, self.gravity, self.redshift = interpolator, gravity, float(z)
        self.theta_keys, self.coord = THETA_KEYS[gravity], LOG10M.copy()
        base = interpolator.emulators[gravity, 0.50][0]
        self.x_mean, self.x_std = np.array(base.x_mean), np.array(base.x_std)
        self.meta = {"gravity": gravity, "redshift": self.redshift, "quantity": "n_gt_M", "cleaning": "strict",
                     "default_cleaning": "strict", "default_route": "strict",
                     "representation": "interpolated in the scale factor between the emulators at z = "
                                       + ", ".join(f"{v:.4f}" for v in NODES.values()),
                     "theta_bounds": [v.tolist() for v in interpolator.bounds[gravity]],
                     "log10M_range": [float(LOG10M[0]), float(LOG10M[-1])],
                     "extrapolated_log10M_range": [LOW_MASS, HIGH_MASS],
                     "record": "analysis/new_redshifts_20261217_v1/README.md"}

    @staticmethod
    def _only_route(cleaning, route):
        if cleaning not in (None, "strict") or route not in (None, "strict", "coarse"):
            raise ValueError("between z = 0.25 and 1.00 hmf has one route (cleaning and route: None or 'strict')")

    def _limits(self, extrapolate):
        low, high = split_sides(extrapolate)
        return (LOW_MASS if low else float(LOG10M[0])), (HIGH_MASS if high else float(LOG10M[-1]))

    def predict(self, theta, *, return_var=False, seed_debias=None, cleaning=None, route=None):
        """n(>=M) on ``coord``, shape (cosmologies, 18); ``seed_debias`` is inert (the training data are corrected)."""
        if return_var:
            raise ValueError("no variance is served between the trained redshifts")
        return np.atleast_2d(self.predict_mass(theta, LOG10M, cleaning=cleaning, route=route))

    def predict_mass(self, theta, log10M, *, extrapolate=None, cleaning=None, route=None):
        """n(>=M) at any masses: 10^12.5-10^14.2, with ``extrapolate`` "low", "high" (= True) or "both" 10^11-10^15.3."""
        self._only_route(cleaning, route)
        low, high = self._limits(extrapolate)
        x = np.atleast_1d(np.asarray(log10M, dtype=np.float64))
        if x.ndim != 1 or not np.isfinite(x).all():
            raise ValueError("log10M must be a finite one-dimensional array")
        if np.any(x < low - 1.0e-9) or np.any(x > high + 1.0e-9):
            raise ValueError(f'log10M outside {low}-{high}; extrapolate="low", "high" or "both" reaches {LOW_MASS} and '
                             f'{HIGH_MASS}')
        x = np.clip(x, low, high)
        rows = self._shared.check_theta(self.gravity, theta)
        out = np.exp([self._shared.ln_abundance(self.gravity, self.redshift, row, x) for row in rows])
        return out[0] if np.ndim(normalize(theta, self.theta_keys)) == 1 else out

    def ratio_to_lcdm_mass(self, theta, log10M, *, extrapolate=None, cleaning=None, route=None):
        """n_fR(>=M) / n_LCDM(>=M) at any masses (fRn1 only); ``extrapolate`` as in :meth:`predict_mass`, except that
        ``True`` means both sides, as for this ratio at z = 0.25."""
        if self.gravity != "fRn1":
            raise ValueError("the ratio to LCDM is served for fRn1 only")
        rows = self._shared.check_theta("fRn1", theta)
        kw = dict(extrapolate="both" if extrapolate is True else extrapolate, cleaning=cleaning, route=route)
        out = self.predict_mass(rows, log10M, **kw) / HMFAtRedshift(
            self._shared, "LCDM", self.redshift).predict_mass(rows[:, :4], log10M, **kw)
        return out[0] if np.ndim(normalize(theta, self.theta_keys)) == 1 else out

    def mass_from_abundance(self, theta, abundance, *, extrapolate=False, cleaning=None, route=None):
        """log10 M at which n(>=M) equals ``abundance`` (from a table in steps of 0.01 dex; good to about 1e-5 dex)."""
        density = np.atleast_1d(np.asarray(abundance, dtype=np.float64))
        if density.ndim != 1 or not np.isfinite(density).all() or np.any(density <= 0):
            raise ValueError("abundance must be a finite positive one-dimensional array")
        low, high = self._limits(extrapolate)
        grid = np.linspace(low, high, int(round((high - low) / 0.01)) + 1)
        curves = np.log(np.atleast_2d(self.predict_mass(theta, grid, extrapolate=extrapolate, cleaning=cleaning, route=route)))
        target, out = np.log(density), []
        for curve in curves:
            if np.any(np.diff(curve) >= 0):
                raise ValueError("the mass function does not fall with mass at this cosmology")
            if np.any(target > curve[0] + 1.0e-9) or np.any(target < curve[-1] - 1.0e-9):
                raise ValueError("abundance outside the served HMF range")
            out.append(PchipInterpolator(curve[::-1], grid[::-1])(np.clip(target, curve[-1], curve[0])))
        return out[0] if np.ndim(normalize(theta, self.theta_keys)) == 1 else np.array(out)


def served_redshift(z):
    """Whether ``z`` lies in the range served by interpolation (0.25 to 1.00)."""
    return bool(Z_RANGE[0] - 1.0e-9 <= float(z) <= Z_RANGE[1] + 1.0e-9)


class HMFNodeProperty(TrainedProperty):
    """``hmf_node``: the mass function emulators trained at z = 0.5054, 0.7482 and 0.9990 (labels 0.50, 0.75, 1.00).

    Ingredients of ``hmf`` between the redshifts; use ``hmf`` for predictions. Trained and installed by
    ``haloemu.campaigns.hmf_new_redshifts_release``.
    """

    name = NODE_PROPERTY
    coord_name = "log10M"
    representation = ("the recipe of hmf at z = 0.25: LCDM n(>=M) over Tinker et al. (2008), four eigen-curves; fRn1 the ratio "
                      "to LCDM over the screening reference, one Gaussian process")
    train_depends = ("halocat.density_stats.load_corrected('hmf'), models 1-64 and 69-72, boxes 1-5",)

    def assemble(self, imodels, iboxes, **kw):
        raise NotImplementedError("hmf_node is trained by haloemu.campaigns.hmf_new_redshifts_release")

    def build(self, bundle, **hyper):
        raise NotImplementedError("hmf_node is trained by haloemu.campaigns.hmf_new_redshifts_release")
