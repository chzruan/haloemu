"""The released emulator of the halo velocity dispersion, ``halo_dispersion`` (LCDM and fRn1, z = 0.25).

    reg = haloemu.get_registry()
    out = reg.predict("halo_dispersion", "fRn1", 0.25, [0.3089, 0.6774, 0.9667, 0.8279, -5.0], log10m=[13.0, 14.0])
    out["sigma_1d"]   # median 1-D dispersion of a halo's bound particles [km/s]
    out["scatter"]    # 1-sigma scatter of ln(sigma) within a 0.1-dex bin of mass

Model (:mod:`.definitions`): in each of the 26 bins of log10 Mtot (12.4 to 15.0, 0.1 dex) one Gaussian process over the
cosmology for ln(median of x) and one for ln(scatter of x), x = sigma_1D / V_ref(Mtot); the bins of a quantity share
their length scales (:mod:`.shared_gp`).  For fRn1 the processes give the logarithm of the ratio to the LCDM model with
the same (Omega_m, h, n_s, S_8), measured from the paired simulations, and the released LCDM emulator is multiplied by
it: the fRn1 entry reads the LCDM entry through the registry (``bind_registry``), and the inventory of released
emulators records the checksum of the LCDM file it was validated with.  Between bin centres the logarithms are
interpolated linearly in log10 M.  Outside the centres (12.45 and 14.95) the curves are continued by the rules of
``CONTINUATION`` (:mod:`.continuation`); beyond the trained range 12.4 to 15.0 only on request (``extrapolate``).

Below 12.4 the continued values follow the fall of the dispersion in these simulations, which is most likely a matter of
their resolution: they describe the simulations, not real haloes.

This is version 3 of ``analysis/halo_dispersion_emulator_20261206_v1`` (its README is the record of the method, the
tests and the limits), moved here unchanged on 2026-12-06.
"""
from __future__ import annotations

import numpy as np

from haloemu.core.artifact import ArtifactIO
from haloemu.core.theta import as_matrix, normalize, standardize

from . import definitions as df
from .continuation import continue_curve
from .definitions import KEYS, TARGETS
from .shared_gp import SharedScaleGP

#: how each curve is continued below the first and above the last bin centre: (rule, number of end bins).
#: "ratio" is ln(fRn1 / LCDM).  Chosen by the tests of ``mass_extrapolation.py test`` of the record.
CONTINUATION = {
    "LCDM": {"median": {"low": ("decaying", 3), "high": ("power", 5)},
             "scatter": {"low": ("decaying", 3), "high": ("power", 8)}},
    "ratio": {"median": {"low": ("power", 3), "high": ("vanishing", 3)},
              "scatter": {"low": ("vanishing", 3), "high": ("vanishing", 3)}},
}
EXTRAPOLATION_RANGE = (11.95, 15.45)      # on request: 0.5 dex beyond the end bin centres, as far as tested
EXTRAPOLATE = {False: (False, False), "low": (True, False), "high": (False, True), "both": (True, True), True: (True, True)}
QUANTITIES = ("sigma_1d", "sigma_3d", "x", "scatter")
ROUNDS = 40
SCALE_STARTS = (0.3, 1.0, 3.0)          # of the shared length scales, in standard deviations


class HaloDispersionEmulator(ArtifactIO):
    """Median and scatter of the halo velocity dispersion against mass, for the cosmologies of one gravity.

    ``gps[target]`` are the processes of ln(median) and ln(scatter) for "LCDM"; for "fRn1" those of the logarithm of
    the ratio to LCDM, and the LCDM emulator is read from the registry the entry was loaded with (or given by
    :meth:`with_base`).  ``continuation_error`` holds the rms error of the continuation rules against the distance
    from the end bin centre: ``distance`` and ``"<target>|<side>"`` with side -1 (low) or +1 (high).
    """

    coord_name = "log10M"
    redshift = df.REDSHIFT

    def __init__(self, gravity, *, x_mean, x_std, theta_min, theta_max, gps, ratio_cap_low=None,
                 continuation_error=None, meta=None):
        if gravity not in KEYS:
            raise ValueError(f"gravity is one of {tuple(KEYS)}, not {gravity!r}")
        self.gravity = gravity
        self.theta_keys = KEYS[gravity]
        self.coord = df.CENTRES.copy()
        self.x_mean, self.x_std = np.asarray(x_mean, float), np.asarray(x_std, float)
        self.theta_min, self.theta_max = np.asarray(theta_min, float), np.asarray(theta_max, float)
        self.gps = dict(gps)
        #: largest fRn1 / LCDM ratio of the median in the three lowest bins of the training set (fRn1 only): the level
        #: of unscreened haloes; the continued ratio does not exceed it below 12.45
        self.ratio_cap_low = None if ratio_cap_low is None else float(ratio_cap_low)
        self.continuation_error = {k: np.asarray(v, float) for k, v in (continuation_error or {}).items()}
        self.meta = dict(meta or {})
        self._base = None
        self._registry = None

    # ---------------- the LCDM emulator of an fRn1 entry ----------------

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_base"] = None
        state["_registry"] = None
        return state

    def __setstate__(self, state):
        state.setdefault("_base", None)
        state.setdefault("_registry", None)
        self.__dict__.update(state)

    def bind_registry(self, registry):
        """Called by ``Registry.load``: the registry the fRn1 emulator reads the released LCDM entry from."""
        self._registry = registry

    def with_base(self, lcdm):
        """Give an fRn1 emulator its LCDM emulator directly (training and tests; a released entry reads the registry)."""
        if self.gravity != "fRn1" or getattr(lcdm, "gravity", None) != "LCDM":
            raise ValueError("with_base gives an fRn1 emulator its LCDM emulator")
        self._base = lcdm
        return self

    def _lcdm(self):
        if self._base is not None:
            return self._base
        if self._registry is None:
            raise RuntimeError("the fRn1 halo_dispersion emulator multiplies the released LCDM emulator: load it with "
                               "Registry.load / Registry.predict, or give the LCDM emulator with with_base()")
        return self._registry.load("halo_dispersion", "LCDM", self.redshift)

    # ---------------- prediction ----------------

    def _own_logs(self, theta, allow_outside):
        """This emulator's processes on the bin centres: {target: (mean, variance)}, each ``(cosmologies, 26)``."""
        outside = (theta < self.theta_min - 1e-9) | (theta > self.theta_max + 1e-9)
        if outside.any() and not allow_outside:
            raise ValueError(f"cosmology outside the trained range of {self.theta_keys}: "
                             f"{self.theta_min} to {self.theta_max}")
        Xn = (theta - self.x_mean) / self.x_std
        return {t: self.gps[t].predict(Xn) for t in TARGETS}

    def _log_bins(self, theta, allow_outside):
        theta = as_matrix(theta, self.theta_keys)
        if self.gravity == "LCDM":
            return theta, {"LCDM": self._own_logs(theta, allow_outside)}
        base = self._lcdm()
        return theta, {"LCDM": base._own_logs(theta[:, :len(base.theta_keys)], allow_outside),
                       "ratio": self._own_logs(theta, allow_outside)}

    def _continuation_error(self, t, masses):
        """Rms error of the continuation rule at ``masses`` (zero between the bin centres), in the logarithm."""
        out = np.zeros_like(masses)
        if not self.continuation_error:
            return out
        grid = np.r_[0.0, self.continuation_error["distance"]]
        for side, end in ((-1, df.CENTRES[0]), (+1, df.CENTRES[-1])):
            sel = side * (masses - end) > 0
            table = np.r_[0.0, self.continuation_error[f"{t}|{side}"]]
            out[sel] = np.interp(np.abs(masses[sel] - end), grid, table)
        return out

    def predict(self, theta, log10m=None, *, allow_outside=False, extrapolate=False, seed_debias=None):
        """Median dispersion and scatter for one cosmology or several.

        ``theta``: (Omega_m, h, n_s, S_8) for "LCDM", with logf_R0 appended for "fRn1"; a mapping with those names is
        accepted too.
        ``log10m``: log10 of Mtot [Msun/h] between 12.4 and 15.0; default the 26 bin centres (``coord``).
        ``extrapolate``: "high" allows masses up to 15.45, "low" down to 11.95, "both" or True both (see the module
        docstring on the low side).
        ``allow_outside``: accept cosmologies outside the trained ranges.
        ``seed_debias``: accepted for uniformity with the other emulators and changes nothing (no seed correction is
        applied or needed: the record's seed check).

        Returns a dictionary of arrays ``(cosmologies, masses)``:
        ``sigma_1d``, ``sigma_3d``  median dispersion [km/s];
        ``x``                      median of sigma_1D / V_ref;
        ``scatter``                scatter of ln sigma within a 0.1-dex mass bin;
        ``x_err``, ``scatter_err`` fractional standard deviations: the processes' own (with the bins' extra
                                   scatter), and outside the bin centres the rms error of the continuation rule
                                   at that distance, added in quadrature;
        ``v_ref``                  the yardstick V_ref(Mtot) [km/s];
        ``log10m``                 the masses;
        ``continued``              True outside the bin centres 12.45 to 14.95 (a continuation rule is used);
        ``extrapolated``           True outside the trained range 12.4 to 15.0.
        """
        if extrapolate not in EXTRAPOLATE:
            raise ValueError('extrapolate is False, "low", "high" or "both"')
        masses = df.CENTRES if log10m is None else np.atleast_1d(np.asarray(log10m, dtype=np.float64))
        if masses.ndim != 1 or masses.size == 0 or not np.isfinite(masses).all():
            raise ValueError("log10m must be a number or a list of finite numbers")
        low, high = EXTRAPOLATE[extrapolate]
        lo = EXTRAPOLATION_RANGE[0] if low else df.LOGM_MIN
        hi = EXTRAPOLATION_RANGE[1] if high else df.LOGM_MAX
        if masses.min() < lo - 1e-9 or masses.max() > hi + 1e-9:
            raise ValueError(f"log10 M must lie between {lo} and {hi} (extrapolate=\"low\", \"high\" or \"both\" "
                             f"continues the curves to {EXTRAPOLATION_RANGE[0]} and {EXTRAPOLATION_RANGE[1]})")
        theta, logs = self._log_bins(theta, allow_outside)
        cap = self.ratio_cap_low
        value, variance = {}, {}
        for t in TARGETS:
            rows, var_rows = [], []
            for i in range(len(theta)):
                rule = CONTINUATION["LCDM"][t]
                y = continue_curve(df.CENTRES, logs["LCDM"][t][0][i], masses, rule["low"], rule["high"])
                var = np.interp(masses, df.CENTRES, logs["LCDM"][t][1][i])
                if "ratio" in logs:
                    rule = CONTINUATION["ratio"][t]
                    y = y + continue_curve(df.CENTRES, logs["ratio"][t][0][i], masses, rule["low"], rule["high"],
                                           cap=None if (t != "median" or cap is None) else np.log(cap))
                    var = var + np.interp(masses, df.CENTRES, logs["ratio"][t][1][i])
                rows.append(y)
                var_rows.append(var + self._continuation_error(t, masses) ** 2)
            value[t], variance[t] = np.array(rows), np.array(var_rows)
        x = np.exp(value["median"])
        v_ref = np.stack([df.v_ref(10.0 ** masses, om) for om in theta[:, 0]])
        return {"log10m": masses, "x": x, "sigma_1d": x * v_ref, "sigma_3d": np.sqrt(3.0) * x * v_ref,
                "scatter": np.exp(value["scatter"]),
                "x_err": np.sqrt(np.clip(variance["median"], 0.0, None)),
                "scatter_err": np.sqrt(np.clip(variance["scatter"], 0.0, None)), "v_ref": v_ref,
                "continued": (masses < df.CENTRES[0] - 1e-9) | (masses > df.CENTRES[-1] + 1e-9),
                "extrapolated": (masses < df.LOGM_MIN - 1e-9) | (masses > df.LOGM_MAX + 1e-9)}

    def predict_mass(self, theta, log10M, *, extrapolate=False, quantity="sigma_1d", allow_outside=False):
        """One quantity of :meth:`predict` at the masses ``log10M``: an array ``(masses,)`` for one cosmology given as a
        vector or a mapping, ``(cosmologies, masses)`` for a stack.  ``quantity``: "sigma_1d" (default), "sigma_3d",
        "x" or "scatter"."""
        if quantity not in QUANTITIES:
            raise ValueError(f"quantity is one of {QUANTITIES}, not {quantity!r}")
        single = normalize(theta, self.theta_keys).ndim == 1
        values = self.predict(theta, log10M, allow_outside=allow_outside, extrapolate=extrapolate)[quantity]
        return values[0] if single else values


# ---------------- training ----------------

def stack_targets(median, e_median, scatter, e_scatter):
    """The two targets side by side, ``(cosmologies, 52)``: 26 bins of ln median, then 26 of ln scatter."""
    return np.hstack([median, scatter]), np.hstack([e_median, e_scatter])


def fit_processes(Xn, Y, Yerr, *, rounds=ROUNDS, scale_starts=SCALE_STARTS, log=None):
    """The processes of the two targets from standardised cosmologies and the stacked targets of :func:`stack_targets`.

    The search for the shared length scales starts from ``scale_starts`` standard deviations; the start with the best
    likelihood is carried on and its bins refitted from several starting points (:mod:`.shared_gp`).
    """
    n = Y.shape[1] // 2
    gps = {}
    for j, t in enumerate(TARGETS):
        y, e = Y[:, j * n:(j + 1) * n], Yerr[:, j * n:(j + 1) * n]
        first = [SharedScaleGP(np.full(Xn.shape[1], np.log(s))).fit(Xn, y, e, rounds=rounds, refine=False)
                 for s in scale_starts]
        best = min(first, key=lambda g: g.nll_)
        gps[t] = SharedScaleGP(best.log_ell).fit(Xn, y, e, warm=best.hyper(), rounds=rounds)
        if log is not None:
            jitter = [h[1] for h in gps[t].hyper()]
            log(f"{t}: -ln L from the starts {tuple(scale_starts)}: {[round(g.nll_, 1) for g in first]}; final "
                f"{gps[t].nll_:.1f}, log length scales {np.round(gps[t].log_ell, 2)}, ln extra scatter "
                f"{min(jitter):.1f} to {max(jitter):.1f}")
    return gps


def build_emulator(gravity, theta, Y, Yerr, *, ratio_cap_low=None, continuation_error=None, meta=None, **fit):
    """Fit and wrap: the emulator of one gravity from its training cosmologies and stacked targets."""
    Xn, x_mean, x_std = standardize(theta, KEYS[gravity])
    theta = np.asarray(theta, float)
    return HaloDispersionEmulator(gravity, x_mean=x_mean, x_std=x_std, theta_min=theta.min(0), theta_max=theta.max(0),
                                  gps=fit_processes(Xn, np.asarray(Y, float), np.asarray(Yerr, float), **fit),
                                  ratio_cap_low=ratio_cap_low, continuation_error=continuation_error, meta=meta)


def leave_one_out(emulator, theta, Y, Yerr):
    """Leave one training cosmology out with the hyperparameters of the full fit: predicted minus measured for the
    emulator's own targets (for fRn1 the logarithm of the ratio to LCDM), ``{target: (cosmologies, 26)}``, and the
    indices of the interior cosmologies (within 2.5 standard deviations of the centre of the design)."""
    from haloemu.core.loo import corner_indices
    theta = np.asarray(theta, float)
    Xn = (theta - emulator.x_mean) / emulator.x_std
    n, out = Y.shape[1] // 2, {}
    for j, t in enumerate(TARGETS):
        y, e = Y[:, j * n:(j + 1) * n], Yerr[:, j * n:(j + 1) * n]
        pred = np.array([emulator.gps[t].refit_without(Xn, y, e, i)[0] for i in range(len(Xn))])
        pred[~np.isfinite(y)] = np.nan
        out[t] = pred - y
    return out, np.setdiff1d(np.arange(len(Xn)), corner_indices(Xn, mode="radius", radius=2.5))


__all__ = ["HaloDispersionEmulator", "CONTINUATION", "EXTRAPOLATION_RANGE", "QUANTITIES", "stack_targets",
           "fit_processes", "build_emulator", "leave_one_out"]
