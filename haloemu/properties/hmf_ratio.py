"""Cumulative halo mass function emulated as a ratio to an analytical formula.

LCDM: ``n(>=M | theta) = r(M | theta) * n_ref(>=M | theta)`` with ``n_ref``
the Tinker et al. (2008) reference of :mod:`haloemu.properties.hmf_reference`
and ``r`` a PCA + Gaussian-process emulator of the measured ratio (the ratio
itself, not its logarithm).

fRn1: ``n_fR(>=M | theta_5) = r_B(M | theta_5) * B_ref(M | theta_5) * n_LCDM``
with ``B_ref`` the screening reference of
:mod:`haloemu.properties.hmf_fr_reference`, ``r_B`` a PCA + Gaussian-process
emulator of the measured seed-paired ratio divided by that reference, and
``n_LCDM`` the LCDM emulator above (:class:`HMFScreenedRatioEmulator`,
2026-10-02). Before that date the fRn1 ratio was emulated without a
reference (``MGBoostEmulator``).

:class:`HMFRatioRouter` serves the ratio emulator and nothing else: the two
earlier mass function emulators (the cleaned direct fit of 2026-09-09 and the
historical raw emulator) were removed from its routes on 2026-10-01 by the
user's decision. They cannot be selected in any ``hmf`` call. Copies stay
stored in the file only as the fixed inputs of the released emulators that
were trained with them (density-threshold bias; differential bias, xi_hh,
xi_hh_excl, vel_binned), which receive them by their recorded checksums
through ``Registry.load_dependency``.

Beyond the highest trained threshold the prediction can be continued on
request (``extrapolate=True``): the ratio is held at its value at the last
trained threshold, i.e. the reference is rescaled to pass through the last
emulated point. Below the lowest trained threshold the LCDM abundance alone is
extrapolated, with ``extrapolate="low"`` or ``"both"`` (2026-12-17,
:mod:`haloemu.properties.hmf_low_mass`); ``extrapolate=True`` refuses those
masses.
Holding the ratio drops its slope, so d ln n / d log10 M jumped at the join
(by -2.6 to +7.8 per cent of itself over the LCDM design); a file that
records ``HIGH_MASS_SLOPE_JOIN`` (2026-10-18, user: "fix the mass function's
kink at 10^14.7") carries the slope of ln n over the first 0.2 dex above the
join and returns to the held curve there, so n(>=M) is continuous in slope
and unchanged from 0.2 dex above the join on.

The fRn1/LCDM ratio alone is continued below the lowest trained threshold on
request (``ratio_to_lcdm_mass(..., extrapolate=True)``, user's decision of
2026-10-02): the differential mass function returns to the Li & Hu (2011)
form, which is the screening reference of the emulator, and the cumulative
ratio follows by adding up haloes (``RATIO_CONTINUATION``).

Above the highest trained threshold the fRn1/LCDM ratio of the emulator with
the mass in units of the screening mass is continued by its own Gaussian
process (``RATIO_HIGH_MASS_CONTINUATION``, 2026-10-03): at the mass
coordinate reached there by a strong-field cosmology, cosmologies with a
lower screening mass have trained points; for the weakest fields that
coordinate lies beyond every training point and the process returns to its
mean, so the continued ratio is floored at one (version 2, 2026-10-03: in
Hu-Sawicki f(R) the abundance is never below the LCDM one), or at the
emulated ratio at the highest trained threshold if that is lower. n_fR(>=M)
is then the LCDM continuation (ratio to the formula held, which drops the
slope of that ratio at the highest trained threshold) times the continued
ratio. The emulator file must record the rule for it to be served; without
the record the ratio is held, as before.
"""

from __future__ import annotations

import numpy as np

from haloemu.core import memo
from haloemu.core.emulator import SavedEmulator
from haloemu.core.theta import as_matrix, normalize
from haloemu.properties.boost import MGBoostEmulator
import haloemu.properties.hmf_fr_reference as hmf_fr_reference
import haloemu.properties.hmf_reference as hmf_reference
from haloemu.properties.hmf_low_mass import split_sides
from haloemu.properties.hmf_strict_routes import HMFStrictRouter

#: message of every call that asks for one of the removed emulators
REMOVED = ("the earlier mass function emulators (cleaned direct fit, historical raw) were removed "
           "on 2026-10-01; hmf serves the ratio emulator only (cleaning in (None, 'strict'), "
           "route in (None, 'strict', 'coarse'))")

#: highest mass served by the continuation; the count itself is bounded at
#: 10^15.5 Msun/h, and the continuation was checked against the 100-box
#: fiducial up to this mass (z=0.25)
CONTINUATION_MAX_LOG10M = 15.3

#: high-mass continuation of the fRn1/LCDM ratio of the emulator with the mass
#: in units of the screening mass (user's instruction of 2026-10-03); recorded
#: in the metadata of an emulator file that serves it
RATIO_HIGH_MASS_CONTINUATION = {
    "version": 2,
    "quantity": "n_fR(>=M) / n_LCDM(>=M) above the highest trained threshold, up to log10 M = 15.3",
    "mass_step_dex": 0.02,
    "rule": "B(M) = Q(theta, log10 M/M_th) B_ref(M): the Gaussian process over the cosmology and the mass "
            "in units of the screening mass evaluated beyond the highest trained threshold, times the "
            "screening reference; joins the emulator at the highest trained threshold",
    "floor": "B(M) is never below one, nor below the emulated ratio at the highest trained threshold "
             "(version 2: beyond the trained range of the mass coordinate the process returns to its "
             "mean, below one; in Hu-Sawicki f(R) the abundance is never below the LCDM one)",
    "abundance": "n_fR(>=M) = [LCDM continuation: ratio to the Tinker et al. (2008) formula held, which "
                 "drops the slope of that ratio at the highest trained threshold] x B(M)",
    "without_the_record": "the ratio is held at its value at the highest trained threshold",
}

#: join of the high-mass continuation in slope (2026-10-18); recorded in the
#: metadata of an emulator file that serves it, else the continuation joins in
#: value only. In a file that records it, the clause of
#: ``RATIO_HIGH_MASS_CONTINUATION["abundance"]`` that the held ratio "drops the
#: slope" holds from M_c + 0.2 dex on only. The join is continuous in slope, not
#: in curvature (b(M) = dB/dn of a bias emulator is then continuous but kinked
#: at M_c), and it is a smoothness choice: against the counts above 10^14.7 it
#: is neutral to slightly worse than the held ratio (review of 2026-10-19,
#: analysis/hmf_slope_join_review_20261019_v1/). Each gravity's file carries its
#: own step, so inside the window n_fR / n_LCDM differs from
#: ``ratio_to_lcdm_mass`` by up to 0.2 per cent (0.003 at F5).
HIGH_MASS_SLOPE_JOIN = {
    "version": 1,
    "quantity": "ln n(>=M) from the highest trained threshold M_c to M_c + 0.2 dex",
    "width_dex": 0.2,
    "rule": "the continuation (the ratio to the Tinker et al. (2008) formula held, times the continued fRn1/LCDM "
            "ratio where recorded) is multiplied by exp[(s_e - s_c) D t (1 - t)^2], t = (log10 M - log10 M_c) / D, "
            "D = width_dex, with s_e and s_c the slopes d ln n / d log10 M of the emulated curve (its monotone "
            "interpolant) and of the continuation (its interpolants) at M_c: n(>=M) keeps its value at M_c, is "
            "continuous in slope there and equals the continuation from M_c + D on",
}

#: low-mass continuation of the fRn1/LCDM ratio; recorded in the metadata of
#: an emulator that serves it and compared with this record at every call, so
#: its text stays as recorded: since 2026-12-17 the LCDM mass function does have
#: a low-mass extrapolation (hmf_low_mass), n_fR below M_j is still not served
RATIO_CONTINUATION = {
    "version": 1,
    "quantity": "n_fR(>=M) / n_LCDM(>=M) below the lowest trained threshold M_j",
    "min_log10M": 11.0,
    "mass_step_dex": 0.02,
    "form": "Li & Hu (2011) interpolation of the variance between linear f(R) and LCDM: the screening "
            "reference of the emulator, with its fitted screening numbers",
    "rule": "ratio of the differential mass functions R(M) = R_form(M) q_j^[(M / M_j)^beta]; q_j is the "
            "emulator over the form in the lowest trained bin, beta the screening exponent of the form; "
            "B(M) = [B(M_j) N(M_j) + sum of R dN] / N(M) with N the Tinker et al. (2008) LCDM abundance "
            "of the reference, used as weights",
    "abundance_below_M_j": "not served: the LCDM mass function has no low-mass continuation",
}


class HMFRatioEmulator(SavedEmulator):
    """LCDM cumulative mass function: emulated ratio times the reference."""

    def __init__(self, model, *, redshift, **kw):
        super().__init__(model, **kw)
        self.redshift = float(redshift)
        self.reference = dict(hmf_reference.REFERENCE)

    def reference_abundance(self, theta):
        """n_ref(>=M) on the trained thresholds, shape ``(m, Nc)``."""
        rows = as_matrix(theta, self.theta_keys)
        return np.stack([hmf_reference.cumulative_reference(row, self.redshift, self.coord)
                         for row in rows])

    def ratio(self, theta, *, return_var: bool = False):
        """The emulated ratio n / n_ref on the trained thresholds."""
        return SavedEmulator.predict(self, theta, return_var=return_var, seed_debias=False)

    @memo.memoized
    def predict(self, theta, *, return_var: bool = False, seed_debias: bool | None = None):
        """n(>=M) on the trained thresholds; ``seed_debias`` is inert here."""
        reference = self.reference_abundance(theta)
        if return_var:
            ratio, variance = self.ratio(theta, return_var=True)
            return ratio * reference, variance * reference ** 2
        return self.ratio(theta) * reference

    def predict_cov(self, theta, *, seed_debias: bool | None = None):
        """Covariance of the emulated ratio, scaled by the reference."""
        reference = self.reference_abundance(theta)
        cov = SavedEmulator.predict_cov(self, theta, seed_debias=False)
        return cov * reference[:, :, None] * reference[:, None, :]


class HMFScreenedRatioEmulator(MGBoostEmulator):
    """fRn1 cumulative mass function: emulated ratio to a screening reference.

    The model emulates ``r_B = B / B_ref`` with ``B = n_fR / n_LCDM`` measured
    on pairs of boxes that share their initial conditions. The prediction is
    ``r_B * B_ref * n_LCDM``, the last factor from the embedded LCDM emulator.
    The variance is that of ``r_B`` scaled by the two deterministic factors;
    it omits the error of the LCDM emulator.
    """

    def __init__(self, model, *, redshift, screening, **kw):
        kw.setdefault("mode", "ratio")
        super().__init__(model, **kw)
        if self.mode != "ratio":
            raise ValueError("the screened fRn1 mass function is a ratio to LCDM")
        self.redshift = float(redshift)
        self.screening = tuple(float(v) for v in screening)
        if len(self.screening) != hmf_fr_reference.N_SCREENING:
            raise ValueError("the screening numbers are (log10 M_0, p, q, beta, A)")
        self.fr_reference = dict(hmf_fr_reference.FR_REFERENCE)

    def reference_ratio(self, theta):
        """B_ref on the trained thresholds, shape ``(m, Nc)``."""
        rows = as_matrix(theta, self.theta_keys)
        return np.stack([hmf_fr_reference.reference_ratio(row, self.redshift, self.coord, self.screening)
                         for row in rows])

    def ratio_to_lcdm(self, theta, *, return_var: bool = False):
        """The emulated n_fR / n_LCDM on the trained thresholds."""
        theta = normalize(theta, self.theta_keys)
        reference = self.reference_ratio(theta)
        if return_var:
            ratio, variance = SavedEmulator.predict(self, theta, return_var=True, seed_debias=False)
            return ratio * reference, variance * reference ** 2
        return SavedEmulator.predict(self, theta, seed_debias=False) * reference

    def _low_mass_ratio(self, row, emulated):
        """(grid, B) from ``RATIO_CONTINUATION['min_log10M']`` to the lowest trained threshold."""
        step, low = RATIO_CONTINUATION["mass_step_dex"], float(self.coord[0])
        join = int(round((low - RATIO_CONTINUATION["min_log10M"]) / step))
        first = join + int(round((float(self.coord[1]) - low) / step))
        grid = np.round(low + step * (np.arange(first + 1) - join), 8)
        table = hmf_fr_reference.ReferenceTable(row, self.redshift, grid)
        form, lcdm = table.ratio(self.screening), table.cumulative_lcdm[:first + 1]
        in_bin = lcdm[join] - lcdm[first]                       # LCDM haloes of the lowest trained bin
        in_form = (form[join] * lcdm[join] - form[first] * lcdm[first]) / in_bin
        in_emulator = (emulated[0] * lcdm[join] - emulated[1] * lcdm[first]) / in_bin
        offset = in_emulator / in_form
        if not (np.isfinite(offset) and offset > 0):
            raise ValueError("the emulated ratio cannot be continued: no positive differential ratio at the join")
        counts = lcdm[:join] - lcdm[1:join + 1]
        form_ratio = (form[:join] * lcdm[:join] - form[1:join + 1] * lcdm[1:join + 1]) / counts
        below = low - (grid[:join] + 0.5 * step)                # dex below the join, bin centres
        ratio = form_ratio * offset ** (10.0 ** (-self.screening[3] * below))
        added = np.cumsum((ratio * counts)[::-1])[::-1]
        out = np.concatenate([(emulated[0] * lcdm[join] + added) / lcdm[:join], [emulated[0]]])
        return grid[:join + 1], out

    def _high_mass_ratio(self, row, emulated):
        """(grid, B) from the highest trained threshold to ``CONTINUATION_MAX_LOG10M``: the ratio held."""
        cap = float(self.coord[-1])
        grid = np.round(cap + 0.02 * np.arange(int(round((CONTINUATION_MAX_LOG10M - cap) / 0.02)) + 1), 8)
        return grid, np.full(grid.size, emulated[-1])

    def ratio_to_lcdm_mass(self, theta, log10M, *, extrapolate: bool = False, high_mass: str = "rule"):
        """n_fR(>=M) / n_LCDM(>=M) at arbitrary masses.

        Inside the trained thresholds: monotone interpolation of the emulated
        ratio. With ``extrapolate=True`` the ratio is continued above the
        highest trained threshold (up to ``CONTINUATION_MAX_LOG10M``) by the
        rule of the class (``high_mass="rule"``: held at its last value for
        this class; the process continued in the mass coordinate, floored at
        one, for :class:`haloemu.properties.hmf_fr_mass_gp.HMFScreenedMassGPEmulator`;
        ``high_mass="held"`` holds it for any class) and below the lowest one
        with the Li & Hu form (down to ``RATIO_CONTINUATION['min_log10M']``).
        Between the thresholds this interpolation of ln B differs from the
        ratio of two interpolated abundances by up to 0.1 per cent.
        """
        from scipy.interpolate import PchipInterpolator

        theta = normalize(theta, self.theta_keys)
        mass = np.atleast_1d(np.asarray(log10M, dtype=float))
        if mass.ndim != 1 or not np.isfinite(mass).all():
            raise ValueError("log10M must be a finite one-dimensional array")
        low, cap = float(self.coord[0]), float(self.coord[-1])
        floor, ceiling = (RATIO_CONTINUATION["min_log10M"], CONTINUATION_MAX_LOG10M) if extrapolate else (low, cap)
        if np.any(mass < floor - 1.0e-12) or np.any(mass > ceiling + 1.0e-12):
            raise ValueError(f"the ratio to LCDM is served for log10M in [{floor}, {ceiling}]"
                             + ("" if extrapolate else "; the continuation needs extrapolate=True"))
        mass = np.clip(mass, floor, ceiling)
        below, above = mass < low, mass > cap
        out = []
        for row, emulated in zip(np.atleast_2d(theta), np.atleast_2d(self.ratio_to_lcdm(theta))):
            if not np.isfinite(emulated).all() or np.any(emulated <= 0):
                raise ValueError("the emulated ratio to LCDM must be finite and positive")
            values = np.empty(mass.size)
            inside = ~(below | above)
            values[inside] = np.exp(PchipInterpolator(self.coord, np.log(emulated))(mass[inside]))
            if above.any():
                if high_mass == "held":
                    grid, continued = HMFScreenedRatioEmulator._high_mass_ratio(self, row, emulated)
                else:
                    grid, continued = self._high_mass_ratio(row, emulated)
                values[above] = np.exp(PchipInterpolator(grid, np.log(continued))(mass[above]))
            if below.any():
                grid, continued = self._low_mass_ratio(row, emulated)
                values[below] = np.exp(PchipInterpolator(grid, np.log(continued))(mass[below]))
            out.append(values)
        out = np.stack(out)
        return out[0] if np.ndim(theta) == 1 else out

    @memo.memoized
    def predict(self, theta, *, return_var: bool = False, seed_debias: bool | None = None):
        """n_fR(>=M) on the trained thresholds; ``seed_debias`` is inert here."""
        theta = normalize(theta, self.theta_keys)
        base = self._base(theta)
        if return_var:
            ratio, variance = self.ratio_to_lcdm(theta, return_var=True)
            return ratio * base, variance * base ** 2
        return self.ratio_to_lcdm(theta) * base

    def predict_cov(self, theta, *, seed_debias: bool | None = None):
        """Covariance of the emulated ratio, scaled by the reference and the LCDM emulator."""
        theta = normalize(theta, self.theta_keys)
        scale = self.reference_ratio(theta) * self._base(theta)
        cov = SavedEmulator.predict_cov(self, theta, seed_debias=False)
        return cov * scale[:, :, None] * scale[:, None, :]


def _slope_join(x, cap, width, step):
    """ln of the factor of ``HIGH_MASS_SLOPE_JOIN``: step D t (1 - t)^2 for 0 <= t <= 1, zero beyond."""
    t = np.clip((np.asarray(x, dtype=np.float64) - cap) / width, 0.0, 1.0)
    return step * width * t * (1.0 - t) ** 2


class HMFRatioRouter(HMFStrictRouter):
    """The ratio emulator; the earlier emulators are stored inputs, not routes."""

    _serves_high_side = True

    def __init__(self, *, strict_artifact, raw_artifact, previous_router, meta):
        self.previous = previous_router
        super().__init__(strict_artifact=strict_artifact, raw_artifact=raw_artifact, meta=meta)

    # ---------------- contract ----------------

    def _reference_emulator(self):
        """The LCDM ratio emulator behind the default route."""
        art = self.strict
        base = getattr(art, "base_artifact", None)
        return art if base is None else base

    def _verify_contract(self):
        super()._verify_contract()
        reference = self._reference_emulator()
        if not isinstance(reference, HMFRatioEmulator):
            raise ValueError("the default HMF must be built on the ratio emulator")
        if reference.reference != hmf_reference.REFERENCE:
            raise ValueError("the emulator was trained with a different analytical reference")
        if not np.isclose(reference.redshift, float(self.meta.get("redshift")), rtol=0.0, atol=1.0e-12):
            raise ValueError("redshift of the reference differs from the emulator")
        if isinstance(self.strict, HMFScreenedRatioEmulator):
            if self.strict.fr_reference != hmf_fr_reference.FR_REFERENCE:
                raise ValueError("the emulator was trained with a different f(R) reference")
            if not np.isclose(self.strict.redshift, reference.redshift, rtol=0.0, atol=1.0e-12):
                raise ValueError("redshift of the f(R) reference differs from the emulator")
            recorded = self._contract_meta.get("fr_reference", {}).get("screening_values")
            if recorded is None or tuple(recorded) != self.strict.screening:
                raise ValueError("the screening numbers differ from their recorded values")
            from haloemu.properties.hmf_fr_mass_gp import MASS_GP, HMFScreenedMassGPEmulator
            if isinstance(self.strict, HMFScreenedMassGPEmulator):
                mass_gp = self._contract_meta.get("mass_gp") or {}
                if {k: mass_gp.get(k) for k in MASS_GP} != MASS_GP or self.strict.mass_gp != MASS_GP:
                    raise ValueError("the emulator was built with a different process over the mass coordinate")
        recorded = self._contract_meta.get("ratio_continuation")
        if self.meta.get("ratio_continuation") != recorded:
            raise ValueError("the continuation of the ratio differs from its recorded contract")
        if recorded is not None and (recorded != RATIO_CONTINUATION
                                     or not isinstance(self.strict, HMFScreenedRatioEmulator)):
            raise ValueError("the recorded continuation of the ratio is not the one of this code")
        recorded = self._contract_meta.get("high_mass_slope_join")
        if self.meta.get("high_mass_slope_join") != recorded:
            raise ValueError("the slope join of the high-mass continuation differs from its recorded contract")
        if recorded is not None and recorded != HIGH_MASS_SLOPE_JOIN:
            raise ValueError("the recorded slope join of the high-mass continuation is not the one of this code")
        recorded = self._contract_meta.get("ratio_high_mass_continuation")
        if self.meta.get("ratio_high_mass_continuation") != recorded:
            raise ValueError("the high-mass continuation of the ratio differs from its recorded contract")
        if recorded is not None and (recorded != RATIO_HIGH_MASS_CONTINUATION
                                     or type(self.strict).__name__ != "HMFScreenedMassGPEmulator"):
            raise ValueError("the recorded high-mass continuation of the ratio is not the one of this code "
                             f"(recorded version {recorded.get('version')}, code version "
                             f"{RATIO_HIGH_MASS_CONTINUATION['version']}); re-record it with "
                             "haloemu.campaigns.hmf_fr_mass_gp_release high_mass")
        previous = getattr(self, "previous", None)
        if not isinstance(previous, HMFStrictRouter) or isinstance(previous, HMFRatioRouter):
            raise ValueError("the preserved previous default must be the cleaned direct emulator")
        if tuple(previous.theta_keys) != self.theta_keys or not np.array_equal(previous.coord, self.coord):
            raise ValueError("preserved and current HMF differ in thresholds or parameters")
        source = self._contract_meta.get("components", {}).get("previous_default", {})
        if len(str(source.get("sha256", ""))) != 64:
            raise ValueError("the preserved previous default needs its recorded checksum")
        if self.meta.get("available_cleanings") != ["strict"] or set(self.meta.get("routes") or {}) != {"strict"}:
            raise ValueError("the ratio emulator is the only route of this mass function")

    def pinned_previous_default(self, pinned_sha256):
        """The cleaned direct emulator of 2026-09-09, identified by its file checksum.

        Not a route of ``hmf``: handed only to a recipe that was trained with
        it, as the complete emulator object it was, so that recipe is served
        the same numbers bit for bit.
        """
        from haloemu.registry import ArtifactIntegrityError
        self._verify_contract()
        source = self._contract_meta.get("components", {}).get("previous_default", {})
        if not pinned_sha256 or source.get("sha256") != pinned_sha256:
            raise ArtifactIntegrityError("preserved HMF default does not match the recipe checksum")
        return self.previous

    def _select(self, theta, cleaning, route):
        if cleaning not in (None, "strict") or route not in (None, "strict", "coarse"):
            raise ValueError(REMOVED)
        return super()._select(theta, cleaning, route)

    # ---------------- the fRn1/LCDM ratio ----------------

    def ratio_to_lcdm_mass(self, theta, log10M, *, extrapolate=None, cleaning=None, route=None):
        """n_fR(>=M) / n_LCDM(>=M) at arbitrary masses (fRn1 emulator with the screening reference).

        With ``extrapolate=True`` the ratio is also served above the highest
        trained threshold (by the rule the file records: its process continued
        in the mass coordinate, floored at one; else held at its last value)
        and below the lowest one,
        down to ``RATIO_CONTINUATION['min_log10M']``, where it returns to the
        Li & Hu form. The abundance itself is not served below the lowest
        trained threshold.
        """
        _, art = self._select(theta, cleaning, route)
        if not isinstance(art, HMFScreenedRatioEmulator):
            raise ValueError("the ratio to LCDM is served by the fRn1 emulator with the screening reference only")
        if extrapolate and self._contract_meta.get("ratio_continuation") != RATIO_CONTINUATION:
            raise ValueError("this emulator file does not record the continuation of the ratio")
        return art.ratio_to_lcdm_mass(normalize(theta, self.theta_keys), log10M, extrapolate=bool(extrapolate),
                                      high_mass=self._high_mass_rule())

    def _high_mass_rule(self):
        """``"rule"`` when the emulator file records the high-mass continuation of the ratio, else ``"held"``."""
        return "rule" if self._contract_meta.get("ratio_high_mass_continuation") == RATIO_HIGH_MASS_CONTINUATION else "held"

    # ---------------- continuation in mass ----------------

    def _reference_log_curve(self, row):
        """ln n_ref as a function of log10 M for one cosmology (PCHIP)."""
        from scipy.interpolate import PchipInterpolator

        reference = self._reference_emulator()
        columns = [self.theta_keys.index(key) for key in reference.theta_keys]
        grid, cumulative = hmf_reference.reference_curve(
            np.asarray(row, dtype=np.float64)[columns], reference.redshift, self.coord[0])
        return PchipInterpolator(grid[:-1], np.log(cumulative[:-1]), extrapolate=False)

    def _continued_log_curves(self, theta, label, route):
        """Per cosmology: ln n on the trained range and its continuation above."""
        from scipy.interpolate import PchipInterpolator

        rows = np.atleast_2d(normalize(theta, self.theta_keys))
        cap = float(self.coord[-1])
        ratio_rule = self._high_mass_rule() == "rule" and label == "strict"
        join = self._contract_meta.get("high_mass_slope_join") == HIGH_MASS_SLOPE_JOIN
        width = float(HIGH_MASS_SLOPE_JOIN["width_dex"])
        out = []
        for row, inside in zip(rows, self._curves(theta, label, route)):
            reference = self._reference_log_curve(row)
            offset = float(inside(cap) - reference(cap))         # ln of the ratio to the formula held fixed
            slope = float(reference.derivative()(cap))           # of the continuation at the join
            if ratio_rule:                                       # fRn1: times the continued ratio to LCDM
                emulated = self.strict.ratio_to_lcdm(row)[0]
                grid, continued = self.strict._high_mass_ratio(row, emulated)
                extra = PchipInterpolator(grid, np.log(continued / continued[0]), extrapolate=False)
                slope += float(extra.derivative()(cap))
                held = (lambda x, f=reference, c=offset, g=extra: f(x) + c + g(x))
            else:
                held = (lambda x, f=reference, c=offset: f(x) + c)
            if join:                                             # carry the slope over the first width dex
                step = float(inside.derivative()(cap)) - slope
                out.append((inside, lambda x, h=held, d=step: h(x) + _slope_join(x, cap, width, d)))
            else:
                out.append((inside, held))
        return out

    def predict_mass(self, theta, log10M, *, extrapolate=None, cleaning=None, route=None):
        """n(>=M) at arbitrary masses.

        Inside the trained thresholds: monotonic interpolation. With
        ``extrapolate=True`` the prediction is continued above the highest
        trained threshold up to ``CONTINUATION_MAX_LOG10M``: the ratio to the
        Tinker et al. (2008) formula is held at its last trained value, and for
        fRn1 with the high-mass record the result is multiplied by the
        fRn1/LCDM ratio continued by its own process
        (``RATIO_HIGH_MASS_CONTINUATION``). Holding the ratio drops its slope;
        a file that records ``HIGH_MASS_SLOPE_JOIN`` carries the slope of ln n
        over the first 0.2 dex and is continuous in slope there, else d ln n /
        d log10 M jumps at the highest trained threshold (by +1.9 per cent of
        itself at the median of the LCDM design, -2.6 to +7.8). Masses below
        the lowest trained threshold are served for LCDM only, with
        ``extrapolate="low"`` (not above the trained thresholds) or
        ``"both"``, down to log10 M = 11
        (:mod:`haloemu.properties.hmf_low_mass`); ``"high"`` is ``True``.
        """
        low_side, extrapolate = split_sides(extrapolate)
        if low_side:
            return self._predict_mass_low(theta, log10M, high=extrapolate, cleaning=cleaning, route=route)
        label, _ = self._select(theta, cleaning, route)
        if not extrapolate:
            return super().predict_mass(theta, log10M, extrapolate=extrapolate,
                                        cleaning=cleaning, route=route)
        mass = np.atleast_1d(np.asarray(log10M, dtype=float))
        if mass.ndim != 1 or not np.isfinite(mass).all():
            raise ValueError("log10M must be a finite one-dimensional array")
        low, cap = float(self.coord[0]), float(self.coord[-1])
        if np.any(mass < low - 1.0e-12):
            raise ValueError(f"no continuation of n(>=M) below the lowest trained threshold {low}"
                             + ("; the fRn1/LCDM ratio alone is continued (ratio_to_lcdm_mass)"
                                if isinstance(self.strict, HMFScreenedRatioEmulator)
                                else '; the LCDM low-mass extrapolation needs extrapolate="low" or "both"'))
        if np.any(mass > CONTINUATION_MAX_LOG10M + 1.0e-12):
            raise ValueError(f"the continuation is served up to log10M={CONTINUATION_MAX_LOG10M}")
        inside = mass <= cap + 1.0e-12
        out = []
        for trained, continued in self._continued_log_curves(theta, label, route):
            values = np.empty(mass.size)
            values[inside] = np.exp(trained(np.clip(mass[inside], low, cap)))
            values[~inside] = np.exp(continued(np.minimum(mass[~inside], CONTINUATION_MAX_LOG10M)))
            out.append(values)
        out = np.stack(out)
        return out[0] if np.ndim(normalize(theta, self.theta_keys)) == 1 else out

    def mass_from_abundance(self, theta, abundance, *, cleaning=None, route=None, extrapolate=False):
        """Invert the served curve; ``extrapolate=True`` includes the continuation above the trained
        thresholds, ``"low"`` the LCDM low-mass extrapolation, ``"both"`` the two."""
        low_side, extrapolate = split_sides(extrapolate)
        if low_side:
            return self._mass_from_abundance_low(theta, abundance, high=extrapolate, cleaning=cleaning, route=route)
        label, _ = self._select(theta, cleaning, route)
        if not extrapolate:
            return super().mass_from_abundance(theta, abundance, cleaning=cleaning, route=route)
        from scipy.optimize import brentq

        density = np.atleast_1d(np.asarray(abundance, dtype=float))
        if density.ndim != 1 or not np.isfinite(density).all() or np.any(density <= 0):
            raise ValueError("abundance must be a finite positive one-dimensional array")
        target = np.log(density)
        low, cap = float(self.coord[0]), float(self.coord[-1])
        result = []
        for trained, continued in self._continued_log_curves(theta, label, route):
            highest, at_cap = float(trained(low)), float(trained(cap))
            lowest = float(continued(CONTINUATION_MAX_LOG10M))
            if np.any(target < lowest - 1.0e-12) or np.any(target > highest + 1.0e-12):
                raise ValueError("abundance outside the served HMF range")
            masses = []
            for value in np.clip(target, lowest, highest):
                if value >= at_cap:
                    masses.append(brentq(lambda x: float(trained(x) - value), low, cap, xtol=1.0e-12))
                else:
                    masses.append(brentq(lambda x: float(continued(x) - value), cap,
                                         CONTINUATION_MAX_LOG10M, xtol=1.0e-12))
            result.append(masses)
        out = np.asarray(result)
        return out[0] if np.ndim(normalize(theta, self.theta_keys)) == 1 else out
