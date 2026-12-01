"""Shared machinery for the ABCS phase-matched response emulators.

Every ABCS trained property emulates the response to the fiducial
cosmology at the shared phase (per abcs_frozed_seed_note.md):

* ratio mode (sign-definite columns):    R(theta) = S(theta) / S(c000)
* additive mode (zero-crossing columns): D(theta) = S(theta) - S(c000)

The artifact stores the c000 ph000 measurement ``s0_ph000`` and predicts
``R_emu x s0`` (or ``D_emu + s0``) — the phase-matched frame.  Anchoring to
the 25-phase c000 ensemble mean is a standard ``core.debias`` block attached
by :func:`build_anchor_block` once the anchor phases are measured:

* ratio:    eps  = s0 / s_ens  (multiplicative)  ->  served R_emu x s_ens
* additive: delta = s0 - s_ens (additive)        ->  served D_emu + s_ens

so ``predict(theta)`` returns ensemble-anchored science predictions by
default and ``predict(theta, seed_debias=False)`` returns the ph000-frame
prediction for comparisons against the phase-matched grid simulations —
exactly the prediction-time convention of the frozen-seed note, with the
anchor's calibration noise propagated by ``debias.apply``/``apply_cov``.
"""

from __future__ import annotations

import numpy as np

from haloemu.core import debias
from haloemu.core.bundle import TrainingBundle
from haloemu.core.emulator import PCAGPEmulator, SavedEmulator
from haloemu.suites.abacus import (ABCS_THETA_KEYS, Simulation,
                                   base_suite, theta_matrix)

#: registry gravity-slot tag for the AbacusSummit base suite
SUITE_TAG = "ABCS"
REDSHIFT = 0.5

#: house-converged GP defaults (2026-06-16 restarts campaign)
GP_DEFAULTS = dict(kernel="expsquared", mean="constant", weighted=True,
                   n_restarts=10)


class ABCSResponseEmulator(SavedEmulator):
    """Deployable ABCS artifact: response GP x stored fiducial measurement.

    ``mode`` is ``"ratio"`` or ``"additive"``; ``s0_ph000`` is the c000
    ph000 measurement on the trained columns.  ``col_meta`` carries flat
    column labels for surface properties (e.g. ``col_pair``, ``col_r``).
    The ensemble anchor lives in ``seed_debias_`` (absent until the anchor
    phases are measured; predictions are then ph000-frame and
    ``anchored`` is False).
    """

    def __init__(self, model, *, mode: str, s0_ph000, col_meta=None, **kw):
        super().__init__(model, **kw)
        if mode not in ("ratio", "additive"):
            raise ValueError(f"unknown response mode {mode!r}")
        self.mode = mode
        self.s0_ph000 = np.asarray(s0_ph000, dtype=np.float64)
        self.col_meta = {k: np.asarray(v) for k, v in (col_meta or {}).items()}

    # ------------------------------------------------------------ prediction
    @property
    def anchored(self) -> bool:
        return getattr(self, "seed_debias_", None) is not None

    def predict_response(self, theta, *, return_var: bool = False):
        """The raw emulated response R(theta) or D(theta).

        ``seed_debias=False``: the anchor block belongs on the composed
        statistic, not on the response — see :meth:`predict`.
        """
        return super().predict(theta, return_var=return_var,
                               seed_debias=False)

    def predict(self, theta, *, return_var: bool = False, seed_debias=None):
        # the base returns the UNANCHORED response; the anchor block is
        # applied once below, on the composed statistic (the shared
        # convention in haloemu.core.debias)
        resp, rvar = super().predict(theta, return_var=True,
                                     seed_debias=False)
        if self.mode == "ratio":
            mean = resp * self.s0_ph000[None, :]
            var = rvar * self.s0_ph000[None, :] ** 2
        else:
            mean = resp + self.s0_ph000[None, :]
            var = rvar
        mean, var = debias.apply(debias.get_block(self), mean, var,
                                 enabled=seed_debias)
        return (mean, var) if return_var else mean

    def predict_cov(self, theta, *, seed_debias=None):
        cov = super().predict_cov(theta, seed_debias=False)
        if self.mode == "ratio":
            outer = self.s0_ph000[:, None] * self.s0_ph000[None, :]
            cov = cov * outer[None, :, :]
        mean = self.predict(theta, seed_debias=False)
        return debias.apply_cov(debias.get_block(self), mean, cov,
                                enabled=seed_debias)


def build_anchor_block(mode: str, s0_ph000, s_ens, s_ens_sem, *,
                       date: str, calibration: str, validation=None,
                       note: str = "") -> dict:
    """The ensemble anchor as a ``core.debias`` block (see module docstring)."""
    s0 = np.asarray(s0_ph000, dtype=np.float64)
    ens = np.asarray(s_ens, dtype=np.float64)
    sem = np.asarray(s_ens_sem, dtype=np.float64)
    if s0.shape != ens.shape or s0.shape != sem.shape:
        raise ValueError("anchor arrays must match the trained columns")
    if mode == "ratio":
        if not (np.isfinite(ens).all() and (np.abs(ens) > 0).all()
                and (np.sign(ens) == np.sign(s0)).all()):
            raise ValueError("ratio anchor needs sign-consistent, nonzero "
                             "ensemble means on every column")
        correction = s0 / ens
        correction_sem = np.abs(correction) * sem / np.abs(ens)
        block_mode = "multiplicative"
    elif mode == "additive":
        correction = s0 - ens
        correction_sem = sem.copy()
        block_mode = "additive"
    else:
        raise ValueError(f"unknown response mode {mode!r}")
    return {
        "version": 1, "mode": block_mode, "date": str(date),
        "correction": correction.tolist(),
        "correction_sem": correction_sem.tolist(),
        "default_on": True,
        "calibration": str(calibration),
        "validation": dict(validation or {}),
        "note": note or ("25-phase c000 ensemble anchor; pass "
                         "seed_debias=False against ph000 grid boxes"),
    }


# ---------------------------------------------------------------- assembly
def grid_simulations(imodels) -> list[Simulation]:
    """CLI cosmology numbers -> grid simulations (ph000), validated."""
    valid = {int(s.cosmology.id[1:]) for s in base_suite().GRID}
    sims = []
    for imodel in imodels:
        if int(imodel) not in valid:
            raise ValueError(
                f"c{int(imodel):03d} is not in the ABCS emulator grid "
                "(c100-c126, c130-c181)")
        sims.append(Simulation.from_parts(int(imodel), 0))
    return sims


def fiducial_simulation() -> Simulation:
    return base_suite().FIDUCIAL


def response_bundle(*, sims, S, s0, coord, mode: str, yerr,
                    col_meta=None, meta=None) -> TrainingBundle:
    """Assemble a :class:`TrainingBundle` of response targets.

    ``S`` is the (N_sims, Nc) matrix of measured statistics on the kept
    columns, ``s0`` the c000 ph000 measurement, ``yerr`` the response-space
    noise estimate (same shape as the targets).
    """
    S = np.asarray(S, dtype=np.float64)
    s0 = np.asarray(s0, dtype=np.float64)
    if mode == "ratio":
        Y = S / s0[None, :]
    elif mode == "additive":
        Y = S - s0[None, :]
    else:
        raise ValueError(f"unknown response mode {mode!r}")
    if not np.isfinite(Y).all():
        raise ValueError("response targets contain non-finite values — "
                         "the column mask must remove them")

    X = theta_matrix([sim.cosmology for sim in sims])
    x_mean = X.mean(axis=0)
    x_std = X.std(axis=0)
    if not (x_std > 0).all():
        raise ValueError("a theta column does not vary across the grid")
    return TrainingBundle(
        X=X, Xn=(X - x_mean) / x_std, x_mean=x_mean, x_std=x_std,
        Y=Y, Yerr=np.asarray(yerr, dtype=np.float64),
        coord=np.asarray(coord, dtype=np.float64),
        theta_keys=ABCS_THETA_KEYS,
        imodels=np.array([int(sim.cosmology.id[1:]) for sim in sims]),
        meta={"suite": SUITE_TAG, "response_mode": mode,
              "fiducial": fiducial_simulation().name,
              "s0_ph000": s0.tolist(),
              **({"col_meta_keys": sorted(col_meta)} if col_meta else {}),
              **(meta or {})},
    )


def build_response_artifact(bundle, *, mode: str, transform: str,
                            n_components: int, coord_name: str,
                            col_meta=None, jitter_floor_frac: float = 0.0,
                            **overrides) -> ABCSResponseEmulator:
    """Fit the response GP and wrap it as a deployable artifact."""
    settings = {**GP_DEFAULTS, **overrides}
    model = PCAGPEmulator(n_components=int(n_components),
                          transform=transform,
                          jitter_floor_frac=jitter_floor_frac, **settings)
    model.fit(bundle.Xn, bundle.Y, bundle.Yerr)
    s0 = np.asarray(bundle.meta["s0_ph000"], dtype=np.float64)
    return ABCSResponseEmulator(
        model, mode=mode, s0_ph000=s0, col_meta=col_meta,
        x_mean=bundle.x_mean, x_std=bundle.x_std, coord=bundle.coord,
        coord_name=coord_name, theta_keys=bundle.theta_keys,
        meta={k: v for k, v in bundle.meta.items() if k != "s0_ph000"},
    )


def in_sample_response_metrics(artifact, bundle) -> dict:
    """Quick acceptance numbers: in-sample response residuals plus the
    fiducial identity check (R(theta_c000) must be 1 / D must be 0 —
    c000 is never in the training set)."""
    resp = artifact.predict_response(bundle.X)
    if bundle.meta["response_mode"] == "ratio":
        frac = np.abs(resp / bundle.Y - 1.0)
    else:
        scale = np.maximum(np.abs(bundle.Y), np.abs(bundle.Y).mean())
        frac = np.abs(resp - bundle.Y) / scale
    from haloemu.suites.abacus import Cosmology, theta_from_cosmology
    theta0 = theta_from_cosmology(Cosmology.from_id("c000"))
    resp0 = artifact.predict_response(theta0)[0]
    ident = np.abs(resp0 - 1.0) if bundle.meta["response_mode"] == "ratio" \
        else np.abs(resp0)
    return {
        "in_sample_median_frac": float(np.median(frac)),
        "in_sample_p95_frac": float(np.percentile(frac, 95)),
        "in_sample_max_frac": float(frac.max()),
        "fiducial_identity_median": float(np.median(ident)),
        "fiducial_identity_max": float(ident.max()),
        "n_models": int(bundle.Y.shape[0]),
        "n_columns": int(bundle.Y.shape[1]),
        "anchored": bool(getattr(artifact, "seed_debias_", None)),
    }
