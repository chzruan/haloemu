"""Deployable peak-height b(>M) emulator: predict from *arbitrary* raw θ.

The :class:`PeakHeightEmulator` wraps a universal b(ν) baseline + a θ-residual
GP into a single artifact whose ``predict(θ)`` works for any cosmology — peak
height ν = δ_c/σ(M; θ) is computed analytically (colossus EH98) at call time, so
no per-cosmology ``PkTable`` is needed. The *training* ν is computed the same
way for self-consistency.

    from haloemu.properties.bias_cumulative import PeakHeightEmulator
    emu = PeakHeightEmulator.load(".../artifacts/b_cum/LCDM/z0.25/emulator.pkl")
    b = emu.predict([0.31, 0.677, 0.967, 0.83])     # (1, N_thresholds)

Build/save the artifact with ``train_peak_emulator.py`` / ``haloemu train
b_cum`` (kept separate so this module is always imported — never ``__main__``
— which keeps the pickled class reference module-qualified and loadable
everywhere).

NOTE (gravity-conditional baseline): ν uses colossus EH98 with the 4 GR
background parameters — there is no logf_R0 dependence. For fRn1 the b(ν)
polynomial is therefore a *coordinate* fit on the fRn1 training data (not GR
theory) and ``inner`` sees the full 5-dim θ, absorbing the MG signal. Gated
by ``baseline_compare.py`` (fRn1 z=0.25 interior LOO: peak 1.04% beats
no-baseline PCA 1.52% / log-PCA 1.24%) — the representation is kept for fRn1.
"""

from __future__ import annotations

import numpy as np

from haloemu.core import memo
from haloemu.core import theta as theta_mod
from haloemu.core.artifact import ArtifactIO
from haloemu.core.emulator import PCAGPEmulator, PerBinGPEmulator

from .peak_height import nu_matrix_theta


class PeakHeightEmulator(ArtifactIO):
    """b(>M) from raw θ via a universal b(ν) baseline + θ-residual emulator.

    Attributes
    ----------
    coef_ : (base_deg+1,) polynomial in log ν.
    inner_ : residual emulator (PCAGPEmulator / PerBinGPEmulator) on θ, or None.
    x_mean_, x_std_, thresholds, theta_keys, redshift_ : metadata.
    """

    def __init__(self, *, coef, inner, x_mean, x_std, thresholds, theta_keys,
                 redshift, meta=None):
        self.coef_ = np.asarray(coef, dtype=np.float64)
        self.inner_ = inner
        self.x_mean_ = np.asarray(x_mean, dtype=np.float64)
        self.x_std_ = np.asarray(x_std, dtype=np.float64)
        self.thresholds = np.asarray(thresholds, dtype=np.float64)
        self.theta_keys = tuple(theta_keys)
        self.redshift_ = float(redshift)
        self.meta = dict(meta or {})

    def baseline(self, nu):
        return np.polyval(self.coef_, np.log(nu))

    def nu(self, theta):
        """ν on the threshold grid for raw θ ``(d,)`` or ``(m, d)``."""
        X = theta_mod.as_matrix(theta, self.theta_keys)
        return nu_matrix_theta(X, self.theta_keys, self.thresholds,
                               self.redshift_)

    @memo.memoized
    def predict(self, theta, *, return_var: bool = False,
                seed_debias: bool | None = None):
        """Predict b(>M) for raw θ in ``theta_keys`` order → ``(m, Nt)``.

        ``seed_debias`` is part of the shared artifact contract; b_cum
        carries no frozen-seed block, so it is a no-op here (see
        :mod:`haloemu.core.debias`).
        """
        from haloemu.core import debias
        X = theta_mod.as_matrix(theta, self.theta_keys)
        nu = self.nu(X)
        base = self.baseline(nu)
        block = debias.get_block(self)
        if self.inner_ is None:
            mean, var = debias.apply(block, base, np.zeros_like(base),
                                     enabled=seed_debias)
            return (mean, var) if return_var else mean
        Xn = (X - self.x_mean_) / self.x_std_
        if return_var:
            r, v = self.inner_.predict(Xn, return_var=True)
            return debias.apply(block, base + r, v, enabled=seed_debias)
        mean, _ = debias.apply(block, base + self.inner_.predict(Xn),
                               enabled=seed_debias)
        return mean

    def predict_cov(self, theta, *, seed_debias: bool | None = None):
        """Full cross-threshold predictive covariance ``(m, Nt, Nt)`` for raw θ.

        The b(ν) baseline is deterministic given θ, so the covariance is that of
        the θ-residual emulator alone (zeros if there is no residual model)."""
        from haloemu.core import debias
        X = theta_mod.as_matrix(theta, self.theta_keys)
        nt = self.thresholds.size
        cov = (np.zeros((X.shape[0], nt, nt)) if self.inner_ is None
               else self.inner_.predict_cov((X - self.x_mean_) / self.x_std_))
        block = debias.get_block(self)
        if debias.is_enabled(block, seed_debias):
            cov = debias.apply_cov(block, self.predict(X, seed_debias=False),
                                   cov, enabled=True)
        return cov

    @memo.memoized
    def predict_mass(self, theta, log10M, *, extrapolate=True,
                     max_log10m=None):
        """Predict b(>M) at arbitrary ``log10M`` thresholds for raw θ.

        A single θ vector or a historical one-row θ matrix returns
        ``(n_mass,)``; a matrix with two or more rows returns
        ``(n_theta, n_mass)``.

        Within the trained range the emulator is used directly. For LCDM,
        above it (when ``extrapolate``) the curve uses the guarded empirical
        cumulative-bias continuation — see
        :func:`.extrapolate.predict_with_extrapolation`. Modified-gravity
        schemas stop at the trained edge. With ``extrapolate=False``
        out-of-range masses fall back to clamped emulator interpolation.

        ``max_log10m=None`` applies the public per-gravity ceiling. An
        explicit value evaluates the continuation under that frozen
        ceiling instead — for in-suite compositions whose trained
        companions were calibrated against a specific ceiling (the
        fixed-number-density bias chain froze 15.0 at its 2026-08-14
        release), never for user-facing mass requests.
        """
        from .extrapolate import (
            max_extrapolated_log10m,
            predict_with_extrapolation,
        )
        target = np.atleast_1d(np.asarray(log10M, dtype=np.float64))
        max_mass = (max_extrapolated_log10m(
            self.theta_keys,
            float(np.max(np.asarray(self.thresholds, dtype=np.float64))),
        ) if max_log10m is None else float(max_log10m))
        if np.any(target > max_mass + 1.0e-12):
            raise ValueError(
                "high-mass continuation is limited to "
                f"log10M<={max_mass:g} for this gravity")
        if not extrapolate:
            thr = self.thresholds
            theta_array = np.asarray(theta, dtype=np.float64)
            curves = np.asarray(self.predict(theta_array))
            values = np.stack([
                np.interp(target, thr, curve) for curve in curves
            ])
            return (values[0] if theta_array.ndim == 1
                    or (theta_array.ndim == 2 and theta_array.shape[0] == 1)
                    else values)
        return predict_with_extrapolation(self, theta, target,
                                          max_log10m=max_log10m)


def train_peak_emulator(td, *, base_deg=5, inner="pca", kernel="expsquared",
                        mean="constant", n_components=4, weighted=True,
                        n_restarts=10, jitter_floor_frac=0.0, logger=print):
    # n_restarts 3->10 (restarts audit 2026-06-16) for the uniform suite
    # default; the audit verified b_cum is FLAT in restarts (LCDM LOO 0.462%,
    # fRn1 1.04% unchanged 3->16) -> convergence insurance, not a fix.
    """Fit a :class:`PeakHeightEmulator` on a :class:`~.data.TrainingData`.

    ν is computed analytically (colossus) for every training θ, so training and
    prediction share one ν definition.
    """
    nu = nu_matrix_theta(td.X, td.theta_keys, td.thresholds,
                         td.meta["redshift"])
    coef = np.polyfit(np.log(nu).ravel(), td.Y.ravel(), base_deg)
    R = td.Y - np.polyval(coef, np.log(nu))
    Rbox = (None if td.Ybox is None
            else td.Ybox - np.polyval(coef, np.log(nu))[:, None, :])
    logger(f"[peak-train] baseline deg={base_deg}; residual std={R.std():.4f} "
           f"(vs raw b std {td.Y.std():.3f})")
    if inner == "none":
        inner_model = None
    elif inner == "perbin":
        inner_model = PerBinGPEmulator(kernel=kernel, mean=mean,
                                       n_restarts=n_restarts).fit(
            td.Xn, R, td.Yerr)
    else:
        inner_model = PCAGPEmulator(kernel=kernel, mean=mean,
                                    n_components=n_components,
                                    weighted=weighted,
                                    n_restarts=n_restarts,
                                    jitter_floor_frac=jitter_floor_frac).fit(
            td.Xn, R, td.Yerr, Ybox=Rbox)
    return PeakHeightEmulator(
        coef=coef, inner=inner_model, x_mean=td.x_mean, x_std=td.x_std,
        thresholds=td.thresholds, theta_keys=td.theta_keys,
        redshift=td.meta["redshift"],
        meta={**td.meta, "base_deg": base_deg, "inner": inner,
              "kernel": kernel, "mean": mean, "n_components": n_components,
              "weighted": weighted,
              "jitter_floor_frac": jitter_floor_frac,
              "nu_source": "colossus_EH98"})
