"""xi_mm — matter correlation function ξ_mm(r) (trained property).

**Representation (v2): signed departure from linear theory.** The emulated
quantity is ``Δξ(r; θ) = ξ_mm − ξ_lin(r; θ)`` on the full contiguous grid
r ∈ [2, 125] Mpc/h, with the linear-theory baseline ξ_lin computed
analytically per θ (colossus, Eisenstein–Hu 1998 transfer *with* BAO
wiggles — the same baseline pattern as ``b_cum``'s peak-height ν).
Predictions return ``ξ = ξ_lin(θ) + Δξ``; noise-weighted linear PCA +
one GP per mode.

Why not log-PCA (the v1 representation): log requires ξ > 0 in **every**
training cosmology, and 15 of the 64 design models dip to ξ ≈ −10⁻⁴
somewhere in r ∈ [62, 97] (low-amplitude cosmologies approaching their
zero crossing early). The all-positive trim therefore silently removed
the *entire* (60, 100) Mpc/h interval — a hidden interior hole spanning
the pre-BAO decline — leaving two stranded grid points at 100/104 that
made the support look continuous. Predict-time log-interpolation across
the hole overestimated fiducial ξ_mm by up to +134 % at r ≈ 80
(χ ≈ +5.8), which propagated coherently into every ξ_hh bin pair beyond
60 Mpc/h. With the signed Δξ representation the BAO shape and the zero
crossing live in the analytic baseline, the GP carries only the smooth
nonlinear departure, and negativity is a non-issue.

The upstream product is the FFTLog transform of the measured P(k)
(``halocat.xi_mm_io.pk_to_xi_mm``; settings recorded in meta). The
small-r end is still cut at ``r_min`` (default 2 Mpc/h): below that the
``pk_k_max=6`` truncation makes ξ a non-converged product, *and* those
ultra-precise columns hog the noise-weighted PCA (the Phase-2 lesson).
"""

from __future__ import annotations

import numpy as np

from haloemu.core import memo
from haloemu.core.bundle import TrainingBundle
from haloemu.core.emulator import PCAGPEmulator, SavedEmulator
from haloemu.core.statistics import mean_sem_n, require_positive_sem
from haloemu.properties.base import TrainedProperty

#: upstream pk→xi transform settings (must match assemble defaults; recorded
#: in artifact meta and reused verbatim by the Hankel-consistency gate)
FFTLOG_SETTINGS = dict(pk_k_max=6.0, n_log_grid=2000, pad_decades=3.0,
                       lowk_fit_frac=0.15, highk_fit_frac=0.15,
                       highk_damp_mult=4.0, r_min_pad=0.05, r_max_pad=200.0,
                       smooth_xi=False)

#: build() defaults — FIXED component count: the weighted-space var_target
#: auto-k saturates at 3–4 components and underfits the linear window
#: (Phase-2 diagnostic: LOO[30,60] 3.9% auto → 1.4% at k=8, r≥2)
#: n_restarts 3->10 (restarts audit 2026-06-16): LCDM xi_mm is flat in
#: restarts; the fRn1 xi_mm boost gains in design-interior LOO (window
#: 0.52%->0.39%, plateau r10) -> raised to the converged value.
DEFAULT_HYPER = dict(kernel="expsquared", mean="constant", n_components=8,
                     weighted=True, n_restarts=10)

#: amplitude floor for fractional statistics (|ξ| below this → χ only)
AMP_FLOOR = 1e-2

#: frozen-seed kernel: K(k) is tapered to zero over this log-k window.
#: The design's fractional power fluctuation is shared by every cosmology
#: where the phases evolve linearly (design test 2026-09-04: per-model
#: roughness of P/P_lin at k < 0.12 drops 0.077 -> 0.021 after dividing
#: out the fiducial's frozen fluctuation, correlation 0.97; paired-seed
#: cross-model ratios are 14x smoother than independent-seed ones). The
#: window keeps the quasi-linear band that carries the BAO damping
#: (k <= 0.5) in full and fades the kernel through the one-loop regime,
#: where the θ-scaling of a fixed-phase realisation is no longer
#: P_lin-like and the per-column multiplicative residual (fitted where
#: |ξ| > AMP_FLOOR, i.e. r < ~45 Mpc/h) is the validated correction.
#: Fiducial sensitivity (z=0.25, pulls over 45-115 Mpc/h vs the 100-box
#: mean): rms 0.89/0.89/0.86/0.86 and max 2.16/2.03/1.87/1.84 for
#: windows (0.2,0.5)/(0.3,0.8)/(0.5,1.5)/(3,6) — the choice barely
#: matters; the residual maximum sits at the BAO peak (r = 104) and is
#: the GP's own interpolation error at the fiducial, not a seed effect.
SEED_KERNEL_K_TAPER = (0.5, 1.5)


def _kernel_taper(k, taper=SEED_KERNEL_K_TAPER):
    """Cosine taper in log k: 1 below k1, 0 above k2."""
    k = np.asarray(k, dtype=np.float64)
    k1, k2 = float(taper[0]), float(taper[1])
    t = np.clip((np.log(k) - np.log(k1)) / (np.log(k2) - np.log(k1)),
                0.0, 1.0)
    return 0.5 * (1.0 + np.cos(np.pi * t))


def fit_seed_kernel(k, pk_frozen, pk_indep_boxes, pk_lin_fid, *,
                    taper=SEED_KERNEL_K_TAPER):
    """Frozen-seed power kernel K(k) from the fiducial P(k) boxes.

    The design shares its five IC phase fields with fiducial boxes 1-5,
    so the design's frozen cosmic-variance realisation in P(k) is, per
    k-shell, the θ-independent fractional fluctuation

        f(k) = P_frozen(k) / P_indep(k) - 1

    (linear theory: δ_k = √P_lin(k; θ) · ĝ_k with ĝ fixed, so the
    shell-averaged |δ_k|² is P_lin times a fixed number). Its imprint on
    ξ at any θ is the Hankel image of ``P_ens(k; θ) f(k)``; with
    ``P_ens ≈ P_lin^EH98(θ) · B_fid(k)`` (B_fid the fiducial's measured
    nonlinear-over-EH98 ratio, θ-independent to first order at the k
    that matter for r > 30 Mpc/h) the served term is

        δξ_K(r; θ) = H[P_lin(θ) (1 + K)](r) − H[P_lin(θ)](r),
        K(k) = f(k) · B_fid(k) · taper(k).

    Returns a dict with ``K``, ``K_sem`` (the independent-box mean's
    noise, propagated), ``f``, ``B`` and the taper.
    """
    k = np.asarray(k, dtype=np.float64)
    pf = np.asarray(pk_frozen, dtype=np.float64)
    boxes = np.asarray(pk_indep_boxes, dtype=np.float64)
    pl = np.asarray(pk_lin_fid, dtype=np.float64)
    if boxes.ndim != 2 or boxes.shape[1] != k.size or pf.shape != k.shape \
            or pl.shape != k.shape:
        raise ValueError("kernel inputs must share the k grid")
    if boxes.shape[0] < 2:
        raise ValueError("need at least two independent boxes")
    p6 = boxes.mean(axis=0)
    sem6 = boxes.std(axis=0, ddof=1) / np.sqrt(boxes.shape[0])
    if not (np.all(p6 > 0) and np.all(pf > 0) and np.all(pl > 0)):
        raise ValueError("P(k) inputs must be positive")
    f = pf / p6 - 1.0
    B = p6 / pl
    w = _kernel_taper(k, taper)
    K = f * B * w
    # δf from the independent mean: f = pf/p6 - 1 -> σ_f = pf σ_6 / p6²
    K_sem = (pf * sem6 / p6 ** 2) * B * w
    return {"K": K, "K_sem": K_sem, "f": f, "B": B, "taper": w,
            "n_indep": int(boxes.shape[0])}


def seed_kernel_term(spec, theta, theta_keys):
    """Evaluate the ``xi_mm_pk_kernel_v1`` θ-term on the block's r grid.

    ``spec`` is the block's ``theta_term`` dict (``k``, ``K``, ``r``,
    ``theta_keys`` — the LCDM keys the P_lin baseline needs — ``redshift``,
    ``fftlog_settings``, optional ``sem_r``); ``theta`` is the CALLER's raw
    θ in ``theta_keys`` order (a 5-parameter f(R) artifact forwards its
    own keys and the LCDM columns are picked by name). Returns
    ``(term (m, Nr), sem (Nr,) or None)``.

    The transform is the suite's own P(k)→ξ pipeline (``pk_to_xi_mm``,
    settings recorded in the spec), applied to ``P_lin(1+K)`` and
    ``P_lin`` separately so the low-/high-k power-law pads see positive,
    self-consistent spectra; their difference is the kernel image.
    """
    from haloemu.core.halocat_copy import pk_to_xi_mm
    from haloemu.core import theta as theta_mod
    from haloemu.properties.pk_mm import pk_lin_curve

    keys = tuple(theta_keys)
    lin_keys = tuple(spec["theta_keys"])
    X = theta_mod.as_matrix(theta, keys)
    try:
        cols = [keys.index(kk) for kk in lin_keys]
    except ValueError:
        raise ValueError(
            f"seed kernel needs {lin_keys}; caller's theta_keys are {keys}")
    X_lin = X[:, cols]
    k = np.asarray(spec["k"], dtype=np.float64)
    K = np.asarray(spec["K"], dtype=np.float64)
    r = np.asarray(spec["r"], dtype=np.float64)
    fs = dict(spec["fftlog_settings"])
    plin = pk_lin_curve(X_lin, lin_keys, k, float(spec["redshift"]))
    out = np.empty((X_lin.shape[0], r.size))
    for i in range(X_lin.shape[0]):
        out[i] = (pk_to_xi_mm(k, plin[i] * (1.0 + K), r, **fs)
                  - pk_to_xi_mm(k, plin[i], r, **fs))
    sem = spec.get("sem_r")
    return out, (None if sem is None else np.asarray(sem, dtype=np.float64))


@memo.memoized
def xi_lin_curve(theta_rows, theta_keys, r, redshift):
    """Linear-theory ξ_lin(r; θ) for raw θ rows → (n, Nr).

    colossus EH98-with-wiggles, flat LCDM from (Omega_m, h, n_s, S_8)
    exactly as in ``bias_cumulative.peak_height.colossus_cosmology`` (Ω_b h²
    fixed). Used identically at train and predict time, so any baseline
    inaccuracy (EH98 vs the true transfer) is absorbed smoothly by Δξ.
    """
    from haloemu.properties.bias_cumulative.peak_height import colossus_cosmology

    theta_rows = np.atleast_2d(np.asarray(theta_rows, dtype=np.float64))
    r = np.asarray(r, dtype=np.float64)
    out = np.empty((theta_rows.shape[0], r.size))
    for i, row in enumerate(theta_rows):
        td = {k: row[j] for j, k in enumerate(theta_keys)}
        with colossus_cosmology(td) as cosmo:
            out[i] = cosmo.correlationFunction(r, float(redshift))
    return out


def load_xi_training_data(
    gravity: str = "LCDM",
    redshift: float = 0.25,
    imodels=range(1, 65),
    iboxes=range(1, 6),
    *,
    kind: str = "nonlinear",
    r_min: float = 2.0,
    r_max: float = 125.0,
    seed_correction=None,
    logger=print,
) -> TrainingBundle:
    """Assemble + clean the ξ_mm(r) training set.

    The grid is a fixed contiguous window [r_min, r_max] — **no positivity
    trim** (the signed Δξ representation doesn't need one; the v1
    all-positive trim is what carved the (60, 100) hole).

    ``seed_correction`` names halocat's data-side seed correction release
    (``"v1"``): every box's P(k) is corrected and transformed; the bundle
    then carries ``meta["seed_correction"]``
    (:func:`haloemu.properties.seed_correction.bundle_block`). ``None``
    leaves the bundle as before.
    """
    from halocat.xi_mm_manager import assemble_xi_mm_emulator_training_set

    from haloemu.properties.seed_correction import assembler_kwargs

    imodels = list(imodels)
    iboxes = list(iboxes)
    d = assemble_xi_mm_emulator_training_set(gravity, redshift, imodels,
                                             iboxes, kind=kind,
                                             avg_iboxes=False,
                                             **FFTLOG_SETTINGS,
                                             **assembler_kwargs(seed_correction))
    r = np.asarray(d["r"], dtype=np.float64)
    n_model, n_real = len(imodels), len(iboxes)
    Ybox = np.asarray(d["xi_mm"], dtype=np.float64).reshape(
        n_model, n_real, r.size)
    Y, Yerr, n_box = mean_sem_n(Ybox, axis=1)

    ok = (r >= float(r_min)) & (r <= float(r_max)) & np.isfinite(Y).all(axis=0)
    r_f, Y_f, sem_f = r[ok], Y[:, ok], Yerr[:, ok]
    if r_f.size == 0:
        raise ValueError("no radii survive the [r_min, r_max] trim")
    require_positive_sem(sem_f, n_box[:, ok], name="xi_mm across-box SEM")
    # the window trim must never produce an interior hole
    gap = np.max(np.diff(np.log(r_f)))
    if gap > 2.0 * np.median(np.diff(np.log(r_f))):
        raise ValueError(f"non-contiguous radius grid (max log-gap {gap:.3f})")

    theta = np.asarray(d["theta"], dtype=np.float64).reshape(
        n_model, n_real, -1)[:, 0]
    n_neg = int((Y_f <= 0).sum())
    logger(f"[xi-data] {gravity} z={redshift}: {r.size} radii -> "
           f"[{r_min:g},{r_max:g}] keeps {r_f.size} "
           f"[{r_f[0]:.2f}..{r_f[-1]:.1f}] Mpc/h (contiguous); "
           f"{n_neg} signed-negative entries kept; "
           f"median rel-SEM {np.median(sem_f / np.abs(Y_f)):.3%}")

    x_mean = theta.mean(axis=0)
    x_std = np.where(theta.std(axis=0) > 0, theta.std(axis=0), 1.0)
    meta = {
        "gravity": gravity,
        "redshift": float(redshift),
        "iboxes": np.asarray(iboxes),
        "quantity": "xi_mm",
        "kind": d["kind"],
        "k_max": float(d["k_max"]),
        "fftlog_settings": dict(FFTLOG_SETTINGS),
        "r_min": float(r_min),
        "r_max": float(r_max),
        "n_negative_entries": n_neg,
        "baseline": "eh98_colossus",
        "n_contributing": n_box[:, ok],
        "cache_key": d["cache_key"],
    }
    if seed_correction is not None:
        from haloemu.properties.seed_correction import bundle_block
        meta["seed_correction"] = bundle_block("xi_mm", seed_correction, r_f,
                                               assembled=d)
        logger(f"[xi-data] seed correction {seed_correction}: record "
               f"{meta['seed_correction']['record'].get('cache_key', '')[:12]}"
               f", assembler key {d['cache_key'][:12]}")
    return TrainingBundle(
        X=np.asarray(theta, dtype=np.float64),
        Xn=(theta - x_mean) / x_std,
        x_mean=x_mean, x_std=x_std,
        Y=Y_f, Yerr=sem_f, coord=r_f,
        theta_keys=tuple(d["theta_keys"]),
        imodels=np.asarray(d["imodels"]),
        meta=meta,
        Ybox=Ybox[:, :, ok],
    )


class XiMMEmulator(SavedEmulator):
    """ξ_mm = ξ_lin(θ) (analytic baseline) + emulated Δξ.

    ``baseline="eh98_colossus"`` (the deployed configuration) computes
    ξ_lin per θ at call time; ``"none"`` (synthetic tests) means the
    wrapped model emulates ξ directly. The predictive (co)variance is the
    Δξ model's — the baseline is deterministic.
    """

    def __init__(self, model, *, redshift, baseline="eh98_colossus", **kw):
        super().__init__(model, **kw)
        self.redshift = float(redshift)
        self.baseline = str(baseline)

    def _base(self, theta):
        X = np.atleast_2d(np.asarray(theta, dtype=np.float64))
        if self.baseline == "none":
            return np.zeros((X.shape[0], self.coord.size))
        return xi_lin_curve(X, self.theta_keys, self.coord, self.redshift)

    @memo.memoized
    def predict(self, theta, *, return_var: bool = False,
                seed_debias: bool | None = None):
        from haloemu.core import debias
        block = debias.get_block(self)
        kw = dict(enabled=seed_debias, theta=theta,
                  theta_keys=self.theta_keys)
        if return_var:
            d, v = super().predict(theta, return_var=True,
                                   seed_debias=False)
            mean, v = debias.apply(block, d + self._base(theta), v, **kw)
            return mean, v
        mean, _ = debias.apply(block,
                               super().predict(theta, seed_debias=False)
                               + self._base(theta), **kw)
        return mean

    def predict_cov(self, theta, *, seed_debias: bool | None = None):
        from haloemu.core import debias
        block = debias.get_block(self)
        cov = super().predict_cov(theta, seed_debias=False)
        if debias.is_enabled(block, seed_debias):
            mean = self.predict(theta, seed_debias=False)
            cov = debias.apply_cov(block, mean, cov, enabled=True,
                                   theta=theta, theta_keys=self.theta_keys)
        return cov


class XiMMProperty(TrainedProperty):
    """Matter 2pcf ξ_mm(r): linear-baseline Δξ, weighted PCA + GP per mode."""

    name = "xi_mm"
    coord_name = "r"
    representation = "lin-pca-delta-eh98"
    train_depends = ("xi_mm-measurement",)        # itself FFTLog of pk_mm data
    external_deps = ("colossus",)

    def assemble(self, imodels=range(1, 65), iboxes=range(1, 6), **kw):
        if self.gravity != "LCDM":
            # seed-paired additive MG boost δξ = ξ_target − ξ_LCDM composed
            # with the LCDM artifact (ratio is ill-defined through the ξ
            # zero crossing): direct 5-dim Δξ GP plateaus at window LOO
            # ~1.8% for any k (k_sweep.py) vs 0.52% composed
            # (fRn1_boost_evidence.py).
            from haloemu.properties.boost import load_boost_training_data
            return load_boost_training_data("xi_mm", self.gravity,
                                            self.redshift, imodels, iboxes,
                                            **kw)
        return load_xi_training_data(self.gravity, self.redshift,
                                     imodels, iboxes, **kw)

    def build(self, bundle, *, logger=print, baseline=None, **hyper):
        if str(bundle.meta.get("representation", "")).startswith("mg-boost"):
            from haloemu.properties.boost import build_boost_emulator
            return build_boost_emulator(bundle, coord_name=self.coord_name,
                                        logger=logger, **hyper)
        cfg = {**DEFAULT_HYPER, **hyper}
        baseline = (bundle.meta.get("baseline", "eh98_colossus")
                    if baseline is None else baseline)
        if baseline == "none":
            base = np.zeros_like(bundle.Y)
        else:
            base = xi_lin_curve(bundle.X, bundle.theta_keys, bundle.coord,
                                self.redshift)
        Ybox = (None if bundle.Ybox is None
                else bundle.Ybox - base[:, None, :])
        block = bundle.meta.get("seed_correction")
        if block is not None and Ybox is not None:
            # corrected data: the five-box covariance of the mean with the
            # correction's paired term in quadrature on the diagonal (the
            # additive baseline leaves the errors unchanged)
            from haloemu.properties.seed_correction import (
                paired_error, training_noise)
            paired = paired_error(block, bundle.Y)
            Yerr_fit, Ycov = training_noise(Ybox, bundle.Yerr, paired)
            model = PCAGPEmulator(log_transform=False, **cfg).fit(
                bundle.Xn, bundle.Y - base, Yerr_fit, Ycov=Ycov)
            noise = "five-box covariance of the mean plus the paired term"
        else:
            model = PCAGPEmulator(log_transform=False, **cfg).fit(
                bundle.Xn, bundle.Y - base, bundle.Yerr, Ybox=Ybox)
            noise = "five-box realisations (Ybox)"
        logger(f"[xi-build] delta-xi PCA kept {len(model.gps_)} components "
               f"(baseline: {baseline}; noise: {noise})")
        return XiMMEmulator(
            model, redshift=self.redshift, baseline=baseline,
            x_mean=bundle.x_mean, x_std=bundle.x_std,
            coord=bundle.coord, coord_name=self.coord_name,
            theta_keys=bundle.theta_keys,
            meta={**bundle.meta, "representation": self.representation,
                  "log_transform": False, "baseline": baseline,
                  "training_noise": noise, **cfg,
                  "n_components": len(model.gps_)},
        )

    def validate(self, artifact, bundle) -> dict:
        """Amplitude-masked fractional stats (ratios are meaningless where
        ξ → 0 near the zero crossing) plus χ vs the across-box SEM, which
        stays meaningful through the BAO region."""
        Y, Yerr = bundle.Y, bundle.Yerr
        if str(bundle.meta.get("representation", "")).startswith("mg-boost"):
            # boost bundles fit δξ; validate the composed data-space
            # prediction against the measured target-gravity mean
            Y = bundle.meta["Y_data"]
            Yerr = np.where(bundle.meta["Y_data_err"] > 0,
                            bundle.meta["Y_data_err"], np.inf)
        pred = artifact.predict(bundle.X)
        e = pred / Y - 1.0
        chi = (pred - Y) / Yerr
        win = (bundle.coord >= 30.0) & (bundle.coord <= 60.0)
        bao = (bundle.coord >= 60.0) & (bundle.coord <= 110.0)
        amp = np.abs(Y) > AMP_FLOOR
        return {
            "in_sample_rms_frac_masked": float(
                np.sqrt(np.mean(e[amp] ** 2))),
            "in_sample_rms_frac_linwin_masked": float(
                np.sqrt(np.mean(e[:, win][amp[:, win]] ** 2))),
            "in_sample_chi_rms": float(np.sqrt(np.mean(chi ** 2))),
            "in_sample_chi_rms_bao_60_110": float(
                np.sqrt(np.mean(chi[:, bao] ** 2))),
            "amp_floor": AMP_FLOOR,
            "median_rel_sem": float(
                np.nanmedian(np.where(np.isfinite(Yerr), Yerr, np.nan)
                             / np.abs(Y))),
            "n_train": int(bundle.X.shape[0]),
            "n_r": int(Y.shape[1]),
        }
