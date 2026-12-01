"""pk_mm — matter power spectrum P_mm(k) (trained property).

**v2 representation: ratio-to-linear with a low-k anchor.** The emulated
target is the boost

    R(k; θ) = P_mm(k) / P_lin(k; θ)

with P_lin from colossus EH98-with-wiggles (the same deployable baseline
pattern as ξ_mm's Δξ and b_cum's peak height), log-PCA + one ExpSquared GP
per mode. At predict time the boost's low-k limb is smoothly anchored to
exactly 1 (cosine in log k over ``LOWK_ANCHOR_BLEND``), i.e. the prediction
approaches pure linear theory at large scales:

    P(k; θ) = P_lin(k; θ) · [1 + s(k) (R(k; θ) − 1)],   s: 0 → 1.

Motivation (the frozen-seed finding, DOCUMENTATION.md §12): all 64 design
models share the same five IC seeds, so the measured low-k limb is both
noisy (rel-SEM ~16 % at k < 0.01) and coherently offset from the ensemble
mean (+4 % below k = 0.03, +1.2 % over [0.03, 0.1] vs the 100-box
fiducials) — an offset that leave-one-out can never see. Below the blend
the ensemble truth IS linear theory (nonlinear corrections < 0.1 % at
k < 0.03, z = 0.25), so anchoring removes both the noise and the frozen
offset by construction; above the blend the measured nonlinear boost is
kept. Residual systematics: the EH98 transfer itself (~1 %) below the
blend, and the un-corrected tail of the frozen-seed offset (~1 %) just
above it.

v1 (absolute log-PCA) is recovered exactly with ``baseline="none"``
(synthetic tests; the blend is disabled there too).
"""

from __future__ import annotations

import numpy as np

from haloemu.core import memo
from haloemu.core.bundle import TrainingBundle
from haloemu.core.emulator import PCAGPEmulator, SavedEmulator
from haloemu.core.statistics import mean_sem_n, require_positive_sem
from haloemu.properties.base import TrainedProperty

#: build() defaults — FIXED component count (the weighted-space var_target
#: auto-k saturates at 3 components and underfits; Phase-2 diagnostic:
#: LOO[k∈0.03–6] 3.4% auto → 0.7% at k=8)
#: n_restarts 3->10 (restarts audit 2026-06-16): LCDM pk_mm is flat in
#: restarts (converged at 3); raised to the suite-wide converged value.
DEFAULT_HYPER = dict(kernel="expsquared", mean="constant", n_components=8,
                     weighted=True, n_restarts=10)

#: low-k anchor blend window [k1, k2] in h/Mpc: below k1 the prediction is
#: exactly P_lin (EH98); the emulated boost switches on over [k1, k2]
#: (cosine in log k). k1 = 0.03 keeps nonlinear corrections < 0.1% below
#: the anchor; k2 = 0.10 spans the limb where the frozen-seed offset
#: (+1.2%) and genuine nonlinearity (~1%) are comparable.
LOWK_ANCHOR_BLEND = (0.03, 0.10)


@memo.memoized
def pk_lin_curve(theta_rows, theta_keys, k, redshift):
    """Linear-theory P_lin(k; θ) for raw θ rows → (n, Nk).

    colossus EH98-with-wiggles, flat LCDM from (Omega_m, h, n_s, S_8)
    exactly as in ``bias_cumulative.peak_height.colossus_cosmology`` (Ω_b h²
    fixed). Used identically at train and predict time, so the smooth
    EH98-vs-true-transfer imperfection is absorbed by the boost GP
    everywhere the boost is emulated (it survives only below the low-k
    anchor, where the boost is pinned to 1).
    """
    from haloemu.properties.bias_cumulative.peak_height import colossus_cosmology

    theta_rows = np.atleast_2d(np.asarray(theta_rows, dtype=np.float64))
    k = np.asarray(k, dtype=np.float64)
    out = np.empty((theta_rows.shape[0], k.size))
    for i, row in enumerate(theta_rows):
        td = {key: row[j] for j, key in enumerate(theta_keys)}
        with colossus_cosmology(td) as cosmo:
            out[i] = cosmo.matterPowerSpectrum(k, float(redshift))
    return out


def blend_weight(k, blend=LOWK_ANCHOR_BLEND):
    """Anchor weight s(k) ∈ [0, 1]: 0 below k1 (pure linear), 1 above k2
    (pure emulated boost), cosine taper in log k between."""
    k = np.asarray(k, dtype=np.float64)
    k1, k2 = float(blend[0]), float(blend[1])
    t = np.clip((np.log(k) - np.log(k1)) / (np.log(k2) - np.log(k1)),
                0.0, 1.0)
    return 0.5 * (1.0 - np.cos(np.pi * t))


#: The supplement runs (models 65-72) write their wavenumbers with one digit
#: fewer in the PowerDM table than the design runs: the same 147 bins (same
#: box and mesh) differ by up to 4e-6 relative, which halocat's stacker
#: rejects (it wants an exact match). :func:`assemble_pk` assembles such
#: models separately and places them on the first model's grid when every
#: wavenumber agrees to this tolerance (a 4e-6 shift in k moves P(k) by
#: ~1e-5 relative, far below the 0.15 per cent across-box error).
K_GRID_RTOL = 1e-5


def assemble_pk(gravity, redshift, imodels, iboxes, *, kind="nonlinear",
                avg_iboxes=False, seed_correction=None):
    """halocat's P(k) assembly, tolerant of the supplement runs' k grid.

    Returns the assembler's dict; when models had to be merged across
    grids it also carries ``k_grid_aligned`` (the models placed on the
    reference grid and the largest relative wavenumber difference).
    ``seed_correction`` (a halocat release tag such as ``"v1"``) is
    forwarded to the assembler, which corrects every box before stacking
    (:mod:`haloemu.properties.seed_correction`); ``None`` is the raw
    suite, byte-identical to before the keyword existed.
    """
    from halocat.pk_mm_manager import assemble_pk_mm_emulator_training_set

    from haloemu.properties.seed_correction import assembler_kwargs

    imodels, iboxes = list(imodels), list(iboxes)
    sc = assembler_kwargs(seed_correction)
    try:
        return assemble_pk_mm_emulator_training_set(
            gravity, redshift, imodels, iboxes, kind=kind,
            avg_iboxes=avg_iboxes, **sc)
    except ValueError as exc:
        if "k-grid mismatch" not in str(exc) or len(imodels) < 2:
            raise
    parts = [assemble_pk_mm_emulator_training_set(
        gravity, redshift, [m], iboxes, kind=kind, avg_iboxes=avg_iboxes,
        **sc)
        for m in imodels]
    k = np.asarray(parts[0]["k"], dtype=np.float64)
    moved, worst = [], 0.0
    for m, d in zip(imodels, parts):
        km = np.asarray(d["k"], dtype=np.float64)
        if km.shape != k.shape or not np.allclose(km, k, rtol=K_GRID_RTOL,
                                                   atol=0.0):
            raise ValueError(
                f"pk_mm {gravity} z={redshift}: model {m} has a different k "
                f"grid from model {imodels[0]} (beyond rtol {K_GRID_RTOL})")
        diff = float(np.max(np.abs(km / k - 1.0)))
        if diff > 0.0:
            moved.append(int(m))
            worst = max(worst, diff)
    out = dict(parts[0])
    out["k"] = k
    out["imodels"] = np.asarray(imodels)
    stacked = ("pk_mm", "theta", "present") + (
        ("pk_mm_var",) if avg_iboxes else ("imodels_flat", "iboxes_flat"))
    for key in stacked:
        out[key] = np.concatenate([np.asarray(d[key]) for d in parts], axis=0)
    import hashlib
    out["cache_key"] = hashlib.blake2b(
        "|".join(str(d["cache_key"]) for d in parts).encode(),
        digest_size=16).hexdigest()
    out["k_grid_aligned"] = {"reference_imodel": int(imodels[0]),
                             "aligned_imodels": moved,
                             "max_rel_k_diff": worst, "rtol": K_GRID_RTOL}
    return out


def load_pk_training_data(
    gravity: str = "LCDM",
    redshift: float = 0.25,
    imodels=range(1, 65),
    iboxes=range(1, 6),
    *,
    kind: str = "nonlinear",
    seed_correction=None,
    logger=print,
) -> TrainingBundle:
    """Assemble the P_mm(k) training set (no trims — P(k) is complete).

    ``seed_correction`` names halocat's data-side seed correction release
    (``"v1"``); the bundle then carries ``meta["seed_correction"]`` with the
    record's identity, construction codes and error fractions
    (:func:`haloemu.properties.seed_correction.bundle_block`). ``None``
    leaves the bundle as before.
    """
    imodels = list(imodels)
    iboxes = list(iboxes)
    d = assemble_pk(gravity, redshift, imodels, iboxes, kind=kind,
                    avg_iboxes=False, seed_correction=seed_correction)
    k = np.asarray(d["k"], dtype=np.float64)
    n_model, n_real = len(imodels), len(iboxes)
    Ybox = np.asarray(d["pk_mm"], dtype=np.float64).reshape(
        n_model, n_real, k.size)
    Y, Yerr, n_box = mean_sem_n(Ybox, axis=1)
    if not (np.isfinite(Y).all() and (Y > 0).all()):
        raise ValueError("P(k) training matrix is not finite-positive")
    require_positive_sem(Yerr, n_box, name="pk_mm across-box SEM")

    theta = np.asarray(d["theta"], dtype=np.float64).reshape(
        n_model, n_real, -1)[:, 0]
    logger(f"[pk-data] {gravity} z={redshift}: P(k) {Y.shape} on "
           f"k=[{k[0]:.4f},{k[-1]:.2f}] ({d['kind']}); median rel-SEM "
           f"{np.median(Yerr / Y):.3%}")

    x_mean = theta.mean(axis=0)
    x_std = np.where(theta.std(axis=0) > 0, theta.std(axis=0), 1.0)
    meta = {
        "gravity": gravity,
        "redshift": float(redshift),
        "iboxes": np.asarray(iboxes),
        "quantity": "pk_mm",
        "kind": d["kind"],
        "k_max": float(d["k_max"]),
        "baseline": "eh98_colossus",
        "n_contributing": n_box,
        "cache_key": d["cache_key"],
        **({"k_grid_aligned": d["k_grid_aligned"]}
           if "k_grid_aligned" in d else {}),
    }
    if seed_correction is not None:
        from haloemu.properties.seed_correction import bundle_block
        meta["seed_correction"] = bundle_block("pk_mm", seed_correction, k,
                                               assembled=d)
        logger(f"[pk-data] seed correction {seed_correction}: record "
               f"{meta['seed_correction']['record'].get('cache_key', '')[:12]}"
               f", assembler key {d['cache_key'][:12]}")
    return TrainingBundle(
        X=np.asarray(theta, dtype=np.float64),
        Xn=(theta - x_mean) / x_std,
        x_mean=x_mean, x_std=x_std,
        Y=Y, Yerr=Yerr, coord=k,
        theta_keys=tuple(d["theta_keys"]),
        imodels=np.asarray(d["imodels"]),
        meta=meta,
        Ybox=Ybox,
    )


class PkMMEmulator(SavedEmulator):
    """P_mm = P_lin(θ) × low-k-anchored emulated boost.

    The wrapped model emulates R = P/P_lin (log-PCA); ``predict`` returns
    P_lin·[1 + s(k)(R−1)] with the anchor weight s(k) from
    :func:`blend_weight`. ``baseline="none"`` (synthetic tests) disables
    both the baseline and the anchor — the wrapped model then emulates P
    directly (v1 behaviour). Predictive variance is the boost model's,
    propagated through the composition ((P_lin·s)² scaling).
    """

    def __init__(self, model, *, redshift, baseline="eh98_colossus",
                 blend=LOWK_ANCHOR_BLEND, **kw):
        super().__init__(model, **kw)
        self.redshift = float(redshift)
        self.baseline = str(baseline)
        self.blend = (float(blend[0]), float(blend[1]))

    def _base_and_s(self, theta):
        X = np.atleast_2d(np.asarray(theta, dtype=np.float64))
        if self.baseline == "none":
            return (np.ones((X.shape[0], self.coord.size)),
                    np.ones(self.coord.size))
        return (pk_lin_curve(X, self.theta_keys, self.coord, self.redshift),
                blend_weight(self.coord, self.blend))

    @memo.memoized
    def predict(self, theta, *, return_var: bool = False,
                seed_debias: bool | None = None):
        from haloemu.core import debias
        block = debias.get_block(self)
        base, s = self._base_and_s(theta)
        if return_var:
            R, v = super().predict(theta, return_var=True,
                                   seed_debias=False)
            return debias.apply(block, base * (1.0 + s * (R - 1.0)),
                                v * (base * s) ** 2, enabled=seed_debias)
        R = super().predict(theta, seed_debias=False)
        mean, _ = debias.apply(block, base * (1.0 + s * (R - 1.0)),
                               enabled=seed_debias)
        return mean


class PkMMProperty(TrainedProperty):
    """Matter power spectrum P_mm(k): linear-baseline boost, log-PCA + GP
    per mode, low-k limb anchored to linear theory."""

    name = "pk_mm"
    coord_name = "k"
    representation = "log-pca-ratio-eh98-lowk-anchor"
    train_depends = ("pk_mm-measurement",)
    external_deps = ("colossus",)

    def assemble(self, imodels=range(1, 65), iboxes=range(1, 6), **kw):
        if self.gravity != "LCDM":
            # seed-paired MG boost composed with the LCDM artifact: the
            # direct 5-dim GP plateaus at window LOO ~2.3% for any k
            # (k_sweep.py) vs 0.55% composed (fRn1_boost_evidence.py).
            from haloemu.properties.boost import load_boost_training_data
            return load_boost_training_data("pk_mm", self.gravity,
                                            self.redshift, imodels, iboxes,
                                            **kw)
        return load_pk_training_data(self.gravity, self.redshift,
                                     imodels, iboxes, **kw)

    def build(self, bundle, *, logger=print, baseline=None, anchor=True,
              **hyper):
        """Fit the boost GP. ``anchor=False`` serves the emulated boost at
        every k (the blend window is placed below the grid), for the
        comparison of decision D2.1 of the seed-corrected retrain."""
        if str(bundle.meta.get("representation", "")).startswith("mg-boost"):
            from haloemu.properties.boost import build_boost_emulator
            return build_boost_emulator(bundle, coord_name=self.coord_name,
                                        logger=logger, **hyper)
        cfg = {**DEFAULT_HYPER, **hyper}
        baseline = (bundle.meta.get("baseline", "eh98_colossus")
                    if baseline is None else baseline)
        if baseline == "none":
            base = np.ones_like(bundle.Y)
        else:
            base = pk_lin_curve(bundle.X, bundle.theta_keys, bundle.coord,
                                self.redshift)
        Ybox = (None if bundle.Ybox is None
                else bundle.Ybox / base[:, None, :])
        block = bundle.meta.get("seed_correction")
        if block is not None and Ybox is not None:
            # corrected data: the five-box covariance of the mean with the
            # correction's paired term in quadrature on the diagonal
            from haloemu.properties.seed_correction import (
                paired_error, training_noise)
            paired = paired_error(block, bundle.Y) / base
            Yerr_fit, Ycov = training_noise(Ybox, bundle.Yerr / base, paired)
            model = PCAGPEmulator(log_transform=True, **cfg).fit(
                bundle.Xn, bundle.Y / base, Yerr_fit, Ycov=Ycov)
            noise = "five-box covariance of the mean plus the paired term"
        else:
            model = PCAGPEmulator(log_transform=True, **cfg).fit(
                bundle.Xn, bundle.Y / base, bundle.Yerr / base, Ybox=Ybox)
            noise = "five-box realisations (Ybox)"
        blend = LOWK_ANCHOR_BLEND
        if not anchor:
            k0 = float(np.min(bundle.coord))
            blend = (0.25 * k0, 0.5 * k0)
        logger(f"[pk-build] boost log-PCA kept {len(model.gps_)} components "
               f"(baseline: {baseline}; low-k anchor "
               f"{blend if baseline != 'none' and anchor else 'off'}; "
               f"noise: {noise})")
        return PkMMEmulator(
            model, redshift=self.redshift, baseline=baseline, blend=blend,
            x_mean=bundle.x_mean, x_std=bundle.x_std,
            coord=bundle.coord, coord_name=self.coord_name,
            theta_keys=bundle.theta_keys,
            meta={**bundle.meta, "representation": self.representation,
                  "log_transform": True, "baseline": baseline,
                  "lowk_anchor_blend": list(blend),
                  "lowk_anchor": bool(anchor and baseline != "none"),
                  "training_noise": noise, **cfg,
                  "n_components": len(model.gps_)},
        )

    def validate(self, artifact, bundle) -> dict:
        Y, Yerr = bundle.Y, bundle.Yerr
        if str(bundle.meta.get("representation", "")).startswith("mg-boost"):
            # boost bundles fit the ratio; validate the composed data-space
            # prediction against the measured target-gravity mean
            Y, Yerr = bundle.meta["Y_data"], bundle.meta["Y_data_err"]
        pred = artifact.predict(bundle.X)
        e = pred / Y - 1.0
        # the full-range stat includes the low-k limb, where the anchored
        # prediction intentionally departs from the (frozen-seed, noisy)
        # training data — quote the fully-emulated window separately
        kwin = (bundle.coord >= LOWK_ANCHOR_BLEND[1]) & (bundle.coord <= 6.0)
        return {
            "in_sample_rms_frac": float(np.sqrt(np.mean(e ** 2))),
            "in_sample_rms_frac_emulated_win": float(
                np.sqrt(np.mean(e[:, kwin] ** 2))),
            "in_sample_max_frac": float(np.max(np.abs(e))),
            "median_rel_sem": float(np.median(Yerr / Y)),
            "n_train": int(bundle.X.shape[0]),
            "n_k": int(Y.shape[1]),
        }
