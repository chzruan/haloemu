#!/usr/bin/env python3
"""Driver: cumulative b(>log10M) emulator → differential b(log10M) + covariance.

Per cosmology θ: take the cumulative-bias emulator's mean b(>x) and full
cross-threshold predictive covariance, Tinker-extend to the requested high-mass
grid, model n̄(>x; θ) with the in-suite ``hmf`` emulator, invert to b(x) = dB/dn̄
(monotone PCHIP fit, analytic derivative), and build the b(x) covariance by
Monte-Carlo replay of the whole pipeline over draws from the emulator covariance
(Ledoit–Wolf shrinkage). Emits sanity/validity flags, an HDF5 product, and three
diagnostic figures.

Walled-off: reads ONLY the cumulative-bias emulator + the HMF emulator — never
pair counts, ξ_hh, or ξ_AB.

Example::

    micromamba run -n cosemu python3 \
        haloemu/properties/bias_differential/driver.py --imodels 0,1,32 \
        --logM-hi 15.0 --n-replays 300
"""

from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # noqa: E402

import numpy as np  # noqa: E402

from haloemu.properties.bias_cumulative.extrapolate import extend_bcum  # noqa: E402

from . import numerics, physics  # noqa: E402
from .nbar import NBAR_ROUTE_VERSION, nbar_cumulative  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DELTA_C_NOTE = "r_ab(r) stochasticity guard NOT WIRED to this emulator route: " \
    "the cumulative GP emulator carries no r_ab, so b(x) assumes deterministic " \
    "bias across the threshold ladder. (solve_b_eff now emits r_ab per " \
    "measured box — the planned suite `r_ab` artifact wires the guard; see " \
    "SUITE_DESIGN.md Phase 3.)"


def _redshift_of(emu):
    return float(getattr(emu, "redshift_", None) or emu.meta["redshift"])


def r_ab_guard_stats(rmat, vmat=None, *, tol=0.05, frac_tol=0.0):
    """Guard statistics for the deterministic-ladder assumption (v2).

    The v1 guard compared the raw ``max|r_ab - 1|`` over ~435 noisy pairs
    against ``tol`` — a max-statistic over a noise-dominated field that the
    r_ab audit (af3777d) showed false-trips at 13/64 LCDM design θ (spurious
    GP excursions up to 0.203 where the measurement is 1.008 ± 0.032). v2 is
    variance-aware: each pair's deviation is debiased by twice its predictive
    σ, ``excess = max(|r_ab − 1| − 2·sqrt(var), 0)``, and the trip rule also
    consults the pair fraction beyond tol (``frac_tol`` = 0 keeps the pure
    debiased-max rule).

    Parameters
    ----------
    rmat : (Nt, Nt) array
        Predicted r_ab matrix (NaN = untrained pairs).
    vmat : (Nt, Nt) array or None
        Predictive variance; ``None`` falls back to the raw v1 deviations
        (excess = deviation).
    tol : float
        Tolerance on the (debiased) deviation from 1.
    frac_tol : float
        Trip only when *additionally* more than this fraction of pairs has a
        raw deviation beyond ``tol`` (immunity to a single garbage pair).

    Returns
    -------
    dict with ``max_dev``, ``frac_beyond_tol`` (raw, v1-compatible),
    ``max_excess``, ``frac_excess_beyond_tol``, ``ok_raw`` (v1 rule) and
    ``ok`` (v2 rule: trip iff ``max_excess > tol`` and
    ``frac_beyond_tol > frac_tol``).
    """
    rmat = np.asarray(rmat, dtype=np.float64)
    iu = np.triu_indices(rmat.shape[0], k=1)
    dev = np.abs(rmat - 1.0)[iu]
    if vmat is None:
        excess = dev
    else:
        sd = np.sqrt(np.clip(np.asarray(vmat, dtype=np.float64)[iu],
                             0.0, None))
        excess = np.clip(dev - 2.0 * sd, 0.0, None)
    fin = np.isfinite(dev) & np.isfinite(excess)
    dev, excess = dev[fin], excess[fin]
    n = int(dev.size)
    if n == 0:
        nan = float("nan")
        return {"max_dev": nan, "frac_beyond_tol": nan, "max_excess": nan,
                "frac_excess_beyond_tol": nan, "ok_raw": False, "ok": False,
                "n_pairs": 0}
    max_dev = float(np.max(dev))
    frac_beyond = float(np.mean(dev > tol))
    max_excess = float(np.max(excess))
    frac_excess_beyond = float(np.mean(excess > tol))
    return {
        "max_dev": max_dev,
        "frac_beyond_tol": frac_beyond,
        "max_excess": max_excess,
        "frac_excess_beyond_tol": frac_excess_beyond,
        "ok_raw": bool(max_dev <= tol),
        "ok": bool(not (max_excess > tol and frac_beyond > frac_tol)),
        "n_pairs": n,
    }


def _draw_bcum(mean_thr, cov_thr, n, rng):
    """Draw ``n`` b(>x_thr) realizations from N(mean, cov) (cov is low-rank)."""
    U, S, _ = np.linalg.svd(cov_thr)
    L = U * np.sqrt(np.clip(S, 0.0, None))           # (Nt, Nt)
    Z = rng.standard_normal((mean_thr.size, n))
    return mean_thr[:, None] + L @ Z                 # (Nt, n)


def convert_one(emu, theta, *, x_min=None, logM_hi=15.0, dx=0.05,
                n_replays=300, seed=12345, store_replays=False,
                hmf_artifact=None, nbar_source="hmf",
                r_ab_artifact=None, r_ab_tol=0.05, r_ab_frac_tol=0.0):
    """Convert one cosmology. Returns a result dict (see :func:`write_hdf5`).

    n̄ comes from the in-suite ``hmf`` artifact (pass it via ``hmf_artifact``
    — the registry's derived dispatch does — or it is loaded from the
    registry's explicit ``b_diff`` dependency for the emulator's (gravity, z)).
    The released recipe uses its pinned historical raw HMF. An explicitly
    supplied strict handle keeps its own bounds. ``nbar_source="freyja"``
    keeps the legacy external route for cross-checks.

    ``r_ab_artifact`` (optional, registry-resolved) wires the **validity
    guard**: the inversion assumes deterministic bias across the threshold
    ladder (r_ab ≡ 1); when the artifact is supplied, the predicted
    inter-threshold stochasticity is checked against ``r_ab_tol`` and the
    result carries ``r_ab_ok`` / ``r_ab_max_dev`` instead of the not-wired
    warning. ``r_ab_ok`` uses the variance-aware v2 statistic of
    :func:`r_ab_guard_stats` (the raw v1 fields ``r_ab_max_dev`` /
    ``r_ab_frac_beyond_tol`` and the v1 verdict ``r_ab_ok_raw`` are kept
    for back-compat).
    """
    theta = np.asarray(theta, dtype=np.float64).reshape(-1)
    z = _redshift_of(emu)
    gravity = str(emu.meta.get("gravity", "LCDM"))
    hmf_dependency = None
    if hmf_artifact is None and nbar_source == "hmf":
        from haloemu.registry import Registry
        registry = Registry()
        hmf_artifact = registry.load_dependency("b_diff", "hmf", gravity, z)
        hmf_dependency = registry.dependency_info("b_diff", "hmf", gravity, z)
    tk = emu.theta_keys
    thr = np.asarray(emu.thresholds, dtype=np.float64)

    b_mean_thr = np.asarray(emu.predict(theta))[0]
    cov_thr = np.asarray(emu.predict_cov(theta))[0]

    x0 = thr[0] if x_min is None else float(x_min)
    x_grid = np.round(np.arange(x0, logM_hi + 1e-9, dx), 6)
    support = (float(thr[0]), float(thr[-1]))
    extrapolated = bool(x_grid[-1] > support[1] + 1e-9)

    nbar = nbar_cumulative(theta, tk, x_grid, gravity=gravity, redshift=z,
                           source=nbar_source,
                           hmf_artifact=hmf_artifact)   # fixed across replays
    b_cum = extend_bcum(thr, b_mean_thr, theta, tk, z, x_grid)
    mean = numerics.convert(x_grid, b_cum, nbar)

    # Monte-Carlo replay through the whole pipeline
    rng = np.random.default_rng(seed)
    draws = _draw_bcum(b_mean_thr, cov_thr, n_replays, rng)   # (Nt, R)
    reps = np.empty((n_replays, x_grid.size))
    for r in range(n_replays):
        bc_r = extend_bcum(thr, draws[:, r], theta, tk, z, x_grid)
        B_r = nbar * bc_r
        reps[r] = numerics.dB_dnbar(nbar, B_r, nbar)
    cov, shrink = numerics.shrinkage_cov(reps)
    b_err = np.sqrt(np.clip(np.diag(cov), 0.0, None))

    checks = physics.sanity_checks(x_grid, mean["b_primary"], b_cum, mean["B"])
    xfd = physics.xform_agreement(mean["b_primary"], mean["b_xform"])

    result = {
        "theta": theta, "theta_keys": tk, "redshift": z,
        "x_grid": x_grid, "support": support, "extrapolated": extrapolated,
        "b_diff": mean["b_primary"], "b_diff_xform": mean["b_xform"],
        "b_err": b_err, "cov": cov, "gamma": mean["gamma"],
        "nbar": nbar, "b_cum": b_cum, "B": mean["B"],
        "thresholds_in": thr, "b_cum_in": b_mean_thr,
        "b_diff_per_replay": reps if store_replays else None,
        "n_replays": n_replays, "shrinkage": shrink,
        "checks": checks, "xform_max_frac_diff": xfd,
        "nbar_source": ("freyja_hmf_emulator" if nbar_source == "freyja"
                        else "haloemu_hmf_artifact"),
        "nbar_route_version": (1 if nbar_source == "freyja"
                               else NBAR_ROUTE_VERSION),
        "r_ab_available": False, "r_ab_warning": DELTA_C_NOTE,
    }
    if hmf_dependency is not None:
        result["hmf_dependency"] = hmf_dependency

    if r_ab_artifact is not None:
        try:
            rmat, vmat = r_ab_artifact.predict(theta, return_var=True)
            rmat, vmat = np.asarray(rmat)[0], np.asarray(vmat)[0]
        except TypeError:                      # artifact without return_var
            rmat, vmat = np.asarray(r_ab_artifact.predict(theta))[0], None
        g = r_ab_guard_stats(rmat, vmat, tol=r_ab_tol, frac_tol=r_ab_frac_tol)
        result.update({
            "r_ab_available": True,
            "r_ab_max_dev": g["max_dev"],
            "r_ab_frac_beyond_tol": g["frac_beyond_tol"],
            "r_ab_tol": float(r_ab_tol),
            "r_ab_ok": g["ok"],
            # v2 (variance-aware) additions; v1 verdict kept as r_ab_ok_raw
            "r_ab_max_excess": g["max_excess"],
            "r_ab_frac_excess_beyond_tol": g["frac_excess_beyond_tol"],
            "r_ab_frac_tol": float(r_ab_frac_tol),
            "r_ab_ok_raw": g["ok_raw"],
            "r_ab_guard_version": 2,
            "r_ab_warning": "" if g["ok"] else (
                f"predicted inter-threshold stochasticity exceeds "
                f"tol={r_ab_tol:g}: max|r_ab-1|={g['max_dev']:.3f} "
                f"(2σ-debiased excess {g['max_excess']:.3f}) — the "
                f"deterministic-ladder assumption is strained at this θ"),
        })

    return result


def write_hdf5(result, path, *, attrs=None):
    """Atomic HDF5 write of one conversion result."""
    import h5py
    tmp = path + ".tmp"
    with h5py.File(tmp, "w") as f:
        for k in ("x_grid", "b_diff", "b_diff_xform", "b_err", "cov", "gamma",
                  "nbar", "b_cum", "B", "thresholds_in", "b_cum_in", "theta"):
            f.create_dataset(k, data=np.asarray(result[k]))
        if result.get("b_diff_per_replay") is not None:
            f.create_dataset("b_diff_per_replay",
                             data=result["b_diff_per_replay"])
        f.attrs["theta_keys"] = list(result["theta_keys"])
        f.attrs["redshift"] = result["redshift"]
        f.attrs["support"] = list(result["support"])
        f.attrs["extrapolated"] = result["extrapolated"]
        f.attrs["fit_form"] = "pchip"
        f.attrs["cov_route"] = "mc_replay_ledoitwolf"
        f.attrs["nbar_source"] = result.get("nbar_source",
                                            "haloemu_hmf_artifact")
        f.attrs["nbar_route_version"] = result.get(
            "nbar_route_version", NBAR_ROUTE_VERSION)
        if result.get("hmf_dependency") is not None:
            import json
            f.attrs["hmf_dependency"] = json.dumps(result["hmf_dependency"], sort_keys=True)
        f.attrs["n_replays"] = result["n_replays"]
        f.attrs["shrinkage"] = result["shrinkage"]
        f.attrs["sanity_b_le_bcum"] = result["checks"]["b_le_bcum"]
        f.attrs["sanity_monotonic"] = result["checks"]["monotonic"]
        f.attrs["boundary_ok"] = result["checks"]["boundary_ok"]
        f.attrs["xform_max_frac_diff"] = result["xform_max_frac_diff"]
        f.attrs["r_ab_available"] = result["r_ab_available"]
        f.attrs["r_ab_warning"] = result["r_ab_warning"]
        if result["r_ab_available"]:
            f.attrs["r_ab_max_dev"] = result["r_ab_max_dev"]
            f.attrs["r_ab_tol"] = result["r_ab_tol"]
            f.attrs["r_ab_ok"] = result["r_ab_ok"]
            for k in ("r_ab_frac_beyond_tol", "r_ab_max_excess",
                      "r_ab_frac_excess_beyond_tol", "r_ab_frac_tol",
                      "r_ab_ok_raw", "r_ab_guard_version"):
                if k in result:               # v2 guard fields (back-compat)
                    f.attrs[k] = result[k]
        for k, v in (attrs or {}).items():
            f.attrs[k] = v
    os.replace(tmp, path)


def plot_diagnostics(result, out_png, *, label=""):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["text.usetex"] = False        # avoid unicode-in-LaTeX
    import matplotlib.pyplot as plt
    x = result["x_grid"]
    bd, be = result["b_diff"], result["b_err"]
    bc = result["b_cum"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    # (1) B vs n-bar with PCHIP fit
    nb, B = result["nbar"], result["B"]
    xs, ys = numerics._strict_increasing(nb, B)
    from scipy.interpolate import PchipInterpolator
    ng = np.linspace(nb.min(), nb.max(), 300)
    axes[0].plot(nb, B, "o", ms=3, alpha=0.6, label="B = n̄·b(>x)")
    axes[0].plot(ng, PchipInterpolator(xs, ys)(ng), "-", lw=1.5, label="PCHIP")
    axes[0].set_xlabel(r"$\bar n(>x)\ [(h/{\rm Mpc})^3]$")
    axes[0].set_ylabel(r"$B(>x)=\bar n\,b(>x)$")
    axes[0].set_title("bias-weighted count vs n̄")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, ls=":", alpha=0.4)

    # (2) b(x): both forms + replay band
    axes[1].fill_between(x, bd - be, bd + be, alpha=0.25, label="±1σ (replay)")
    axes[1].plot(x, bd, "-", lw=1.8, label="b(x) primary (dB/dn̄)")
    axes[1].plot(x, result["b_diff_xform"], "--", lw=1.2, label="b(x) x-form")
    axes[1].set_xlabel(r"$\log_{10}(M/[M_\odot/h])$")
    axes[1].set_ylabel(r"$b(\log_{10}M)$")
    axes[1].set_title("differential bias (two estimators)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, ls=":", alpha=0.4)

    # (3) b(x) overlaid on b(>x)
    axes[2].plot(x, bc, "-", lw=1.6, label="b(>x) cumulative")
    axes[2].plot(x, bd, "-", lw=1.6, label="b(x) differential")
    axes[2].axvline(result["support"][1], color="k", ls=":", lw=1)
    axes[2].set_xlabel(r"$\log_{10}(M/[M_\odot/h])$")
    axes[2].set_ylabel("bias")
    axes[2].set_title("b(x) ≤ b(>x)")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, ls=":", alpha=0.4)

    fig.suptitle(label)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def _default_emulator_path(gravity, redshift):
    """Registry artifact for b_cum, falling back to the legacy pickle."""
    from haloemu.registry import artifact_path
    p = artifact_path("b_cum", gravity, redshift)
    if os.path.exists(p):
        return p
    return os.path.join(HERE, "..", "bias_cumulative",
                        "b_eff_peak_emulator.pkl")


def main(argv=None):
    from haloemu.core.util import parse_int_list

    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gravity", default="LCDM")
    p.add_argument("--redshift", type=float, default=0.25)
    p.add_argument("--imodels", default="0",
                   help="design imodels (θ via halocat.cosmology.get_cosmology)")
    p.add_argument("--emulator", default=None,
                   help="b_cum emulator pkl (default: registry artifact)")
    p.add_argument("--logM-hi", type=float, default=15.0)
    p.add_argument("--dx", type=float, default=0.05)
    p.add_argument("--n-replays", type=int, default=300)
    p.add_argument("--store-replays", action="store_true")
    p.add_argument("--outdir", default=os.path.join(HERE, "out"))
    args = p.parse_args(argv)

    from halocat.cosmology import get_cosmology

    from haloemu.properties.bias_cumulative.peak_emulator import (
        PeakHeightEmulator)
    emu_path = args.emulator or _default_emulator_path(args.gravity,
                                                       args.redshift)
    emu = PeakHeightEmulator.load(emu_path)
    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs(os.path.join(args.outdir, "plots"), exist_ok=True)

    for m in parse_int_list(args.imodels):
        theta = [get_cosmology(args.gravity, m)[k] for k in emu.theta_keys]
        res = convert_one(emu, theta, logM_hi=args.logM_hi, dx=args.dx,
                          n_replays=args.n_replays,
                          store_replays=args.store_replays)
        h5 = os.path.join(args.outdir,
                          f"b_diff_{args.gravity}_z{args.redshift:.2f}_"
                          f"imodel{m}.hdf5")
        write_hdf5(res, h5, attrs={"gravity": args.gravity, "imodel": m})
        png = os.path.join(args.outdir, "plots",
                           f"b_diff_imodel{m}.png")
        plot_diagnostics(res, png,
                         label=f"{args.gravity} z={args.redshift:g} imodel={m}")
        c = res["checks"]
        print(f"[b_diff] imodel={m}: wrote {os.path.basename(h5)}  "
              f"b≤b(>): {c['b_le_bcum']}  mono: {c['monotonic']}  "
              f"boundary: {c['boundary_ok']}  xform Δ={res['xform_max_frac_diff']:.1%}  "
              f"shrink={res['shrinkage']:.2f}")
    print(f"[b_diff] {DELTA_C_NOTE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
