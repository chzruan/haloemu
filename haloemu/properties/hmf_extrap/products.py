r"""Products: ``hmf_extrap.h5`` and the fixed-redshift ``HMFModel`` API.

Spec §6, under the 2026-09-03 fixed-redshift decision: every product is
built and served at a fixed snapshot redshift — no interpolation in z
anywhere. Per (gravity, node, z):

- ΛCDM: the Prompt-3 default — the GP anchored ratio over the Tinker08
  reference (realised σ), full mass range;
- fRn1: n_GR(product) × R_fR with ln R_fR served as a GP whose prior
  mean is the fitted §4 screening form (the spec-recorded remedy for
  the form's stiff cutoff). Design nodes fit the paired-count ratio
  with jackknife errors; the unpaired fiducials fit the Poisson
  residuals against the GR-fiducial product.

Every curve is a coherent 300-draw posterior push-through: dn/dlnM and
n(>M) share the same draws, so their quantile bands are consistent.
"""

from __future__ import annotations

import os

import numpy as np

from . import forms, fr_growth, likelihood, measure, ratio
from .sigma import SPEC_VERSION

OUT_ROOT_DEFAULT = "<data>/degrace_pilot/hmf"
PRODUCT_STEP = 0.01                # internal integration grid
OUT_STEP = 0.02                    # spec §6 output grid
UPPER_LOG10M = 16.5
N_DRAWS = 300
Z_MATCH_TOL = 0.005                # registry-style exact snapping


def product_path(out_root: str) -> str:
    return os.path.join(out_root, "extrap", "hmf_extrap.h5")


# --- f(R) node helpers (shared with the Prompt-4 campaign) ----------------

def logf_r0(imodel: int, *, fiducial: str | None = None) -> float:
    from halocat.cosmology import get_cosmology
    if fiducial == "fid_f5n1":
        return float(get_cosmology("fRn1", 0)["logf_R0"])
    if fiducial == "fid_f6n1":
        return float(get_cosmology("fRn1", -1)["logf_R0"])
    return float(get_cosmology("fRn1", imodel)["logf_R0"])


def fr_counts(out_root, imodel, z_label, edges, iboxes):
    """fRn1 counts per box, rebinned onto the GR analysis bins."""
    grid = measure.fine_edges()[::10]
    lo = int(round((edges[0] - grid[0]) / 0.1))
    hi = int(round((edges[-1] - grid[0]) / 0.1))
    stack = []
    for ibox in iboxes:
        data = measure.read_measurement(
            measure.measurement_path(out_root, "fRn1", imodel, ibox))
        _, coarse = measure.rebin_counts(
            data["per_z"][float(z_label)]["counts"])
        stack.append(coarse[lo:hi])
    return np.asarray(stack)


def fr_node_context(imodel, z_labels, *, out_root,
                    fiducial: str | None = None) -> dict:
    """σ table, ε_lin tables and identifiers shared across one node."""
    from .sigma import load_node_power, resolve_node

    gr_imodel = 0 if fiducial else imodel
    label = fiducial if fiducial else measure.sigma_label("fRn1",
                                                          imodel)
    table = measure.SigmaTable(label, out_root)
    spectrum = load_node_power(resolve_node(label))
    a_by_z = {z: 1.0 / (1.0 + table.z_exact(z)) for z in z_labels}
    f_r0_abs = 10.0 ** logf_r0(imodel, fiducial=fiducial)
    eps = fr_growth.epsilon_lin_tables(
        spectrum, table.omega_m, f_r0_abs, a_by_z, table.log10m)
    return {"label": label, "table": table, "gr_imodel": gr_imodel,
            "eps": eps, "f_r0_abs": f_r0_abs,
            "logf_r0": logf_r0(imodel, fiducial=fiducial)}


def _fine_grid():
    n = int(round((UPPER_LOG10M - ratio.PRODUCT_LOG10M[0])
                  / PRODUCT_STEP))
    return ratio.PRODUCT_LOG10M[0] + PRODUCT_STEP * np.arange(n + 1)


_GAUSS_Q16 = 0.9944578832097532        # |z| of the 16th/84th percentile


def _push_through(ref, lnr_draws, fine, *, lnr_mean=None, lnr_sd=None):
    """dn/dlnM and n(>M) quantiles on the output grid.

    n(>M) quantiles come from the coherent draws (the integral couples
    the correlated ln R field nonlinearly). dn/dlnM quantiles are
    ANALYTIC when (lnr_mean, lnr_sd) are given — the pointwise ln R
    distribution is Gaussian on every route, and the 300-draw
    percentile carries visible Monte-Carlo noise in the far tail where
    the GP correlation length is short (regression finding,
    2026-09-03: slope jumps up to 0.9 at log10M > 15.7).
    """
    dnd = ref[None, :] * np.exp(lnr_draws)
    lnm = fine * np.log(10.0)
    seg = 0.5 * (dnd[:, 1:] + dnd[:, :-1]) * np.diff(lnm)[None, :]
    ngt = np.concatenate([seg[:, ::-1].cumsum(axis=1)[:, ::-1],
                          np.zeros((dnd.shape[0], 1))], axis=1)
    idx = np.round((ratio.PRODUCT_LOG10M - fine[0])
                   / PRODUCT_STEP).astype(int)
    q = (16, 50, 84)
    ngt_q = np.percentile(ngt[:, idx], q, axis=0)
    if lnr_mean is None:
        dnd_q = np.percentile(dnd[:, idx], q, axis=0)
    else:
        mid = ref[idx] * np.exp(lnr_mean[idx])
        lo = mid * np.exp(-_GAUSS_Q16 * lnr_sd[idx])
        hi = mid * np.exp(+_GAUSS_Q16 * lnr_sd[idx])
        dnd_q = np.stack([lo, mid, hi])
    return dnd_q, ngt_q


def build_lcdm_product(imodel: int, z_label: float, *, out_root: str,
                       n_min: int, seed: int = 5) -> dict:
    """ΛCDM product for one (node, z): GP anchored ratio (spec §4b)."""
    data = likelihood.build_fit_data(
        "LCDM", imodel, z_label, out_root=out_root,
        sigma_variant="realised", n_min=n_min)
    fit = ratio.fit_gp(data)
    fine = _fine_grid()
    ref = forms.reference_dndlnm(data.table, z_label,
                                 delta_mean=data.delta_vir,
                                 variant="realised_mean", log10m=fine)
    nu_fine = data.table.nu(fine, z_label, "realised_mean")
    draws = ratio._lnr_draws(fit, nu_fine, N_DRAWS, seed)
    mean, cov = ratio.gp_predict(fit, nu_fine)
    sd = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    dnd_q, ngt_q = _push_through(ref, draws, fine, lnr_mean=mean,
                                 lnr_sd=sd)
    dev = likelihood.deviance(data, ratio.lnr_point(fit))
    from .sigma import resolve_node
    label = measure.sigma_label("LCDM", imodel)
    return {
        "gravity": "LCDM", "imodel": imodel, "z_label": z_label,
        "label": label,
        "dnd_q": dnd_q, "ngt_q": ngt_q,
        "meta": {
            "kind": "lcdm_gp_anchored_ratio",
            "theta": resolve_node(label)["theta"].tolist(),
            "sigma_variant": "realised", "serve_variant":
                "realised_mean", "n_min": n_min,
            "delta_vir": data.delta_vir,
            "z_exact": data.table.z_exact(z_label),
            "gp_amp": fit["amp"], "gp_ell": fit["ell"],
            "gp_n_bins": fit["n_bins"],
            "deviance": dev["deviance"], "dof": dev["n_bins"],
            "fit_edges": [float(data.edges[0]), float(data.edges[-1])],
            "n_draws": N_DRAWS,
        }}


def build_fr_product(imodel: int, z_label: float, *, out_root: str,
                     n_min: int, fiducial: str | None = None,
                     seed: int = 9) -> dict:
    """fRn1 product: GR GP product × [screening-mean + residual-GP]."""
    from halocat import config as C

    ctx = fr_node_context(imodel, [z_label], out_root=out_root,
                          fiducial=fiducial)
    data_gr = likelihood.build_fit_data(
        "LCDM", ctx["gr_imodel"], z_label, out_root=out_root,
        sigma_variant="realised", n_min=n_min)
    fit_gr = ratio.fit_gp(data_gr)
    model = ratio.ScreeningRatio(ctx["table"], z_label,
                                 data_gr.delta_vir,
                                 ctx["eps"][z_label])
    fr_iboxes = (list(C.IBOXES_FIDUCIAL) if fiducial
                 else list(C.IBOXES))
    fr_imodel = (0 if fiducial == "fid_f5n1"
                 else -1 if fiducial == "fid_f6n1" else imodel)
    counts_fr = fr_counts(out_root, fr_imodel, z_label, data_gr.edges,
                          fr_iboxes)

    if fiducial is None:
        pair = measure.paired_count_ratio(counts_fr,
                                          data_gr.counts_by_box)
        screen_fit = ratio.fit_screening_gaussian(model, data_gr, pair)
        keep = (np.isfinite(pair["ratio"]) & (pair["ratio"] > 0)
                & (pair["err"] > 0))
        resid_y = (np.log(pair["ratio"][keep])
                   - np.log(model.bin_average(data_gr,
                                              screen_fit["params"])
                            [keep]))
        resid_err = pair["err"][keep] / pair["ratio"][keep]
        resid_nu = data_gr.nu_centres[keep]
        route = "paired_jackknife"
    else:
        ln_r_gr = ratio.lnr_point(fit_gr)
        screen_fit = ratio.fit_screening_poisson(
            model, data_gr, ln_r_gr, counts_fr.sum(axis=0))
        pooled = counts_fr.sum(axis=0)
        keep = pooled >= ratio.GP_MIN_COUNT
        resid_y = np.log(pooled[keep] / screen_fit["mu"][keep])
        resid_err = 1.0 / np.sqrt(pooled[keep])
        resid_nu = data_gr.nu_centres[keep]
        route = "fiducial_poisson_unpaired"
    resid_gp = ratio.gp_regress(resid_nu, resid_y, resid_err)

    fine = _fine_grid()
    ref = forms.reference_dndlnm(data_gr.table, z_label,
                                 delta_mean=data_gr.delta_vir,
                                 variant="realised_mean", log10m=fine)
    nu_fine = data_gr.table.nu(fine, z_label, "realised_mean")
    gr_draws = ratio._lnr_draws(fit_gr, nu_fine, N_DRAWS, seed)
    screen_mean = model.ln_r(fine, screen_fit["params"])
    resid_draws = ratio._lnr_draws(resid_gp, nu_fine, N_DRAWS,
                                   seed + 1)
    gr_mean, gr_cov = ratio.gp_predict(fit_gr, nu_fine)
    rs_mean, rs_cov = ratio.gp_predict(resid_gp, nu_fine)
    sd = np.sqrt(np.clip(np.diag(gr_cov), 0.0, None)
                 + np.clip(np.diag(rs_cov), 0.0, None))
    dnd_q, ngt_q = _push_through(
        ref, gr_draws + screen_mean[None, :] + resid_draws, fine,
        lnr_mean=gr_mean + screen_mean + rs_mean, lnr_sd=sd)
    return {
        "gravity": "fRn1", "imodel": fr_imodel, "z_label": z_label,
        "label": ctx["label"],
        "dnd_q": dnd_q, "ngt_q": ngt_q,
        "meta": {
            "kind": "fr_gp_with_screening_mean", "route": route,
            "logf_r0": ctx["logf_r0"],
            "screen_params": np.asarray(
                screen_fit["params"]).tolist(),
            "screen_at_bound": screen_fit["at_bound"],
            "resid_gp_amp": resid_gp["amp"],
            "resid_gp_ell": resid_gp["ell"],
            "resid_gp_n_bins": resid_gp["n_bins"],
            "sigma_variant": "realised",
            "serve_variant": "realised_mean", "n_min": n_min,
            "delta_vir": data_gr.delta_vir,
            "z_exact": data_gr.table.z_exact(z_label),
            "gr_gp_amp": fit_gr["amp"], "gr_gp_ell": fit_gr["ell"],
            "fit_edges": [float(data_gr.edges[0]),
                          float(data_gr.edges[-1])],
            "n_draws": N_DRAWS,
        }}


def ensure_product_file(path: str, *, extra_attrs: dict | None = None):
    """Open (create if needed) hmf_extrap.h5 with the root grid/attrs."""
    import h5py

    from haloemu import __version__ as haloemu_version

    os.makedirs(os.path.dirname(path), exist_ok=True)
    f = h5py.File(path, "a")
    if "log10M" not in f:
        f["log10M"] = ratio.PRODUCT_LOG10M
        f.attrs.update({
            "spec_version": SPEC_VERSION,
            "haloemu_version": haloemu_version,
            "grid": "log10M 11..16, 0.02 dex",
            "redshift_convention": ("fixed-redshift products; NO z "
                                    "interpolation (2026-09-03 "
                                    "decision)"),
            "quantiles": "p16/median/p84 from coherent posterior draws",
        })
    if extra_attrs:
        f.attrs.update(extra_attrs)
    return f


def write_product_group(h5file, product: dict) -> None:
    """Write one (gravity, node, z) product group (h5py file handle)."""
    name = (f"{product['gravity']}/{product['label']}"
            f"/z{product['z_label']:.2f}")
    if name in h5file:
        del h5file[name]
    grp = h5file.create_group(name)
    for tag, arr in (("dndlnM", product["dnd_q"]),
                     ("n_gt", product["ngt_q"])):
        grp[f"{tag}_p16"] = arr[0]
        grp[f"{tag}_median"] = arr[1]
        grp[f"{tag}_p84"] = arr[2]
    for key, value in product["meta"].items():
        if value is None:
            continue
        grp.attrs[key] = value


# --- the fixed-redshift serving API ---------------------------------------

class HMFModel:
    """Fixed-redshift lookup over ``hmf_extrap.h5`` (spec §6).

    ``z`` must match a stored snapshot label within ±0.005 (the
    registry's snapping tolerance); anything else raises — there is NO
    redshift interpolation by design (2026-09-03 decision). Mass
    interpolation is linear in ln(dn/dlnM) vs ln M inside the
    tabulated grid; outside it raises.
    """

    def __init__(self, path: str):
        import h5py

        self.path = os.path.abspath(path)
        self._data: dict = {}
        with h5py.File(self.path, "r") as f:
            self.log10m = f["log10M"][...]
            self.attrs = dict(f.attrs)
            for gravity in f:
                if not isinstance(f[gravity], h5py.Group):
                    continue
                for label in f[gravity]:
                    for zname in f[gravity][label]:
                        grp = f[gravity][label][zname]
                        key = (gravity, label,
                               round(float(zname[1:]), 2))
                        self._data[key] = {
                            "attrs": dict(grp.attrs),
                            **{k: grp[k][...] for k in grp}}
        self.lnm = self.log10m * np.log(10.0)

    @classmethod
    def load(cls, out_root_or_path: str) -> "HMFModel":
        path = out_root_or_path
        if os.path.isdir(out_root_or_path):
            path = product_path(out_root_or_path)
        return cls(path)

    def nodes(self, gravity: str | None = None):
        keys = sorted({(g, n) for g, n, _ in self._data
                       if gravity is None or g == gravity})
        return keys

    def redshifts(self, gravity: str, node: str):
        return sorted(z for g, n, z in self._data
                      if g == gravity and n == node)

    def _group(self, gravity: str, node: str, z: float) -> dict:
        for (g, n, z_stored), grp in self._data.items():
            if g == gravity and n == node and \
                    abs(z_stored - float(z)) <= Z_MATCH_TOL:
                return grp
        raise KeyError(
            f"no product for ({gravity}, {node}, z={z}); stored "
            f"redshifts for this node: "
            f"{self.redshifts(gravity, node)} — products are "
            "fixed-redshift by design (no z interpolation)")

    def _curve(self, gravity, node, z, variant):
        grp = self._group(gravity, node, z)
        key = f"dndlnM_{variant}"
        if key not in grp:
            raise KeyError(f"unknown variant {variant!r}; use "
                           "median|p16|p84")
        return grp[key]

    def dndlnM(self, lnm, node: str, z: float, *,
               gravity: str = "LCDM", variant: str = "median"):
        """dn/dlnM at natural-log masses ln(M/[Msun/h])."""
        lnm = np.asarray(lnm, dtype=np.float64)
        if np.any(lnm < self.lnm[0] - 1e-9) or \
                np.any(lnm > self.lnm[-1] + 1e-9):
            raise ValueError(
                f"lnM outside the tabulated grid "
                f"[{self.lnm[0]:.3f}, {self.lnm[-1]:.3f}] "
                "(log10M 11..16); refusing to extrapolate")
        curve = self._curve(gravity, node, z, variant)
        return np.exp(np.interp(lnm, self.lnm,
                                np.log(np.clip(curve, 1e-300, None))))

    def n_gt(self, mass, node: str, z: float, *,
             gravity: str = "LCDM", variant: str = "median"):
        """n(>M) by trapezoid over the tabulated ln(dn/dlnM) curve."""
        mass = np.asarray(mass, dtype=np.float64)
        lnm_query = np.log(mass)
        if np.any(lnm_query < self.lnm[0] - 1e-9) or \
                np.any(lnm_query > self.lnm[-1] + 1e-9):
            raise ValueError("M outside the tabulated grid")
        curve = self._curve(gravity, node, z, variant)
        ln_curve = np.log(np.clip(curve, 1e-300, None))
        out = np.empty(lnm_query.size)
        for i, lq in enumerate(np.atleast_1d(lnm_query)):
            grid = np.concatenate([[lq],
                                   self.lnm[self.lnm > lq + 1e-12]])
            y = np.interp(grid, self.lnm, ln_curve)
            # exact integral of the log-linear interpolant: each
            # segment is exp(a + b x), integrating to (f2 - f1)/b
            dx = np.diff(grid)
            b = np.diff(y) / dx
            f1, f2 = np.exp(y[:-1]), np.exp(y[1:])
            seg = np.where(np.abs(b) > 1e-12, (f2 - f1) / b,
                           0.5 * (f1 + f2) * dx)
            out[i] = float(seg.sum())
        return out.reshape(mass.shape) if mass.shape else float(out[0])

    def n_gt_table(self, node: str, z: float, *,
                   gravity: str = "LCDM", variant: str = "median"):
        """The stored draw-coherent n(>M) quantile curve."""
        return self._group(gravity, node, z)[f"n_gt_{variant}"]

    _cache: dict = {}

    def hod_adapter(self, node: str, z: float, *,
                    gravity: str = "LCDM"):
        """Vectorised dn/dlnM(lnM) callable for HOD integrals in lnM.

        The object annyun consumes: masses in ln(M/[Msun/h]), output in
        (Mpc/h)^-3 per unit lnM, valid for log10M in [11, 16], raising
        outside. Fixed z; no interpolation.
        """
        self._group(gravity, node, z)          # fail fast if absent
        return lambda lnm: self.dndlnM(lnm, node, z, gravity=gravity)


def _emulator_file(out_root: str, gravity: str, z: float) -> str:
    return os.path.join(out_root, "emu",
                        f"hmf_extrap_emu_{gravity}_z{z:.2f}.pkl")


def _hull_check(saved, theta_matrix) -> None:
    lo = np.asarray(saved.meta["hull_min"])
    hi = np.asarray(saved.meta["hull_max"])
    bad = (theta_matrix < lo - 1e-9) | (theta_matrix > hi + 1e-9)
    if np.any(bad):
        names = [k for k, b in zip(saved.theta_keys, bad[0]) if b]
        raise ValueError(
            f"theta outside the design hull in {names}; the emulator "
            f"refuses to extrapolate (hull: {lo.tolist()} .. "
            f"{hi.tolist()})")


def predict_theta(theta, *, gravity: str = "LCDM", z: float = 0.25,
                  out_root: str = OUT_ROOT_DEFAULT) -> dict:
    """Emulated product at arbitrary θ inside the design hull (Prompt 6).

    Fixed-redshift: the (gravity, z) emulator pickle must exist —
    there is no interpolation between snapshots. ΛCDM emulates the
    n(>M) product curve directly (log-PCA-GP over θ4); fRn1 composes
    the ΛCDM emulator with the emulated boost n_fR/n_GR over θ5.
    dn/dlnM is derived from the served cumulative curve (the standing
    no-independent-differential rule).
    """
    from haloemu.core.emulator import SavedEmulator
    from haloemu.core.theta import as_matrix

    path = _emulator_file(out_root, gravity, z)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"no trained hmf_extrap emulator at {path} — emulators are "
            "fixed-redshift; train with haloemu.campaigns."
            "hmf_extrap_emu")
    saved = SavedEmulator.load(path)
    x = as_matrix(theta, saved.theta_keys)
    _hull_check(saved, x)
    curve = np.asarray(saved.predict(theta))[0]
    if gravity == "fRn1":
        lcdm = SavedEmulator.load(_emulator_file(out_root, "LCDM", z))
        theta4 = x[0, :4]
        _hull_check(lcdm, theta4[None, :])
        n_lcdm = np.asarray(lcdm.predict(theta4))[0]
        ln_interp = np.interp(saved.coord, lcdm.coord,
                              np.log(np.clip(n_lcdm, 1e-300, None)))
        n_gt = np.exp(ln_interp) * curve          # boost composition
    else:
        n_gt = curve
    lnm = saved.coord * np.log(10.0)
    ln_ngt = np.log(np.clip(n_gt, 1e-300, None))
    dnd = -n_gt * np.gradient(ln_ngt, lnm)
    return {"log10M": saved.coord.copy(), "n_gt": n_gt,
            "dndlnM": dnd, "gravity": gravity, "redshift": float(z),
            "theta": np.asarray(x[0]).tolist(),
            "kind": "emulated (design-hull); per-node products remain "
                    "the reference", "fixed_redshift": True}


def load_model(out_root_or_path: str = OUT_ROOT_DEFAULT) -> HMFModel:
    """Process-cached :class:`HMFModel` loader (keyed by mtime)."""
    path = out_root_or_path
    if os.path.isdir(path):
        path = product_path(path)
    key = (os.path.abspath(path), os.path.getmtime(path))
    if key not in HMFModel._cache:
        HMFModel._cache.clear()
        HMFModel._cache[key] = HMFModel(path)
    return HMFModel._cache[key]
