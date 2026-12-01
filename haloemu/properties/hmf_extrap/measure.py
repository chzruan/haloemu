r"""Fine HMF count measurement and ν-space attachment (spec §2).

Measurement side: a 0.01-dex histogram of log10(Mtot) over [10, 16.5]
per (gravity, node, realisation, z), with the catalogue-header metadata
the stored products discard (exact expansion factor, particle mass,
per-snapshot Δ_vir). Analysis side: rebinning to 0.1-dex analysis bins
(zeros kept — under a Poisson likelihood zeros are data), σ/ν/Jacobian
attachment from the Prompt-1 σ tables (ensemble or realised variant),
the exact bin-integral f(σ) estimator (never bin-centre evaluation),
and the paired fR/GR count ratio with jackknife + Poisson-floor errors.

halocat stays read-only: the catalogue layout constants come from
``halocat.config``; the fast reader parses only the mass column. This
measurement belongs upstream eventually (``doc/halocat_requests.md``).
"""

from __future__ import annotations

import os
import re

import numpy as np

from .sigma import DELTA_C, SPEC_VERSION, read_sigma_table

# --- fine measurement grid (spec §2; changes require a spec edit) ---------
FINE_LOG10M_MIN = 10.0
FINE_LOG10M_MAX = 16.5
FINE_DLOG10M = 0.01
ANALYSIS_DLOG10M = 0.10          # default analysis bins built from fine
#: resolution cut, kept as a parameter. Raised 200 -> 500 on 2026-09-02:
#: the measured N/reference ratio shows a spurious overcounting bump
#: peaking at ~200-400 particles (up to +18% at the highest-Omega_m
#: node) and an incompleteness cliff below ~200, with the smooth plateau
#: reached only above ~600-800 particles (spec §2 note).
N_MIN_DEFAULT = 500

_FLOAT = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?"

FIDUCIAL_LABELS = {("LCDM", 0): "fid_gr", ("fRn1", 0): "fid_f5n1",
                   ("fRn1", -1): "fid_f6n1"}


def fine_edges() -> np.ndarray:
    n = int(round((FINE_LOG10M_MAX - FINE_LOG10M_MIN) / FINE_DLOG10M))
    return FINE_LOG10M_MIN + FINE_DLOG10M * np.arange(n + 1)


def sigma_label(gravity: str, imodel: int) -> str:
    """σ-table node label for one (gravity, imodel) — tables are ν_GR."""
    if (gravity, imodel) in FIDUCIAL_LABELS:
        return FIDUCIAL_LABELS[(gravity, imodel)]
    if 1 <= imodel <= 72:
        return f"design_m{imodel:02d}"
    raise ValueError(f"no sigma-table label for ({gravity}, {imodel})")


# --- catalogue access (read-only; layout constants from halocat) ----------

def parse_catalogue_header(dat_path: str) -> dict:
    """The 8-line CatshortV header that halocat discards (plan §3)."""
    from halocat import config as C

    with open(dat_path, encoding="utf-8", errors="replace") as stream:
        lines = [stream.readline() for _ in range(C.CATALOGUE_HEADER_LINES)]
    patterns = {
        "a_expn": rf"A\s*=\s*({_FLOAT})",
        "omega_m_header": rf"Omega_0\s*=\s*({_FLOAT})",
        "h_header": rf"hubble\s*=\s*({_FLOAT})",
        "m_p": rf"Mass of smallest particle \(Msunh\)\s*=\s*({_FLOAT})",
        "delta_vir_mean": rf"Overdensity limit\s*=\s*({_FLOAT})",
    }
    header: dict = {}
    text = "".join(lines)
    for key, pattern in patterns.items():
        match = re.search(pattern, text)
        if match:
            header[key] = float(match.group(1).replace("D", "E"))
    missing = sorted(set(patterns) - set(header))
    if missing:
        raise ValueError(f"{dat_path}: header fields not found: {missing}")
    header["z_exact"] = 1.0 / header["a_expn"] - 1.0
    return header


def read_mtot(gravity: str, imodel: int, ibox: int, z_label: float):
    """Mtot array [Msun/h] for one realisation/snapshot + provenance.

    Prefers the ``halo.hdf5`` mirror when halocat has one (fast HDF5
    read); otherwise parses only the mass column of the source ``.DAT``.
    The header metadata always comes from the source ``.DAT``.
    """
    import h5py
    from halocat import config as C

    snapnum = C.snapnum_for_redshift(z_label, imodel)
    dat_path = C.get_catalogue_path(gravity, imodel, ibox, snapnum)
    header = parse_catalogue_header(dat_path)

    mirror = os.path.join(C.get_output_dir(gravity, z_label, imodel, ibox),
                          "halo.hdf5")
    if os.path.isfile(mirror):
        with h5py.File(mirror, "r") as f:
            mass = f[C.MASS_COLUMN][...]
        source = {"path": mirror, "kind": "halo.hdf5 mirror"}
    else:
        col = C.CATALOGUE_COLUMNS.index(C.MASS_COLUMN)
        mass = np.loadtxt(dat_path, skiprows=C.CATALOGUE_HEADER_LINES,
                          usecols=col, dtype=np.float64)
        source = {"path": dat_path, "kind": "CatshortV.DAT mass column"}
    source["dat_path"] = dat_path
    source["snapnum"] = int(snapnum)
    return np.asarray(mass, dtype=np.float64), header, source


def fine_histogram(mass: np.ndarray) -> dict:
    """Spec-§2 fine histogram of one catalogue's positive masses."""
    mass = np.asarray(mass, dtype=np.float64)
    positive = mass[mass > 0.0]
    log10m = np.log10(positive)
    edges = fine_edges()
    counts, _ = np.histogram(log10m, bins=edges)
    return {
        "counts": counts.astype(np.int64),
        "n_total": int(mass.size),
        "n_nonpositive": int(mass.size - positive.size),
        "n_underflow": int(np.count_nonzero(log10m < edges[0])),
        "n_overflow": int(np.count_nonzero(log10m >= edges[-1])),
        "max_log10M": float(log10m.max()) if log10m.size else np.nan,
    }


def measure_one(gravity: str, imodel: int, ibox: int,
                z_label: float) -> dict:
    """Measure one (gravity, node, realisation, snapshot)."""
    mass, header, source = read_mtot(gravity, imodel, ibox, z_label)
    result = fine_histogram(mass)
    result.update(header)
    result["z_label"] = float(z_label)
    result["snapnum"] = source["snapnum"]
    result["source_path"] = source["path"]
    result["source_kind"] = source["kind"]
    result["source_bytes"] = int(os.path.getsize(source["path"]))
    return result


# --- per-(gravity, node, ibox) measurement file ---------------------------

def measurement_path(root: str, gravity: str, imodel: int,
                     ibox: int) -> str:
    label = sigma_label(gravity, imodel)
    return os.path.join(root, "measurements", gravity,
                        f"{label}_b{ibox:03d}.h5")


def write_measurement(path: str, gravity: str, imodel: int, ibox: int,
                      per_z: list[dict]) -> None:
    import h5py

    from haloemu import __version__ as haloemu_version

    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with h5py.File(tmp, "w") as f:
        f["fine_edges_log10M"] = fine_edges()
        f.attrs.update({
            "gravity": gravity, "imodel": int(imodel), "ibox": int(ibox),
            "node_label": sigma_label(gravity, imodel),
            "fine_dlog10M": FINE_DLOG10M,
            "spec_version": SPEC_VERSION,
            "haloemu_version": haloemu_version,
            "subhalo_status": "DistinctSub == 0 throughout the delivered "
                              "catalogues (distinct haloes only)",
            "mass_definition": "BDM spherical-overdensity virial (Mtot); "
                               "per-snapshot Delta_vir in each z group",
        })
        for rec in per_z:
            grp = f.create_group(f"z{rec['z_label']:.2f}")
            grp["counts"] = rec["counts"]
            for key in ("z_label", "snapnum", "a_expn", "z_exact",
                        "omega_m_header", "h_header", "m_p",
                        "delta_vir_mean", "n_total", "n_nonpositive",
                        "n_underflow", "n_overflow", "max_log10M",
                        "source_path", "source_kind", "source_bytes"):
                grp.attrs[key] = rec[key]
    os.replace(tmp, path)


def read_measurement(path: str) -> dict:
    import h5py

    out: dict = {"per_z": {}}
    with h5py.File(path, "r") as f:
        out["fine_edges_log10M"] = f["fine_edges_log10M"][...]
        out["attrs"] = dict(f.attrs)
        for name in f:
            if name.startswith("z"):
                grp = f[name]
                rec = dict(grp.attrs)
                rec["counts"] = grp["counts"][...]
                out["per_z"][float(rec["z_label"])] = rec
    return out


# --- rebinning ------------------------------------------------------------

def rebin_counts(fine_counts: np.ndarray,
                 dlog10m: float = ANALYSIS_DLOG10M):
    """Fine → analysis bins (edges aligned; zeros kept)."""
    fine_counts = np.asarray(fine_counts)
    factor = int(round(dlog10m / FINE_DLOG10M))
    if not np.isclose(factor * FINE_DLOG10M, dlog10m):
        raise ValueError("analysis bin width must be a multiple of the "
                         f"fine width {FINE_DLOG10M}")
    if fine_counts.shape[-1] % factor:
        raise ValueError("fine grid does not divide into analysis bins")
    shape = fine_counts.shape[:-1] + (fine_counts.shape[-1] // factor,
                                      factor)
    coarse = fine_counts.reshape(shape).sum(axis=-1)
    edges = fine_edges()[::factor]
    return edges, coarse


# --- σ / ν attachment and the bin-integral f(σ) estimator -----------------

class SigmaTable:
    """Cached accessor over one Prompt-1 σ table (one node)."""

    def __init__(self, label: str, root: str):
        self.label = label
        path = os.path.join(root, "sigma", f"{label}.h5")
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"sigma table for {label!r} not built: {path}")
        data = read_sigma_table(path)
        self.path = path
        self.log10m = data["log10M"]
        self.omega_m = float(data["attrs"]["omega_m"])
        self.rho_m = float(data["attrs"]["rho_m"])
        self.box_size = float(data["attrs"]["box_size"])
        self.volume = self.box_size**3
        self._sigma = {
            "ensemble": data["sigma_ensemble_discrete"],
            "realised": data["sigma_realised"],
        }
        self._dln = {
            "ensemble": data["dlnsigma_dlnM_ensemble_discrete"],
            "realised": data["dlnsigma_dlnM_realised"],
        }
        self._iboxes = {int(b): i
                        for i, b in enumerate(data["realised_iboxes"])}
        self._growth = dict(zip(np.round(data["growth/z_label"], 2),
                                data["growth/D_exact"]))
        self._z_exact = dict(zip(np.round(data["growth/z_label"], 2),
                                 data["growth/z_exact"]))

    def growth(self, z_label: float) -> float:
        key = round(float(z_label), 2)
        if key not in self._growth:
            raise KeyError(f"{self.label}: no growth entry for z_label "
                           f"{z_label} (have {sorted(self._growth)})")
        return float(self._growth[key])

    def z_exact(self, z_label: float) -> float:
        return float(self._z_exact[round(float(z_label), 2)])

    def _column(self, table: dict, variant: str, ibox):
        if variant == "ensemble":
            return table["ensemble"]
        if variant == "realised":
            if ibox is None:
                raise ValueError("realised variant needs an ibox")
            return table["realised"][self._iboxes[int(ibox)]]
        if variant == "realised_mean":
            # box-averaged realised column; the bin-weight integral is
            # linear in |dlnsigma/dlnM| (one sign), so pooling counts
            # against realised_mean weights equals summing per-box weights
            return table["realised"].mean(axis=0)
        raise ValueError(f"unknown sigma variant {variant!r}")

    def sigma0(self, log10m, variant: str = "ensemble", ibox=None):
        """σ(M, z=0) interpolated (linearly in ln σ vs log10M)."""
        col = self._column(self._sigma, variant, ibox)
        return np.exp(np.interp(np.asarray(log10m, dtype=np.float64),
                                self.log10m, np.log(col)))

    def dln_sigma_dlnm(self, log10m, variant: str = "ensemble", ibox=None):
        """dlnσ/dlnM (z-independent: D cancels in the log-derivative)."""
        col = self._column(self._dln, variant, ibox)
        return np.interp(np.asarray(log10m, dtype=np.float64),
                         self.log10m, col)

    def nu(self, log10m, z_label: float, variant: str = "ensemble",
           ibox=None):
        """ν = δ_c / [σ(M, 0) D(z_exact)] (spec §1; ν_GR always)."""
        return DELTA_C / (self.sigma0(log10m, variant, ibox)
                          * self.growth(z_label))

    def bin_weights(self, edges_log10m, variant: str = "ensemble",
                    ibox=None) -> np.ndarray:
        """W_i = V ∫_bin (ρ̄_m/M) |dlnσ/dlnM| dlnM on the fine σ grid.

        The exact bin integral of the f(σ)→counts map, so that
        f̂_i = N_i / W_i is the bin-averaged multiplicity — never a
        bin-centre evaluation (spec §3 pitfall).
        """
        edges = np.asarray(edges_log10m, dtype=np.float64)
        if edges.ndim != 1 or edges.size < 2:
            raise ValueError("need at least two bin edges")
        step = self.log10m[1] - self.log10m[0]
        idx = np.round((edges - self.log10m[0]) / step)
        if not np.allclose(self.log10m[0] + idx * step, edges,
                           atol=1e-9):
            raise ValueError("analysis edges must lie on the sigma-table "
                             "grid (0.01-dex multiples of its origin)")
        dln = np.abs(self.dln_sigma_dlnm(self.log10m, variant, ibox))
        integrand = (self.rho_m / 10.0**self.log10m) * dln * np.log(10.0)
        weights = np.empty(edges.size - 1)
        for i in range(edges.size - 1):
            lo, hi = int(idx[i]), int(idx[i + 1])
            weights[i] = np.trapezoid(integrand[lo:hi + 1],
                                      self.log10m[lo:hi + 1])
        return self.volume * weights


def f_sigma_estimate(counts, edges_log10m, table: SigmaTable,
                     z_label: float, variant: str = "ensemble",
                     ibox=None) -> dict:
    """Bin-averaged f̂(σ) per analysis bin, with Poisson errors.

    ``counts`` may be (nbin,) for one realisation or (B, nbin) — summed
    over the leading axis with the weights scaled by B (equal volumes).
    """
    counts = np.asarray(counts)
    n_real = 1 if counts.ndim == 1 else counts.shape[0]
    pooled = counts if counts.ndim == 1 else counts.sum(axis=0)
    weights = table.bin_weights(edges_log10m, variant, ibox) * n_real
    f_hat = pooled / weights
    centres = 0.5 * (np.asarray(edges_log10m)[:-1]
                     + np.asarray(edges_log10m)[1:])
    return {
        "f": f_hat,
        "f_err": np.sqrt(pooled) / weights,
        "counts": pooled,
        "weights": weights,
        "nu_centre": table.nu(centres, z_label, variant, ibox),
        "nu_edges": table.nu(np.asarray(edges_log10m), z_label, variant,
                             ibox),
        "log10m_centre": centres,
        "variant": variant, "z_label": float(z_label),
    }


# --- paired fR/GR count ratio (spec §4 error model) -----------------------

def paired_count_ratio(counts_fr: np.ndarray,
                       counts_gr: np.ndarray) -> dict:
    """R = ΣN_fR/ΣN_GR per bin with jackknife + Poisson-floor errors.

    Jackknife is over the paired realisations (same seeds ⇒ sample
    variance cancels). The floor uses the unmatched-halo proxy
    √|ΣN_fR − ΣN_GR| / ΣN_GR — a lower bound on the Poisson noise of
    the haloes that differ between the twins (spec §4; without a
    halo-by-halo match the exact unmatched count is unavailable, and a
    5-box jackknife is never trusted below this floor).
    """
    counts_fr = np.asarray(counts_fr, dtype=np.float64)
    counts_gr = np.asarray(counts_gr, dtype=np.float64)
    if counts_fr.shape != counts_gr.shape or counts_fr.ndim != 2:
        raise ValueError("expect matching (B, nbin) paired count arrays")
    import warnings

    n_boxes = counts_fr.shape[0]
    tot_fr, tot_gr = counts_fr.sum(axis=0), counts_gr.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"), \
            warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Mean of empty slice",
                                RuntimeWarning)
        ratio = np.where(tot_gr > 0, tot_fr / tot_gr, np.nan)
        loo = np.array([
            np.where(tot_gr - counts_gr[b] > 0,
                     (tot_fr - counts_fr[b]) / (tot_gr - counts_gr[b]),
                     np.nan)
            for b in range(n_boxes)])
        err_jack = np.sqrt((n_boxes - 1) / n_boxes
                           * np.nansum((loo - np.nanmean(loo, axis=0))**2,
                                       axis=0))
        err_floor = np.where(
            tot_gr > 0,
            np.sqrt(np.maximum(np.abs(tot_fr - tot_gr), 1.0)) / tot_gr,
            np.nan)
    floor_used = err_jack < err_floor
    return {"ratio": ratio, "err_jack": err_jack, "err_floor": err_floor,
            "err": np.fmax(err_jack, err_floor),
            "floor_used": floor_used,
            "n_fr": tot_fr, "n_gr": tot_gr, "n_boxes": n_boxes}


# --- resolution cut -------------------------------------------------------

def resolution_mask(edges_log10m, m_p: float,
                    n_min: int = N_MIN_DEFAULT) -> np.ndarray:
    """True for analysis bins whose LOWER edge is ≥ n_min × m_p."""
    lower = np.asarray(edges_log10m, dtype=np.float64)[:-1]
    return 10.0**lower >= float(n_min) * float(m_p)
