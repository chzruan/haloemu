r"""Box-corrected :math:`\sigma(M)` tables for the HMF extrapolation campaign.

Implements spec §1 of ``doc/hmf_extrapolation_spec.md`` (v1):

- ensemble variant: the node's normalised GLAM IC table (``PkTable.dat``
  through :func:`halocat.sigma.normalize_glam_ic_power`; never EH98) summed
  over the box's exact integer k-lattice, with a continuum tail above the
  lattice-sum boundary;
- realised variant: the measured IC power ``PowerDM.log.0000`` per
  realisation (z_init = 100), linearly scaled to z = 0 with the node's
  exact flat-ΛCDM growth factor;
- continuum integrals (uncut, and k_min = 2π/L cut) as diagnostics;
- analytic d ln σ / d ln M through dW/dR (never finite differences).

Units follow the suite: k in h/Mpc, P in (Mpc/h)^3, R in Mpc/h, M in
Msun/h. ln M is canonical in code; log10 M appears in grids/files only.

All heavy inputs are read through halocat (read-only). Nothing here
imports jax or halocat at module scope, per the package convention.
"""

from __future__ import annotations

import os
import re

import numpy as np

# --- campaign constants (spec §1/§2; changes require a spec edit) ---------
SPEC_VERSION = "doc/hmf_extrapolation_spec.md v1 (2026-09-02)"
DELTA_C = 1.686                      # constant-δc convention (spec §1)
LOG10M_MIN, LOG10M_MAX, DLOG10M = 9.0, 17.0, 0.01
LATTICE_N_MAX = 128                  # exact lattice sum for |n| <= this
CONTINUUM_N_GRID = 6000              # log-k trapezoid resolution
#: continuum integrals always reach at least this k, using GLAM's P∝k⁻³
#: continuation where the table ends earlier (the fiducial tables stop at
#: k = 5.2 — below the particle Nyquist — while design tables reach 1719)
K_CONTINUUM_HI_MIN = 1000.0
GLAM_PK_TUNE_POWER = 1.005 ** 2      # IC amplitude fudge, in power
FIDUCIAL_ROOTS = {
    "fid_gr": "<data>/DESI_MGx100/data/GR",
    "fid_f5n1": "<data>/mg_glam/F5n1_L1024Np2048Ng4096",
    "fid_f6n1": "<data>/mg_glam/F6n1_L1024Np2048Ng4096",
}
#: fid_gr has no IC files on disk (runs transferred without them); its
#: ensemble spectrum is borrowed from the same-cosmology F5n1 tree and the
#: CAMB fallback is validated against that table (plan §5 gap 4).
FIDUCIAL_PK_SOURCE = {
    "fid_gr": "fid_f5n1", "fid_f5n1": "fid_f5n1", "fid_f6n1": "fid_f6n1",
}
FIDUCIAL_SENTINELS = {"fid_gr": ("LCDM", 0), "fid_f5n1": ("fRn1", 0),
                      "fid_f6n1": ("fRn1", -1)}

_FLOAT = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?"


def sigma_backend():
    """halocat's IC-power feature when present, vendored port otherwise.

    The feature lives in halocat's stash since the 2026-09-03 worktree
    cleanup; restoring it upstream makes this return halocat again
    (see ``_glam_power`` and doc/halocat_requests.md item 1).
    """
    try:
        from halocat import sigma as backend
        return backend
    except ImportError:
        from . import _glam_power as backend
        return backend


def ic_run_dir(gravity: str, imodel: int) -> str:
    """The GLAM model directory holding PkTable.dat/Init.dat.

    Uses halocat's IC dispatcher when available; otherwise derives it
    from the committed catalogue-path dispatcher (model dir = three
    levels above CatshortV: <model>/Run1/CATALOGS/CatshortV...).
    """
    from halocat import config as C

    if hasattr(C, "get_ic_run_dir"):
        return C.get_ic_run_dir(gravity, imodel)
    cat = C.get_catalogue_path(gravity, imodel, 1, 137)
    return os.path.dirname(os.path.dirname(os.path.dirname(cat)))


def log10m_grid() -> np.ndarray:
    """The canonical campaign mass grid (spec §6 sigma-table grid)."""
    n = int(round((LOG10M_MAX - LOG10M_MIN) / DLOG10M))
    return LOG10M_MIN + DLOG10M * np.arange(n + 1)


def node_labels() -> list[str]:
    """All σ-table node labels: design m1..m72 + the three fiducials."""
    return [f"design_m{i:02d}" for i in range(1, 73)] + list(FIDUCIAL_ROOTS)


# --- top-hat window and its analytic derivative ---------------------------

def top_hat_window(x):
    """W(x) = 3(sin x − x cos x)/x³, series-stabilised at small x."""
    values = np.asarray(x, dtype=np.float64)
    out = np.empty_like(values)
    small = np.abs(values) < 0.35
    xs = values[small]
    out[small] = (1.0 - xs**2 / 10.0 + xs**4 / 280.0 - xs**6 / 15120.0
                  + xs**8 / 1330560.0)
    xl = values[~small]
    out[~small] = 3.0 * (np.sin(xl) - xl * np.cos(xl)) / xl**3
    return out


def top_hat_window_derivative(x):
    """dW/dx = −3 j₂(x)/x = 3(x² sin x − 3 sin x + 3x cos x)/x⁴.

    The closed form loses all precision below x ~ 0.1 (the O(x) terms
    cancel to O(x⁵)), so a series is used for small arguments.
    """
    values = np.asarray(x, dtype=np.float64)
    out = np.empty_like(values)
    small = np.abs(values) < 0.35
    xs = values[small]
    out[small] = (-xs / 5.0 + xs**3 / 70.0 - xs**5 / 2520.0
                  + xs**7 / 166320.0)
    xl = values[~small]
    out[~small] = 3.0 * (xl**2 * np.sin(xl) - 3.0 * np.sin(xl)
                         + 3.0 * xl * np.cos(xl)) / xl**4
    return out


# --- exact ΛCDM growth (spec §1: same D for f(R) nodes; ν is ν_GR) --------

def growth_factor(z, omega_m: float, *, normalized: bool = True):
    """Linear growth D(z) for flat matter+Λ, by the exact integral.

    D(a) ∝ E(a) ∫₀ᵃ da' / [a' E(a')]³ with E² = Ωm a⁻³ + (1 − Ωm);
    no Carroll fit (spec §1). ``normalized`` divides by D(z=0).
    Radiation is deliberately omitted — the GLAM runs evolve matter+Λ
    only, and the realised variant must use the code's own dynamics.
    """
    from scipy.integrate import quad

    omega_m = float(omega_m)
    if not (0.0 < omega_m <= 1.0):
        raise ValueError("omega_m must lie in (0, 1]")
    z_arr = np.atleast_1d(np.asarray(z, dtype=np.float64))
    if np.any(~np.isfinite(z_arr)) or np.any(z_arr <= -1.0):
        raise ValueError("z must be finite and > -1")
    lam = 1.0 - omega_m

    def integrand(ap):
        return ap**1.5 / (omega_m + lam * ap**3) ** 1.5

    def unnorm(a):
        e_of_a = np.sqrt(omega_m / a**3 + lam)
        val, _ = quad(integrand, 0.0, a, epsabs=1e-12, epsrel=1e-11)
        return e_of_a * val

    d = np.array([unnorm(1.0 / (1.0 + zz)) for zz in z_arr])
    if normalized:
        d = d / unnorm(1.0)
    return d[0] if np.isscalar(z) or np.ndim(z) == 0 else d


# --- integer k-lattice shell multiplicities -------------------------------

def lattice_multiplicities(n_max: int = LATTICE_N_MAX,
                           cache_dir: str | None = None):
    """r₃(m) = # of integer (i,j,k) with i²+j²+k² = m, for 1 ≤ m ≤ n_max².

    Returned as ``(m_values, counts)`` restricted to the sphere |n| ≤ n_max
    and to represented shells (r₃ > 0). Cached as npz when ``cache_dir``
    is given (the count is L-independent; L only maps m → k).
    """
    n_max = int(n_max)
    if n_max < 1:
        raise ValueError("n_max must be a positive integer")
    if cache_dir is not None:
        cache = os.path.join(cache_dir, f"lattice_r3_nmax{n_max}.npz")
        if os.path.isfile(cache):
            data = np.load(cache)
            return data["m_values"], data["counts"]

    axis = np.arange(-n_max, n_max + 1, dtype=np.int64)
    sq = axis**2
    plane = (sq[:, None] + sq[None, :]).ravel()
    m_cap = n_max * n_max
    counts = np.zeros(m_cap + 1, dtype=np.int64)
    for s in sq[: n_max + 1]:            # i and −i contribute identically
        weight = 1 if s == 0 else 2
        m3 = plane + s
        keep = m3 <= m_cap
        counts += weight * np.bincount(m3[keep], minlength=m_cap + 1)
    counts[0] -= 1                       # drop the k = 0 mode
    m_values = np.nonzero(counts)[0]
    m_values = m_values[m_values >= 1]
    result = (m_values.astype(np.int64), counts[m_values])

    if cache_dir is not None:
        os.makedirs(cache_dir, exist_ok=True)
        tmp = cache + f".{os.getpid()}.tmp.npz"   # savez appends .npz itself
        np.savez(tmp[:-4], m_values=result[0], counts=result[1])
        os.replace(tmp, cache)
    return result


def lattice_continuum_boundary(n_max: int, m_values, counts,
                               box_size: float) -> float:
    """Mode-count-conserving continuum start k after the exact lattice sum.

    The continuum tail begins at the radius whose sphere holds exactly the
    number of modes the lattice sum consumed: (4π/3) n_c³ = Σ r₃.
    """
    total = float(np.sum(counts))
    n_c = (3.0 * total / (4.0 * np.pi)) ** (1.0 / 3.0)
    return 2.0 * np.pi * n_c / float(box_size)


# --- power interpolation with the GLAM table-edge branches ----------------

def _interp_power_glam(k_query, k_table, p_table):
    """log-log interpolation with GLAM's P∝k / P∝k⁻³ edge continuations."""
    kq = np.asarray(k_query, dtype=np.float64)
    out = np.exp(np.interp(np.log(kq), np.log(k_table), np.log(p_table)))
    below = kq < k_table[0]
    above = kq > k_table[-1]
    out[below] = p_table[0] * kq[below] / k_table[0]
    out[above] = p_table[-1] * (k_table[-1] / kq[above]) ** 3
    return out


# --- σ² building blocks ---------------------------------------------------

_R_CHUNK = 64


def _sigma2_sum(radii, k_modes, weights, power, box_size):
    """Discrete-sum σ² and dσ²/dlnR: (1/L³) Σ w P W², (2/L³) Σ w P W (xW')."""
    radii = np.asarray(radii, dtype=np.float64)
    sigma2 = np.empty_like(radii)
    ds2_dlnr = np.empty_like(radii)
    wp = weights * power
    inv_v = 1.0 / float(box_size) ** 3
    for lo in range(0, radii.size, _R_CHUNK):
        rr = radii[lo:lo + _R_CHUNK, None]
        x = rr * k_modes[None, :]
        w = top_hat_window(x)
        xwp = x * top_hat_window_derivative(x)
        sigma2[lo:lo + _R_CHUNK] = inv_v * np.sum(wp[None, :] * w**2, axis=1)
        ds2_dlnr[lo:lo + _R_CHUNK] = inv_v * 2.0 * np.sum(
            wp[None, :] * w * xwp, axis=1)
    return sigma2, ds2_dlnr


def sigma2_continuum(radii, k_table, p_table, *, k_lo, k_hi,
                     n_grid: int = CONTINUUM_N_GRID):
    """Continuum σ²(R) and dσ²/dlnR: (2π²)⁻¹ ∫ k³ P W² dln k on [k_lo, k_hi]."""
    if not (0.0 < k_lo < k_hi):
        raise ValueError("require 0 < k_lo < k_hi")
    kk = np.exp(np.linspace(np.log(k_lo), np.log(k_hi), int(n_grid)))
    pp = _interp_power_glam(kk, k_table, p_table)
    radii = np.asarray(radii, dtype=np.float64)
    sigma2 = np.empty_like(radii)
    ds2_dlnr = np.empty_like(radii)
    lnk = np.log(kk)
    base = kk**3 * pp / (2.0 * np.pi**2)
    for lo in range(0, radii.size, _R_CHUNK):
        rr = radii[lo:lo + _R_CHUNK, None]
        x = rr * kk[None, :]
        w = top_hat_window(x)
        xwp = x * top_hat_window_derivative(x)
        sigma2[lo:lo + _R_CHUNK] = np.trapezoid(base[None, :] * w**2, lnk,
                                                axis=1)
        ds2_dlnr[lo:lo + _R_CHUNK] = np.trapezoid(
            base[None, :] * 2.0 * w * xwp, lnk, axis=1)
    return sigma2, ds2_dlnr


def sigma2_lattice_plus_tail(radii, k_table, p_table, *, box_size,
                             n_max: int = LATTICE_N_MAX,
                             cache_dir: str | None = None):
    """Box-corrected ensemble σ²: exact lattice shells + continuum tail."""
    m_values, counts = lattice_multiplicities(n_max, cache_dir=cache_dir)
    k_modes = 2.0 * np.pi * np.sqrt(m_values.astype(np.float64)) / box_size
    p_modes = _interp_power_glam(k_modes, k_table, p_table)
    s2_lat, ds2_lat = _sigma2_sum(radii, k_modes,
                                  counts.astype(np.float64), p_modes,
                                  box_size)
    k_c = lattice_continuum_boundary(n_max, m_values, counts, box_size)
    k_hi = max(float(k_table[-1]), K_CONTINUUM_HI_MIN)
    s2_tail, ds2_tail = sigma2_continuum(radii, k_table, p_table,
                                         k_lo=k_c, k_hi=k_hi)
    return s2_lat + s2_tail, ds2_lat + ds2_tail, k_c


# --- realised variant -----------------------------------------------------

def parse_powerdm_ic(path: str) -> dict:
    """Parse one GLAM ``PowerDM.log.0000`` file (measured IC power).

    Returns k [h/Mpc], n_modes, power [(Mpc/h)³] and the snapshot's
    expansion state from the second header line.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    with open(path, encoding="utf-8", errors="replace") as stream:
        stream.readline()
        header = stream.readline()
    m_a = re.search(rf"Aexpn\s*=\s*({_FLOAT})", header)
    m_z = re.search(rf"Redshift\s*=\s*({_FLOAT})", header)
    if not (m_a and m_z):
        raise ValueError(f"{path}: cannot parse Aexpn/Redshift header")
    arr = np.loadtxt(path, skiprows=3, usecols=(1, 2, 3), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] < 10:
        raise ValueError(f"{path}: unexpected PowerDM layout {arr.shape}")
    k, n_modes, power = arr[:, 0], arr[:, 1], arr[:, 2]
    if np.any(k <= 0) or np.any(n_modes < 0) or np.any(power < 0):
        raise ValueError(f"{path}: non-physical PowerDM values")
    return {"k": k, "n_modes": n_modes, "power": power,
            "a_expn": float(m_a.group(1)), "redshift": float(m_z.group(1)),
            "path": os.path.abspath(path)}


def sigma2_realised(radii, ic_power: dict, k_table, p_table, *,
                    box_size: float, omega_m: float, k_max: float):
    """Realised σ²(R, z=0): D-scaled binned IC-mode sum + ensemble tail.

    The binned measured spectrum stands in for per-mode |δ_k|² (the IC
    particle data were deleted; spec §1 records the approximation). Bins
    up to ``k_max`` (the particle Nyquist = active IC modes) enter the
    sum; above it the tune-free ensemble continuum closes the integral.
    Returns (σ², dσ²/dlnR, tail_fraction).
    """
    keep = ic_power["k"] <= float(k_max)
    if not np.any(keep):
        raise ValueError("no IC power bins below k_max")
    scale = (1.0 / growth_factor(ic_power["redshift"], omega_m,
                                 normalized=False)
             * growth_factor(0.0, omega_m, normalized=False)) ** 2
    # growth_factor(0, normalized=False)/growth_factor(z_ic, ...) = D0/Dic
    s2_ic, ds2_ic = _sigma2_sum(
        radii, ic_power["k"][keep], ic_power["n_modes"][keep],
        ic_power["power"][keep] * scale, box_size)
    s2_tail, ds2_tail = sigma2_continuum(
        radii, k_table, p_table, k_lo=float(k_max),
        k_hi=max(float(k_table[-1]), K_CONTINUUM_HI_MIN))
    s2 = s2_ic + s2_tail
    return s2, ds2_ic + ds2_tail, s2_tail / s2


def ic_amplitude_ratio(ic_powers, pred_untuned, *, k_max: float,
                       tune_power: float = GLAM_PK_TUNE_POWER) -> dict:
    """Measured-IC / ensemble amplitude ratio, in BOTH tune conventions.

    ``ic_powers`` are :func:`parse_powerdm_ic` records sharing one k grid;
    ``pred_untuned`` is the tune-free ensemble spectrum scaled to the IC
    redshift on that grid. Each realisation gets its own mode-weighted
    mean ratio over ``k < k_max``; the across-box scatter gives a standard
    error, so the check can *measure* which amplitude the IC generator
    delivered instead of assuming it. R1 review (2026-09-03): GLAM's
    ``PMP2start`` rescales every realisation to the ``Setup.dat`` target
    rms, and the 100-box fiducials give 0.9997 +- 0.0004 against the
    UNTUNED prediction at k = 0.1-0.2 -- the 1.005 tune is not in the
    boxes. ``closer_to`` names the convention the data favour.
    """
    if not ic_powers:
        raise ValueError("need at least one IC power record")
    k = np.asarray(ic_powers[0]["k"], dtype=np.float64)
    pred = np.asarray(pred_untuned, dtype=np.float64)
    if pred.shape != k.shape:
        raise ValueError("pred_untuned must be tabulated on the IC k grid")
    window = k < float(k_max)
    if not np.any(window):
        raise ValueError("no IC bins below k_max")
    weights = np.asarray(ic_powers[0]["n_modes"], dtype=np.float64)[window]
    per_box = []
    ratios = []
    for rec in ic_powers:
        if np.asarray(rec["k"]).shape != k.shape \
                or not np.allclose(rec["k"], k):
            raise ValueError("IC power records must share one k grid")
        r = np.asarray(rec["power"], dtype=np.float64)[window] / pred[window]
        ratios.append(r)
        per_box.append(float(np.sum(weights * r) / np.sum(weights)))
    per_box = np.asarray(per_box)
    pooled = np.mean(ratios, axis=0)
    mean_ratio = float(per_box.mean())
    sem = (float(per_box.std(ddof=1) / np.sqrt(per_box.size))
           if per_box.size > 1 else float("nan"))
    pooled_mean = float(np.sum(weights * pooled) / np.sum(weights))
    rms = float(np.sqrt(np.sum(weights * (pooled - pooled_mean) ** 2)
                        / np.sum(weights)))
    tuned = mean_ratio / float(tune_power)
    return {
        "mean_ratio_vs_untuned": mean_ratio,
        "mean_ratio_vs_tuned": tuned,
        "sem": sem, "rms": rms, "n_boxes": int(per_box.size),
        "tune_power": float(tune_power),
        "closer_to": ("untuned" if abs(mean_ratio - 1.0)
                      <= abs(tuned - 1.0) else "tuned"),
    }


# --- node resolution ------------------------------------------------------

def resolve_node(label: str) -> dict:
    """Map a node label to θ, spectrum paths and realised-power sources.

    Design labels ``design_m{01..72}`` use the LCDM run tree (the fRn1
    twin shares PkTable, Init and seeds byte-for-byte); fiducial labels
    are listed in :data:`FIDUCIAL_ROOTS`. σ tables are gravity-agnostic
    by construction (spec §1: ν is always ν_GR).
    """
    from halocat import config as C
    from halocat.cosmology import get_cosmology

    if label.startswith("design_m"):
        imodel = int(label[len("design_m"):])
        if not 1 <= imodel <= 72:
            raise ValueError(f"design imodel out of range in {label!r}")
        run_dir = ic_run_dir("LCDM", imodel)
        cosmo = get_cosmology("LCDM", imodel)
        boxes = list(C.IBOXES)
        power_path = os.path.join(run_dir, "PkTable.dat")
        config_path = os.path.join(run_dir, "Init.dat")
        twin_dir = ic_run_dir("fRn1", imodel)
    elif label in FIDUCIAL_ROOTS:
        run_dir = FIDUCIAL_ROOTS[label]
        gravity, imodel = FIDUCIAL_SENTINELS[label]
        cosmo = {k: v for k, v in get_cosmology(gravity, imodel).items()
                 if k != "logf_R0"}
        boxes = list(C.IBOXES_FIDUCIAL)
        source_root = FIDUCIAL_ROOTS[FIDUCIAL_PK_SOURCE[label]]
        power_path = os.path.join(source_root, "PkTable.dat")
        config_path = os.path.join(source_root, "Init.dat")
        twin_dir = None
    else:
        raise ValueError(
            f"unknown node label {label!r}; expected design_mNN or one of "
            f"{sorted(FIDUCIAL_ROOTS)}")

    theta = [cosmo["Omega_m"], cosmo["h"], cosmo["n_s"], cosmo["S_8"]]
    sigma8 = cosmo["S_8"] * np.sqrt(0.3 / cosmo["Omega_m"])
    return {
        "label": label,
        "theta": np.asarray(theta, dtype=np.float64),
        "theta_keys": ("Omega_m", "h", "n_s", "S_8"),
        "omega_m": float(cosmo["Omega_m"]),
        "sigma8_theta": float(sigma8),
        "power_path": power_path,
        "config_path": config_path,
        "run_dir": run_dir,
        "twin_run_dir": twin_dir,
        "iboxes": boxes,
        "ic_power_paths": {
            b: os.path.join(run_dir, f"Run{b}",
                            f"PowerDM.log.0000.{b:04d}.dat")
            for b in boxes},
    }


def load_node_power(node: dict):
    """The node's normalised ensemble spectrum (GLAM Sn rule; never EH98)."""
    backend = sigma_backend()

    spectrum = backend.read_linear_power_spectrum(
        node["power_path"], config_path=node["config_path"])
    if spectrum.sigma8_config is None:
        raise ValueError(f"{node['config_path']}: no sig8 in Init.dat")
    rel = abs(spectrum.sigma8_config - node["sigma8_theta"]) \
        / node["sigma8_theta"]
    if rel > 5e-4:
        raise ValueError(
            f"{node['label']}: θ-derived σ8 {node['sigma8_theta']:.6f} vs "
            f"Init.dat {spectrum.sigma8_config:.6f} (rel {rel:.2e}) — "
            "design-table/IC mismatch; refusing to normalise")
    return backend.normalize_glam_ic_power(spectrum)


def camb_linear_power(omega_m: float, h: float, n_s: float,
                      sigma8_target: float, *, omega_b_h2: float = 0.0224,
                      omega_nu_h2: float = 0.00064):
    """CAMB fallback spectrum, normalised exactly like a GLAM table.

    Replicates the IC generation recipe (plan §4.2): fixed ombh2/omnuh2,
    one massive neutrino, CAMB run at h_camb = √(h² + ωown_ν/Ωm) so that
    Ωm h² = ωb + ωc (the N-body convention), amplitude then imposed via
    the same Sn = σ8²/I8 rule as every PkTable. Used only where no table
    exists (spec §1); validated against on-disk tables by the campaign.
    """
    import camb
    backend = sigma_backend()

    h_camb = float(np.sqrt(h**2 + omega_nu_h2 / omega_m))
    omch2 = omega_m * h**2 - omega_b_h2
    if omch2 <= 0:
        raise ValueError("derived omch2 must be positive")
    pars = camb.set_params(
        H0=100.0 * h_camb, ombh2=omega_b_h2, omch2=omch2,
        omnuh2=omega_nu_h2, num_massive_neutrinos=1, nnu=3.046, omk=0.0,
        TCMB=2.7255, YHe=0.2453, As=2.142e-9, ns=n_s, pivot_scalar=0.05,
        WantTransfer=True, kmax=120.0, redshifts=[0.0])
    pars.NonLinear = camb.model.NonLinear_none
    results = camb.get_results(pars)
    k, _, pk = results.get_matter_power_spectrum(minkh=1e-4, maxkh=100.0,
                                                 npoints=900)
    spectrum = backend.LinearPowerSpectrum(
        k=np.asarray(k, dtype=np.float64),
        power=np.asarray(pk[0], dtype=np.float64),
        source_path=f"camb:{camb.__version__}",
        redshift=0.0, omega_m=float(omega_m),
        sigma8_config=float(sigma8_target), box_size=1024.0,
        n_particles_1d=2048, n_grid_1d=4096)
    return backend.normalize_glam_ic_power(spectrum)


# --- catalogue-header expansion factors -----------------------------------

def parse_catalogue_scale_factor(dat_path: str) -> float:
    """Exact expansion factor A from a CatshortV header (spec: exact z)."""
    with open(dat_path, encoding="utf-8", errors="replace") as stream:
        stream.readline()
        line = stream.readline()
    match = re.search(rf"A\s*=\s*({_FLOAT})", line)
    if not match:
        raise ValueError(f"{dat_path}: no expansion factor in header")
    a = float(match.group(1))
    if not (0.0 < a < 1.2):
        raise ValueError(f"{dat_path}: implausible A = {a}")
    return a


# --- table assembly and I/O -----------------------------------------------

def build_sigma_tables(label: str, *, n_max: int = LATTICE_N_MAX,
                       cache_dir: str | None = None,
                       skip_missing_realised: bool = True) -> dict:
    """Compute every spec-§1 σ variant for one node. Pure computation."""
    from halocat import config as C
    backend = sigma_backend()
    radius_from_mass, sigma_r = (backend.radius_from_mass,
                                 backend.sigma_r)

    node = resolve_node(label)
    spectrum = load_node_power(node)
    k_tab, p_tab = spectrum.k, spectrum.power
    box_size = float(spectrum.box_size or C.BOX_SIZE)
    n_row = int(spectrum.n_particles_1d or 2048)
    k_particle_nyq = np.pi * n_row / box_size
    omega_m = node["omega_m"]

    lg = log10m_grid()
    radii = np.asarray(radius_from_mass(10.0**lg, omega_m))

    s2_box, ds2_box, k_c = sigma2_lattice_plus_tail(
        radii, k_tab, p_tab, box_size=box_size, n_max=n_max,
        cache_dir=cache_dir)
    k_hi = max(float(k_tab[-1]), K_CONTINUUM_HI_MIN)
    s2_unc, ds2_unc = sigma2_continuum(radii, k_tab, p_tab, k_lo=1e-5,
                                       k_hi=k_hi)
    k_f = 2.0 * np.pi / box_size
    s2_cut, ds2_cut = sigma2_continuum(radii, k_tab, p_tab, k_lo=k_f,
                                       k_hi=k_hi)

    realised, real_boxes, real_sources = [], [], []
    for b in node["iboxes"]:
        path = node["ic_power_paths"][b]
        if not os.path.isfile(path):
            if skip_missing_realised:
                continue
            raise FileNotFoundError(path)
        ic = parse_powerdm_ic(path)
        s2_r, ds2_r, tail = sigma2_realised(
            radii, ic, k_tab, p_tab, box_size=box_size, omega_m=omega_m,
            k_max=k_particle_nyq)
        realised.append((s2_r, ds2_r, tail))
        real_boxes.append(b)
        real_sources.append(ic["path"])
    if not realised:
        raise FileNotFoundError(
            f"{label}: no PowerDM.log.0000 files found under "
            f"{node['run_dir']}")

    sig_real = np.array([np.sqrt(s) for s, _, _ in realised])
    dln_real = np.array([d / (6.0 * s) for s, d, _ in realised])
    tail_real = np.array([t for _, _, t in realised])

    # spec-§1 diagnostics: uncut σ8 vs target; box σ(8)/σ8
    sigma8_uncut = float(sigma_r(8.0, k_tab, p_tab))
    s2_box8 = sigma2_lattice_plus_tail(
        np.array([8.0]), k_tab, p_tab, box_size=box_size, n_max=n_max,
        cache_dir=cache_dir)[0][0]

    # growth: dense grid + the node's snapshot set with exact A from headers
    z_dense = np.linspace(0.0, 2.5, 501)
    d_dense = growth_factor(z_dense, omega_m)
    snaps = _snapshot_table(node)
    d_exact = growth_factor(np.array([s["z_exact"] for s in snaps]), omega_m)
    for s, d in zip(snaps, d_exact):
        s["D_exact"] = float(d)

    return {
        "node": node, "spectrum": spectrum, "log10M": lg, "radii": radii,
        "sigma_ensemble_discrete": np.sqrt(s2_box),
        "dlnsigma_dlnM_ensemble_discrete": ds2_box / (6.0 * s2_box),
        "sigma_continuum_uncut": np.sqrt(s2_unc),
        "dlnsigma_dlnM_continuum_uncut": ds2_unc / (6.0 * s2_unc),
        "sigma_continuum_kmin_cut": np.sqrt(s2_cut),
        "dlnsigma_dlnM_continuum_kmin_cut": ds2_cut / (6.0 * s2_cut),
        "sigma_realised": sig_real,
        "dlnsigma_dlnM_realised": dln_real,
        "realised_tail_fraction": tail_real,
        "realised_iboxes": np.asarray(real_boxes, dtype=np.int64),
        "realised_sources": real_sources,
        "k_lattice_continuum_boundary": float(k_c),
        "k_realised_max": float(k_particle_nyq),
        "box_size": box_size,
        "sigma8_target": node["sigma8_theta"],
        "sigma8_continuum_uncut": sigma8_uncut,
        "sigma8_box_ratio": float(np.sqrt(s2_box8) / sigma8_uncut),
        "z_dense": z_dense, "D_dense": d_dense, "snapshots": snaps,
        "n_max": int(n_max),
    }


def _snapshot_table(node: dict) -> list[dict]:
    """Exact per-snapshot expansion factors from this node's Run1 headers."""
    from halocat import config as C

    if node["label"].startswith("design_m"):
        snap_map = dict(C.Z_SNAP_MAP)
        cat_dir = os.path.join(node["run_dir"], "Run1", "CATALOGS")
    else:
        snap_map = dict(C.Z_SNAP_MAP_FIDUCIAL)
        cat_dir = os.path.join(node["run_dir"], "Run1", "CATALOGS")
    rows = []
    for z_label in sorted(snap_map):
        snapnum = snap_map[z_label]
        path = os.path.join(cat_dir, f"CatshortV.{snapnum:04d}.0001.DAT")
        if not os.path.isfile(path):
            continue
        a = parse_catalogue_scale_factor(path)
        rows.append({"z_label": float(z_label), "snapnum": int(snapnum),
                     "a_exact": a, "z_exact": 1.0 / a - 1.0})
    if not rows:
        raise FileNotFoundError(f"no catalogue headers under {cat_dir}")
    return rows


def write_sigma_table(path: str, tables: dict, *, extra_attrs=None) -> None:
    """Write one node's σ tables to HDF5 (spec §6 metadata contract)."""
    import h5py

    from haloemu import __version__ as haloemu_version
    from haloemu.core.util import sha256_file
    RHO_CRIT_0 = sigma_backend().RHO_CRIT_0

    node, spectrum = tables["node"], tables["spectrum"]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with h5py.File(tmp, "w") as f:
        f["log10M"] = tables["log10M"]
        f["R"] = tables["radii"]
        for key in ("sigma_ensemble_discrete", "sigma_continuum_uncut",
                    "sigma_continuum_kmin_cut", "sigma_realised",
                    "dlnsigma_dlnM_ensemble_discrete",
                    "dlnsigma_dlnM_continuum_uncut",
                    "dlnsigma_dlnM_continuum_kmin_cut",
                    "dlnsigma_dlnM_realised", "realised_tail_fraction",
                    "realised_iboxes"):
            f[key] = tables[key]
        f["growth/z_dense"] = tables["z_dense"]
        f["growth/D_dense"] = tables["D_dense"]
        snaps = tables["snapshots"]
        f["growth/z_label"] = np.array([s["z_label"] for s in snaps])
        f["growth/snapnum"] = np.array([s["snapnum"] for s in snaps],
                                       dtype=np.int64)
        f["growth/a_exact"] = np.array([s["a_exact"] for s in snaps])
        f["growth/z_exact"] = np.array([s["z_exact"] for s in snaps])
        f["growth/D_exact"] = np.array([s["D_exact"] for s in snaps])
        f["realised_source_sha256"] = np.array(
            [sha256_file(p) for p in tables["realised_sources"]],
            dtype=h5py.string_dtype())
        f["realised_source_path"] = np.array(tables["realised_sources"],
                                             dtype=h5py.string_dtype())

        attrs = {
            "node_label": node["label"],
            "theta": node["theta"], "theta_keys": list(node["theta_keys"]),
            "omega_m": node["omega_m"],
            "sigma8_target": tables["sigma8_target"],
            "sigma8_continuum_uncut": tables["sigma8_continuum_uncut"],
            "sigma8_box_ratio": tables["sigma8_box_ratio"],
            "box_size": tables["box_size"],
            "rho_crit_0": RHO_CRIT_0,
            "rho_m": RHO_CRIT_0 * node["omega_m"],
            "delta_c": DELTA_C,
            "pk_source_path": spectrum.source_path,
            "pk_source_sha256": sha256_file(spectrum.source_path)
            if os.path.isfile(spectrum.source_path) else "n/a",
            "pk_config_path": spectrum.config_path or "n/a",
            "normalization_method": spectrum.normalization_method or "n/a",
            "pk_tune_power": GLAM_PK_TUNE_POWER,
            "pk_tune_convention": ("ensemble EXCLUDES the IC Pk-tune "
                                   "amplitude; realised carries whatever "
                                   "amplitude the IC generator realised "
                                   "(GLAM renormalises each realisation "
                                   "to its target rms; the R1 review of "
                                   "2026-09-03 measured NO 1.005 tune in "
                                   "the boxes: P_IC/P_ens = 0.9997 +- "
                                   "0.0004 at k = 0.1-0.2 over 100 "
                                   "fiducial boxes)"),
            "realised_source": ("PowerDM.log.0000 (z_init=100) x "
                                "[D(0)/D(z_init)]^2; binned-shell "
                                "approximation; ensemble tail above "
                                "k_realised_max"),
            "k_lattice_continuum_boundary":
                tables["k_lattice_continuum_boundary"],
            "k_realised_max": tables["k_realised_max"],
            "lattice_n_max": tables["n_max"],
            "growth_convention": ("flat matter+Lambda exact integral, "
                                  "D(z=0)=1; nu is nu_GR for all "
                                  "gravities"),
            "mass_convention": "M = (4pi/3) rho_m R^3 (mean-density)",
            "spec_version": SPEC_VERSION,
            "haloemu_version": haloemu_version,
        }
        if extra_attrs:
            attrs.update(extra_attrs)
        for key, value in attrs.items():
            f.attrs[key] = value
    os.replace(tmp, path)


def read_sigma_table(path: str) -> dict:
    """Load one node's σ table back into plain arrays + attrs."""
    import h5py

    out: dict = {}
    with h5py.File(path, "r") as f:
        def visit(name, obj):
            if isinstance(obj, h5py.Dataset):
                values = obj[...]
                if values.dtype.kind == "O":
                    values = np.array([v.decode() if isinstance(v, bytes)
                                       else str(v) for v in values])
                out[name] = values
        f.visititems(visit)
        out["attrs"] = {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                        for k, v in f.attrs.items()}
    return out
