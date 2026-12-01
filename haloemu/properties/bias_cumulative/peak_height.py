"""Peak height ν(M) = δ_c/σ(M, z) per cosmology, from the linear P(k).

Halo bias is approximately a *universal* function of peak height, so feeding the
emulator ν instead of raw mass collapses most of the cosmology dependence into a
known relation. This module computes σ(M) (and hence ν) for the DEGRACE-pilot
cosmologies from the GLAM linear initial-condition spectra ``PkTable.dat``.

σ²(R) = (1/2π²) ∫ P(k) W²(kR) k² dk,  with the real-space top-hat window
W(x) = 3(sin x − x cos x)/x³ and R = (3M / 4π ρ̄_m)^(1/3),
ρ̄_m = Ω_m · 2.7754e11 (M⊙/h)/(Mpc/h)³.

The PkTable spectra are at z=0; σ(M, z) = σ(M, 0) · D(z)/D(0) with the standard
flat-ΛCDM linear growth factor. That makes this a GR-only route: f(R) growth is
scale-dependent, so :func:`sigma_of_M` refuses non-LCDM gravities rather than
returning a wrong σ(M).
"""

from __future__ import annotations

import contextlib
import glob
import hashlib
import os
import threading

import numpy as np
from scipy.integrate import quad

# NOTE: ``halocat`` is imported lazily inside the COSMA-only training paths
# (``sigma_of_M`` reads the GLAM PkTables) so that the θ-based PREDICT path —
# which uses only ``colossus`` via ``colossus_cosmology`` — works off-COSMA
# with no halocat install. Keeping this top-level would break
# pk_mm/xi_mm/b_cum/b_diff
# prediction on any machine without halocat. See docs/portability.md.

DELTA_C = 1.686
RHO_CRIT = 2.7754e11        # (M⊙/h) / (Mpc/h)^3
OMEGA_B_H2 = 0.0224         # fixed across the DEGRACE-pilot design (BBN prior)
MG_GLAM_ROOT = "<data>/mg_glam"

# fiducial-cosmology PkTable directories (sentinel imodels)
_FIDUCIAL_DIR = {
    ("LCDM", 0): "GR_L1024Np1024Ng4096",
    ("fRn1", 0): "F5n1_L1024Np2048Ng4096",
    ("fRn1", -1): "F6n1_L1024Np2048Ng4096",
}

_COLOSSUS_LOCK = threading.RLock()


def pktable_path(gravity: str, imodel: int) -> str:
    """Locate the linear-IC ``PkTable.dat`` for one (gravity, imodel)."""
    if imodel <= 0:
        sub = _FIDUCIAL_DIR.get((gravity, imodel))
        if sub is None:
            raise KeyError(f"no fiducial PkTable for ({gravity}, {imodel})")
        return os.path.join(MG_GLAM_ROOT, sub, "PkTable.dat")
    pat = os.path.join(
        MG_GLAM_ROOT,
        f"DurMun_hmfemu_{gravity}_wide_sample_first_64_model{imodel}_*",
        "PkTable.dat")
    hits = sorted(glob.glob(pat))
    if not hits:
        raise FileNotFoundError(pat)
    return hits[0]


def load_linear_pk(gravity: str, imodel: int):
    """Return ``(k, Pk, header_sigma8)`` from the PkTable. k in h/Mpc."""
    path = pktable_path(gravity, imodel)
    sigma8 = np.nan
    with open(path) as f:
        for line in f:
            if line.startswith("#"):
                if "sigma8" in line:
                    sigma8 = float(line.split("=")[-1])
                continue
            break
    arr = np.loadtxt(path, comments="#")
    return arr[:, 0], arr[:, 1], sigma8


def _tophat_w(x):
    # W(x) = 3 (sin x - x cos x) / x^3, with the x→0 limit handled.
    x = np.asarray(x, dtype=np.float64)
    out = np.ones_like(x)
    big = x > 1e-3
    xb = x[big]
    out[big] = 3.0 * (np.sin(xb) - xb * np.cos(xb)) / xb ** 3
    return out


def sigma_R(R, k, Pk):
    """σ(R) at the spectrum's redshift, for scalar or array R (Mpc/h)."""
    R = np.atleast_1d(np.asarray(R, dtype=np.float64))
    lnk = np.log(k)
    out = np.empty_like(R)
    for i, r in enumerate(R):
        integrand = Pk * _tophat_w(k * r) ** 2 * k ** 3   # k^3 → d ln k
        val = np.trapezoid(integrand, lnk) / (2.0 * np.pi ** 2)
        out[i] = np.sqrt(max(val, 0.0))
    return out


def mass_to_radius(M, Omega_m):
    """Lagrangian radius R (Mpc/h) for mass M (M⊙/h)."""
    rho_m = Omega_m * RHO_CRIT
    return (3.0 * np.asarray(M, dtype=np.float64) / (4.0 * np.pi * rho_m)) ** (1.0 / 3.0)


def growth_factor(z, Omega_m):
    """Linear growth D(z) (unnormalized) for flat ΛCDM."""
    Omega_L = 1.0 - Omega_m

    def integrand(a):
        return (a * (Omega_m / a ** 3 + Omega_L) ** 0.5) ** -3

    a = 1.0 / (1.0 + z)
    Ea = (Omega_m / a ** 3 + Omega_L) ** 0.5
    I, _ = quad(integrand, 1e-8, a)
    return 2.5 * Omega_m * Ea * I


def sigma_of_M(M, gravity, imodel, redshift):
    """σ(M, z) for one **LCDM** cosmology (M⊙/h). Returns array matching M.

    The GLAM design-model PkTables are written at each run's initial redshift,
    so only their *shape* is reliable; we take the z=0 amplitude from the header
    σ8 (verified identical to the design-table ``S_8/sqrt(Ω_m/0.3)``) and grow
    to ``redshift`` with the linear ΛCDM growth factor.

    That growth step is what restricts this to GR: f(R) growth is
    scale-dependent and enhanced, so applying a ΛCDM D(z) to an f(R)
    spectrum returns a silently wrong σ(M). Non-GR gravities are refused
    rather than served — use the analytic θ route
    (:func:`nu_matrix_theta`) or add an MG growth model first.
    (:func:`pktable_path` still resolves the f(R) fiducial directories, so
    the raw spectra remain readable for shape work.)
    """
    if str(gravity) != "LCDM":
        raise ValueError(
            f"sigma_of_M is a GR-only path (flat-LCDM linear growth); "
            f"gravity={gravity!r} would get a wrong sigma(M). Use "
            f"nu_matrix_theta for arbitrary cosmologies, or add an MG "
            f"growth factor.")
    from halocat.cosmology import get_cosmology

    cos = get_cosmology(gravity, imodel)
    Omega_m = cos["Omega_m"]
    k, Pk, sigma8 = load_linear_pk(gravity, imodel)
    R = mass_to_radius(M, Omega_m)
    s0_raw = sigma_R(R, k, Pk)
    s8_raw = sigma_R(8.0, k, Pk)[0]                    # normalize shape→σ8
    s0 = s0_raw * (sigma8 / s8_raw)                    # z=0, header-normalized
    growth = growth_factor(redshift, Omega_m) / growth_factor(0.0, Omega_m)
    return s0 * growth


def nu_of_logM(log10M, gravity, imodel, redshift):
    """Peak height ν = δ_c/σ(M, z) at threshold masses (log10 M⊙/h)."""
    M = 10.0 ** np.asarray(log10M, dtype=np.float64)
    return DELTA_C / sigma_of_M(M, gravity, imodel, redshift)


def nu_matrix(gravity, redshift, imodels, log10M):
    """ν for many cosmologies on a shared threshold grid → (n_imodels, n_thr).

    Uses the per-imodel GLAM ``PkTable.dat`` (only defined for the design /
    fiducial models) and is therefore LCDM-only — see :func:`sigma_of_M`.
    For *arbitrary* θ use :func:`nu_logM_theta` / :func:`nu_matrix_theta`,
    which compute σ(M) analytically.
    """
    return np.array([nu_of_logM(log10M, gravity, m, redshift)
                     for m in imodels], dtype=np.float64)


# ---------------------------------------------------------------------------
# Analytic ν for arbitrary θ (Eisenstein-Hu transfer, via colossus)
# ---------------------------------------------------------------------------
#
# The design PkTables only cover the 64 models, so a *deployable* emulator
# needs σ(M) for any cosmology. colossus' EH98 σ(M) reproduces the PkTable
# ν to ~0.2 % over the design (Ω_b h² fixed at 0.0224), well inside what the
# residual GP absorbs. Using it for *both* training and prediction keeps the
# baseline self-consistent.


def sigma8_from_S8(S8, Omega_m):
    """σ8 = S_8 / sqrt(Ω_m / 0.3)."""
    return S8 / np.sqrt(Omega_m / 0.3)


def _set_colossus(theta):
    """Register a colossus cosmology for one θ dict; return its object."""
    from colossus.cosmology import cosmology
    Om = float(theta["Omega_m"])
    h = float(theta["h"])
    ns = float(theta["n_s"])
    s8 = sigma8_from_S8(float(theta["S_8"]), Om)
    Ob = OMEGA_B_H2 / h ** 2
    fingerprint = np.asarray(
        [Om, h, ns, s8, Ob], dtype="<f8").tobytes()
    name = "beff_" + hashlib.blake2b(fingerprint, digest_size=16).hexdigest()
    params = {"flat": True, "H0": 100.0 * h, "Om0": Om, "Ob0": Ob,
              "sigma8": s8, "ns": ns}
    return cosmology.setCosmology(name, params)


@contextlib.contextmanager
def colossus_cosmology(theta):
    """Set one cosmology under a process lock, then restore prior state."""
    from colossus.cosmology import cosmology

    with _COLOSSUS_LOCK:
        try:
            previous = cosmology.getCurrent()
        except Exception:
            previous = None
        current = _set_colossus(theta)
        try:
            yield current
        finally:
            cosmology.setCurrent(previous)


def nu_logM_theta(log10M, theta, redshift):
    """ν = δ_c/σ(M, z) for one arbitrary cosmology θ (dict with the 4 LCDM
    keys), computed analytically (colossus EH98). Works for any θ."""
    from colossus.lss import peaks
    M = 10.0 ** np.asarray(log10M, dtype=np.float64)
    with colossus_cosmology(theta):
        return np.asarray(
            peaks.peakHeight(M, float(redshift)), dtype=np.float64)


def nu_matrix_theta(theta_rows, theta_keys, log10M, redshift):
    """ν for many arbitrary θ rows → (n_rows, n_thr).

    ``theta_rows`` is ``(n, n_params)`` in ``theta_keys`` order.
    """
    theta_rows = np.atleast_2d(np.asarray(theta_rows, dtype=np.float64))
    out = []
    for row in theta_rows:
        td = {k: row[i] for i, k in enumerate(theta_keys)}
        out.append(nu_logM_theta(log10M, td, redshift))
    return np.array(out, dtype=np.float64)
