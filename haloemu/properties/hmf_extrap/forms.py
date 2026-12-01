r"""Literature mass-function forms and the anchored-ratio reference.

Spec §3/§4: Tinker08 (Δ-interpolated coefficients with the paper's
z-evolution), Despali16 (virial, universal fit), Sheth–Tormen, and the
Bryan–Norman virial overdensity. The campaign reference is Tinker08
evaluated at each snapshot's **catalogue-header** Δ_vir (relative to
the mean matter density — the BDM convention), on the **same
box-corrected σ tables as the data**, so finite-volume effects sit
inside the reference, not in the fitted ratio R(ν).

Conventions: f(σ) is the Tinker multiplicity, dn/dlnM =
(ρ̄_m/M) f(σ) |dlnσ/dlnM|; ν = δ_c/σ with δ_c = 1.686 constant.
"""

from __future__ import annotations

import numpy as np

from .sigma import DELTA_C

# Tinker et al. 2008, Table 2 (Δ relative to the MEAN matter density).
TINKER08_TABLE = {
    "delta": np.array([200., 300., 400., 600., 800., 1200., 1600.,
                       2400., 3200.]),
    "A": np.array([0.186, 0.200, 0.212, 0.218, 0.248, 0.255, 0.260,
                   0.260, 0.260]),
    "a": np.array([1.47, 1.52, 1.56, 1.61, 1.87, 2.13, 2.30, 2.53,
                   2.66]),
    "b": np.array([2.57, 2.25, 2.05, 1.87, 1.59, 1.51, 1.46, 1.44,
                   1.41]),
    "c": np.array([1.19, 1.27, 1.34, 1.45, 1.58, 1.80, 1.97, 2.24,
                   2.44]),
}

# Despali et al. 2016, virial masses, universal (all-z) fit.
DESPALI16_VIR = {"A": 0.3298, "a": 0.7663, "p": 0.2579}

# Sheth & Tormen 1999.
SHETH_TORMEN = {"A": 0.3222, "a": 0.707, "p": 0.3}

#: the coefficient table spans Δ ∈ [200, 3200]; the suite needs mild
#: extrapolation down to Δ_vir(z→∞) → 178 (spec §5.2 note) — allow it
#: down to this floor and refuse anything wilder.
TINKER08_DELTA_FLOOR = 170.0


def _tinker08_splines():
    from scipy.interpolate import CubicSpline

    if "_splines" not in TINKER08_TABLE:
        x = np.log10(TINKER08_TABLE["delta"])
        # natural cubic spline in log10(Delta) — the interpolation used by
        # Tinker's own published code. (colossus instead interpolates
        # LINEARLY in Delta and rounds Delta to an integer, which differs
        # by ~2% at Delta between table rows; agreement at table rows is
        # exact — see test_forms_against_colossus.)
        TINKER08_TABLE["_splines"] = {
            key: CubicSpline(x, TINKER08_TABLE[key], bc_type="natural")
            for key in ("A", "a", "b", "c")}
    return TINKER08_TABLE["_splines"]


def tinker08_params(delta_mean: float, z: float = 0.0) -> dict:
    """Δ-interpolated Tinker08 coefficients with the paper's z-evolution.

    A(z) = A0 (1+z)^-0.14, a(z) = a0 (1+z)^-0.06,
    b(z) = b0 (1+z)^-alpha with log10 alpha = -[0.75/log10(Δ/75)]^1.2,
    c constant. Following the paper, the evolution factors are frozen
    above z = 2.5.
    """
    delta_mean = float(delta_mean)
    if not (TINKER08_DELTA_FLOOR <= delta_mean <= 3200.0):
        raise ValueError(
            f"delta_mean={delta_mean:.1f} outside the supported range "
            f"[{TINKER08_DELTA_FLOOR}, 3200]")
    splines = _tinker08_splines()
    x = np.log10(delta_mean)
    zeff = min(max(float(z), 0.0), 2.5)
    alpha = 10.0 ** (-((0.75 / np.log10(delta_mean / 75.0)) ** 1.2))
    return {
        "A": float(splines["A"](x)) * (1.0 + zeff) ** -0.14,
        "a": float(splines["a"](x)) * (1.0 + zeff) ** -0.06,
        "b": float(splines["b"](x)) * (1.0 + zeff) ** -alpha,
        "c": float(splines["c"](x)),
    }


def tinker08_f(sigma, delta_mean: float, z: float = 0.0):
    """f(σ) = A[(σ/b)^-a + 1] exp(-c/σ²)."""
    p = tinker08_params(delta_mean, z)
    sigma = np.asarray(sigma, dtype=np.float64)
    return (p["A"] * ((sigma / p["b"]) ** -p["a"] + 1.0)
            * np.exp(-p["c"] / sigma**2))


def _st_family_f(sigma, big_a: float, a: float, p: float):
    nu = DELTA_C / np.asarray(sigma, dtype=np.float64)
    anu2 = a * nu**2
    return (big_a * np.sqrt(2.0 * a / np.pi) * (1.0 + anu2 ** -p)
            * nu * np.exp(-anu2 / 2.0))


def despali16_f(sigma):
    """Despali16 virial multiplicity (universal fit), f(σ) convention."""
    return _st_family_f(sigma, **{"big_a": DESPALI16_VIR["A"],
                                  "a": DESPALI16_VIR["a"],
                                  "p": DESPALI16_VIR["p"]})


def sheth_tormen_f(sigma):
    """Sheth–Tormen 1999 multiplicity, f(σ) convention."""
    return _st_family_f(sigma, **{"big_a": SHETH_TORMEN["A"],
                                  "a": SHETH_TORMEN["a"],
                                  "p": SHETH_TORMEN["p"]})


def bryan_norman_delta_mean(z: float, omega_m: float) -> float:
    """Bryan–Norman (1998) Δ_vir w.r.t. the MEAN matter density (flat)."""
    omega_m = float(omega_m)
    a3 = (1.0 + float(z)) ** 3
    omega_z = omega_m * a3 / (omega_m * a3 + 1.0 - omega_m)
    x = omega_z - 1.0
    delta_crit = 18.0 * np.pi**2 + 82.0 * x - 39.0 * x**2
    return delta_crit / omega_z


FORMS = {"tinker08": None, "despali16": None, "sheth_tormen": None}


def multiplicity(form: str, sigma, *, delta_mean: float | None = None,
                 z: float = 0.0):
    """Dispatch on the named form (Tinker needs Δ and z)."""
    if form == "tinker08":
        if delta_mean is None:
            raise ValueError("tinker08 needs delta_mean")
        return tinker08_f(sigma, delta_mean, z)
    if form == "despali16":
        return despali16_f(sigma)
    if form == "sheth_tormen":
        return sheth_tormen_f(sigma)
    raise ValueError(f"unknown form {form!r}; known: {sorted(FORMS)}")


def reference_dndlnm(table, z_label: float, *, delta_mean: float,
                     form: str = "tinker08",
                     variant: str = "ensemble", ibox=None,
                     log10m=None):
    """Reference dn/dlnM on the σ-table grid (spec §4).

    ``table`` is a :class:`~haloemu.properties.hmf_extrap.measure
    .SigmaTable``; σ, the Jacobian and D(z) come from it — the same
    box-corrected tables as the data. ``delta_mean`` is the
    catalogue-header Δ_vir for this (node, snapshot); the Tinker
    z-evolution uses the exact snapshot redshift.
    """
    lg = table.log10m if log10m is None else np.asarray(log10m,
                                                        dtype=np.float64)
    sigma_z = table.sigma0(lg, variant, ibox) * table.growth(z_label)
    dln = np.abs(table.dln_sigma_dlnm(lg, variant, ibox))
    f_val = multiplicity(form, sigma_z, delta_mean=delta_mean,
                         z=table.z_exact(z_label))
    return (table.rho_m / 10.0**lg) * f_val * dln


def reference_ngt(table, z_label: float, *, delta_mean: float,
                  form: str = "tinker08", variant: str = "ensemble",
                  ibox=None, upper_log10m: float = 16.5):
    """Reference n(>M) on the σ-table grid by cumulative trapezoid."""
    lg = table.log10m
    dnd = reference_dndlnm(table, z_label, delta_mean=delta_mean,
                           form=form, variant=variant, ibox=ibox)
    lnm = lg * np.log(10.0)
    keep = lg <= upper_log10m
    ngt = np.zeros_like(dnd)
    seg = 0.5 * (dnd[keep][1:] + dnd[keep][:-1]) * np.diff(lnm[keep])
    ngt[np.nonzero(keep)[0][:-1]] = seg[::-1].cumsum()[::-1]
    return ngt
