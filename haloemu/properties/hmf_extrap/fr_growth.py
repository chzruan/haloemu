r"""Linear f(R) growth and the σ-boost ε_lin (spec §4, f(R) block).

Per-k linear growth in Hu–Sawicki f(R) with n = 1:

    δ'' + (2 + dlnH/dlna) δ' = (3/2) Ω_m(a) (G_eff/G) δ ,
    G_eff/G = 1 + (1/3) k² / (k² + a² m²(a)) ,
    m² = 1/(3 f_RR),  f_RR = 2 |f_R0| R₀² / R³ ,
    R = 3 H₀² (Ω_m a⁻³ + 4 Ω_Λ) ,

primes d/dln a, background flat ΛCDM (valid for the design's
|f_R0| ≤ 10⁻⁴). Units: k is comoving in h/Mpc while m² comes out in
H₀²; the factor of c enters once, m²[(h/Mpc)²] = m²[H₀²]/c² with
c = 2997.92458 (H₀ = 100h km/s/Mpc). ν stays ν_GR everywhere (spec §1);
the f(R) growth enters only through ε_lin = σ_fR,lin/σ_GR − 1 and the
ν_fR diagnostic.
"""

from __future__ import annotations

import numpy as np

from .sigma import DELTA_C

C_HMPC = 2997.92458          # c / (100 km/s): converts H0 units to h/Mpc
A_INIT = 1.0e-3              # deep matter domination; MG negligible
K_GRID_DEFAULT = np.geomspace(1e-3, 20.0, 40)
EDS_HIGH_K_EXPONENT = (np.sqrt(33.0) - 1.0) / 4.0


def scalaron_mass2(a, omega_m: float, f_r0_abs: float):
    """m²(a) in (h/Mpc)² for Hu–Sawicki n = 1."""
    a = np.asarray(a, dtype=np.float64)
    if not (0.0 < f_r0_abs < 1e-2):
        raise ValueError("f_r0_abs must be a small positive number")
    omega_l = 1.0 - omega_m
    r_bar = 3.0 * (omega_m * a**-3 + 4.0 * omega_l)        # in H0^2
    r_0 = 3.0 * (omega_m + 4.0 * omega_l)
    m2_h02 = r_bar**3 / (6.0 * f_r0_abs * r_0**2)
    return m2_h02 / C_HMPC**2


def geff_over_g(k: float, a, omega_m: float, f_r0_abs: float):
    """G_eff/G at comoving k [h/Mpc]."""
    m2 = scalaron_mass2(a, omega_m, f_r0_abs)
    a = np.asarray(a, dtype=np.float64)
    return 1.0 + (k**2 / 3.0) / (k**2 + a**2 * m2)


def _solve_growth(omega_m: float, a_targets, mu_of_a, *, a_init=A_INIT,
                  rtol=1e-8):
    """Integrate δ(a) from EdS ICs; returns δ at the target a's."""
    from scipy.integrate import solve_ivp

    omega_l = 1.0 - omega_m

    def rhs(lna, y):
        a = np.exp(lna)
        e2 = omega_m * a**-3 + omega_l
        om_a = omega_m * a**-3 / e2
        dlnh = -1.5 * om_a
        delta, ddelta = y
        return [ddelta,
                -(2.0 + dlnh) * ddelta
                + 1.5 * om_a * mu_of_a(a) * delta]

    a_targets = np.asarray(a_targets, dtype=np.float64)
    sol = solve_ivp(rhs, (np.log(a_init), np.log(a_targets.max())),
                    [a_init, a_init], t_eval=np.log(np.sort(a_targets)),
                    rtol=rtol, atol=1e-12, method="RK45")
    if not sol.success:
        raise RuntimeError(f"growth ODE failed: {sol.message}")
    order = np.argsort(np.argsort(a_targets))
    return sol.y[0][order]


def growth_ratio(omega_m: float, f_r0_abs: float, k_grid=None,
                 a_targets=(1.0,)):
    """g(k, a) = δ_fR(k, a)/δ_GR(a), normalised to 1 at a_init.

    Returns an array of shape (n_k, n_a).
    """
    if k_grid is None:
        k_grid = K_GRID_DEFAULT
    k_grid = np.asarray(k_grid, dtype=np.float64)
    a_targets = np.asarray(a_targets, dtype=np.float64)
    delta_gr = _solve_growth(omega_m, a_targets, lambda a: 1.0)
    out = np.empty((k_grid.size, a_targets.size))
    for i, k in enumerate(k_grid):
        delta_fr = _solve_growth(
            omega_m, a_targets,
            lambda a, k=k: geff_over_g(k, a, omega_m, f_r0_abs))
        out[i] = delta_fr / delta_gr
    return out


def eds_high_k_exponent(f_r0_abs: float = 1e-4) -> float:
    """Diagnostic: growth exponent for μ = 4/3 in EdS (→ (√33−1)/4)."""
    a = np.array([0.05, 0.5])
    delta = _solve_growth(1.0, a, lambda _a: 4.0 / 3.0)
    return float(np.log(delta[1] / delta[0]) / np.log(a[1] / a[0]))


# --- ε_lin(M, z) and its analytic mass derivative -------------------------

def epsilon_lin_tables(spectrum, omega_m: float, f_r0_abs: float,
                       a_exact_by_z: dict, log10m,
                       *, k_grid=None) -> dict:
    """ε_lin(M) and dln(1+ε_lin)/dlnM per z_label (spec §4).

    ``spectrum`` is the node's normalised GLAM table
    (:func:`..sigma.load_node_power`); σ ratios use the uncut continuum
    for both gravities so box effects cancel; growth ratios g(k, z)
    interpolate in ln k with edge clamping (g → 1 below the solved
    grid, saturated plateau above — G_eff is saturated there).
    The derivative comes from the analytic dσ²/dlnR integrals, not
    finite differences.
    """
    from .sigma import K_CONTINUUM_HI_MIN, sigma2_continuum

    if k_grid is None:
        k_grid = K_GRID_DEFAULT
    log10m = np.asarray(log10m, dtype=np.float64)
    from .sigma import sigma_backend
    radii = np.asarray(sigma_backend().radius_from_mass(10.0**log10m,
                                                        omega_m))

    z_labels = sorted(a_exact_by_z)
    a_targets = np.array([a_exact_by_z[z] for z in z_labels])
    g = growth_ratio(omega_m, f_r0_abs, k_grid, a_targets)

    k_hi = max(float(spectrum.k[-1]), K_CONTINUUM_HI_MIN)
    dense_k = np.geomspace(1e-4, k_hi, 3000)
    from .sigma import _interp_power_glam
    p_dense = _interp_power_glam(dense_k, spectrum.k, spectrum.power)

    s2_gr, ds2_gr = sigma2_continuum(radii, dense_k, p_dense,
                                     k_lo=1e-5 * 1.0001, k_hi=k_hi)
    # guard: sigma2_continuum interpolates within the dense table and
    # extends with the GLAM branches below/above it

    out = {}
    for j, z_label in enumerate(z_labels):
        g_dense = np.interp(np.log(dense_k), np.log(k_grid),
                            np.log(g[:, j]))
        g_dense = np.exp(np.clip(g_dense, np.log(g[:, j]).min(),
                                 np.log(g[:, j]).max()))
        s2_fr, ds2_fr = sigma2_continuum(radii, dense_k,
                                         p_dense * g_dense**2,
                                         k_lo=1e-5 * 1.0001, k_hi=k_hi)
        eps = np.sqrt(s2_fr / s2_gr) - 1.0
        dln_term = (ds2_fr / (6.0 * s2_fr)) - (ds2_gr / (6.0 * s2_gr))
        out[z_label] = {"eps_lin": eps, "dln1pe_lin_dlnm": dln_term,
                        "log10m": log10m}
    return out


def nu_fr(table, z_label: float, eps_lin, log10m):
    """Diagnostic ν_fR = ν_GR/(1 + ε_lin) (never used for the ratio)."""
    return (DELTA_C
            / (table.sigma0(log10m, "ensemble") * table.growth(z_label))
            / (1.0 + np.asarray(eps_lin)))
