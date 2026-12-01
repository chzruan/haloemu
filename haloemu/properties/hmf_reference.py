"""Analytical reference for the cumulative halo mass function (numpy only).

The released LCDM mass-function emulators predict the ratio of the
measured cumulative abundance to this reference,

    n(>=M | theta) = r(M | theta) * n_ref(>=M | theta),

and the reference rescaled to the last trained threshold continues the
prediction to higher masses. The reference is the fitting formula of
Tinker et al. (2008) for virial masses:

* linear spectrum: P(k) ~ k^ns T(k)^2 with the full Eisenstein & Hu (1998)
  transfer function (their Eqs. 2-24, with baryon oscillations),
  Omega_b h^2 = 0.0224 and T_cmb = 2.7255 K, normalised to
  sigma_8 = S_8 / sqrt(Omega_m / 0.3);
* growth: D(z) of flat LCDM (matter and a cosmological constant);
* sigma(M): top-hat variance on fixed grids of mass and wavenumber;
* multiplicity: Tinker et al. (2008), their Table 2 interpolated in
  log overdensity, at the virial overdensity of Bryan & Norman (1998);
* the count is bounded like the measurements: haloes up to
  10^15.5 Msun/h.

Almost all of the cost is sigma(M): about 3.5 ms per cosmology. Units:
masses in Msun/h, densities in h^3 Mpc^-3. ``theta`` is
(Omega_m, h, n_s, S_8).

The numbers of every released emulator depend on this module. Changing the
grids, the constants or the order of the operations changes them; the
emulator metadata records ``REFERENCE["version"]``.
"""

from __future__ import annotations

import numpy as np

RHO_CRIT = 2.77536627e11          # h^2 Msun / Mpc^3
DELTA_C = 1.686
LOG10M_UPPER = 15.5               # upper mass of the bounded count
MASS_STEP = 0.02                  # dex
OMEGA_B_H2 = 0.0224
T_CMB = 2.7255
_K = np.logspace(-4.0, 2.5, 400)  # h / Mpc
_LNK = np.log(_K)
# Tinker et al. (2008), their Table 2: overdensity w.r.t. the mean density
_T08_DELTA = np.log10([200.0, 300.0, 400.0, 600.0, 800.0, 1200.0, 1600.0, 2400.0, 3200.0])
_T08_A = np.array([0.186, 0.200, 0.212, 0.218, 0.248, 0.255, 0.260, 0.260, 0.260])
_T08_a = np.array([1.47, 1.52, 1.56, 1.61, 1.87, 2.13, 2.30, 2.53, 2.66])
_T08_b = np.array([2.57, 2.25, 2.05, 1.87, 1.59, 1.51, 1.46, 1.44, 1.41])
_T08_c = np.array([1.19, 1.27, 1.34, 1.45, 1.58, 1.80, 1.97, 2.24, 2.44])

REFERENCE = {
    "version": 1,
    "module": "haloemu.properties.hmf_reference",
    "formula": "Tinker et al. (2008)",
    "mass_definition": "virial overdensity (Bryan & Norman 1998)",
    "transfer_function": "Eisenstein & Hu (1998), with baryon oscillations",
    "Omega_b_h2": OMEGA_B_H2,
    "T_cmb_K": T_CMB,
    "growth": "flat LCDM, matter and a cosmological constant",
    "log10M_upper_inclusive": LOG10M_UPPER,
    "mass_grid_step_dex": MASS_STEP,
    "wavenumber_grid": "400 logarithmic points, 1e-4 to 10^2.5 h/Mpc",
    "theta": ["Omega_m", "h", "n_s", "S_8"],
}


def transfer_eh98(k, om, h, ob, tcmb=T_CMB):
    """Eisenstein & Hu (1998) transfer function with baryon oscillations."""
    omh2, obh2, fb = om * h * h, ob * h * h, ob / om
    fc = 1.0 - fb
    t2, t4 = (tcmb / 2.7) ** 2, (tcmb / 2.7) ** 4
    kh = k * h                                                      # 1 / Mpc
    z_eq = 2.50e4 * omh2 / t4
    k_eq = 7.46e-2 * omh2 / t2
    b1 = 0.313 * omh2 ** -0.419 * (1.0 + 0.607 * omh2 ** 0.674)
    b2 = 0.238 * omh2 ** 0.223
    z_d = 1291.0 * omh2 ** 0.251 / (1.0 + 0.659 * omh2 ** 0.828) * (1.0 + b1 * obh2 ** b2)
    r_d = 31.5 * obh2 / t4 / (z_d / 1.0e3)
    r_eq = 31.5 * obh2 / t4 / (z_eq / 1.0e3)
    sound = 2.0 / (3.0 * k_eq) * np.sqrt(6.0 / r_eq) * np.log(
        (np.sqrt(1.0 + r_d) + np.sqrt(r_d + r_eq)) / (1.0 + np.sqrt(r_eq)))
    k_silk = 1.6 * obh2 ** 0.52 * omh2 ** 0.73 * (1.0 + (10.4 * omh2) ** -0.95)
    q = kh / (13.41 * k_eq)
    a1 = (46.9 * omh2) ** 0.670 * (1.0 + (32.1 * omh2) ** -0.532)
    a2 = (12.0 * omh2) ** 0.424 * (1.0 + (45.0 * omh2) ** -0.582)
    alpha_c = a1 ** -fb * a2 ** -(fb ** 3)
    bb1 = 0.944 / (1.0 + (458.0 * omh2) ** -0.708)
    bb2 = (0.395 * omh2) ** -0.0266
    beta_c = 1.0 / (1.0 + bb1 * (fc ** bb2 - 1.0))
    y = (1.0 + z_eq) / (1.0 + z_d)
    root = np.sqrt(1.0 + y)
    g_y = y * (-6.0 * root + (2.0 + 3.0 * y) * np.log((root + 1.0) / (root - 1.0)))
    alpha_b = 2.07 * k_eq * sound * (1.0 + r_d) ** -0.75 * g_y

    def t0(alpha, beta):
        log_term = np.log(np.e + 1.8 * beta * q)
        return log_term / (log_term + (14.2 / alpha + 386.0 / (1.0 + 69.9 * q ** 1.08)) * q * q)

    f = 1.0 / (1.0 + (kh * sound / 5.4) ** 4)
    t_cdm = f * t0(1.0, beta_c) + (1.0 - f) * t0(alpha_c, beta_c)
    beta_node = 8.41 * omh2 ** 0.435
    s_tilde = sound / (1.0 + (beta_node / (kh * sound)) ** 3) ** (1.0 / 3.0)
    beta_b = 0.5 + fb + (3.0 - 2.0 * fb) * np.sqrt((17.2 * omh2) ** 2 + 1.0)
    t_baryon = (t0(1.0, 1.0) / (1.0 + (kh * sound / 5.2) ** 2)
                + alpha_b / (1.0 + (beta_b / (kh * sound)) ** 3) * np.exp(-(kh / k_silk) ** 1.4)
                ) * np.sin(kh * s_tilde) / (kh * s_tilde)
    return fb * t_baryon + fc * t_cdm


def growth_ratio(z, om):
    """D(z)/D(0) for flat LCDM with matter and a cosmological constant."""
    def growth(a_end):
        a = np.linspace(1.0e-4, a_end, 2048)
        e = np.sqrt(om / a ** 3 + 1.0 - om)
        integrand = 1.0 / (a * e) ** 3
        return e[-1] * np.sum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(a))
    return growth(1.0 / (1.0 + z)) / growth(1.0)


def _tophat(x):
    return 3.0 * (np.sin(x) - x * np.cos(x)) / x ** 3


def sigma_of_mass(mass, theta, z):
    """Linear rms fluctuation sigma(M, z) for theta = (Omega_m, h, n_s, S_8)."""
    om, h, ns, s8 = (float(v) for v in theta)
    sigma8 = s8 / np.sqrt(om / 0.3)
    ob = OMEGA_B_H2 / h ** 2
    power = _K ** (3.0 + ns) * transfer_eh98(_K, om, h, ob) ** 2 / (2.0 * np.pi ** 2)   # k^3 P / 2 pi^2
    radius = np.concatenate([[8.0], (3.0 * mass / (4.0 * np.pi * RHO_CRIT * om)) ** (1.0 / 3.0)])
    integrand = power[None, :] * _tophat(radius[:, None] * _K[None, :]) ** 2
    variance = np.sum(0.5 * (integrand[:, 1:] + integrand[:, :-1]) * np.diff(_LNK)[None, :], axis=1)
    return np.sqrt(variance[1:] / variance[0]) * sigma8 * growth_ratio(z, om)


def tinker08_multiplicity(sigma, om, z):
    """f(sigma) of dn/dlnM = f(sigma) rho_m/M |dln sigma / dln M|, virial masses."""
    om_z = om * (1.0 + z) ** 3 / (om * (1.0 + z) ** 3 + 1.0 - om)
    x = om_z - 1.0
    log_delta = np.log10((18.0 * np.pi ** 2 + 82.0 * x - 39.0 * x * x) / om_z)
    amp0, a0, b0, c = (np.interp(log_delta, _T08_DELTA, t) for t in (_T08_A, _T08_a, _T08_b, _T08_c))
    alpha = 10.0 ** (-(0.75 / (log_delta - np.log10(75.0))) ** 1.2)
    amp, a, b = amp0 * (1.0 + z) ** -0.14, a0 * (1.0 + z) ** -0.06, b0 * (1.0 + z) ** -alpha
    return amp * ((sigma / b) ** -a + 1.0) * np.exp(-c / sigma ** 2)


def reference_curve(theta, z, log10m_min):
    """The reference on its 0.02-dex mass grid from ``log10m_min`` to 15.5.

    Returns ``(log10M grid, n_ref(>=M))``; the last value is zero because
    the count is bounded at 10^15.5 Msun/h.
    """
    theta = np.asarray(theta, dtype=np.float64).reshape(-1)
    if theta.size != 4 or not np.all(np.isfinite(theta)):
        raise ValueError("the reference needs theta = (Omega_m, h, n_s, S_8)")
    n_steps = int(round((LOG10M_UPPER - float(log10m_min)) / MASS_STEP))
    grid = float(log10m_min) + MASS_STEP * np.arange(n_steps + 1)
    mass = 10.0 ** grid
    om = float(theta[0])
    sigma = sigma_of_mass(mass, theta, z)
    slope = -np.gradient(np.log(sigma), np.log(mass))
    dndlnm = tinker08_multiplicity(sigma, om, z) * RHO_CRIT * om / mass * slope
    steps = 0.5 * (dndlnm[1:] + dndlnm[:-1]) * np.log(10.0) * MASS_STEP
    return grid, np.concatenate([np.cumsum(steps[::-1])[::-1], [0.0]])


def cumulative_reference(theta, z, log10m):
    """Bounded cumulative abundance n_ref(>=M) at the thresholds ``log10m``.

    The thresholds must lie on the 0.02-dex grid that starts at
    ``log10m[0]`` (the emulator thresholds, spaced by 0.1 dex, do).
    """
    log10m = np.asarray(log10m, dtype=np.float64)
    grid, cumulative = reference_curve(theta, z, log10m[0])
    index = np.rint((log10m - grid[0]) / MASS_STEP).astype(int)
    if np.any(index < 0) or np.any(index >= grid.size) or not np.allclose(grid[index], log10m):
        raise ValueError("thresholds must lie on the 0.02-dex mass grid below 10^15.5")
    return cumulative[index]


def reference_at(theta, z, log10m, log10m_min):
    """n_ref(>=M) at arbitrary masses in [log10m_min, 15.5).

    Monotonic interpolation of ln n_ref between the grid points of
    :func:`reference_curve`; used for the continuation in mass.
    """
    from scipy.interpolate import PchipInterpolator

    log10m = np.atleast_1d(np.asarray(log10m, dtype=np.float64))
    grid, cumulative = reference_curve(theta, z, log10m_min)
    if np.any(log10m < grid[0] - 1.0e-12) or np.any(log10m > grid[-2] + 1.0e-12):
        raise ValueError(f"the reference is tabulated on [{grid[0]:g}, {grid[-2]:g}]")
    curve = PchipInterpolator(grid[:-1], np.log(cumulative[:-1]), extrapolate=False)
    return np.exp(curve(np.clip(log10m, grid[0], grid[-2])))
