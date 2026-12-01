"""Analytical reference for the f(R)/LCDM ratio of the cumulative mass function.

The fRn1 mass-function emulator predicts the measured ratio
B(M | theta_5) = n_fR(>=M) / n_LCDM(>=M) divided by this reference,

    B(M | theta_5) = r_B(M | theta_5) * B_ref(M | theta_5),

so that the emulated part r_B stays within about 10 per cent of one while B
itself ranges from 1 to 2.5. Numpy only; it reuses the grids, the linear
spectrum and the multiplicity function of :mod:`haloemu.properties.hmf_reference`.

Ingredients
-----------
* Linear growth in Hu-Sawicki f(R) with n = 1, per wavenumber, on a flat
  LCDM background:

      delta'' + (2 + dlnH/dlna) delta' = 3/2 Omega_m(a) mu(k, a) delta,
      mu = 1 + (k^2 / 3) / (k^2 + a^2 m^2(a)),
      m^2 = [3 (Omega_m a^-3 + 4 Omega_L)]^3 / (6 |f_R0| [3 (Omega_m + 4 Omega_L)]^2)

  (m^2 in units of H0^2, primes d/dln a), integrated with a fixed-step
  fourth-order Runge-Kutta scheme from a = 1e-3.
* eps(M) = sigma_fR(M) / sigma_LCDM(M) - 1: the enhancement of the linear rms
  fluctuation without screening (sigma_8 is the LCDM value).
* Screening:

      sigma_eff = sigma_LCDM [1 + A eps S],   S = 1 / (1 + (M / M_th)^beta),
      M_th = M_0 (|f_R(z)| / 1e-5)^p (Omega_m / 0.3)^q,
      |f_R(z)| = |f_R0| [(Omega_m + 4 Omega_L) / (Omega_m (1+z)^3 + 4 Omega_L)]^2.

* Abundance: Tinker et al. (2008) at the virial overdensity, bounded at
  10^15.5 Msun/h; B_ref = n(sigma_eff) / n(sigma_LCDM).

The five screening numbers (log10 M_0, p, q, beta, A) are fitted once to the
training cosmologies and stored with the emulator; they are not constants of
this module. ``theta`` is (Omega_m, h, n_s, S_8, log10 |f_R0|).

The numbers of the released fRn1 emulator depend on this module. Changing the
grids, the constants or the order of the operations changes them; the
emulator metadata records ``FR_REFERENCE["version"]``.
"""

from __future__ import annotations

import numpy as np

from haloemu.properties import hmf_reference as ref

C_OVER_H0 = 2997.92458            # c / (100 km/s), Mpc/h
A_INIT = 1.0e-3                   # start of the growth integration
N_STEPS = 80                      # Runge-Kutta steps in ln a (enhancement exact to 1e-6)
N_SCREENING = 5

FR_REFERENCE = {
    "version": 1,
    "module": "haloemu.properties.hmf_fr_reference",
    "gravity": "Hu-Sawicki f(R), n = 1; flat LCDM background",
    "growth": "per-wavenumber linear growth, fourth-order Runge-Kutta, 80 steps in ln a from a = 1e-3",
    "screening": "sigma_eff = sigma_LCDM [1 + A eps / (1 + (M / M_th)^beta)]; "
                 "M_th = M_0 (|f_R(z)| / 1e-5)^p (Omega_m / 0.3)^q",
    "screening_numbers": ["log10 M_0", "p", "q", "beta", "A"],
    "abundance": "Tinker et al. (2008), virial overdensity, as in haloemu.properties.hmf_reference",
    "base_reference_version": ref.REFERENCE["version"],
    "theta": ["Omega_m", "h", "n_s", "S_8", "logf_R0"],
}


def growth_enhancement(k, om, f_abs, a_end):
    """delta_fR(k, a_end) / delta_LCDM(a_end) for wavenumbers ``k`` in h/Mpc."""
    k = np.asarray(k, dtype=np.float64)
    ol = 1.0 - om
    r0 = 3.0 * (om + 4.0 * ol)

    def rhs(lna, y, modified):
        a = np.exp(lna)
        e2 = om * a ** -3 + ol
        om_a = om * a ** -3 / e2
        if modified:
            m2 = (3.0 * (om * a ** -3 + 4.0 * ol)) ** 3 / (6.0 * f_abs * r0 ** 2) / C_OVER_H0 ** 2
            mu = 1.0 + (k ** 2 / 3.0) / (k ** 2 + a ** 2 * m2)
        else:
            mu = 1.0
        return np.stack([y[1], -(2.0 - 1.5 * om_a) * y[1] + 1.5 * om_a * mu * y[0]])

    def solve(modified):
        y = np.full((2, k.size if modified else 1), A_INIT)
        lna = np.linspace(np.log(A_INIT), np.log(a_end), N_STEPS + 1)
        h = lna[1] - lna[0]
        for x in lna[:-1]:
            k1 = rhs(x, y, modified)
            k2 = rhs(x + 0.5 * h, y + 0.5 * h * k1, modified)
            k3 = rhs(x + 0.5 * h, y + 0.5 * h * k2, modified)
            k4 = rhs(x + h, y + h * k3, modified)
            y = y + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return y[0]

    return solve(True) / solve(False)


def background_field(om, f_abs, z):
    """|f_R(z)| of the cosmological background for n = 1."""
    ol = 1.0 - om
    return f_abs * ((om + 4.0 * ol) / (om * (1.0 + z) ** 3 + 4.0 * ol)) ** 2


class ReferenceTable:
    """The pieces of the reference of one cosmology that do not depend on the screening numbers.

    ``log10m``: thresholds on the 0.02-dex mass grid that starts at
    ``log10m[0]`` (the emulator thresholds, 0.1 dex apart, do).
    """

    def __init__(self, theta, z, log10m):
        theta = np.asarray(theta, dtype=np.float64).reshape(-1)
        if theta.size != 5 or not np.all(np.isfinite(theta)):
            raise ValueError("the f(R) reference needs theta = (Omega_m, h, n_s, S_8, logf_R0)")
        self.theta, self.z = theta, float(z)
        log10m = np.asarray(log10m, dtype=np.float64)
        n_steps = int(round((ref.LOG10M_UPPER - float(log10m[0])) / ref.MASS_STEP))
        self.grid = float(log10m[0]) + ref.MASS_STEP * np.arange(n_steps + 1)
        self.index = np.rint((log10m - self.grid[0]) / ref.MASS_STEP).astype(int)
        if (np.any(self.index < 0) or np.any(self.index >= self.grid.size)
                or not np.allclose(self.grid[self.index], log10m)):
            raise ValueError("thresholds must lie on the 0.02-dex mass grid below 10^15.5")
        self.mass = 10.0 ** self.grid
        om, h, ns, s8, logf = (float(v) for v in theta)
        sigma8 = s8 / np.sqrt(om / 0.3)
        ob = ref.OMEGA_B_H2 / h ** 2
        power = ref._K ** (3.0 + ns) * ref.transfer_eh98(ref._K, om, h, ob) ** 2 / (2.0 * np.pi ** 2)
        boost = growth_enhancement(ref._K, om, 10.0 ** logf, 1.0 / (1.0 + self.z)) ** 2
        radius = np.concatenate([[8.0], (3.0 * self.mass / (4.0 * np.pi * ref.RHO_CRIT * om)) ** (1.0 / 3.0)])
        window = ref._tophat(radius[:, None] * ref._K[None, :]) ** 2
        variance = []
        for spectrum in (power, power * boost):
            integrand = spectrum[None, :] * window
            variance.append(np.sum(0.5 * (integrand[:, 1:] + integrand[:, :-1]) * np.diff(ref._LNK)[None, :], axis=1))
        norm = sigma8 * ref.growth_ratio(self.z, om) / np.sqrt(variance[0][0])     # sigma_8 is the LCDM value
        self.sigma_lcdm = np.sqrt(variance[0][1:]) * norm
        self.eps = np.sqrt(variance[1][1:]) * norm / self.sigma_lcdm - 1.0
        self.field = background_field(om, 10.0 ** logf, self.z)
        self.cumulative_lcdm = self._cumulative(self.sigma_lcdm)

    def _cumulative(self, sigma):
        om = float(self.theta[0])
        slope = -np.gradient(np.log(sigma), np.log(self.mass))
        dndlnm = ref.tinker08_multiplicity(sigma, om, self.z) * ref.RHO_CRIT * om / self.mass * slope
        steps = 0.5 * (dndlnm[1:] + dndlnm[:-1]) * np.log(10.0) * ref.MASS_STEP
        return np.concatenate([np.cumsum(steps[::-1])[::-1], [0.0]])

    def threshold_mass(self, screening):
        """log10 of the screening mass M_th in Msun/h."""
        log_m0, p, q = screening[:3]
        return log_m0 + p * (np.log10(self.field) + 5.0) + q * np.log10(self.theta[0] / 0.3)

    def ratio(self, screening):
        """B_ref at the thresholds for the screening numbers (log10 M_0, p, q, beta, A)."""
        screening = np.asarray(screening, dtype=np.float64).reshape(-1)
        if screening.size != N_SCREENING or not np.all(np.isfinite(screening)):
            raise ValueError("the screening numbers are (log10 M_0, p, q, beta, A)")
        x = self.grid - self.threshold_mass(screening)
        factor = screening[4] / (1.0 + 10.0 ** (screening[3] * x))
        cumulative = self._cumulative(self.sigma_lcdm * (1.0 + self.eps * factor))
        return cumulative[self.index] / self.cumulative_lcdm[self.index]


def reference_ratio(theta, z, log10m, screening):
    """B_ref(M | theta_5) at the thresholds ``log10m``."""
    return ReferenceTable(theta, z, log10m).ratio(screening)
