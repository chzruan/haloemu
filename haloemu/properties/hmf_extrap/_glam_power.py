r"""Vendored fallback for ``halocat.sigma`` (dormant since 2026-09-03).

The campaign's σ tables were built through halocat's uncommitted
IC-linear-power feature (``halocat/sigma.py`` + IC path helpers in
``halocat/config.py``). On 2026-09-03 that worktree was cleaned and the
feature moved into halocat's stash ("pre-cleanup worktree preservation"),
so this module carries a faithful port of exactly the pieces the
campaign needs. ``haloemu.properties.hmf_extrap.sigma`` prefers the
halocat implementation whenever it is importable and falls back here —
the feature was committed upstream as halocat ``7285c14`` (restored
byte-identically from that stash), so this file is dormant — it
re-activates only if halocat.sigma becomes unimportable again (see
``doc/halocat_requests.md`` item 1).

Algorithms are ported verbatim: the GLAM ``PMP2init.f90`` σ8 shape
integral with its low-k k³ branch and table-edge continuations, the
``Sn = σ8²/I8`` normalisation (×2π² to the standard convention), and
the mean-density mass ↔ radius mapping.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, replace

import numpy as np

RHO_CRIT_0 = 2.77536627e11          # (Msun/h) / (Mpc/h)^3
GLAM_SIGMA8_RADIUS = 8.0
GLAM_SIGMA8_K_MIN = 1.0e-5
GLAM_SIGMA8_LOW_K_SWITCH = 1.0e-4
GLAM_SIGMA8_K_MAX = 5.0e1
GLAM_NORMALIZATION_METHOD = \
    "PMP2init.f90:Sn=Sigma8^2/INTG(Ptophat,1e-5,50) [vendored]"

_FLOAT = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?"


def _float(text: str) -> float:
    return float(text.replace("D", "E").replace("d", "e"))


def _top_hat(x):
    """halocat's window (1e-3 series switch), kept for bit-faithfulness."""
    values = np.asarray(x, dtype=np.float64)
    flat = values.reshape(-1)
    result = np.empty_like(flat)
    small = np.abs(flat) < 1.0e-3
    xs = flat[small]
    result[small] = 1.0 - xs**2 / 10.0 + xs**4 / 280.0 - xs**6 / 15120.0
    xl = flat[~small]
    result[~small] = 3.0 * (np.sin(xl) - xl * np.cos(xl)) / xl**3
    return result.reshape(values.shape)


@dataclass
class LinearPowerSpectrum:
    """Drop-in for halocat's tabulated-spectrum record."""

    k: np.ndarray
    power: np.ndarray
    source_path: str
    config_path: str | None = None
    redshift: float | None = None
    omega_m: float | None = None
    sigma8_header: float | None = None
    sigma8_config: float | None = None
    box_size: float | None = None
    n_particles_1d: int | None = None
    n_grid_1d: int | None = None
    source_power_multiplier: float = 1.0
    glam_sn: float | None = None
    glam_sigma8_shape_integral: float | None = None
    normalization_method: str | None = None


def _read_power_header(path: str) -> dict:
    metadata: dict = {}
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            if not line.lstrip().startswith("#"):
                break
            if "Om_m" in line:
                match = re.search(rf"Om_m.*?=\s*({_FLOAT})", line)
                if match:
                    metadata["omega_m"] = _float(match.group(1))
            if "sigma8" in line and "at z" in line:
                match_z = re.search(rf"at\s+z\s*=\s*({_FLOAT})", line)
                match_s8 = re.search(rf"sigma8.*?=\s*({_FLOAT})", line)
                if match_z:
                    metadata["redshift"] = _float(match_z.group(1))
                if match_s8:
                    metadata["sigma8_header"] = _float(match_s8.group(1))
    return metadata


def _read_init_metadata(path: str) -> dict:
    patterns = {
        "box_size": re.compile(rf"^\s*Box\s*=\s*({_FLOAT})"),
        "n_particles_1d": re.compile(rf"^\s*Nrow\s*=\s*({_FLOAT})"),
        "n_grid_1d": re.compile(rf"^\s*Ngrid\s*=\s*({_FLOAT})"),
        "sigma8_config": re.compile(rf"^\s*sig8\s*=\s*({_FLOAT})"),
    }
    metadata: dict = {}
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            for key, pattern in patterns.items():
                match = pattern.search(line)
                if match:
                    value = _float(match.group(1))
                    metadata[key] = (int(value) if key.startswith("n_")
                                     else value)
                    break
    return metadata


def read_linear_power_spectrum(power_path: str, *,
                               config_path: str | None = None
                               ) -> LinearPowerSpectrum:
    power_path = os.path.abspath(os.fspath(power_path))
    if not os.path.isfile(power_path):
        raise FileNotFoundError(power_path)
    table = np.loadtxt(power_path, comments="#", dtype=np.float64)
    if table.ndim != 2 or table.shape[1] != 2:
        raise ValueError(f"{power_path}: expected a two-column table")
    metadata = _read_power_header(power_path)
    resolved = None
    if config_path is not None:
        resolved = os.path.abspath(os.fspath(config_path))
        if not os.path.isfile(resolved):
            raise FileNotFoundError(resolved)
        metadata.update(_read_init_metadata(resolved))
    return LinearPowerSpectrum(
        k=table[:, 0], power=table[:, 1], source_path=power_path,
        config_path=resolved, redshift=metadata.get("redshift"),
        omega_m=metadata.get("omega_m"),
        sigma8_header=metadata.get("sigma8_header"),
        sigma8_config=metadata.get("sigma8_config"),
        box_size=metadata.get("box_size"),
        n_particles_1d=metadata.get("n_particles_1d"),
        n_grid_1d=metadata.get("n_grid_1d"))


def glam_sigma8_shape_integral(k, power, *,
                               quadrature_order: int = 16) -> float:
    k = np.asarray(k, dtype=np.float64)
    power = np.asarray(power, dtype=np.float64)
    order = int(quadrature_order)
    table_boundaries = k[(k > GLAM_SIGMA8_LOW_K_SWITCH)
                         & (k < GLAM_SIGMA8_K_MAX)]
    high_start = max(float(k[-1]), GLAM_SIGMA8_LOW_K_SWITCH)
    if high_start < GLAM_SIGMA8_K_MAX:
        half_period = np.pi / GLAM_SIGMA8_RADIUS
        n_high = max(1, int(np.ceil((GLAM_SIGMA8_K_MAX - high_start)
                                    / half_period)))
        high_boundaries = np.linspace(high_start, GLAM_SIGMA8_K_MAX,
                                      n_high + 1)[1:-1]
    else:
        high_boundaries = np.empty(0, dtype=np.float64)
    boundaries = np.unique(np.concatenate((
        [GLAM_SIGMA8_LOW_K_SWITCH], table_boundaries, high_boundaries,
        [GLAM_SIGMA8_K_MAX])))
    nodes, weights = np.polynomial.legendre.leggauss(order)
    lower = boundaries[:-1, None]
    upper = boundaries[1:, None]
    samples = 0.5 * (lower + upper) + 0.5 * (upper - lower) * nodes
    sample_power = np.interp(samples.ravel(), k, power
                             ).reshape(samples.shape)
    below = samples < k[0]
    above = samples >= k[-1]
    sample_power[below] = power[0] * samples[below] / k[0]
    sample_power[above] = power[-1] * (k[-1] / samples[above]) ** 3
    window = _top_hat(GLAM_SIGMA8_RADIUS * samples)
    interval_integrals = 0.5 * (upper - lower) * np.sum(
        weights * samples**2 * sample_power * window**2, axis=1,
        keepdims=True)
    low_k_integral = (GLAM_SIGMA8_LOW_K_SWITCH**4
                      - GLAM_SIGMA8_K_MIN**4) / 4.0
    result = float(low_k_integral + np.sum(interval_integrals))
    if not np.isfinite(result) or result <= 0.0:
        raise FloatingPointError("GLAM sigma8 shape integral invalid")
    return result


def normalize_glam_ic_power(
        spectrum: LinearPowerSpectrum) -> LinearPowerSpectrum:
    if spectrum.sigma8_config is None:
        raise ValueError("sigma8_config is required for normalisation")
    if spectrum.normalization_method is not None:
        raise ValueError("spectrum already normalised")
    target = float(spectrum.sigma8_config)
    shape_integral = glam_sigma8_shape_integral(spectrum.k,
                                                spectrum.power)
    sn = target**2 / shape_integral
    multiplier = 2.0 * np.pi**2 * sn
    return replace(spectrum, power=spectrum.power * multiplier,
                   source_power_multiplier=multiplier, glam_sn=sn,
                   glam_sigma8_shape_integral=shape_integral,
                   normalization_method=GLAM_NORMALIZATION_METHOD)


def radius_from_mass(mass, omega_m: float):
    masses = np.asarray(mass, dtype=np.float64)
    rho_m = RHO_CRIT_0 * float(omega_m)
    result = (3.0 * masses / (4.0 * np.pi * rho_m)) ** (1.0 / 3.0)
    return float(result) if result.ndim == 0 else result


def sigma_r(radius, k, power):
    """Top-hat σ(R) over the table support (σ8 diagnostic only)."""
    radii = np.atleast_1d(np.asarray(radius, dtype=np.float64))
    k = np.asarray(k, dtype=np.float64)
    window = _top_hat(radii[:, None] * k[None, :])
    integrand = k[None, :] ** 3 * power[None, :] * window**2
    dlnk = np.diff(np.log(k))
    sigma2 = np.sum(0.5 * (integrand[:, 1:] + integrand[:, :-1])
                    * dlnk[None, :], axis=1) / (2.0 * np.pi**2)
    out = np.sqrt(sigma2)
    return float(out[0]) if np.ndim(radius) == 0 else out
