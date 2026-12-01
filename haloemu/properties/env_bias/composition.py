"""Mass-bin bias from the registered cumulative-bias and HMF artifacts.

The identity b_[lo,hi] = (n_lo*b_lo - n_hi*b_hi)/(n_lo - n_hi)
implements the number-weighted average over a bin without a quadrature or a
bin-centre substitution. HMF shape is held fixed, as in the b_diff recipe.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from .data import E1_ZERO_CROSSING_BIN, MASS_EDGES, N_MASS


def _edge_covariance(artifact, theta, edges, central):
    """Delta-method covariance through the same guarded mass interpolator.

    Registry.predict_mass supplies the central curve. The existing mass
    interface does not return covariance; finite differences of its exact
    interpolation/continuation map propagate the registered grid covariance.
    This does not add an unmeasured uncertainty for the empirical tail.
    """
    from haloemu.properties.bias_cumulative.extrapolate import predict_with_extrapolation

    curve = np.asarray(artifact.predict(theta))[0]
    covariance = np.asarray(artifact.predict_cov(theta))[0]
    proxy = SimpleNamespace(thresholds=artifact.thresholds,
                            theta_keys=artifact.theta_keys, meta=artifact.meta)

    def evaluate(values):
        proxy.predict = lambda _: values[None]
        return predict_with_extrapolation(proxy, theta, edges)

    np.testing.assert_allclose(evaluate(curve), central, rtol=1e-10, atol=1e-12)
    jacobian = np.empty((len(edges), len(curve)))
    for j in range(len(curve)):
        step = 1e-5 * max(1.0, abs(curve[j]))
        plus, minus = curve.copy(), curve.copy()
        plus[j] += step
        minus[j] -= step
        jacobian[:, j] = (evaluate(plus) - evaluate(minus)) / (2 * step)
    return jacobian @ covariance @ jacobian.T


def mass_bin_bias(registry, theta, *, gravity="LCDM", redshift=0.25):
    """Use the public b_cum mass route, preserving unsupported bins as NaN."""
    from haloemu.properties.bias_cumulative.extrapolate import max_extrapolated_log10m
    from haloemu.properties.bias_differential.nbar import nbar_from_hmf_artifact

    bias = registry.load("b_cum", gravity, redshift)
    hmf = registry.load("hmf", gravity, redshift)
    maximum = min(max_extrapolated_log10m(bias.theta_keys, max(bias.thresholds)),
                  max(hmf.coord) + 0.5)
    edges = np.asarray(MASS_EDGES)
    supported = edges[1:] <= maximum + 1e-12
    last = int(np.flatnonzero(supported)[-1]) + 1
    active_edges = edges[:last + 1]
    bcum = np.asarray(registry.predict_mass(
        "b_cum", gravity, redshift, theta, active_edges, extrapolate=True))
    abundance = nbar_from_hmf_artifact(hmf, theta, active_edges)
    counts = abundance[:-1] - abundance[1:]
    if np.any(counts <= 0) or not np.isfinite(bcum).all():
        raise ValueError("non-positive bin abundance or invalid cumulative bias")
    weights = np.zeros((last, last + 1))
    idx = np.arange(last)
    weights[idx, idx] = abundance[:-1] / counts
    weights[idx, idx + 1] = -abundance[1:] / counts
    covariance_edges = _edge_covariance(bias, theta, active_edges, bcum)
    mean = np.full(N_MASS, np.nan)
    covariance = np.full((N_MASS, N_MASS), np.nan)
    mean[:last] = weights @ bcum
    covariance[:last, :last] = weights @ covariance_edges @ weights.T
    return {
        "mean": mean, "covariance": covariance,
        "variance": np.diag(covariance), "supported": supported,
        "method": "HMF-number-weighted cumulative edge difference: (n_lo*b_lo-n_hi*b_hi)/(n_lo-n_hi)",
        "route": 'Registry.predict_mass("b_cum", gravity, redshift, theta, edges)',
        "uncertainty": "registered b_cum grid covariance through mass interpolation and edge difference; HMF shape held fixed",
        "omitted_uncertainty": "HMF shape, empirical bias-continuation model, and cross-property covariance",
        "unsupported_reason": f"complete bin edges must be <= log10M {maximum:g}; no clamping or extension of support",
        "dependencies": [{"property": prop, "gravity": gravity, "redshift": redshift,
                          "sha256": registry.entry(prop, gravity, redshift)["sha256"]}
                         for prop in ("b_cum", "hmf")],
    }


def composition_comparison(ratio_mean, ratio_variance, anchor, mass_bias):
    """Independent-property delta-method propagation; signed absolute residuals."""
    rho = np.asarray(ratio_mean).reshape(N_MASS, 4)
    rho_var = np.asarray(ratio_variance).reshape(N_MASS, 4)
    bias = np.asarray(mass_bias["mean"])[:, None]
    bias_var = np.asarray(mass_bias["variance"])[:, None]
    predicted = rho * bias
    variance = bias ** 2 * rho_var + rho ** 2 * bias_var
    measured, measured_err = np.asarray(anchor["b_q"]), np.asarray(anchor["b_q_err"])
    combined = np.sqrt(variance + measured_err ** 2)
    residual = predicted - measured
    # A five-SEM distance from zero is fixed before looking at predictions.
    # E1 where its bias crosses zero (log10M~13.4; bin 3 of the old nine-bin
    # grid, bin 4 of the current one) is excluded explicitly, per the handoff.
    fractional_safe = abs(measured) > 5 * measured_err
    fractional_safe[E1_ZERO_CROSSING_BIN, 0] = False
    fractional = np.divide(residual, measured, out=np.full_like(residual, np.nan),
                           where=fractional_safe)
    return {"mass_bias": mass_bias, "prediction": predicted, "variance": variance,
            "measurement": measured, "measurement_error": measured_err,
            "combined_error": combined, "residual": residual,
            "z": residual / combined, "fractional_residual": fractional,
            "fractional_safe": fractional_safe,
            "pass_1sigma": abs(residual) <= combined,
            "pass_3sigma": abs(residual) <= 3 * combined,
            "uncertainty_assumption": "ratio and mass-only emulator errors independent; first-order product propagation"}
