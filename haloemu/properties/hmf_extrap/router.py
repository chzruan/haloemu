r"""HMFRoutedEmulator — the ``hmf`` serving router (default: extrap).

2026-09-03 user decision: the new across-design HMF emulators become
the DEFAULT behind ``reg.predict("hmf", ...)``; the released 2026-06
emulator is kept as an option. This artifact replaces the pickle at
``artifacts/hmf/<gravity>/z<z>/`` and carries BOTH:

- ``route="extrap"`` (default): the hmf_extrap emulator evaluated on
  the LEGACY coordinate grid (the old artifact's n(>M) left edges), so
  every existing consumer keeps its coordinate contract. ΛCDM is the
  direct log-PCA emulator; fRn1 composes it with the seed-paired boost.
  ``predict_mass`` additionally serves arbitrary masses on the full
  11–16 product grid.
- ``route="legacy"``: the embedded pre-promotion artifact, bit-for-bit
  (its pickle bytes live inside this one; its original sha256 is in
  ``meta["legacy_sha256"]``).

Values change at the default route by design (sub-per-cent inside
12.5–14.7 against held-out fiducials; see the promotion evidence in
``meta``); the promotion campaign re-pins every dependent manifest
entry and records the prediction-snapshot diff.
"""

from __future__ import annotations

import numpy as np

from haloemu.core import memo
from haloemu.core.artifact import ArtifactIO


class HMFRoutedEmulator(ArtifactIO):
    """CurveArtifact serving n(>M) on the legacy grid, routed."""

    def __init__(self, *, legacy_artifact, extrap_lcdm,
                 extrap_boost=None, meta: dict):
        self.legacy = legacy_artifact
        self.extrap_lcdm = extrap_lcdm
        self.extrap_boost = extrap_boost
        self.coord = np.asarray(legacy_artifact.coord,
                                dtype=np.float64).copy()
        self.coord_name = "log10M"
        self.theta_keys = tuple(legacy_artifact.theta_keys)
        source = extrap_boost if extrap_boost is not None \
            else extrap_lcdm
        if tuple(source.theta_keys) != self.theta_keys:
            raise ValueError("legacy/extrap theta schemas disagree")
        self.x_mean = np.asarray(source.x_mean, dtype=np.float64)
        self.x_std = np.asarray(source.x_std, dtype=np.float64)
        self.meta = dict(meta)
        self.meta.setdefault("default_route", "extrap")
        # legacy left edges must sit exactly on the product grid
        step = float(extrap_lcdm.coord[1] - extrap_lcdm.coord[0])
        idx = np.round((self.coord - extrap_lcdm.coord[0])
                       / step).astype(int)
        if not np.allclose(extrap_lcdm.coord[idx], self.coord,
                           atol=1e-9):
            raise ValueError("legacy grid is not a subset of the "
                             "extrap product grid")
        if extrap_boost is not None and not np.array_equal(
                np.asarray(extrap_boost.coord),
                np.asarray(extrap_lcdm.coord)):
            raise ValueError("boost and LCDM extrap grids differ")
        self._idx = idx

    # -- routing -----------------------------------------------------------

    def _resolve_route(self, route):
        resolved = self.meta.get("default_route", "extrap") \
            if route is None else route
        if resolved not in ("extrap", "legacy"):
            raise ValueError(
                f"unknown hmf route {route!r}; use 'extrap' (new "
                "default) or 'legacy' (pre-2026-09 emulator)")
        return resolved

    def _extrap_full(self, theta, *, return_var: bool):
        """Extrap-route n(>M) (and variance) on the FULL product grid."""
        from haloemu.core.theta import as_matrix

        x = as_matrix(theta, self.theta_keys)
        theta4 = x[:, :4]
        if return_var:
            n_l, v_l = self.extrap_lcdm.predict(theta4,
                                                return_var=True)
        else:
            n_l = self.extrap_lcdm.predict(theta4)
            v_l = None
        if self.extrap_boost is None:
            return (n_l, v_l)
        if return_var:
            b, v_b = self.extrap_boost.predict(x, return_var=True)
        else:
            b = self.extrap_boost.predict(x)
            v_b = None
        n = n_l * b
        if not return_var:
            return (n, None)
        # independent-factor propagation (approximate, like the legacy
        # MG-boost composition): var(n)/n^2 = var_l/n_l^2 + var_b/b^2
        with np.errstate(divide="ignore", invalid="ignore"):
            var = n**2 * (v_l / np.clip(n_l, 1e-300, None)**2
                          + v_b / np.clip(b, 1e-300, None)**2)
        return (n, var)

    @memo.memoized
    def predict(self, theta, *, return_var: bool = False,
                seed_debias: bool | None = None, route: str | None = None):
        """n(>M) on the legacy grid. ``route``: extrap (default)|legacy.

        ``seed_debias`` is honoured by the legacy artifact where it
        carries a block and is inert on the extrap route (the new
        emulators carry none) — the CurveArtifact contract.
        """
        resolved = self._resolve_route(route)
        if resolved == "legacy":
            return self.legacy.predict(theta, return_var=return_var,
                                       seed_debias=seed_debias)
        n, var = self._extrap_full(theta, return_var=return_var)
        if return_var:
            return n[..., self._idx], var[..., self._idx]
        return n[..., self._idx]

    def predict_cov(self, theta, *, seed_debias: bool | None = None,
                    route: str | None = None):
        """Cross-column predictive covariance ``(m, Nc, Nc)`` on the
        legacy grid — the other half of the CurveArtifact contract.

        Extrap route: the ΛCDM leg's covariance; for fRn1 the same
        independent-factor composition as ``predict(return_var=True)``
        (``diag(b) Cov_L diag(b) + diag(n_L) Cov_B diag(n_L)``), so the
        diagonal equals the variance ``predict`` returns.  Legacy route:
        the embedded artifact's own ``predict_cov``.
        """
        from haloemu.core.theta import as_matrix

        resolved = self._resolve_route(route)
        if resolved == "legacy":
            return self.legacy.predict_cov(theta, seed_debias=seed_debias)
        x = as_matrix(theta, self.theta_keys)
        theta4 = x[:, :4]
        cov = np.asarray(self.extrap_lcdm.predict_cov(theta4))
        if self.extrap_boost is not None:
            n_l = np.asarray(self.extrap_lcdm.predict(theta4))
            b = np.asarray(self.extrap_boost.predict(x))
            cov_b = np.asarray(self.extrap_boost.predict_cov(x))
            cov = (cov * b[:, :, None] * b[:, None, :]
                   + cov_b * n_l[:, :, None] * n_l[:, None, :])
        return cov[:, self._idx[:, None], self._idx[None, :]]

    def predict_mass(self, theta, log10M, *, extrapolate: bool = True,
                     route: str | None = None):
        """n(>M) at arbitrary masses on the 11–16 product grid.

        Only the extrap route serves this (the legacy artifact never
        did); requests outside the product grid raise (``extrapolate``
        is accepted for the registry's signature and has no effect —
        there is no continuation beyond the grid).  A single θ (vector
        or mapping) returns ``(n_mass,)``; a batch returns ``(m, n_mass)``.
        """
        from haloemu.core.theta import normalize
        from haloemu.registry import MassPredictionNotSupportedError

        resolved = self._resolve_route(route)
        if resolved == "legacy":
            raise MassPredictionNotSupportedError(
                "the legacy hmf artifact does not serve predict_mass; "
                "use route='extrap'")
        lg = np.asarray(log10M, dtype=np.float64)
        grid = np.asarray(self.extrap_lcdm.coord)
        if np.any(lg < grid[0] - 1e-9) or np.any(lg > grid[-1] + 1e-9):
            raise ValueError(
                f"log10M outside the served grid [{grid[0]:g}, "
                f"{grid[-1]:g}]")
        # one θ = a (d,) vector or one mapping; a list of mappings is a
        # batch (normalize returns (m, d) for it), not a 1-D object array
        single = np.ndim(normalize(theta, self.theta_keys)) == 1
        n, _ = self._extrap_full(theta, return_var=False)
        ln_n = np.log(np.clip(np.atleast_2d(n), 1e-300, None))
        out = np.exp(np.stack([np.interp(lg, grid, row)
                               for row in ln_n]))
        return out[0] if single else out
