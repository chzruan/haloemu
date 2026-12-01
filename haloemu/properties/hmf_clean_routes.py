"""Explicit cleaning routes for isolated, bounded HMF candidate registries.

Historical raw routers remain embedded and explicitly reachable. Cleaned
predictions never delegate to their incompatible fine-grid extrapolation legs.
This class does not register a release or validate non-HMF consumers.
"""
from __future__ import annotations

import numpy as np

from haloemu.core.artifact import ArtifactIO
from haloemu.core.theta import as_matrix, normalize


class HMFBracketRouter(ArtifactIO):
    """Strict/exact bounded candidates with explicit historical raw access."""

    def __init__(self, *, strict_artifact, exact_artifact, raw_artifact, meta):
        self.strict = strict_artifact
        self.exact = exact_artifact
        self.raw = raw_artifact
        self.meta = dict(meta)
        self.meta.setdefault('default_cleaning', 'strict')
        self.meta.setdefault('cleaning', 'strict')
        self.meta.setdefault('bounded_log10M_upper_inclusive', 15.5)
        self.meta.setdefault('historical_extrapolation_cleaning', 'raw')
        self.meta.setdefault('historical_extrapolation_log10M_ceiling', 16.5)
        self.meta.setdefault('release_status', 'unresolved')
        self.coord = np.asarray(strict_artifact.coord, dtype=float).copy()
        self.coord_name = 'log10M'
        self.theta_keys = tuple(strict_artifact.theta_keys)
        self.x_mean = np.asarray(strict_artifact.x_mean, dtype=float).copy()
        self.x_std = np.asarray(strict_artifact.x_std, dtype=float).copy()
        self._verify_contract()

    @property
    def thresholds(self):
        return self.coord

    @property
    def base_artifact(self):
        """Expose the ordinary composed base to the existing registry audit."""
        return getattr(self.strict, 'base_artifact', None)

    def _verify_contract(self):
        if self.meta.get('bounded_log10M_upper_inclusive') != 15.5:
            raise ValueError('cleaned HMF metadata cannot change the bounded mass ceiling')
        if self.meta.get('cleaning') != 'strict':
            raise ValueError('router metadata cannot relabel its strict component')
        if self.meta.get('historical_extrapolation_cleaning') != 'raw':
            raise ValueError('historical extrapolation provenance must remain raw')
        if self.meta.get('historical_extrapolation_log10M_ceiling') != 16.5:
            raise ValueError('historical extrapolation mass ceiling must remain 16.5')
        if self.meta.get('default_cleaning') not in ('strict', 'exact', 'raw'):
            raise ValueError('unknown default cleaning bracket')
        for label, art in [('strict', self.strict), ('exact', self.exact)]:
            info = getattr(art, 'meta', {})
            if info.get('cleaning') != label or info.get('bracket', label) != label:
                raise ValueError(f'{label} component cleaning provenance mismatch')
            if not np.array_equal(art.coord, self.coord) or tuple(art.theta_keys) != self.theta_keys:
                raise ValueError('component mass or theta schemas differ')
            for key in ('gravity', 'redshift', 'targets_sha256', 'compact_sha256', 'rule_sha256'):
                if info.get(key) != self.strict.meta.get(key):
                    raise ValueError(f'component {key} identities differ')
            if info.get('estimator', {}).get('log10M_upper_inclusive') != 15.5:
                raise ValueError('cleaned component estimator is not bounded at 15.5')
            bounds = np.asarray(info.get('theta_bounds'), dtype=float)
            if bounds.shape != (2, len(self.theta_keys)) or not np.isfinite(bounds).all():
                raise ValueError('cleaned component must declare its original parameter domain')
            if not np.array_equal(bounds, np.asarray(self.strict.meta['theta_bounds'])):
                raise ValueError('strict/exact parameter domains differ')
        if tuple(self.raw.theta_keys) != self.theta_keys or not np.array_equal(self.raw.coord, self.coord):
            raise ValueError('historical raw and cleaned coordinate contracts differ')
        raw_label = getattr(self.raw, 'meta', {}).get('cleaning', 'raw')
        if raw_label != 'raw':
            raise ValueError('historical raw component has incompatible cleaning provenance')

    def bind_registry(self, registry):
        # Registry overlays JSON metadata before invoking this hook.
        self._verify_contract()

    def _select(self, theta, cleaning, route):
        self._verify_contract()
        label = self.meta['default_cleaning'] if cleaning is None else cleaning
        if label not in ('strict', 'exact', 'raw'):
            raise ValueError("cleaning must be 'strict', 'exact', or explicit 'raw'")
        art = getattr(self, label)
        if label != 'raw':
            if route not in (None, 'legacy', 'coarse'):
                raise ValueError(f'{label} HMF supports only the bounded coarse route; raw extrapolation is incompatible')
            x = as_matrix(theta, self.theta_keys)
            bounds = np.asarray(art.meta['theta_bounds'])
            if not np.isfinite(x).all() or np.any(x < bounds[0] - 1.e-12) or np.any(x > bounds[1] + 1.e-12):
                raise ValueError('theta outside the existing legacy HMF parameter domain')
        return label, art

    def predict(self, theta, *, cleaning=None, route=None, return_var=False,
                seed_debias=None):
        label, art = self._select(theta, cleaning, route)
        kwargs = {'return_var': return_var, 'seed_debias': seed_debias}
        if label == 'raw':
            kwargs['route'] = route
        return art.predict(normalize(theta, self.theta_keys), **kwargs)

    def predict_cov(self, theta, *, cleaning=None, route=None, seed_debias=None):
        label, art = self._select(theta, cleaning, route)
        kwargs = {'seed_debias': seed_debias}
        if label == 'raw':
            kwargs['route'] = route
        return art.predict_cov(normalize(theta, self.theta_keys), **kwargs)

    def _curves(self, theta, cleaning, route):
        from scipy.interpolate import PchipInterpolator
        label, art = self._select(theta, cleaning, route)
        if label == 'raw':
            raise ValueError('bounded cleaned interpolation requires strict or exact cleaning')
        values = np.atleast_2d(art.predict(normalize(theta, self.theta_keys)))
        if not np.isfinite(values).all() or np.any(values <= 0) or np.any(np.diff(values, axis=1) >= 0):
            raise ValueError('HMF curve must be finite, positive and strictly decreasing')
        return [PchipInterpolator(self.coord, np.log(row), extrapolate=False) for row in values]

    def predict_mass(self, theta, log10M, *, extrapolate=None, cleaning=None, route=None):
        label, art = self._select(theta, cleaning, route)
        if label == 'raw':
            return art.predict_mass(normalize(theta, self.theta_keys), log10M,
                                    extrapolate=True if extrapolate is None else extrapolate, route=route)
        if extrapolate:
            raise ValueError(f'{label} HMF does not support extrapolate=True; use its retained native support')
        mass = np.atleast_1d(np.asarray(log10M, dtype=float))
        if mass.ndim != 1 or not np.isfinite(mass).all():
            raise ValueError('log10M must be a finite one-dimensional array')
        if np.any(mass < self.coord[0]-1.e-12) or np.any(mass > self.coord[-1]+1.e-12):
            raise ValueError(f'{label} HMF mass outside retained support [{self.coord[0]}, {self.coord[-1]}]')
        # Snap only the <=1e-12 endpoint roundoff admitted above, never a tail.
        mass = np.clip(mass, self.coord[0], self.coord[-1])
        out = np.stack([np.exp(fn(mass)) for fn in self._curves(theta, label, route)])
        return out[0] if np.ndim(normalize(theta, self.theta_keys)) == 1 else out

    def mass_from_abundance(self, theta, abundance, *, cleaning=None, route=None):
        """Invert the served log-PCHIP only within the retained native range."""
        from scipy.optimize import brentq
        density = np.atleast_1d(np.asarray(abundance, dtype=float))
        if density.ndim != 1 or not np.isfinite(density).all() or np.any(density <= 0):
            raise ValueError('abundance must be a finite positive one-dimensional array')
        result = []
        for fn in self._curves(theta, cleaning, route):
            low, high = fn(self.coord[-1]), fn(self.coord[0])
            target = np.log(density)
            if np.any(target < low-1.e-12) or np.any(target > high+1.e-12):
                raise ValueError('abundance outside the retained HMF range')
            result.append([brentq(lambda x: float(fn(x)-n), self.coord[0], self.coord[-1], xtol=1.e-12)
                           for n in np.clip(target, low, high)])
        out = np.asarray(result)
        return out[0] if np.ndim(normalize(theta, self.theta_keys)) == 1 else out
