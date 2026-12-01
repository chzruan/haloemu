"""Strict HMF serving with preserved historical raw routes for explicit replay."""
from __future__ import annotations

import copy
import numpy as np

from haloemu.core.theta import as_matrix
from haloemu.properties.hmf_clean_routes import HMFBracketRouter


class HMFStrictRouter(HMFBracketRouter):
    """Serve the strict fit by default without loading an exact-sensitivity fit.

    The inherited numerical interface supplies bounded interpolation and
    inversion. Historical routes require ``cleaning='raw'`` explicitly.
    """

    def __init__(self, *, strict_artifact, raw_artifact, meta):
        self.strict = strict_artifact
        self.raw = raw_artifact
        self.meta = dict(meta)
        self.meta.setdefault('default_cleaning', 'strict')
        self.meta.setdefault('default_route', 'strict')
        self.meta.setdefault('cleaning', 'strict')
        self.meta.setdefault('bounded_log10M_upper_inclusive', 15.5)
        self.meta.setdefault('historical_extrapolation_cleaning', 'raw')
        self.meta.setdefault('historical_extrapolation_log10M_ceiling', 16.5)
        self.coord = np.asarray(strict_artifact.coord, dtype=float).copy()
        self.coord_name = 'log10M'
        self.theta_keys = tuple(strict_artifact.theta_keys)
        self.x_mean = np.asarray(strict_artifact.x_mean, dtype=float).copy()
        self.x_std = np.asarray(strict_artifact.x_std, dtype=float).copy()
        self._contract_meta = copy.deepcopy(self.meta)
        self._verify_contract()

    def __setstate__(self, state):
        self.__dict__.update(state)
        # Capture the hashed pickle metadata BEFORE Registry overlays JSON.
        # This also protects artifacts written before this guard existed.
        self._contract_meta = copy.deepcopy(state['meta'])

    def described_routes(self):
        """Clarify the histogram ceiling versus arbitrary-mass serving range."""
        routes = copy.deepcopy(self._contract_meta.get('routes'))
        if isinstance(routes, dict):
            for spec in routes.values():
                if isinstance(spec, dict) and 'ceiling' in spec:
                    spec['histogram_ceiling'] = spec.pop('ceiling')
            if isinstance(routes.get('raw-extrap'), dict):
                routes['raw-extrap']['served_log10M'] = [11.0, 16.0]
        return routes

    def pinned_historical_raw(self, pinned_sha256):
        """Historical recipe ingredient, identified by its original file pin."""
        from haloemu.registry import ArtifactIntegrityError
        self._verify_contract()
        source = self._contract_meta.get('components', {}).get('historical_raw', {})
        if (not pinned_sha256 or source.get('sha256') != pinned_sha256
                or source.get('default_route') != 'legacy'
                or self.raw.meta.get('default_route') != 'legacy'):
            raise ArtifactIntegrityError('historical HMF component does not match the recipe pin/legacy route')
        return self.raw

    def _verify_contract(self):
        if (self.meta.get('cleaning') != 'strict'
                or self.meta.get('bracket') != 'strict'
                or self.meta.get('default_cleaning') != 'strict'
                or self.meta.get('default_route') != 'strict'):
            raise ValueError('the adopted HMF default must retain strict provenance')
        if self.meta.get('bounded_log10M_upper_inclusive') != 15.5:
            raise ValueError('strict HMF cannot change its bounded mass ceiling')
        if (self.meta.get('historical_extrapolation_cleaning') != 'raw'
                or self.meta.get('historical_extrapolation_log10M_ceiling') != 16.5):
            raise ValueError('historical extrapolation must retain its raw 16.5-ceiling provenance')
        info = self.strict.meta
        if info.get('cleaning') != 'strict' or info.get('bracket') != 'strict':
            raise ValueError('the served HMF fit must use strict targets')
        if info.get('estimator', {}).get('log10M_upper_inclusive') != 15.5:
            raise ValueError('strict component estimator must be bounded at 15.5')
        for key in ('gravity', 'redshift', 'targets_sha256', 'compact_sha256',
                    'rule_sha256', 'design_sha256', 'quantity', 'estimator'):
            if self.meta.get(key) != info.get(key):
                raise ValueError(f'strict HMF metadata {key} differs from its component')
        for key in ('release_status', 'available_cleanings', 'components', 'accuracy'):
            if self.meta.get(key) != self._contract_meta.get(key):
                raise ValueError(f'strict HMF metadata {key} differs from its recorded contract')
        if (self.meta.get('routes') != self._contract_meta.get('routes')
                and self.meta.get('routes') != self.described_routes()):
            raise ValueError('strict HMF route descriptions differ from their recorded contract')
        bounds = np.asarray(info.get('theta_bounds'), dtype=float)
        if bounds.shape != (2, len(self.theta_keys)) or not np.isfinite(bounds).all():
            raise ValueError('strict HMF must retain its original parameter domain')
        if not np.array_equal(np.asarray(self.meta.get('theta_bounds')), bounds):
            raise ValueError('strict HMF metadata cannot change its parameter domain')
        for art in (self.strict, self.raw):
            if tuple(art.theta_keys) != self.theta_keys or not np.array_equal(art.coord, self.coord):
                raise ValueError('strict and historical HMF coordinate schemas differ')
        if self.raw.meta.get('cleaning', 'raw') != 'raw':
            raise ValueError('historical HMF routes must retain raw provenance')

    def _select(self, theta, cleaning, route):
        self._verify_contract()
        label = 'strict' if cleaning is None else cleaning
        if label not in ('strict', 'raw'):
            raise ValueError("HMF serves strict by default; only explicit cleaning='raw' is retained for historical replay")
        if label == 'strict':
            if route not in (None, 'strict', 'coarse'):
                raise ValueError("strict HMF supports its bounded coarse route; historical routes require cleaning='raw'")
            x = as_matrix(theta, self.theta_keys)
            bounds = np.asarray(self.strict.meta['theta_bounds'])
            if not np.isfinite(x).all() or np.any(x < bounds[0] - 1.e-12) or np.any(x > bounds[1] + 1.e-12):
                raise ValueError('theta outside the existing strict HMF parameter domain')
        elif route not in (None, 'legacy', 'extrap'):
            raise ValueError("historical raw HMF route must be 'legacy' or 'extrap'")
        return label, getattr(self, label)
