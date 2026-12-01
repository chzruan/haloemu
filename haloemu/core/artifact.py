"""What a registered artifact must provide — declared, not implied.

The suite grew a zoo of artifact classes with quietly divergent
signatures: ``xi_mm`` took ``seed_debias`` and ``pk_mm`` did not, so the
same ``Registry.predict(..., seed_debias=False)`` call worked for one
gravity and raised ``TypeError`` for the other. Nothing said what an
artifact *is*, so nothing could check it.

Two contracts, because the zoo genuinely has two shapes:

:class:`Artifact`
    What every registered artifact provides: ``theta_keys``, ``meta``, and
    ``save``. This is what the registry itself relies on.

:class:`CurveArtifact`
    The θ → curve contract that consumers program against: a ``coord``
    grid with a ``coord_name``, and
    ``predict(theta, *, return_var=False, seed_debias=None)``. Artifacts
    whose output is not a single curve on a coordinate grid — the
    exclusion templates, the count-gate — satisfy :class:`Artifact` only,
    and say so.

``seed_debias`` is accepted by every curve artifact so callers need not
know which ones carry a frozen-seed block. Where a block exists it is
honoured; where none exists the flag is inert. ``test_registry.py``'s
conformance test asserts both halves, so "inert" can never quietly become
"ignored while a block exists".
"""

from __future__ import annotations

import pickle
from typing import Protocol, runtime_checkable

import numpy as np


class ArtifactIO:
    """Pickle persistence, defined once instead of five times.

    ``SavedEmulator``, ``PeakHeightEmulator``, ``XiABSmallREmulator``,
    ``VelMomentEmulator`` and ``VelMomentBoostEmulator`` each carried an
    identical copy of these two methods. Mixing this in changes only the
    class bases, which pickles do not record — existing artifacts load
    unchanged.
    """

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)


class ComposedArtifactMixin:
    """Shared frozen-base lookup for seed-paired composed artifacts.

    Existing concrete class names remain the pickle boundary; this mixin
    consolidates the common theta projection and exactly-once frozen-seed
    call without migrating registered artifacts.
    """

    def _frozen_base(self, theta, method="predict", *args, **kwargs):
        from . import debias

        rows = np.atleast_2d(np.asarray(theta, dtype=np.float64))
        if rows.ndim != 2 or rows.shape[1] != len(self.theta_keys):
            raise ValueError(
                f"theta must have shape (n, {len(self.theta_keys)})"
            )
        cols = [self.theta_keys.index(key) for key in self.base_theta_keys]
        return np.asarray(debias.call_frozen_seed(
            self.base_artifact, method, rows[:, cols], *args, **kwargs))


@runtime_checkable
class Artifact(Protocol):
    """The minimum the registry needs from a persisted artifact."""

    #: raw-θ column names, in the order ``predict`` expects them
    theta_keys: tuple
    #: provenance; the registry merges ``meta.json`` over this at load
    meta: dict

    def save(self, path) -> None: ...


@runtime_checkable
class CurveArtifact(Artifact, Protocol):
    """An artifact that maps raw θ to a curve on a coordinate grid."""

    #: output coordinate grid (log10M thresholds, r, k, …)
    coord: np.ndarray
    #: what ``coord`` means: "log10M" | "r" | "k" | …
    coord_name: str

    def predict(self, theta, *, return_var: bool = False,
                seed_debias: bool | None = None): ...

    def predict_cov(self, theta, *, seed_debias: bool | None = None): ...


def accepts_seed_debias(artifact) -> bool:
    """Whether ``artifact.predict`` takes the ``seed_debias`` keyword."""
    from .debias import _accepts_seed_debias
    fn = getattr(artifact, "predict", None)
    return fn is not None and _accepts_seed_debias(fn)
