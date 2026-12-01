"""Property-plugin ABCs: trained (has weights) vs derived (a recipe).

The suite distinguishes two kinds of property. The registry treats them
uniformly at ``predict()`` time, but their lifecycles differ:

- :class:`TrainedProperty` — assemble a training set from halocat, fit a
  GP-backed artifact, persist weights. Has LOO / ablation / acceptance
  metrics. Its manifest dependencies are **train-time data deps** (upstream
  measurement changed ⇒ retrain).
- :class:`DerivedProperty` — no weights: a deterministic recipe over other
  registry artifacts (and possibly **external** models, e.g. freyja's HMF
  emulator supplying n̄ for ``b_diff``). Its manifest dependencies are
  **predict-time recipe deps** (upstream artifact changed ⇒ re-pin +
  re-validate). ``haloemu train`` refuses derived properties.

Instances are bound to ``(gravity, redshift)`` at construction, so baselines
and ν-computations get z/gravity without threading them through every method.
Baselines are gravity-conditional: GR-flavored baselines (peak-height b(ν),
Sheth-Tormen, linear P(k)) are disabled for fRn1 until an MG-aware variant is
validated.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class PropertyPlugin(ABC):
    """Common base: a property plugin bound to one (gravity, redshift) key."""

    #: registry key segment, e.g. ``"b_cum"``
    name: str = ""

    def __init__(self, gravity: str, redshift: float):
        self.gravity = str(gravity)
        self.redshift = float(redshift)

    def __repr__(self):
        return (f"{type(self).__name__}(name={self.name!r}, "
                f"gravity={self.gravity!r}, z={self.redshift:g})")


class TrainedProperty(PropertyPlugin):
    """A property with trained weights: assemble → build → artifact."""

    #: output coordinate name: "log10M" | "r" | "k"
    coord_name: str = ""
    #: representation tag: "peak-height" | "log-pca" | "pca" | ...
    representation: str = ""
    #: upstream halocat products (TRAIN-time data deps), e.g. ("xi_AB",)
    train_depends: tuple = ()

    @abstractmethod
    def assemble(self, imodels, iboxes, **kw):
        """Build the cleaned training bundle.

        A thin wrap of the halocat ``assemble_*`` adapter that must pass
        provenance through: the bundle carries ``theta``/``Xn``/``Y``/``Yerr``,
        the output ``coord`` grid, ``theta_keys``, and ``meta`` including the
        upstream ``cache_key`` and any cleaning/drop policy applied.
        """

    @abstractmethod
    def build(self, bundle, **hyper):
        """Fit on the bundle; return an artifact exposing
        ``predict(theta)`` / ``predict_cov(theta)`` / ``save(path)``."""

    def validate(self, artifact, bundle) -> dict:
        """Acceptance-gate metrics recorded in the manifest (default: none)."""
        return {}

    def baseline(self, theta, coord):
        """Optional physical prior b₀(θ, coord); default: none.

        Gravity-conditional — implementations must check ``self.gravity`` and
        refuse (return ``None``) where the baseline physics does not apply.
        """
        return None


class DerivedProperty(PropertyPlugin):
    """A property computed from other artifacts: a recipe, not weights."""

    #: property names resolved via the registry (PREDICT-time recipe deps)
    depends_on: tuple = ()
    #: soft deps: resolved when registered, passed as None otherwise
    #: (e.g. b_diff's r_ab validity guard)
    optional_depends: tuple = ()
    #: dependencies outside the suite, recorded in meta but never resolved
    #: by the registry, e.g. ("freyja",)
    external_deps: tuple = ()

    @abstractmethod
    def derive(self, deps: dict, theta, **kw):
        """Evaluate the recipe at raw θ.

        ``deps`` maps each name in :attr:`depends_on` to its loaded artifact
        (resolved by the registry — never from disk paths).
        """

    def validate(self, deps: dict, theta=None, **kw) -> dict:
        """Acceptance metrics for the recipe (default: none).

        A trained property records its metrics in the manifest at train
        time; a recipe has no train step, so its evidence used to live only
        in campaign scripts and never reached ``haloemu list``. This is the
        hook that closes that gap: ``haloemu validate`` calls it, and
        ``Registry.register(kind="derived", accuracy=...)`` should carry
        what it returns.

        ``theta`` defaults to the design centroid of the first dependency,
        so a caller with no cosmology in hand still gets a real evaluation.
        """
        return {}

    def _default_theta(self, deps: dict):
        """Design centroid of the first dependency — a valid interior θ."""
        import numpy as np
        if not self.depends_on:
            raise ValueError("no dependency to take a default theta from")
        art = deps[self.depends_on[0]]
        mu = getattr(art, "x_mean", None)
        if mu is None:
            mu = getattr(art, "x_mean_", None)
        if mu is None:
            raise ValueError(
                f"{self.depends_on[0]} carries no theta-standardization "
                f"stats; pass theta explicitly")
        return np.asarray(mu, dtype=np.float64)
