"""HMFExtrapProperty — serves the fixed-redshift extrapolation products.

A recipe over ``hmf_extrap.h5`` (spec §6): per (gravity, node,
snapshot) posterior-predictive dn/dlnM and n(>M) on the 11–16 grid.
Products are fixed-redshift by design (2026-09-03 decision) — the
plugin's bound redshift must match a stored snapshot label exactly.
The Python-side consumer API is :class:`.products.HMFModel`.
"""

from __future__ import annotations

from haloemu.properties.base import DerivedProperty


class HMFExtrapProperty(DerivedProperty):
    """High-mass HMF extrapolation product lookup (fixed z)."""

    name = "hmf_extrap"
    depends_on = ()
    external_deps = ("hmf_extrap.h5",)

    def derive(self, deps: dict, theta, *, node: str | None = None,
               out_root: str | None = None, seed_debias=None):
        """Return one node's product curves at the plugin's redshift.

        ``theta``, when given, is validated against the node's design
        parameters (ΛCDM products store them); it never selects the
        node — products are per simulated node, not per arbitrary θ
        (the across-design emulator is the separate Prompt-6 step).

        ``seed_debias`` is inert: accepted for the suite's calling
        convention and ignored. The recipe reads only the stored product
        of 2026-09-03 (``hmf_extrap.h5``, built from the uncorrected design
        boxes) and carries no seed block, so there is nothing to switch
        (FROZEN_SEED_CORRECTION.md, "No treatment").
        """
        import numpy as np

        from .products import OUT_ROOT_DEFAULT, load_model

        model = load_model(out_root or OUT_ROOT_DEFAULT)
        if node is None:
            raise ValueError(
                "hmf_extrap serves per simulated node: pass "
                f"node=<label>; available for {self.gravity}: "
                f"{[n for _, n in model.nodes(self.gravity)]}")
        group = model._group(self.gravity, node, self.redshift)
        if theta is not None and "theta" in group["attrs"]:
            stored = np.asarray(group["attrs"]["theta"], dtype=float)
            given = np.asarray(theta, dtype=float)
            if given.shape == stored.shape and \
                    not np.allclose(given, stored, rtol=1e-6):
                raise ValueError(
                    f"theta does not match node {node!r} "
                    f"(stored {stored.tolist()})")
        return {
            "log10M": model.log10m.copy(),
            "dndlnM": {v: group[f"dndlnM_{v}"].copy()
                       for v in ("p16", "median", "p84")},
            "n_gt": {v: group[f"n_gt_{v}"].copy()
                     for v in ("p16", "median", "p84")},
            "meta": dict(group["attrs"]),
            "gravity": self.gravity, "node": node,
            "redshift": self.redshift,
            "fixed_redshift": True,
        }
