"""BDiffProperty — the b_diff plugin (DerivedProperty)."""

from __future__ import annotations

from haloemu.properties.base import DerivedProperty


class BDiffProperty(DerivedProperty):
    """Differential bias b(log10M): inversion of the cumulative emulator.

    A recipe, not a trained model: per θ it takes b(>x) mean + covariance
    from the ``b_cum`` artifact, Tinker-extends, models n̄(>x; θ) with the
    in-suite ``hmf`` artifact (the gated freyja→hmf swap, taken on the
    Phase-1 comparison evidence — freyja remains available in
    :mod:`.nbar` as an explicit cross-check source only), inverts
    b(x) = dB/dn̄, and propagates covariance by Monte-Carlo replay.
    """

    name = "b_diff"
    depends_on = ("b_cum", "hmf")
    optional_depends = ("r_ab",)          # wires the validity guard if trained
    external_deps = ()

    def derive(self, deps: dict, theta, *, seed_debias=None, **kw):
        """Run the inversion at raw θ. Returns the ``convert_one`` result dict
        (``x_grid``, ``b_diff``, ``b_err``, ``cov``, sanity ``checks``, plus
        the r_ab guard fields when the ``r_ab`` artifact is registered).

        ``seed_debias`` is inert: accepted for the suite's calling convention
        and ignored. None of the inputs carries a seed block (``b_cum`` and
        the historical raw mass function are untreated; FROZEN_SEED_CORRECTION.md),
        so there is nothing to switch."""
        from .driver import convert_one
        return convert_one(deps["b_cum"], theta,
                           hmf_artifact=deps["hmf"],
                           r_ab_artifact=deps.get("r_ab"), **kw)
