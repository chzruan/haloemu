"""The labels of the one-sided velocities of halo pairs (LCDM and fRn1, z = 0.25; USER 2026-12-22: "product form is fine; put
it into haloemu on a branch"):

- ``vel_nbar_pt_onesided_share`` (trained): the part of a pair's infall carried by each member,
  share[i, j] = w[i, j] / (w[i, j] + w[j, i]), emulated across cosmologies
  (:class:`haloemu.properties.pt_backbone.onesided.OnesidedShareEmulator`);
- ``vel_nbar_pt_onesided`` (a recipe, no file of its own): w[i, j] = -m10[i, j] * share[i, j], the mean velocity of the member
  of sample i towards its partner in sample j [km/s, positive for infall], with m10 of ``vel_nbar_pt_m10``. The two one-sided
  velocities add up to minus the released m10 exactly.

The share is trained in the record's folder, ``analysis/onesided_velocity_emulator_20261222_v1`` (``extract_onesided.py``,
``onesided_share.py fit``; 5 s on one core), on halocat's one-sided product; haloemu holds the trained files, released by
``haloemu/campaigns/pt_velocity_onesided_release_20261222.py``. The generic ``haloemu train`` has no recipe for it.

Since later on 2026-12-22 (the kSZ model needs three quantities per pair of mass bins: hm-hod-kSZ data/ksz_model_v1/README.md,
entry of 2026-12-16) also

- ``vel_nbar_pt_onesided_second`` (trained): the mean square velocity of one member along the pair and across it, ``par`` and
  ``perp`` (:class:`haloemu.properties.pt_backbone.onesided.OnesidedSecondEmulator`), trained in the same folder
  (``onesided_second.py fit``);
- ``vel_massbin_onesided`` (a recipe, :mod:`haloemu.properties.vel_massbin_onesided`): the three quantities in mass bins.

Served at z = 0.25 only: ``vel_nbar_pt_m10`` answers from 0.25 to 1.00, the share does not (no one-sided velocities are
measured at another redshift), and ``Registry.predict`` refuses the recipe away from 0.25 with a sentence.
"""
from __future__ import annotations

from haloemu.properties.base import DerivedProperty, TrainedProperty
from haloemu.properties.pt_backbone import onesided as OS

RECORD = f"{OS.RECORD}/README.md"


class VelNbarPtOnesidedShareProperty(TrainedProperty):
    """``vel_nbar_pt_onesided_share``: the share of the 528 pairs of halocat's 33 nested samples on the 59 grid59 shells."""

    name = OS.SHARE_LABEL
    artifact_class = OS.OnesidedShareEmulator
    coord_name = "r"
    representation = OS.METHOD
    train_depends = (OS.TRAINING,)
    recipe_script = f"{OS.RECORD}/extract_onesided.py and onesided_share.py fit"

    def assemble(self, imodels=None, iboxes=None, **kw):
        raise NotImplementedError(
            f"{self.name}: the training table is built in {OS.RECORD} (extract_onesided.py on halocat's one-sided product); "
            "haloemu holds only the trained emulators")

    def build(self, bundle, **hyper):
        raise NotImplementedError(
            f"{self.name}: trained by {self.recipe_script}; released into haloemu by "
            "haloemu/campaigns/pt_velocity_onesided_release_20261222.py, never rebuilt here")

    def validate(self, artifact, bundle) -> dict:
        return {"record": RECORD,
                "truth": "the 100-box fiducial runs (LCDM, F5, F6; boxes 6-100) and the training cosmologies inside the limits set "
                         "from observations, each left out in turn; never boxes 1-5",
                "reports": f"{OS.RECORD}/data/evaluation.json, {OS.RECORD}/data/evaluation_log.txt"}


class VelNbarPtOnesidedSecondProperty(TrainedProperty):
    """``vel_nbar_pt_onesided_second``: par and perp of the 1089 ordered pairs (member, partner) of halocat's 33 nested samples on
    the 59 grid59 shells."""

    name = OS.SECOND_LABEL
    artifact_class = OS.OnesidedSecondEmulator
    coord_name = "r"
    representation = OS.SECOND_METHOD
    train_depends = (OS.TRAINING,)
    recipe_script = f"{OS.RECORD}/extract_onesided.py and onesided_second.py fit"

    def assemble(self, imodels=None, iboxes=None, **kw):
        raise NotImplementedError(
            f"{self.name}: the training table is built in {OS.RECORD} (extract_onesided.py on halocat's one-sided product); "
            "haloemu holds only the trained emulators")

    def build(self, bundle, **hyper):
        raise NotImplementedError(
            f"{self.name}: trained by {self.recipe_script}; released into haloemu by "
            "haloemu/campaigns/pt_velocity_onesided_release_20261222.py, never rebuilt here")

    def validate(self, artifact, bundle) -> dict:
        return {"record": RECORD,
                "truth": "the 100-box fiducial runs (LCDM, F5, F6; boxes 6-100) and the training cosmologies inside the limits set "
                         "from observations, each left out in turn; never boxes 1-5",
                "reports": f"{OS.RECORD}/data/evaluation.json (key 'second')"}


class VelNbarPtOnesidedProperty(DerivedProperty):
    """``vel_nbar_pt_onesided``: w[i, j, r], the mean velocity of the member of sample i towards its partner in sample j."""

    name = OS.LABEL
    depends_on = (OS.M10_LABEL, OS.SHARE_LABEL)
    external_deps = ()

    def derive(self, deps: dict, theta, *, lg_nbar=None, fill: bool = True, return_var: bool = False, seed_debias=None, pairs=None,
               allow_unvalidated: bool = False, **kw):
        """The one-sided velocities at ONE cosmology (theta: Omega_m, h, n_s, S_8 and, for fRn1, logf_R0).

        ``lg_nbar=None``: the 28 samples of ``vel_nbar_pt_m10``, densest first; ``lg_nbar=[...]``: any of halocat's 33 trained
        samples (the five sparser ones lg n = -5.640 ... -6.031, where m10 is the released continuation), or any density sparser
        than -6.031 down to -7.38 (the measured continuation of the share; ``continued`` marks them). ``fill=True`` (the
        default) builds the share of the cells without a trained value from cells with a dense partner (``validity["fill"]``;
        ``fill=False``: NaN there). ``tables``, ``far_line``, ``threads``, ``extrapolate``,
        ``linear_pk``, ``twin_linear_pk`` go to ``vel_nbar_pt_m10`` unchanged.

        Returns ``w`` [n, n, 59] (w[i, j]: the member of sample i towards its partner in sample j; km/s, positive for infall),
        ``w_first`` and ``w_second`` [n_pair, 59] (w[pair_i, pair_j] and w[pair_j, pair_i]), ``m10`` [n_pair, 59], ``share``
        [n, n, 59], the marks ``no_share``, ``filled_share``, ``not_emulated`` and ``inside_r_min`` [n_pair, 59] (the last two are
        m10's), ``r``, ``r_edges``, ``lg_nbar``, ``levels``, ``pair_i``, ``pair_j``, ``b1E`` and ``validity``. w is NaN where
        m10 or the share is, and for a pair with a continued sample in the shells centred inside 3.5 Mpc/h (marked
        ``continued_small_r`` [n, n, 59]; ``allow_unvalidated=True`` returns those numbers, 4-66 per cent too high:
        ``OS.CONTINUED_SMALL_R``, USER 2026-12-23)."""
        if return_var:
            raise NotImplementedError(f"{self.name} serves no variance (validity['accuracy'] has the measured errors)")
        if pairs is not None:
            raise TypeError(f"{self.name} returns every pair of the samples asked for; select samples with lg_nbar=[...]")
        unknown = sorted(set(kw) - set(OS.M10_KEYWORDS))
        if unknown:
            raise TypeError(f"{self.name}: unknown keyword(s) {unknown}; accepted: lg_nbar, fill, allow_unvalidated and {list(OS.M10_KEYWORDS)}")
        share_emulator = deps[OS.SHARE_LABEL]
        if lg_nbar is not None:
            # an untrained density is refused before m10 is computed; m10 is asked at the trained samples' own densities (a
            # sample sparser than its trained edge is continued at the density asked for: 0.003 dex would move it by 0.03 per cent)
            lev, lg, _, _ = share_emulator.select(lg_nbar, kw.get("extrapolate"))
            lg_nbar = lg.tolist()                      # trained samples at their own densities, continued ones as asked
        m10 = deps[OS.M10_LABEL].predict(theta, lg_nbar=lg_nbar, **kw)
        share = share_emulator.predict(theta, lg_nbar=m10["lg_nbar"], fill=fill, extrapolate=kw.get("extrapolate"))
        return OS.onesided(m10, share, allow_unvalidated=allow_unvalidated)

    def validate(self, deps: dict, theta=None, **kw) -> dict:
        return {"record": RECORD, "statement": OS.ACCURACY["w_against_fiducial_runs"], "limits": list(OS.LIMITS)}


__all__ = ["VelNbarPtOnesidedShareProperty", "VelNbarPtOnesidedSecondProperty", "VelNbarPtOnesidedProperty"]
