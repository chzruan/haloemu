"""The plain labels ``b_nbar`` and ``xi_hh_nbar``: haloemu's default bias and halo correlation function of the cumulative
density-threshold samples (LCDM and fRn1, z = 0.25).

USER DECISION 2026-11-12 ("can we register the PT-based xi_hh emulators as haloemu's default?" - "yes, go with option A
firstly"): the plain labels are served by the PT-backbone threshold emulators ``b_nbar_pt`` and ``xi_hh_nbar_pt``
(ptbackbone's thr-v2.1 and smallscale-v6; since 2026-11-15 thr-v2.3 for fRn1 and smallscale-v8, whose LCDM emulator is
v6's; :mod:`haloemu.properties.pt_backbone.threshold`), which stay available under
their own labels. The two recipes here hold no numbers and no algorithm: each forwards its call, with every keyword, to the
emulator it names and returns that emulator's dictionary with one more entry, ``validity["plain_label"]``. So

    reg.predict("b_nbar", gravity, 0.25, theta, **kw)        # the numbers of reg.predict("b_nbar_pt", ...)
    reg.predict("xi_hh_nbar", gravity, 0.25, theta, **kw)    # the numbers of reg.predict("xi_hh_nbar_pt", ...)

with the same keywords (``lg_nbar``, ``extrapolate``, ``r``, ``pairs``, ``threads``, ``tables``), the same refusals (a theta
outside the training design, a density between two trained levels, ``return_var=True`` for xi) and the same cost (since
2026-11-19 about 0.05 s per new cosmology for the bias and 0.4 s for xi, with the theory inputs from the table emulator
``tabemu_pt``; with ``tables="runtime"`` about 5 s and 30-55 s, then cached). Units and conventions are the emulators': r in Mpc/h, lg n = log10 of
the number density in (h/Mpc)^3, theta = (Omega_m, h, n_s, S_8[, logf_R0]), one cosmology per call.

NOT the emulators these labels named until 2026-11-12. The density-threshold chain removed that day (git tag v0.2.0)
served 33 levels ordered sparsest first under ``log10_nbar``, on the 40 shell centres only, with a halo exclusion model
below about 2 Mpc/h. The dictionaries returned here have the 28 trained levels ordered DENSEST first under ``lg_nbar``
(sparser samples by the mass extrapolation, on request), ``xi`` per pair next to the cube ``xi_hh``, and one value per
measurement bin below 2.03 Mpc/h, and ``r=`` gives point values where the chain's ``r=`` selected shell values (the two
differ by up to 1.5 per cent at 2-10 Mpc/h and 2-3 per cent beyond 50 Mpc/h at the shell centres). Code written for the
removed emulator must be adapted, not just rerun;
``validity["plain_label"]`` says so in every result.

The recipes are entries of the inventory without a file of their own: ``Registry.load("b_nbar", ...)`` finds nothing to
load; the emulator objects are ``Registry.load("b_nbar_pt", ...)`` and ``Registry.load("xi_hh_nbar_pt", ...)``.
"""
from __future__ import annotations

from haloemu.properties.base import DerivedProperty

#: the date the plain labels were given to the PT-backbone threshold emulators
SINCE = "2026-11-12"
#: plain label -> the emulator that serves it
SERVED_BY = {"b_nbar": "b_nbar_pt", "xi_hh_nbar": "xi_hh_nbar_pt"}
#: what a caller of the removed emulators has to know (carried in every result)
DIFFERS = ("not the density-threshold chain that carried this label until 2026-11-12 (git tag v0.2.0): the 28 trained levels "
           "are ordered densest first under 'lg_nbar' (the chain had 33 levels, sparsest first, under 'log10_nbar'); samples "
           "sparser than lg n = -5.542 are served by the mass extrapolation on request (validated at r >= 5 Mpc/h only); "
           "'r=' gives POINT values at any radius (under the chain it selected the values of the measurement shells: at the "
           "shell centres the two differ by up to 1.5 per cent at 2-10 Mpc/h and 2-3 per cent beyond 50 Mpc/h; the call "
           "without 'r=' returns the shell values); below 2.03 Mpc/h xi is one value per measurement bin, with no halo "
           "exclusion model")


def plain_label_note(label: str) -> dict:
    """The entry ``validity["plain_label"]`` of a result served under ``label``."""
    return {"label": label, "served_by": SERVED_BY[label], "since": SINCE, "same_numbers_as": SERVED_BY[label],
            "differs_from_the_removed_emulator": DIFFERS}


class _PlainLabelProperty(DerivedProperty):
    """A recipe that forwards to one released emulator and labels the result."""

    external_deps = ()

    def derive(self, deps: dict, theta, **kw):
        """The dictionary of the emulator ``depends_on[0]`` at ONE cosmology, every keyword passed on unchanged, with
        ``validity["plain_label"]`` added. Nothing else is computed here."""
        out = deps[self.depends_on[0]].predict(theta, **kw)
        if not isinstance(out, dict):
            raise TypeError(f"{self.depends_on[0]} did not return a dictionary; {self.name} cannot label its result")
        out = dict(out)
        out["validity"] = {**(out.get("validity") or {}), "plain_label": plain_label_note(self.name)}
        return out

    def validate(self, deps: dict, theta=None, **kw) -> dict:
        """The recipe adds no number of its own: its accuracy is the emulator's."""
        return {"served_by": self.depends_on[0],
                "statement": f"the numbers and the accuracy statements are those of {self.depends_on[0]} "
                             f"(reg.entry('{self.depends_on[0]}', gravity, 0.25)['accuracy'])"}


class BNbarDefaultProperty(_PlainLabelProperty):
    """``b_nbar``: the Eulerian bias b1E of the cumulative density-threshold samples and alpha0, served by ``b_nbar_pt``."""

    name = "b_nbar"
    depends_on = ("b_nbar_pt",)


class XiHHNbarDefaultProperty(_PlainLabelProperty):
    """``xi_hh_nbar``: xi_hh(r | n_i, n_j) of the cumulative density-threshold pairs from 0.50 to 120.5 Mpc/h, served by
    ``xi_hh_nbar_pt``."""

    name = "xi_hh_nbar"
    depends_on = ("xi_hh_nbar_pt",)


__all__ = ["BNbarDefaultProperty", "XiHHNbarDefaultProperty", "SERVED_BY", "SINCE", "DIFFERS", "plain_label_note"]
