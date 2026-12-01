#!/usr/bin/env python3
"""Register the b_diff derived entry for a (gravity, redshift).

b_diff is a recipe (no weights): the b_cum -> Tinker-extend -> n-bar ->
dB/dn-bar inversion in :mod:`.driver`. The LCDM entry was registered ad hoc
at the Phase-1 swap; this script is the reproducible path for new
gravities/redshifts. It requires the ``b_cum`` and ``hmf`` artifacts to be
registered already (``r_ab`` is picked up as the optional validity guard if
present).

The quantitative validation of the recipe flows through the xi_hh gates
(xi_hh_validation.py / xi_hh_full_validation.py), which exercise the same
inversion via ``bin_average_bias``; the accuracy field points there.

Example::

    micromamba run -n cosemu python3 \
        haloemu/properties/bias_differential/register.py \
        --gravity fRn1 --redshift 0.25
"""

from __future__ import annotations

import argparse
import sys


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gravity", default="fRn1")
    p.add_argument("--redshift", type=float, default=0.25)
    args = p.parse_args(argv)

    from haloemu.registry import Registry
    from haloemu.properties.bias_differential.nbar import NBAR_ROUTE_VERSION
    reg = Registry()
    for d in ("b_cum", "hmf"):
        reg.load(d, args.gravity, args.redshift)   # raises if missing

    depends = [{"property": "b_cum", "dep_kind": "predict-time"},
               {"property": "hmf", "dep_kind": "predict-time"}]
    if reg.entry("r_ab", args.gravity, args.redshift) is not None:
        depends.append({"property": "r_ab",
                        "dep_kind": "predict-time-optional"})

    xihh = reg.entry("xi_hh", args.gravity, args.redshift)
    acc = {"validation": "exercised through the xi_hh factorization + "
                         "full-scale gates (bin_average_bias uses the same "
                         "b_cum->b_diff inversion)"}
    if xihh is not None and "window_ratio_mean" in xihh.get("accuracy", {}):
        a = xihh["accuracy"]
        acc["xihh_factorization_ratio"] = (
            f"1 {a['window_ratio_mean']:+.2%} +/- {a['window_ratio_std']:.2%}"
            f" ({args.gravity} z={args.redshift:g} sweep, r in [30,60] Mpc/h)")

    entry = reg.register(
        "b_diff", args.gravity, args.redshift, kind="derived",
        meta={
            "recipe": "convert_one: b_cum -> Tinker-extend -> n-bar(in-suite "
                      "hmf artifact, PCHIP log-interp + anchored "
                      "generalised-Schechter tail above cap) -> dB/dn-bar; "
                      "MC-replay "
                      "cov",
            "nbar_source": "haloemu_hmf_artifact",
            "nbar_route_version": NBAR_ROUTE_VERSION,
            "r_ab_guard": ("wired (optional dep): predicted stochasticity "
                           "checked vs tol=0.05"
                           if len(depends) == 3 else
                           "not wired (no r_ab artifact registered)"),
        },
        depends=depends, accuracy=acc)
    print(f"registered {entry['key']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
