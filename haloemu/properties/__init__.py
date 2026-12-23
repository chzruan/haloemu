"""Property plugins, one per emulated/derived halo property.

``PROPERTY_MODULES`` is the plugin registry: property name → (module, class).
Resolution is lazy so that ``import haloemu`` never drags in jax/halocat;
plugins are imported only when the registry dispatches to them.
"""

from __future__ import annotations

import importlib

from .base import DerivedProperty, PropertyPlugin, TrainedProperty

PROPERTY_MODULES = {
    "b_cum": ("haloemu.properties.bias_cumulative.plugin", "BCumProperty"),
    "b_diff": ("haloemu.properties.bias_differential.plugin", "BDiffProperty"),
    "env_bias_ratio": ("haloemu.properties.env_bias.plugin", "EnvBiasRatioProperty"),
    "hmf": ("haloemu.properties.hmf", "HMFProperty"),
    # the mass function emulators trained at z = 0.5054, 0.7482, 0.9990 (2026-12-17): ingredients of "hmf" at any
    # redshift between 0.25 and 1.00 (hmf_redshift.py), not a product of their own
    "hmf_node": ("haloemu.properties.hmf_redshift", "HMFNodeProperty"),
    "pk_mm": ("haloemu.properties.pk_mm", "PkMMProperty"),
    "xi_mm": ("haloemu.properties.xi_mm", "XiMMProperty"),
    "r_ab": ("haloemu.properties.r_ab", "RAbProperty"),
    # the small-r xi_mm amplitude emulator (2026-07 small-scale campaign)
    "xi_mm_smallr": ("haloemu.properties.xi_mm_smallr", "XiMMSmallRProperty"),
    # Removed on 2026-11-12 (USER DECISION; the last state with them is the
    # git tag v0.2.0): the density-threshold xi_hh chain (the emulators behind
    # xi_hh_nbar and b_nbar until then, xi_hh, xi_hh_nbar_dn, xi_hh_nbar_excl,
    # xi_hh_nbar_physexcl; the two labels now serve the PT emulators, below), the
    # mass-threshold xi_hh emulators (xi_hh_smallr, xi_hh_bin_smallr,
    # xi_hh_excl), b_nbar_k0 and the pairwise-velocity emulators
    # (vel_<moment>, vel_nbar_<moment>, vel_binned).
    # the density-threshold PT emulators transplanted from ptbackbone (LCDM
    # and fRn1, z = 0.25; thr-v2.1 and smallscale-v6, released 2026-11-12;
    # since 2026-11-15 thr-v2.3 for fRn1 and smallscale-v8, whose LCDM
    # emulator is v6's): the threshold bias b1E at the 28 cumulative density levels
    # with alpha0, and xi_hh of the threshold pairs from 0.50 to 120.5 Mpc/h
    # (an emulated small-scale factor on the PT backbone, with a mass
    # extrapolation to sparser samples). The mass-bin PT emulators (xi_hh_pt,
    # vel_pt_<moment>, allhalo_pt) and the recipes xi_hh_pt_combined and
    # xi_hh_nbar_pt_combined were removed on 2026-11-12 (git commit faf9bb7
    # has them)
    "b_nbar_pt": ("haloemu.properties.pt_backbone_threshold_property",
                  "BNbarPtProperty"),
    "xi_hh_nbar_pt": ("haloemu.properties.pt_backbone_threshold_property",
                      "XiHHNbarPtProperty"),
    # the density-threshold PT velocity emulators transplanted from ptbackbone
    # (velthr v5, released 2026-11-17; LCDM and fRn1, z = 0.25): the pairwise
    # velocity moments m10, c20, c02 of the 406 pairs of the same 28 density
    # levels on halocat's 37 mixed37 shells (0.5-152.7 Mpc/h). Not the removed
    # vel_nbar_<moment> emulators (git tag v0.2.0). Since 2026-11-23 m10 is
    # velthr-m10-v6-grid59 on halocat's 59 grid59 shells (0.5-153.3 Mpc/h);
    # c20 and c02 stay on the 37 mixed37 shells
    "vel_nbar_pt_m10": ("haloemu.properties.pt_backbone_velocity_property",
                        "VelNbarPtM10Property"),
    # the v5 m10 emulator on the 37 mixed37 shells (what vel_nbar_pt_m10
    # served until 2026-11-23), kept (until 2026-11-27 an input of
    # vel_massbin_c20; since then part of the kept 37-shell set); not the
    # current m10
    "vel_nbar_pt_m10_mixed37": ("haloemu.properties.pt_backbone_velocity_property",
                                "VelNbarPtM10Mixed37Property"),
    # since 2026-11-27 c20 and c02 are the second moments on the 59 grid59 shells
    # (ptbackbone's emulators of ln[(m20 +- m02) / b^2], v3-grid59), read from
    # vel_nbar_pt_msum_mdif, which holds the trained files once; the v5
    # emulators on the 37 mixed37 shells are kept as the _mixed37 labels
    "vel_nbar_pt_c20": ("haloemu.properties.pt_backbone_velocity_property",
                        "VelNbarPtC20Property"),
    "vel_nbar_pt_c02": ("haloemu.properties.pt_backbone_velocity_property",
                        "VelNbarPtC02Property"),
    "vel_nbar_pt_msum_mdif": ("haloemu.properties.pt_backbone_velocity_property",
                              "VelNbarPtMsumMdifProperty"),
    # since 2026-11-28 the third moments on the 59 grid59 shells (ptbackbone's
    # emulators of ln(-m30 / bbar^3) and ln(-m12 / bbar^3); the retrained files v2-grid59 since the update of that day), read from
    # vel_nbar_pt_m30_m12, which holds the trained files once; c30 and c12 are
    # rebuilt in haloemu from the served m10 and second moments
    "vel_nbar_pt_m30_m12": ("haloemu.properties.pt_backbone_velocity_property",
                            "VelNbarPtM30M12Property"),
    "vel_nbar_pt_m30": ("haloemu.properties.pt_backbone_velocity_property",
                        "VelNbarPtM30Property"),
    "vel_nbar_pt_m12": ("haloemu.properties.pt_backbone_velocity_property",
                        "VelNbarPtM12Property"),
    "vel_nbar_pt_c30": ("haloemu.properties.pt_backbone_velocity_property",
                        "VelNbarPtC30Property"),
    "vel_nbar_pt_c12": ("haloemu.properties.pt_backbone_velocity_property",
                        "VelNbarPtC12Property"),
    # since 2026-11-28 the fourth moments on the 59 grid59 shells (ptbackbone's emulators of ln(m40 / bbar^4), ln(m22 / bbar^4),
    # ln(m04 / bbar^4) on fixed shells, files v2-grid59), read from vel_nbar_pt_m40_m22_m04, which holds the trained files
    # once; c40, c22, c04 are rebuilt in haloemu from the served lower moments
    "vel_nbar_pt_m40_m22_m04": ("haloemu.properties.pt_backbone_velocity_property",
                                "VelNbarPtM40M22M04Property"),
    "vel_nbar_pt_m40": ("haloemu.properties.pt_backbone_velocity_property",
                        "VelNbarPtM40Property"),
    "vel_nbar_pt_m22": ("haloemu.properties.pt_backbone_velocity_property",
                        "VelNbarPtM22Property"),
    "vel_nbar_pt_m04": ("haloemu.properties.pt_backbone_velocity_property",
                        "VelNbarPtM04Property"),
    "vel_nbar_pt_c40": ("haloemu.properties.pt_backbone_velocity_property",
                        "VelNbarPtC40Property"),
    "vel_nbar_pt_c22": ("haloemu.properties.pt_backbone_velocity_property",
                        "VelNbarPtC22Property"),
    "vel_nbar_pt_c04": ("haloemu.properties.pt_backbone_velocity_property",
                        "VelNbarPtC04Property"),
    "vel_nbar_pt_c20_mixed37": ("haloemu.properties.pt_backbone_velocity_property",
                                "VelNbarPtC20Mixed37Property"),
    "vel_nbar_pt_c02_mixed37": ("haloemu.properties.pt_backbone_velocity_property",
                                "VelNbarPtC02Mixed37Property"),
    # the one-sided velocities of halo pairs (2026-12-22; LCDM and fRn1,
    # z = 0.25 only): the velocity of EACH member of a pair towards its
    # partner, w[i, j] = -m10[i, j] * share[i, j]. The share (the part of
    # the pair's infall carried by each member) is the trained label; the
    # recipe multiplies it with vel_nbar_pt_m10
    "vel_nbar_pt_onesided_share": ("haloemu.properties.pt_velocity_onesided_property",
                                   "VelNbarPtOnesidedShareProperty"),
    "vel_nbar_pt_onesided": ("haloemu.properties.pt_velocity_onesided_property",
                             "VelNbarPtOnesidedProperty"),
    # the mean square velocity of one member of a pair, along the pair and
    # across it (trained; later on 2026-12-22), and the three one-sided
    # quantities in mass bins (a recipe: the threshold-to-bin conversion for
    # ordered pairs, with xi_hh_nbar_pt and hmf): what the kSZ halo model needs
    "vel_nbar_pt_onesided_second": ("haloemu.properties.pt_velocity_onesided_property",
                                    "VelNbarPtOnesidedSecondProperty"),
    "vel_massbin_onesided": ("haloemu.properties.vel_massbin_onesided",
                             "VelMassBinOnesidedProperty"),
    # the table emulator of the theory inputs of the five pt labels above
    # (ptbackbone's tabemu, released 2026-11-19; LCDM and fRn1, z = 0.25):
    # the bias anchor's linear P(k), the LPT and lattice tables, the linear
    # and f(k) pieces at any cosmology of the design box in milliseconds.
    # Their default source (tables="emulated"); tables="runtime" keeps CAMB
    # and velocileptors
    "tabemu_pt": ("haloemu.properties.pt_tabemu_property",
                  "TabemuPtProperty"),
    # the density-threshold emulators at other redshifts (2026-12-19; user's
    # decisions of that day): b_nbar_pt and xi_hh_nbar_pt answer at any true
    # redshift from 0.25 to 1.00 (pt_backbone/threshold_redshift.py). These
    # four labels hold what that needs and are ingredients, not products of
    # their own: the bias and xi emulators trained at z = 0.5054, 0.7482,
    # 0.9990 (labels 0.50, 0.75, 1.00), the second LCDM table emulator
    # (S_8 0.45-0.65, z = 0.25) and the f(R) table emulators of those redshifts
    "b_nbar_pt_node": ("haloemu.properties.pt_backbone_redshift_property",
                       "BNbarPtNodeProperty"),
    "xi_hh_nbar_pt_node": ("haloemu.properties.pt_backbone_redshift_property",
                           "XiHHNbarPtNodeProperty"),
    "tabemu_pt_low_s8": ("haloemu.properties.pt_backbone_redshift_property",
                         "TabemuPtLowS8Property"),
    "tabemu_pt_node": ("haloemu.properties.pt_backbone_redshift_property",
                       "TabemuPtNodeProperty"),
    # the pairwise-velocity emulators of the density-threshold samples at the
    # trained redshifts 0.5054, 0.7482, 0.9990 (2026-12-21; labels 0.50, 0.75,
    # 1.00): ingredients of the vel_nbar_pt_* labels at those redshifts
    # (pt_backbone/velocity_redshift.py); no other redshift is served
    "vel_nbar_pt_m10_node": ("haloemu.properties.pt_velocity_redshift_property",
                             "VelNbarPtM10NodeProperty"),
    "vel_nbar_pt_msum_mdif_node": ("haloemu.properties.pt_velocity_redshift_property",
                                   "VelNbarPtMsumMdifNodeProperty"),
    "vel_nbar_pt_m30_m12_node": ("haloemu.properties.pt_velocity_redshift_property",
                                 "VelNbarPtM30M12NodeProperty"),
    "vel_nbar_pt_m40_m22_m04_node": ("haloemu.properties.pt_velocity_redshift_property",
                                     "VelNbarPtM40M22M04NodeProperty"),
    # the plain labels (USER DECISION 2026-11-12): recipes that return the
    # dictionaries of b_nbar_pt and xi_hh_nbar_pt. NOT the density-threshold
    # chain that carried these labels until that day (git tag v0.2.0)
    "b_nbar": ("haloemu.properties.threshold_default",
               "BNbarDefaultProperty"),
    "xi_hh_nbar": ("haloemu.properties.threshold_default",
                   "XiHHNbarDefaultProperty"),
    # xi_hh in mass bins (USER DECISION 2026-11-13): the threshold-to-bin
    # conversion of xi_hh_nbar_pt, mass edges mapped to densities by hmf
    "xi_hh_massbin": ("haloemu.properties.xi_hh_massbin",
                      "XiHHMassBinProperty"),
    # the pairwise velocity moments in mass bins (USER DECISION 2026-11-20):
    # the threshold-to-bin conversion of vel_nbar_pt_<moment>, pair weights
    # from xi_hh_nbar_pt, mass edges mapped to densities by hmf; since
    # 2026-11-27 c20 and c02 on the 59 shells from the second moments
    "vel_massbin_m10": ("haloemu.properties.vel_massbin",
                        "VelMassBinM10Property"),
    "vel_massbin_c20": ("haloemu.properties.vel_massbin",
                        "VelMassBinC20Property"),
    "vel_massbin_c02": ("haloemu.properties.vel_massbin",
                        "VelMassBinC02Property"),
    # the third moments in mass bins (2026-11-28): the same conversion of
    # vel_nbar_pt_m30 / _m12 / _c30 / _c12
    "vel_massbin_m30": ("haloemu.properties.vel_massbin",
                        "VelMassBinM30Property"),
    "vel_massbin_m12": ("haloemu.properties.vel_massbin",
                        "VelMassBinM12Property"),
    "vel_massbin_c30": ("haloemu.properties.vel_massbin",
                        "VelMassBinC30Property"),
    "vel_massbin_c12": ("haloemu.properties.vel_massbin",
                        "VelMassBinC12Property"),
    # the fourth moments of mass-bin pairs (2026-11-28), from vel_nbar_pt_m40 / _m22 / _m04 / _c40 / _c22 / _c04
    "vel_massbin_m40": ("haloemu.properties.vel_massbin",
                        "VelMassBinM40Property"),
    "vel_massbin_m22": ("haloemu.properties.vel_massbin",
                        "VelMassBinM22Property"),
    "vel_massbin_m04": ("haloemu.properties.vel_massbin",
                        "VelMassBinM04Property"),
    "vel_massbin_c40": ("haloemu.properties.vel_massbin",
                        "VelMassBinC40Property"),
    "vel_massbin_c22": ("haloemu.properties.vel_massbin",
                        "VelMassBinC22Property"),
    "vel_massbin_c04": ("haloemu.properties.vel_massbin",
                        "VelMassBinC04Property"),
    # the halo velocity dispersion (USER REQUEST 2026-12-06; LCDM and fRn1,
    # z = 0.25): median and scatter within a 0.1-dex mass bin of the 1-D
    # dispersion of a halo's bound particles, against log10 Mtot (12.4 to
    # 15.0, on request 11.95 to 15.45) and cosmology; version 3 of
    # analysis/halo_dispersion_emulator_20261206_v1
    "halo_dispersion": ("haloemu.properties.halo_dispersion.plugin",
                        "HaloDispersionProperty"),
    # high-mass HMF extrapolation campaign (2026-09, doc/hmf_extrapolation_
    # spec.md): sigma-table library first; the serving recipe registers
    # after the anchored-ratio fits pass validation
    "hmf_extrap": ("haloemu.properties.hmf_extrap.plugin",
                   "HMFExtrapProperty"),
    # AbacusSummit z=0.50 campaign (suite tag "ABCS" in the gravity slot):
    # phase-matched response emulators anchored to the 25-phase c000 mean
    # (haloemu/suites/, ABCS_PORT_PLAN.md)
    "abcs_hmf": ("haloemu.properties.abcs_hmf", "ABCSHMFProperty"),
    "abcs_xi_hh": ("haloemu.properties.abcs_xi_hh", "ABCSXiHHProperty"),
    "abcs_xi_hh_bao": ("haloemu.properties.abcs_xi_hh",
                       "ABCSXiHHBaoProperty"),
    **{f"abcs_vel_{m}": ("haloemu.properties.abcs_velocity",
                         f"ABCSVel{m.capitalize()}Property")
       for m in ("m10", "c20", "c02", "c12", "c30", "c40", "c04", "c22")},
}


def get_plugin_class(name: str):
    """Resolve a property name to its plugin class (lazy import)."""
    try:
        mod_name, cls_name = PROPERTY_MODULES[name]
    except KeyError:
        raise KeyError(
            f"unknown property {name!r}; known: {sorted(PROPERTY_MODULES)}"
        ) from None
    return getattr(importlib.import_module(mod_name), cls_name)


__all__ = [
    "PropertyPlugin",
    "TrainedProperty",
    "DerivedProperty",
    "PROPERTY_MODULES",
    "get_plugin_class",
]
