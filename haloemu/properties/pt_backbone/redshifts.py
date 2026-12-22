# Copied from ptbackbone ptbb/config.py (commit 2f4448a, sha256 aee2694c596b147220dac5bb30383d5bc58a82981d66d17a5d8a1e903accdc55) for haloemu's pt emulators
# (haloemu/properties/pt_backbone/redshifts.py; the new redshifts of the threshold emulators, 2026-12-19). One block of the file is copied, whole and unedited: from the comment above REDSHIFTS to the line before load_config Origin: <data>/ptbackbone (branch xi-z0505-20261217).
# (REDSHIFTS, redshift_key, SETS, SERVED_SET, product_set, zdir, zprod, ztag, tabemu_dir, with their comments). The lines between the
# two rows of '# ----' are ptbackbone's; the three lines above them (the description, the import) are haloemu's.
# This is the ONE place in haloemu that holds the redshift labels, the exact redshifts of the training snapshots and the mean
# overdensity of the halo definition at each (the Tinker anchor): threshold_redshift.py and tabemu_redshift.py read them from here.
# redshift_key, product_set, zdir, zprod, ztag and tabemu_dir follow ptbackbone's environment variables (PTBB_REDSHIFT, PTBB_SET,
# PTBB_TABEMU): only the copied functions that read ptbackbone's own folders call them; haloemu's predictions do not.
"""The redshifts of the density-threshold emulators: the labels, the exact redshifts and the mean overdensities (ptbackbone's
ptbb/config.py, REDSHIFTS and the small functions next to it)."""
from __future__ import annotations

import os

# ---------------------------------------------------------------- copied from ptbb/config.py
# The redshifts of the threshold xi_hh / bias emulators (2026-12-17). key: the label of the files and folders; z: the exact redshift of
# the training runs' snapshot (halocat's attribute z_exact; 0.25: config.yaml); delta_mean: the virial overdensity over the mean density
# at the fiducial Omega_m that the Tinker anchor takes for every cosmology (0.25: the 263.4 in use since 2026-11; the others: Bryan &
# Norman 1998 at z, times 263.4 over the same formula at z = 0.25384, i.e. the same convention).
REDSHIFTS = {0.25: {"z": 0.25384, "delta_mean": 263.4},
             0.50: {"z": 0.5053892936713436, "delta_mean": 230.9},
             0.75: {"z": 0.7481906227055, "delta_mean": 213.5},
             1.00: {"z": 0.9989605405189299, "delta_mean": 202.6}}


def redshift_key() -> float:
    """The redshift label the scripts work at: PTBB_REDSHIFT (env; default 0.25), one of REDSHIFTS."""
    key = round(float(os.environ.get("PTBB_REDSHIFT") or 0.25), 2)
    if key not in REDSHIFTS:
        raise ValueError(f"PTBB_REDSHIFT={key}: no such redshift, use one of {sorted(REDSHIFTS)}")
    return key


# A second set of products at 0.50 (USER 2026-12-19, after the review of that day): "b" = the seed-noise factor taken at the exact redshift 0.5054, from
# the fiducial boxes interpolated between z = 0.4825 and 0.5290, instead of halocat's factor of z = 0.4825 (the first set, ""), which leaves an offset of
# 0.2-0.4 % at 10-50 Mpc/h in every training cosmology (ptbb/zdata.py). The fits and emulators of set b carry the suffix b in their folder names
# (reports/..._z0.50b_..., <data_root>/smallscale/z0.50b); the theory tables are the same for both. PTBB_SET=a|b (env) names the set the scripts work on and
# the predictor reads; without it SERVED_SET is used.
SETS = {0.50: ("", "b")}
SERVED_SET = {0.50: "b"}          # USER 2026-12-19: "switch to set b" (PTBB_SET=a reads the first set)


def product_set(key: float | None = None) -> str:
    """'' or 'b': the set of products of a redshift label (only 0.50 has two)."""
    key = redshift_key() if key is None else round(float(key), 2)
    if key not in SETS:
        return ""
    s = os.environ.get("PTBB_SET")
    s = SERVED_SET[key] if not s else ("" if s == "a" else s)
    if s not in SETS[key]:
        raise ValueError(f"PTBB_SET={s}: the sets at {key} are a and b")
    return s


def zdir(key: float | None = None) -> str:
    """Folder name of a redshift label ('z0.25', 'z0.50'): the theory tables."""
    return f"z{redshift_key() if key is None else float(key):.2f}"


def zprod(key: float | None = None) -> str:
    """Folder name of the fitted products of a redshift label: zdir plus the set ('z0.50', 'z0.50b')."""
    return zdir(key) + product_set(key)


def ztag(key: float | None = None) -> str:
    """Suffix of the report and archive folders: '' at 0.25 (the names in use before 2026-12-17), '_z0.50' at 0.50 ('_z0.50b' for set b)."""
    key = redshift_key() if key is None else round(float(key), 2)
    return "" if key == 0.25 else f"_z{key:.2f}{product_set(key)}"


def tabemu_dir() -> str:
    """Folder name of a table-emulator campaign under <data_root>: 'tabemu' (the campaign of November 2026, z = 0.25, S_8 0.65-0.945), or the one
    named by PTBB_TABEMU (env), e.g. 'tabemu_lowS8' (LCDM, S_8 0.45-0.65: the tables of higher redshifts, see scripts/tabemu_design.py)."""
    name = os.environ.get("PTBB_TABEMU") or "tabemu"
    if not name.startswith("tabemu") or "/" in name:
        raise ValueError(f"PTBB_TABEMU={name}: a folder name starting with 'tabemu'")
    return name
# ---------------------------------------------------------------- end of the copy
