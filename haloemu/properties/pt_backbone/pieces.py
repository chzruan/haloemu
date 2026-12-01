"""The small pieces of ptbackbone that the copied threshold code imports from modules haloemu does not copy whole (2026-11-12).

Every definition below is the verbatim source of its origin (extracted by line range, nothing edited); the files and their
sha256 at the copy:

- ``ptbb/emu/core.py`` (commit 60c4046, sha256 4fc6cc8c01a966cf7b81c409dbc0ee47bd905a4eb5a00cb3a3e5db80ac55a037): ``gp_kern``, ``scale_theta``.
- ``ptbb/fit/core.py`` (commit 60c4046, sha256 a4e2c9a8593384bcc92549f05312bcba091c4046ac52491efde18a80fe1e3492): ``hartlap``, ``b2_lazeyras_lagrangian``.
- ``ptbb/emu/final.py`` (commit 60c4046, sha256 04cf433e891384543cfc616685378dfb1e7c5cac331db161a94c466a70c92625): ``load_final``.
- ``ptbb/config.py`` (commit 60c4046, sha256 e211bb5ca97ec8118db984db0334c29b470b9fed4392020036746f8d9ddbafbd): ``GROWTH_SUFFIX``, ``theory_table_dir``.

Origin: ptbackbone. It replaces ``evaluate.py`` of the transplant of 2026-11-05, which also held the predictors of the
mass-bin emulators removed on 2026-11-12.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle

import numpy as np


# ================================================================ ptbb/emu/core.py
def gp_kern(t1, t2, ls):
    d = (t1[:, None, :] - t2[None, :, :]) / ls
    return np.exp(-0.5 * (d**2).sum(-1))


def scale_theta(th, lo, hi):
    return 2 * (np.asarray(th) - lo) / (hi - lo) - 1


# ================================================================ ptbb/fit/core.py
def hartlap(nsamp, p):
    return (nsamp - p - 2.0) / (nsamp - 1.0)


def b2_lazeyras_lagrangian(b1L):
    """Lazeyras+16 Eulerian b2(b1) (delta + b2/2 delta^2 convention) mapped to Lagrangian
    b2^L = b2^E - (8/21) b1^L (local-Lagrangian evolution); returns value and d/db1."""
    bE = 1.0 + b1L
    b2E = 0.412 - 2.143 * bE + 0.929 * bE**2 + 0.008 * bE**3
    d = -2.143 + 2 * 0.929 * bE + 3 * 0.008 * bE**2
    return b2E - 8.0 / 21.0 * b1L, d - 8.0 / 21.0


# ================================================================ ptbb/emu/final.py
def load_final(path, check_sha=True):
    """Read a final emulator; with check_sha the pickle's sha256 is compared with the sidecar json's."""
    if check_sha:
        side = os.path.splitext(path)[0] + ".json"
        if os.path.exists(side):
            rec = json.load(open(side))
            sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
            if sha != rec["sha256"]:
                raise ValueError(f"{path}: sha256 {sha[:12]} differs from the record's {rec['sha256'][:12]}")
    with open(path, "rb") as f:
        return pickle.load(f)


# ================================================================ ptbb/config.py
GROWTH_SUFFIX = {"lcdm": "", "fR": "_fRgrowth"}


def theory_table_dir(gravity: str, model: int, growth: str = "lcdm") -> str:
    """Name of the theory table directory under <data_root>/theory for (gravity, model, growth input).

    lcdm (the LCDM D(a) tables): glam_<gravity>_m<m>; the fRn1 fiducials m <= 0 (F5n1 = 0, F6n1 = -1) share the GR
    fiducial's IC table, seeds and base cosmology, so their LCDM-theory tables are glam_fid_planck15.
    fR (the Hu-Sawicki f(R) linear growth D(k, a) in P_L; the adopted fRn1 input, user decision 2026-11-07):
    glam_<gravity>_m<m>_fRgrowth, the fiducials glam_fid_f5_fRgrowth / glam_fid_f6_fRgrowth."""
    sfx = GROWTH_SUFFIX[growth]
    model = int(model)
    if model <= 0:
        if growth == "lcdm":
            return "glam_fid_planck15"
        return {0: "glam_fid_f5", -1: "glam_fid_f6"}[model] + sfx
    return f"glam_{gravity.lower()}_m{model}{sfx}"
