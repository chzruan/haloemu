# Copied from ptbackbone ptbb/tabemu/zlcdm.py (commit 2f4448a, sha256 584e5894ebd9a361d8951261f940d009545ff74a35e756d233fac062d5935aad) for haloemu's pt emulators
# (haloemu/properties/pt_backbone/tabemu_zlcdm.py; the new redshifts of the threshold emulators, 2026-12-19). Only the import lines marked below were changed (relative
# imports inside this subpackage); nothing else was edited. Origin: <data>/ptbackbone (branch xi-z0505-20261217).
# _emulators() loads the two LCDM table emulators from ptbackbone's data root when _EM is empty (load_config: here haloemu's stand-in,
# which raises): haloemu never reaches that, because haloemu.properties.pt_backbone.tabemu_redshift puts the released emulators of
# tabemu_pt/LCDM and tabemu_pt_low_s8/LCDM into _EM (under _LOCK, in the order of FOLDERS) before any call. LCDMAtRedshift.sha256
# hashes ptbackbone's two files: haloemu uses its subclass tabemu_redshift.LCDMAtRedshift, which takes the sha256 of the released
# files (the same bytes, the same value).
"""The LCDM theory inputs at any redshift from the table emulators of z = 0.25384 (2026-12-18).

In LCDM the growth does not depend on scale, so the linear spectrum at redshift z of a cosmology (Omega_m, h, n_s, S_8) is the spectrum at z0 = 0.25384 of
the cosmology with S_8' = S_8 D(z) / D(z0) and the same other parameters. Everything built from P_L(k, z) alone is therefore the same function:
the Xi00 tables and their counterterm, xi, xibar, psi_r, psi_perp, sigma_u^2 and its box deficit. The velocity tables carry u = aH f once (Xi10 and its
counterterm) or twice (Xi20, Xi02 and theirs): they are rescaled by u(z) / u(z0) of the cosmology. lin_pk, the z = 0 spectrum, is divided by
[D(z) / D(z0)]^2 again. D, f, aH: ptbb.emu.runtime.growth_factors (exact).

Two emulators cover S_8': the one of November 2026 (0.65-0.945, <data_root>/tabemu) and the low one (0.45-0.65, <data_root>/tabemu_lowS8); z = 1 needs
S_8' down to 0.45 for the lowest S_8 of the training range. Test against the stored tables of the 68 training cosmologies at z = 0.505, 0.748, 0.999:
scripts/z_tabemu_check.py.

    inp = lcdm_inputs(theta, z)                          # the dict of ptbb.tabemu.exact (LCDM keys)
    tab = ptbb.smallscale.model.Tables.from_inputs(inp)
"""
from __future__ import annotations

import os
import threading

import numpy as np

from .redshifts import REDSHIFTS  # haloemu: relative import (the same table as ptbb/config.py)
from .source import load_config  # haloemu: relative import (haloemu's stand-in: it raises)

Z0 = REDSHIFTS[0.25]["z"]
FOLDERS = ("tabemu", "tabemu_lowS8")                               # tried in this order: the first whose S_8 range holds S_8'
U1 = ("T_Xi10", "CT_Xi10")
U2 = ("T_Xi20", "T_Xi02", "CT_Xi20_s0", "CT_Xi20_s2", "CT_Xi02_s0", "CT_Xi02_s2")
_EM, _LOCK = {}, threading.Lock()


def _emulators():
    with _LOCK:
        if not _EM:
            from . import tabemu_emulator as E  # haloemu: relative import
            root = load_config()["paths"]["data_root"]
            for f in FOLDERS:
                p = os.path.join(root, f, "emulator", "tabemu_LCDM.npz")
                if os.path.exists(p):
                    _EM[f] = E.load(p)
        return dict(_EM)


def rescaled_theta(theta, z: float) -> np.ndarray:
    """(Omega_m, h, n_s, S_8 D(z) / D(z0))."""
    from . import runtime as RT  # haloemu: relative import
    th = np.array(np.asarray(theta, float).reshape(-1)[:4])
    th[3] *= RT.growth_factors(th[0], float(z))[0] / RT.growth_factors(th[0], Z0)[0]
    return th


def lcdm_inputs(theta, z: float, folder: str = None) -> dict:
    """folder: use this emulator only (the tests); default: the first of FOLDERS whose range holds the rescaled cosmology."""
    from . import runtime as RT  # haloemu: relative import
    th = np.asarray(theta, float).reshape(-1)[:4]
    t2 = rescaled_theta(th, z)
    ems = _emulators()
    name = folder or next((f for f, e in ems.items() if np.all(t2 >= e.lo - 1e-9) and np.all(t2 <= e.hi + 1e-9)), None)
    if name is None or name not in ems:
        raise ValueError(f"theta {th.tolist()} at z = {z}: S_8 D(z) / D({Z0}) = {t2[3]:.4f} is outside the table emulators "
                         + ", ".join(f"{f} [{e.lo[3]:.3f}, {e.hi[3]:.3f}]" for f, e in ems.items()))
    out = dict(ems[name].inputs(t2))
    D, f, aH, _ = RT.growth_factors(th[0], float(z))
    D0, f0, aH0, _ = RT.growth_factors(th[0], Z0)
    s = aH * f / (aH0 * f0)
    for k in U1:
        out[k] = out[k] * s
    for k in U2:
        out[k] = out[k] * s**2
    out["lin_pk"] = out["lin_pk"] / (D / D0) ** 2
    out.update({"theta": th.copy(), "z": float(z), "D_ratio": float(D), "f": float(f), "aH": float(aH), "u": float(aH * f), "table_emulator": name, "S_8_rescaled": float(t2[3])})
    return out


class LCDMAtRedshift:
    """The LCDM part of an f(R) table emulator at redshift z: curves(theta4) as ptbb.tabemu.emulator.Emulator.curves gives them (the blocks of
    ptbb.tabemu.blocks on the emulators' cut grids), from lcdm_inputs."""

    def __init__(self, z: float):
        self.z = float(z)

    def curves(self, theta) -> dict:
        from . import tabemu_blocks as B  # haloemu: relative import
        inp = lcdm_inputs(theta, self.z)
        return {s["name"]: B.value(inp, s) for s in B.specs("LCDM")}

    def sha256(self) -> str:
        """One identity of the LCDM emulator files in use (in the order of FOLDERS)."""
        import hashlib
        from .tabemu_emulator import file_sha256  # haloemu: relative import
        root = load_config()["paths"]["data_root"]
        return hashlib.sha256("".join(file_sha256(os.path.join(root, f, "emulator", "tabemu_LCDM.npz")) for f in _emulators()).encode()).hexdigest()
