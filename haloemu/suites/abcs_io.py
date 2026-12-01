"""Read ABCS cleaned halo catalogues for measurement.

Every measurement driver in the ABCS campaign goes through
:func:`load_cleaned_halos`, which enforces the cleaned-catalogue requirement
(:func:`require_cleaned`) and returns the same dictionary layout the halocat
measurement functions consume (``x, y, z, vx, vy, vz, Mtot``).

Reading pattern: the catalogue datasets are gzip+shuffle compressed with
about-1M-row chunks, so boolean/fancy indexing directly into a dataset is
pathologically slow.  Always read sequential slices and mask in numpy.

Coordinates: the archival files store box-centred positions in
[-L/2, L/2) Mpc/h; pycorr/Corrfunc periodic mode wants [0, L).  The shift is
``(pos + L/2) mod L`` with an explicit clamp for float rounding at the
boundary.
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np

DEFAULT_CHUNK_ROWS = 2_000_000


def cleaning_receipt_path(cleaned_path) -> Path:
    return Path(str(cleaned_path) + ".cleaning.json")


def read_cleaning_receipt(cleaned_path) -> dict:
    return json.loads(cleaning_receipt_path(cleaned_path).read_text())


def require_cleaned(path) -> dict:
    """Hard check that ``path`` is a verified cleaned catalogue.

    Returns the parsed cleaning receipt.  Raises if the file is missing,
    is not marked cleaned, or its receipt does not record a passed
    verification.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"cleaned catalogue missing: {path}")
    with h5py.File(path, "r") as h5:
        if not bool(h5.attrs.get("cleaned", False)):
            raise RuntimeError(f"catalogue is not marked cleaned: {path}")
    receipt_file = cleaning_receipt_path(path)
    if not receipt_file.is_file():
        raise RuntimeError(f"cleaning receipt missing: {receipt_file}")
    receipt = json.loads(receipt_file.read_text())
    if not receipt.get("verification", {}).get("passed", False):
        raise RuntimeError(f"cleaning verification did not pass: {receipt_file}")
    return receipt


def shift_positions_inplace(positions: np.ndarray, box_size: float) -> np.ndarray:
    """Box-centred [-L/2, L/2) -> [0, L), safe against float rounding."""
    positions += 0.5 * box_size
    np.mod(positions, box_size, out=positions)
    # float rounding can land exactly on L after the mod; clamp into range
    positions[positions >= box_size] -= box_size
    return positions


def load_cleaned_halos(
    simulation,
    logM_min: float,
    *,
    logM_max: float | None = None,
    need_velocity: bool = True,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    skip_receipt_check: bool = False,
):
    """Load a mass-selected cleaned catalogue as a halocat-style dict.

    Parameters
    ----------
    simulation : Simulation or path
        A :class:`haloemu.suites.abacus.Simulation` (its ``cleaned_path()``
        is used) or a direct path to a cleaned catalogue file.
    logM_min, logM_max : float
        Inclusive lower / exclusive upper mass selection in log10 Msun/h.
    need_velocity : bool
        Skip reading velocities when False (e.g. for clustering only).
    skip_receipt_check : bool
        Only for the cleaning pipeline's own internal reads.

    Returns
    -------
    data : dict
        ``x, y, z`` in [0, L) Mpc/h, ``vx, vy, vz`` in km/s (if requested),
        ``Mtot`` in Msun/h — the layout halocat's measurement functions take.
    info : dict
        ``box_size``, ``n_kept``, ``n_total``, ``particle_mass``,
        ``redshift``, ``path``.
    """
    if hasattr(simulation, "cleaned_path"):
        path = Path(simulation.cleaned_path())
    else:
        path = Path(simulation)
    if not skip_receipt_check:
        require_cleaned(path)

    mass_lo = 10.0 ** float(logM_min)
    mass_hi = None if logM_max is None else 10.0 ** float(logM_max)

    kept_mass, kept_pos, kept_vel = [], [], []
    with h5py.File(path, "r") as h5:
        header = json.loads(h5.attrs["header_json"])
        box_size = float(header["BoxSizeHMpc"])
        total = h5["mass"].shape[0]
        for start in range(0, total, chunk_rows):
            stop = min(start + chunk_rows, total)
            mass = h5["mass"][start:stop]
            keep = mass >= mass_lo
            if mass_hi is not None:
                keep &= mass < mass_hi
            if not keep.any():
                continue
            kept_mass.append(mass[keep])
            kept_pos.append(h5["position"][start:stop][keep])
            if need_velocity:
                kept_vel.append(h5["velocity"][start:stop][keep])

    if kept_mass:
        mass = np.concatenate(kept_mass)
        positions = np.concatenate(kept_pos)
    else:
        mass = np.empty(0, dtype=np.float32)
        positions = np.empty((0, 3), dtype=np.float32)
    shift_positions_inplace(positions, box_size)

    data = {
        "x": positions[:, 0], "y": positions[:, 1], "z": positions[:, 2],
        "Mtot": mass,
    }
    if need_velocity:
        velocities = (np.concatenate(kept_vel) if kept_vel
                      else np.empty((0, 3), dtype=np.float32))
        data.update({"vx": velocities[:, 0], "vy": velocities[:, 1],
                     "vz": velocities[:, 2]})

    info = {
        "box_size": box_size,
        "n_kept": int(mass.size),
        "n_total": int(total),
        "particle_mass": float(header["ParticleMassHMsun"]),
        "redshift": float(header["Redshift"]),
        "path": str(path),
    }
    return data, info
