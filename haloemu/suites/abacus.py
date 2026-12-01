"""AbacusSummit suite metadata: cosmologies, simulations, and the theta adapter.

This module is the single source of cosmological parameters for the ABCS
emulation campaign.  Analysis modules must never hard-code parameter values;
they build their theta vectors through :func:`theta_from_cosmology` /
:func:`theta_matrix` and address data through :class:`Simulation` paths.

Layering (many simulations share one cosmology — parameters are never
duplicated per realization)::

    Cosmology  ->  SimulationSuite  ->  Simulation (one realization)

The parameter table is a vendored copy of the canonical AbacusSummit
cosmologies CSV:

    source: <data>/HaloModel/hmd/cosmologies_abacussummit.csv
    sha256: a16b44111fce3464b96ca51e936b065a496ac99b0b4132dec4852b58f4600d74
    (98 rows: c000-c004, c009-c022, c100-c126, c130-c181)

Reference: https://abacussummit.readthedocs.io/en/latest/cosmologies.html

Theta convention for the z=0.50 emulator campaign
-------------------------------------------------
``ABCS_THETA_KEYS = (omega_b, omega_cdm, sigma8_cb, n_s, alpha_s, N_ur,
w0_fld, wa_fld)`` — the eight parameters actually varied across the
c100-c126 derivative grid and the c130-c181 emulator grid.

* ``h`` is EXCLUDED: on this grid h is derived by holding the CMB acoustic
  scale fixed, i.e. it is a deterministic function of the retained
  parameters.  Including it would add a collinear ninth direction to a
  79-point design.  It remains available as ``cosmology.h``.
* ``sigma8_cb`` (CDM+baryon amplitude) rather than A_s or sigma8_m: haloes
  trace the CDM+baryon field in Abacus (neutrinos are a smooth background),
  and sigma8_cb is the realized late-time amplitude.  A_s stays available
  in ``cosmology.parameters`` for an alternative-amplitude comparison.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------- paths
HOLDINGS_ROOT = Path("<data>/abcs_haloes")
PILOT_ROOT = Path("<data>/abcs_pilot")

COSMOLOGY_CSV = Path(__file__).parent / "data" / "cosmologies_abacussummit.csv"
COSMOLOGY_CSV_SHA256 = (
    "a16b44111fce3464b96ca51e936b065a496ac99b0b4132dec4852b58f4600d74"
)

#: per massive-neutrino species contribution to N_eff in the Abacus setup
_NEFF_PER_NCDM = 1.0132
#: sum m_nu [eV] = _MNU_COEFF * omega_ncdm (93.14 eV convention)
_MNU_COEFF = 93.14

ABCS_THETA_KEYS = (
    "omega_b", "omega_cdm", "sigma8_cb", "n_s",
    "alpha_s", "N_ur", "w0_fld", "wa_fld",
)

_NUMERIC_COLUMNS = (
    "omega_b", "omega_cdm", "h", "A_s", "n_s", "alpha_s", "N_ur",
    "N_ncdm", "omega_ncdm", "w0_fld", "wa_fld", "sigma8_m", "sigma8_cb",
)


def _load_table() -> dict[str, dict]:
    """Parse the vendored CSV into {cosmology id: parameter dict}."""
    table: dict[str, dict] = {}
    with COSMOLOGY_CSV.open(newline="") as handle:
        for row in csv.DictReader(handle):
            root = row["root"].strip()          # space-padded in the CSV
            match = re.fullmatch(r"abacus_cosm(\d{3})", root)
            if match is None:
                raise ValueError(f"unexpected root column entry: {root!r}")
            cid = f"c{match.group(1)}"
            params = {}
            for key in _NUMERIC_COLUMNS:
                cell = row[key].strip()
                if key == "omega_ncdm" and "," in cell:
                    # e.g. c019 lists one omega_ncdm per massive species;
                    # store the sum (what Omega_m and sum_mnu need)
                    species = tuple(float(x) for x in cell.split(","))
                    params["omega_ncdm_species"] = species
                    params[key] = sum(species)
                else:
                    params[key] = float(cell)
            params["notes"] = row["notes"].strip()
            table[cid] = params
    if len(table) != 98:
        raise ValueError(f"cosmology table has {len(table)} rows, expected 98")
    return table


_TABLE: dict[str, dict] | None = None
_COSMOLOGY_CACHE: dict[str, "Cosmology"] = {}


def _table() -> dict[str, dict]:
    global _TABLE
    if _TABLE is None:
        _TABLE = _load_table()
    return _TABLE


def _canonical_id(cosmo_id) -> str:
    """Accept 'c000', 'abacus_cosm000', '000', or an int; return 'cNNN'."""
    if isinstance(cosmo_id, (int, np.integer)):
        return f"c{int(cosmo_id):03d}"
    text = str(cosmo_id).strip()
    match = re.fullmatch(r"(?:abacus_cosm|c)?(\d{1,3})", text)
    if match is None:
        raise ValueError(f"cannot parse cosmology identifier: {cosmo_id!r}")
    return f"c{int(match.group(1)):03d}"


class Cosmology:
    """One AbacusSummit cosmology (parameters from the vendored table).

    Use :meth:`from_id`; all simulations of one cosmology share a single
    cached instance (``Cosmology.from_id("c000") is Cosmology.from_id(0)``).

    ``parameters`` holds the raw CSV row; ``derived_parameters`` holds
    quantities computed from it.  Both are exposed as attributes, e.g.
    ``cosmo.Omega_m``, ``cosmo.h``, ``cosmo.sigma8``, ``cosmo.ns``,
    ``cosmo.w0``, ``cosmo.wa``, ``cosmo.sum_mnu``, ``cosmo.N_eff``.
    """

    def __init__(self, cosmo_id: str, parameters: dict):
        self.id = cosmo_id
        self.parameters = dict(parameters)
        p = self.parameters
        self.derived_parameters = {
            "Omega_m": (p["omega_b"] + p["omega_cdm"] + p["omega_ncdm"])
            / p["h"] ** 2,
            "sigma8": p["sigma8_cb"],
            "sum_mnu": _MNU_COEFF * p["omega_ncdm"],
            "N_eff": p["N_ur"] + _NEFF_PER_NCDM * p["N_ncdm"],
            "ns": p["n_s"],
            "w0": p["w0_fld"],
            "wa": p["wa_fld"],
        }

    @classmethod
    def from_id(cls, cosmo_id) -> "Cosmology":
        cid = _canonical_id(cosmo_id)
        cached = _COSMOLOGY_CACHE.get(cid)
        if cached is None:
            try:
                params = _table()[cid]
            except KeyError:
                raise KeyError(
                    f"cosmology {cid} is not in the AbacusSummit table "
                    f"(known ids: c000-c004, c009-c022, c100-c126, c130-c181)"
                ) from None
            cached = _COSMOLOGY_CACHE[cid] = cls(cid, params)
        return cached

    def __getattr__(self, name: str):
        # only called when normal attribute lookup fails
        for source in ("parameters", "derived_parameters"):
            store = self.__dict__.get(source)
            if store is not None and name in store:
                return store[name]
        raise AttributeError(f"Cosmology has no attribute {name!r}")

    def __repr__(self) -> str:
        return f"Cosmology({self.id!r})"

    def __eq__(self, other) -> bool:
        return isinstance(other, Cosmology) and other.id == self.id

    def __hash__(self) -> int:
        return hash(("Cosmology", self.id))


def theta_from_cosmology(cosmology: Cosmology) -> np.ndarray:
    """The 8-parameter emulator theta vector (order = ABCS_THETA_KEYS)."""
    return np.array(
        [cosmology.parameters[key] for key in ABCS_THETA_KEYS], dtype=float
    )


def theta_matrix(cosmologies) -> np.ndarray:
    """Stack theta vectors for an iterable of Cosmology objects -> (N, 8)."""
    return np.vstack([theta_from_cosmology(c) for c in cosmologies])


_SIM_NAME_RE = re.compile(
    r"AbacusSummit_(?P<resolution>[A-Za-z0-9]+)_c(?P<cid>\d{3})"
    r"_ph(?P<phase>\d{3,4})"
)


class Simulation:
    """One simulation realization: ``AbacusSummit_<resolution>_<cNNN>_<phNNN>``.

    ``sim = Simulation("AbacusSummit_base_c000_ph000")`` gives
    ``sim.cosmology.id == "c000"``, ``sim.suite == "base"``,
    ``sim.phase == 0``.  The cosmology object is shared between all
    realizations of the same cosmology.
    """

    def __init__(self, name: str):
        match = _SIM_NAME_RE.fullmatch(name.strip())
        if match is None:
            raise ValueError(f"cannot parse simulation name: {name!r}")
        self.name = match.group(0)
        self.suite = match.group("resolution")
        self.cosmology = Cosmology.from_id(match.group("cid"))
        self.phase = int(match.group("phase"))

    @classmethod
    def from_name(cls, name: str) -> "Simulation":
        return cls(name)

    @classmethod
    def from_parts(cls, cosmo_id, phase: int, suite: str = "base") -> "Simulation":
        cid = _canonical_id(cosmo_id)
        return cls(f"AbacusSummit_{suite}_{cid}_ph{int(phase):03d}")

    # ------------------------------------------------------------- data paths
    def reduced_path(self, z_str: str = "0.500") -> Path:
        """Archival (uncleaned) reduction: existing holdings first, else pilot."""
        holdings = (HOLDINGS_ROOT / "catalogues/reduced" / f"z{z_str}"
                    / f"{self.name}.hdf5")
        if holdings.exists():
            return holdings
        return PILOT_ROOT / "reduced" / f"z{z_str}" / f"{self.name}.hdf5"

    def cleaned_path(self) -> Path:
        return (PILOT_ROOT / "cleaned" / self.suite / self.cosmology.id
                / f"ph{self.phase:03d}" / "halos_cleaned.hdf5")

    def measurement_dir(self) -> Path:
        return (PILOT_ROOT / "measurements" / self.suite / self.cosmology.id
                / f"ph{self.phase:03d}")

    def staging_raw_dir(self, z_str: str = "0.500") -> Path:
        return PILOT_ROOT / "staging/raw" / f"z{z_str}" / self.name

    def staging_cleaning_dir(self, z_str: str = "0.500") -> Path:
        return (PILOT_ROOT / "staging/cleaning" / f"z{z_str}" / self.name
                / "cleaned_halo_info")

    def header(self, redshift: float = 0.5) -> dict:
        """Simulation header via the offline abacusutils metadata bundle."""
        from abacusnbody.metadata import get_meta
        return get_meta(self.name, redshift=redshift)

    def particle_mass(self, redshift: float = 0.5) -> float:
        return float(self.header(redshift)["ParticleMassHMsun"])

    def __repr__(self) -> str:
        return f"Simulation({self.name!r})"

    def __eq__(self, other) -> bool:
        return isinstance(other, Simulation) and other.name == self.name

    def __hash__(self) -> int:
        return hash(("Simulation", self.name))


#: alias — one Simulation object is one realization of its cosmology
Realization = Simulation


class SimulationSuite:
    """The AbacusSummit "base" suite as used by the z=0.50 campaign.

    Frozen realization sets (decided 2026-08-04):

    * ``GRID``             — 79 emulator-design boxes: c100-c126 (derivative
      grid) + c130-c181 (emulator grid), all ph000.
    * ``FIDUCIAL``         — c000 ph000 (on disk with the grid).
    * ``ANCHOR_C000``      — c000 ph000-ph024: the 25-phase ensemble anchor.
    * ``ANCHOR_SECONDARY`` — c001-c004 x ph000-ph005: the matched-phase
      validation set of the frozen-seed note.
    """

    name = "base"
    box_size = 2000.0            # Mpc/h
    z_str = "0.500"
    redshift = 0.5

    GRID_COSMOLOGY_IDS = tuple(
        f"c{i:03d}" for i in (*range(100, 127), *range(130, 182))
    )

    def __init__(self):
        self.GRID = tuple(
            Simulation.from_parts(cid, 0) for cid in self.GRID_COSMOLOGY_IDS
        )
        self.FIDUCIAL = Simulation.from_parts("c000", 0)
        self.ANCHOR_C000 = tuple(
            Simulation.from_parts("c000", ph) for ph in range(25)
        )
        self.ANCHOR_SECONDARY = tuple(
            Simulation.from_parts(f"c{c:03d}", ph)
            for c in range(1, 5) for ph in range(6)
        )

    def all_z050(self) -> tuple:
        """Every realization the campaign measures (128 in total)."""
        return (*self.GRID, *self.ANCHOR_C000, *self.ANCHOR_SECONDARY)

    def grid_theta_matrix(self) -> np.ndarray:
        return theta_matrix([sim.cosmology for sim in self.GRID])


_BASE_SUITE: SimulationSuite | None = None


def base_suite() -> SimulationSuite:
    """Shared singleton of the base-suite description."""
    global _BASE_SUITE
    if _BASE_SUITE is None:
        _BASE_SUITE = SimulationSuite()
    return _BASE_SUITE


def resolve_simulations(spec: str) -> list[Simulation]:
    """Turn a driver CLI selector into a simulation list.

    Accepted: ``grid`` (79 design boxes), ``fiducial`` (c000 ph000),
    ``anchor-c000`` (25 phases), ``anchor-secondary`` (c001-c004 x ph000-005),
    ``anchors`` (both anchor sets), ``all`` (every campaign box, 128), or a
    comma-separated list of full simulation names.
    """
    suite = base_suite()
    named = {
        "grid": list(suite.GRID),
        "fiducial": [suite.FIDUCIAL],
        "anchor-c000": list(suite.ANCHOR_C000),
        "anchor-secondary": list(suite.ANCHOR_SECONDARY),
        "anchors": list(suite.ANCHOR_C000) + list(suite.ANCHOR_SECONDARY),
        "all": list(suite.all_z050()),
    }
    key = spec.strip().lower()
    if key in named:
        return named[key]
    return [Simulation(name) for name in spec.split(",") if name.strip()]


if __name__ == "__main__":       # print simulation names for Slurm sim-lists
    import sys as _sys
    for _sim in resolve_simulations(_sys.argv[1] if len(_sys.argv) > 1
                                    else "all"):
        print(_sim.name)
