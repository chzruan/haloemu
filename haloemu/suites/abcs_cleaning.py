"""Apply AbacusSummit merger-tree cleaning to already-reduced catalogues.

The archival reductions in the holdings keep every CompaSO L1 halo in
sorted-superslab order (``cleaned=False``).  The public ``cleaned_halo_info``
files are row-aligned with ``halo_info`` per superslab (abacusutils asserts
exactly this before column-stacking them), so cleaning can be applied as a
positional join onto a reduced file without re-downloading the raw
``halo_info``:

* rows with ``N_total == 0`` were merged away — drop them;
* surviving rows get ``N = N_total`` and ``mass = N_total x particle mass``;
* positions and velocities are NOT touched by cleaning — copied unchanged.

Every box passes :func:`verify_alignment` (hard checks) before anything is
written; the one-off pilot additionally runs
:func:`verify_join_vs_abacusutils` against the reference implementation
(``CompaSOHaloCatalog(cleaned=True)`` on raw + cleaning files).

Output schema ``abacus_halo_cleaned_minimal`` v1: datasets ``id`` (uint64),
``N`` (uint32), ``mass`` (float32, Msun/h), ``position`` (float32 (N,3),
box-centred Mpc/h), ``velocity`` (float32 (N,3), km/s); attrs carry the
copied ``header_json``, ``cleaned=True``, row counts, and provenance.
A ``<file>.cleaning.json`` receipt records the verification outcome — the
measurement drivers refuse catalogues without a passed receipt.
"""

from __future__ import annotations

import datetime
import glob
import hashlib
import json
import os
import time
from pathlib import Path

import h5py
import numpy as np

from .abcs_io import cleaning_receipt_path

SCHEMA_NAME = "abacus_halo_cleaned_minimal"
SCHEMA_VERSION = "1.0.0"
DEFAULT_CHUNK_ROWS = 2_000_000
_CHUNK_1D = 1_048_576          # match the archival files' chunking
_CHUNK_2D = 349_525


def _module_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _open_asdf(path):
    """Open an AbacusSummit ASDF file (registers the blosc decompressor)."""
    try:
        import abacusnbody.data.asdf  # noqa: F401  (side-effect import)
    except Exception:
        pass
    import asdf
    return asdf.open(path, lazy_load=True, memmap=False)


def read_cleaning_columns(cleaning_dir, fields=("N_total", "haloindex")):
    """Concatenate columns from ``cleaned_halo_info_*.asdf`` in sorted order.

    Sorted filename order matches the sorted-superslab row order of the
    reduced files.  Returns ``{"fields": {...}, "files": [...],
    "rows_per_file": [...]}``.
    """
    files = sorted(glob.glob(os.path.join(str(cleaning_dir),
                                          "cleaned_halo_info_*.asdf")))
    if not files:
        raise FileNotFoundError(
            f"no cleaned_halo_info_*.asdf under {cleaning_dir}")
    columns = {name: [] for name in fields}
    rows_per_file = []
    for filename in files:
        with _open_asdf(filename) as af:
            data = af.tree["data"]
            first = np.asarray(data[fields[0]])
            rows_per_file.append(int(first.shape[0]))
            columns[fields[0]].append(first)
            for name in fields[1:]:
                block = np.asarray(data[name])
                if block.shape[0] != first.shape[0]:
                    raise RuntimeError(
                        f"column length mismatch in {filename}: "
                        f"{name} has {block.shape[0]} rows, "
                        f"{fields[0]} has {first.shape[0]}")
                columns[name].append(block)
    return {
        "fields": {name: np.concatenate(parts)
                   for name, parts in columns.items()},
        "files": [os.path.basename(f) for f in files],
        "rows_per_file": rows_per_file,
    }


#: minimum fraction of surviving rows whose particle count is unchanged by
#: cleaning (N_total == N). A one-row misalignment drives this to ~0, so it
#: is a sharp positional check; in practice most haloes gain nothing.
MIN_UNCHANGED_FRACTION = 0.5


def verify_alignment(reduced_path, cleaning, *,
                     chunk_rows: int = DEFAULT_CHUNK_ROWS) -> dict:
    """Hard row-alignment checks between a reduced file and cleaning columns.

    The cleaning ``haloindex`` is a per-superslab sequential row label
    (``slab_prefix + row``), NOT the CompaSO ``id`` stored in the reduced
    file — the two are different identifier schemes.  Alignment is
    positional, exactly as abacusutils asserts, and is verified by (any
    failure raises):

    1. total cleaning rows == reduced ``n_halos`` == length of ``id``;
    2. ``haloindex`` is exactly sequential within every cleaning file and
       the per-file starting labels increase across files (so the sorted
       concatenation order matches the sorted-superslab reduced order);
    3. per row, ``N_total == 0`` (merged away) or ``N_total >= N``
       (cleaning only ever adds particles to survivors);
    4. at least ``MIN_UNCHANGED_FRACTION`` of surviving rows have
       ``N_total == N`` exactly (a one-row shift destroys this).

    Returns a summary dict with survivor statistics.
    """
    n_total_col = cleaning["fields"]["N_total"]
    haloindex = cleaning["fields"].get("haloindex")
    rows_per_file = list(cleaning.get("rows_per_file", []))
    n_rows = int(n_total_col.shape[0])

    if haloindex is not None and rows_per_file:
        bounds = np.cumsum([0] + rows_per_file)
        starts = []
        for f, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:])):
            seg = np.asarray(haloindex[lo:hi], dtype=np.int64)
            if seg.size and not np.array_equal(
                    seg - seg[0], np.arange(seg.size, dtype=np.int64)):
                raise RuntimeError(
                    f"haloindex not sequential in cleaning file "
                    f"{cleaning['files'][f]} — misalignment, aborting")
            starts.append(int(seg[0]) if seg.size else None)
        present = [s for s in starts if s is not None]
        if present != sorted(present):
            raise RuntimeError(
                "cleaning files are not in superslab order — aborting")

    with h5py.File(reduced_path, "r") as h5:
        n_halos = int(h5.attrs["n_halos"])
        n_ids = int(h5["id"].shape[0])
        if not (n_rows == n_halos == n_ids):
            raise RuntimeError(
                f"row-count mismatch for {reduced_path}: cleaning={n_rows}, "
                f"attrs n_halos={n_halos}, id rows={n_ids}")
        sum_n_reduced = 0
        n_unchanged = 0
        for start in range(0, n_rows, chunk_rows):
            stop = min(start + chunk_rows, n_rows)
            n_red = h5["N"][start:stop].astype(np.int64)
            n_tot = np.asarray(n_total_col[start:stop], dtype=np.int64)
            violation = (n_tot != 0) & (n_tot < n_red)
            if violation.any():
                bad = int(np.nonzero(violation)[0][0]) + start
                raise RuntimeError(
                    f"cleaning invariant violated at row {bad} of "
                    f"{reduced_path}: 0 < N_total < N — misalignment, "
                    "aborting")
            n_unchanged += int(np.count_nonzero((n_tot > 0)
                                                & (n_tot == n_red)))
            sum_n_reduced += int(n_red.sum())

    survivors = int(np.count_nonzero(n_total_col))
    unchanged_fraction = n_unchanged / max(survivors, 1)
    if unchanged_fraction < MIN_UNCHANGED_FRACTION:
        raise RuntimeError(
            f"only {100 * unchanged_fraction:.1f}% of surviving rows have "
            f"N_total == N (require >= {100 * MIN_UNCHANGED_FRACTION:.0f}%) "
            f"for {reduced_path} — misalignment, aborting")
    return {
        "n_rows": n_rows,
        "n_survivors": survivors,
        "n_merged_away": n_rows - survivors,
        "survivor_fraction": survivors / n_rows,
        "unchanged_fraction": unchanged_fraction,
        "sum_N_reduced": sum_n_reduced,
        "sum_N_total": int(np.asarray(n_total_col, dtype=np.int64).sum()),
        "haloindex_checked": haloindex is not None and bool(rows_per_file),
    }


def _create_output(h5, n_estimate: int):
    kw = {"compression": "gzip", "compression_opts": 4, "shuffle": True}
    make = h5.create_dataset
    return {
        "id": make("id", shape=(0,), maxshape=(None,), dtype=np.uint64,
                   chunks=(_CHUNK_1D,), **kw),
        "N": make("N", shape=(0,), maxshape=(None,), dtype=np.uint32,
                  chunks=(_CHUNK_1D,), **kw),
        "mass": make("mass", shape=(0,), maxshape=(None,), dtype=np.float32,
                     chunks=(_CHUNK_1D,), **kw),
        "position": make("position", shape=(0, 3), maxshape=(None, 3),
                         dtype=np.float32, chunks=(_CHUNK_2D, 3), **kw),
        "velocity": make("velocity", shape=(0, 3), maxshape=(None, 3),
                         dtype=np.float32, chunks=(_CHUNK_2D, 3), **kw),
    }


def _append(dataset, values):
    start = dataset.shape[0]
    dataset.resize(start + values.shape[0], axis=0)
    dataset[start:] = values


def apply_join_cleaning(reduced_path, cleaning_dir, out_path, *,
                        cleaning: dict | None = None,
                        chunk_rows: int = DEFAULT_CHUNK_ROWS,
                        logger=print) -> dict:
    """Produce a cleaned catalogue from a reduced file + cleaning columns.

    ``cleaning`` may be passed pre-loaded (tests); otherwise it is read from
    ``cleaning_dir``.  Runs :func:`verify_alignment` first (hard checks),
    streams the surviving rows to ``out_path``, and writes the
    ``.cleaning.json`` receipt.  Returns the receipt dict.
    """
    t0 = time.time()
    reduced_path = Path(reduced_path)
    out_path = Path(out_path)
    if cleaning is None:
        cleaning = read_cleaning_columns(cleaning_dir)
    alignment = verify_alignment(reduced_path, cleaning,
                                 chunk_rows=chunk_rows)
    logger(f"[clean] {reduced_path.name}: alignment ok — "
           f"{alignment['n_survivors']}/{alignment['n_rows']} survive "
           f"({100 * alignment['survivor_fraction']:.2f}%)")

    n_total_col = cleaning["fields"]["N_total"]
    n_rows = alignment["n_rows"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")

    with h5py.File(reduced_path, "r") as src:
        header = json.loads(src.attrs["header_json"])
        particle_mass = float(header["ParticleMassHMsun"])
        with h5py.File(tmp_path, "w") as dst:
            out = _create_output(dst, alignment["n_survivors"])
            for start in range(0, n_rows, chunk_rows):
                stop = min(start + chunk_rows, n_rows)
                n_tot = np.asarray(n_total_col[start:stop], dtype=np.int64)
                keep = n_tot > 0
                if not keep.any():
                    continue
                kept_n = n_tot[keep]
                _append(out["id"], src["id"][start:stop][keep]
                        .astype(np.uint64))
                _append(out["N"], kept_n.astype(np.uint32))
                _append(out["mass"],
                        (kept_n * particle_mass).astype(np.float32))
                _append(out["position"], src["position"][start:stop][keep])
                _append(out["velocity"], src["velocity"][start:stop][keep])
            dst.attrs["schema_name"] = SCHEMA_NAME
            dst.attrs["schema_version"] = SCHEMA_VERSION
            dst.attrs["cleaned"] = True
            dst.attrs["header_json"] = src.attrs["header_json"]
            dst.attrs["n_raw"] = alignment["n_rows"]
            dst.attrs["n_halos"] = alignment["n_survivors"]
            dst.attrs["n_merged_away"] = alignment["n_merged_away"]
            dst.attrs["source_reduced_path"] = str(reduced_path)
            dst.attrs["source_reduced_size"] = reduced_path.stat().st_size
            dst.attrs["cleaning_files_json"] = json.dumps(cleaning["files"])
            dst.attrs["code_sha256"] = _module_sha256()
            dst.attrs["created"] = (
                datetime.datetime.now(datetime.timezone.utc).isoformat())
    os.replace(tmp_path, out_path)

    receipt = {
        "schema": f"{SCHEMA_NAME} {SCHEMA_VERSION}",
        "output": str(out_path),
        "output_size_bytes": out_path.stat().st_size,
        "source_reduced_path": str(reduced_path),
        "source_reduced_size": reduced_path.stat().st_size,
        "cleaning_files": cleaning["files"],
        "cleaning_rows_per_file": cleaning["rows_per_file"],
        "verification": {"passed": True, "checks": alignment},
        "elapsed_seconds": round(time.time() - t0, 1),
        "code_sha256": _module_sha256(),
        "created": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    cleaning_receipt_path(out_path).write_text(json.dumps(receipt, indent=2))
    logger(f"[clean] wrote {out_path} "
           f"({receipt['output_size_bytes'] / 1e9:.2f} GB, "
           f"{receipt['elapsed_seconds']} s)")
    return receipt


def verify_join_vs_abacusutils(simulation, *, logger=print) -> dict:
    """PILOT ONLY: byte-level check of the join against abacusutils.

    Takes a :class:`haloemu.suites.abacus.Simulation` whose raw halo_info
    and cleaning ASDF are still staged (``KEEP_RAW=1`` pilot run).
    abacusutils requires the canonical archive layout
    (``SIM/halos/zX.XXX/halo_info`` + ``cleaning/SIM/zX.XXX/
    cleaned_halo_info``), which the staging area does not use, so a
    temporary symlink shim is built automatically.

    Loads the reference cleaned catalogue with ``CompaSOHaloCatalog``
    (whole box in memory, tens of GB — run inside a >= 128 GB
    allocation; the returned ``N`` column is the cleaned ``N_total``)
    and asserts against the joined file:

    * identical survivor id sets (after sorting);
    * identical ``N`` per id;
    * ``mass`` equal to ``N x ParticleMassHMsun`` at float32;
    * positions and velocities bitwise equal per id.
    """
    import tempfile
    from pathlib import Path

    from abacusnbody.data.compaso_halo_catalog import CompaSOHaloCatalog
    from .abacus import base_suite

    raw_halo_info = Path(simulation.staging_raw_dir()) / "halo_info"
    cleaning_dir = Path(simulation.staging_cleaning_dir())
    joined_path = simulation.cleaned_path()
    if not raw_halo_info.is_dir():
        raise FileNotFoundError(f"staged raw missing: {raw_halo_info}")
    if not cleaning_dir.is_dir():
        raise FileNotFoundError(f"staged cleaning missing: {cleaning_dir}")

    z_name = f"z{base_suite().z_str}"
    with tempfile.TemporaryDirectory(prefix="abcs_shim_") as tmp:
        shim = Path(tmp)
        halos_dir = shim / simulation.name / "halos" / z_name
        halos_dir.mkdir(parents=True)
        (halos_dir / "halo_info").symlink_to(raw_halo_info)
        clean_z = shim / "cleaning" / simulation.name / z_name
        clean_z.mkdir(parents=True)
        (clean_z / "cleaned_halo_info").symlink_to(cleaning_dir)
        cat = CompaSOHaloCatalog(
            # cleandir must be a Path — abacusutils calls .parent on it
            halos_dir, cleaned=True, cleandir=shim / "cleaning",
            fields=["id", "N", "x_L2com", "v_L2com"], subsamples=False,
        )
    halos = cat.halos
    ref_keep = np.asarray(halos["N"]) > 0
    ref_id = np.asarray(halos["id"])[ref_keep]
    ref_n = np.asarray(halos["N"])[ref_keep]
    ref_pos = np.asarray(halos["x_L2com"])[ref_keep]
    ref_vel = np.asarray(halos["v_L2com"])[ref_keep]
    ref_order = np.argsort(ref_id, kind="stable")

    with h5py.File(joined_path, "r") as h5:
        header = json.loads(h5.attrs["header_json"])
        particle_mass = float(header["ParticleMassHMsun"])
        got_id = h5["id"][:]
        got_order = np.argsort(got_id, kind="stable")
        checks = {}
        checks["survivor_ids_equal"] = bool(
            np.array_equal(ref_id[ref_order],
                           got_id[got_order].astype(ref_id.dtype)))
        if not checks["survivor_ids_equal"]:
            raise RuntimeError(
                f"survivor id sets differ: reference {ref_id.size} rows, "
                f"joined {got_id.size} rows")
        checks["N_equal"] = bool(
            np.array_equal(ref_n[ref_order].astype(np.int64),
                           h5["N"][:][got_order].astype(np.int64)))
        checks["mass_equal_float32"] = bool(
            np.array_equal(
                (ref_n[ref_order] * particle_mass).astype(np.float32),
                h5["mass"][:][got_order]))
        checks["position_equal"] = bool(
            np.array_equal(ref_pos[ref_order].astype(np.float32),
                           h5["position"][:][got_order]))
        checks["velocity_equal"] = bool(
            np.array_equal(ref_vel[ref_order].astype(np.float32),
                           h5["velocity"][:][got_order]))

    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise RuntimeError(
            f"join-cleaning does not reproduce abacusutils: {failed}")
    logger(f"[clean-pilot] all reference checks passed on {joined_path}")
    return checks
