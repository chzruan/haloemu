"""Fetch the trained emulator files, which are not kept in the git repository.

``haloemu download`` (or :func:`fetch`) downloads one archive attached to the GitHub release of this version of
the package, checks every file against the ``SHA256SUMS`` list inside the archive and the whole set against the
checksums recorded in this package's ``manifest.json`` (``Registry.check``), and only then moves the files into
place: ``haloemu/artifacts`` next to the code, or the folder named by ``HALOEMU_ARTIFACTS``.

Only the Python standard library is used here.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.request

from . import __version__

#: the archive of the trained emulator files of this version
ARCHIVE = f"haloemu-emulators-{__version__}.tar.gz"
#: GitHub ``owner/repository`` whose release carries the archive
REPOSITORY = "chzruan/haloemu"
DEFAULT_URL = f"https://github.com/{REPOSITORY}/releases/download/v{__version__}/{ARCHIVE}"


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, out: str, quiet: bool) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": f"haloemu/{__version__}"})
    with urllib.request.urlopen(req, timeout=60) as r, open(out, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        got = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            got += len(chunk)
            if not quiet and total:
                print(f"\r  {got / 1e6:7.1f} / {total / 1e6:.1f} MB", end="", file=sys.stderr, flush=True)
    if not quiet:
        print(file=sys.stderr)


def _members(tar: tarfile.TarFile):
    """Plain files and folders with relative names only."""
    out = []
    for m in tar.getmembers():
        parts = m.name.split("/")
        if not (m.isfile() or m.isdir()) or m.name.startswith("/") or ".." in parts:
            raise ValueError(f"refusing archive member {m.name!r}")
        out.append(m)
    return out


def _verify_sums(folder: str) -> int:
    """Check every file against SHA256SUMS; no file may be missing or unlisted. Returns the number of files."""
    sums = os.path.join(folder, "SHA256SUMS")
    want = {}
    with open(sums) as f:
        for line in f:
            if line.strip():
                h, name = line.rstrip("\n").split("  ", 1)
                want[name] = h
    have = set()
    for dp, _, fn in os.walk(folder):
        for name in fn:
            rel = os.path.relpath(os.path.join(dp, name), folder).replace(os.sep, "/")
            if rel != "SHA256SUMS":
                have.add(rel)
    if have != set(want):
        raise RuntimeError(f"archive content does not match SHA256SUMS: missing {sorted(set(want) - have)[:5]}, "
                           f"unlisted {sorted(have - set(want))[:5]}")
    bad = [n for n, h in want.items() if _sha256(os.path.join(folder, n)) != h]
    if bad:
        raise RuntimeError(f"{len(bad)} file(s) do not match SHA256SUMS, e.g. {bad[:3]}")
    return len(want)


def fetch(url: str | None = None, dest: str | None = None, archive: str | None = None,
          force: bool = False, quiet: bool = False) -> str:
    """Download (or take ``archive``), check, and install the trained emulator files; return their folder.

    ``url`` defaults to ``HALOEMU_DOWNLOAD_URL`` or the GitHub release of this version; ``dest`` to the folder
    the registry reads (``haloemu/artifacts`` or ``HALOEMU_ARTIFACTS``). A non-empty ``dest`` is replaced only
    with ``force=True``.
    """
    from .registry import DEFAULT_MANIFEST, DEFAULT_ROOT, Registry

    dest = os.path.abspath(dest or DEFAULT_ROOT)
    if os.path.isdir(dest) and os.listdir(dest) and not force:
        raise FileExistsError(f"{dest} is not empty; use --force to replace it")
    parent = os.path.dirname(dest)
    os.makedirs(parent, exist_ok=True)
    work = tempfile.mkdtemp(prefix=".haloemu-download-", dir=parent)
    try:
        if archive is None:
            url = url or os.environ.get("HALOEMU_DOWNLOAD_URL") or DEFAULT_URL
            archive = os.path.join(work, ARCHIVE)
            if not quiet:
                print(f"downloading {url}", file=sys.stderr)
            _download(url, archive, quiet)
        staging = os.path.join(work, "artifacts")
        os.makedirs(staging)
        with tarfile.open(archive, "r:*") as tar:
            members = _members(tar)
            if hasattr(tarfile, "data_filter"):
                tar.extractall(staging, members=members, filter="data")
            else:                                                   # Python without extraction filters
                tar.extractall(staging, members=members)
        n = _verify_sums(staging)
        if not quiet:
            print(f"{n} files match SHA256SUMS; checking them against the manifest ...", file=sys.stderr)
        rep = Registry(root=staging, manifest_path=DEFAULT_MANIFEST).check()
        if rep["problems"]:
            raise RuntimeError(f"the downloaded files do not match this package's manifest: {rep['problems'][:3]} "
                               f"(is the archive for haloemu {__version__}?)")
        if os.path.exists(dest):
            shutil.rmtree(dest)
        os.replace(staging, dest)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    if not quiet:
        print(f"installed {n} files ({rep['checked']} trained emulators) in {dest}", file=sys.stderr)
    return dest
