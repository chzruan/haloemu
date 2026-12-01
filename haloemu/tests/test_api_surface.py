"""The library / campaign boundary, kept honest by a test.

``haloemu/properties/`` used to hold 145 modules of which only 31 were
reachable from any prediction — the other 114 were sweeps, gates, evidence
runs and figure code, installed as part of the package and impossible to
tell apart from library code by reading the directory. They now live in
``haloemu.campaigns``.

A directory split only stays meaningful if something checks it, so these
tests assert the two invariants that make the boundary real: no library
module imports a campaign module, and every module left in ``properties``
is reachable from the plugin table or the core.
"""

from __future__ import annotations

import ast
import pathlib
import re

import pytest

HALOEMU = pathlib.Path(__file__).resolve().parent.parent
PROPERTIES = HALOEMU / "properties"
CAMPAIGNS = HALOEMU / "campaigns"


def _imported_modules(path: pathlib.Path) -> set[str]:
    """Dotted ``haloemu.*`` module names imported by one file."""
    out: set[str] = set()
    try:
        tree = ast.parse(path.read_text())
    except SyntaxError:                     # pragma: no cover - syntax is CI'd
        return out
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
                "haloemu"):
            out.add(node.module)
        elif isinstance(node, ast.Import):
            out.update(a.name for a in node.names
                       if a.name.startswith("haloemu"))
    return out


def _is_package_path(path: pathlib.Path) -> bool:
    """True when every directory between ``haloemu`` and the file is a package."""
    directory = path.parent
    while directory != HALOEMU:
        if not (directory / "__init__.py").exists():
            return False
        directory = directory.parent
    return True


def _library_files():
    """Every shipped library file: core, registry, cli, suites, properties.

    Files under non-package directories (``properties/plots/...``: figure
    scripts and the provenance source snapshots that campaigns copy next
    to their candidate artifacts) are not importable library code and do
    not ship, so they are not held to the boundary.
    """
    for path in HALOEMU.rglob("*.py"):
        rel = path.relative_to(HALOEMU)
        if rel.parts[0] in ("campaigns", "tests", "__pycache__"):
            continue
        if not _is_package_path(path):
            continue
        yield path


#: Library -> campaign imports that are known and tolerated for now. Each
#: entry is a debt with a reason; do not add to this list to make the test
#: pass — remove the dependency instead.
#:
#: None since 2026-11-12: the one entry, the density-threshold velocity route
#: (``properties/velocity_nbar_massbin.py`` serving through
#: ``campaigns/velocity_nbar_massbin_serve.py``), went with the removal of
#: the velocity emulators (git tag v0.2.0 has it).
KNOWN_LIBRARY_TO_CAMPAIGN_IMPORTS: set = set()


def test_no_library_module_imports_a_campaign_module():
    offenders = []
    for path in _library_files():
        for mod in _imported_modules(path):
            if mod.startswith("haloemu.campaigns") and (
                    str(path.relative_to(HALOEMU)), mod
                    ) not in KNOWN_LIBRARY_TO_CAMPAIGN_IMPORTS:
                offenders.append(f"{path.relative_to(HALOEMU)} -> {mod}")
    assert not offenders, (
        "library code must not depend on the campaign record; move the "
        "shared piece into haloemu/properties (or core) instead:\n  "
        + "\n  ".join(offenders))


def test_every_properties_module_is_reachable():
    """No new one-off may accumulate in ``properties`` unnoticed."""
    from haloemu.properties import PROPERTY_MODULES

    names = {p.stem for p in PROPERTIES.glob("*.py")} - {"__init__"}
    packages = {d.name for d in PROPERTIES.iterdir()
                if d.is_dir() and (d / "__init__.py").exists()}

    reachable = {m.split(".")[2] for m, _ in PROPERTY_MODULES.values()}
    for path in _library_files():
        if path.parent == PROPERTIES and path.stem in names:
            continue                                  # a candidate, not a root
        for mod in _imported_modules(path):
            if mod.startswith("haloemu.properties."):
                reachable.add(mod.split(".")[2])

    seen, stack = set(), list(reachable)
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        sources = ([PROPERTIES / f"{name}.py"] if name in names
                   else sorted((PROPERTIES / name).glob("*.py"))
                   if name in packages else [])
        for src in sources:
            for mod in _imported_modules(src):
                if mod.startswith("haloemu.properties."):
                    stack.append(mod.split(".")[2])

    orphans = sorted(names - seen)
    assert not orphans, (
        "these modules sit in haloemu/properties but nothing in the library "
        f"reaches them — they belong in haloemu/campaigns: {orphans}")


def test_campaigns_is_not_packaged():
    import tomllib
    cfg = tomllib.loads((HALOEMU.parent / "pyproject.toml").read_text())
    exclude = cfg["tool"]["setuptools"]["packages"]["find"].get("exclude", [])
    assert any(e.startswith("haloemu.campaigns") for e in exclude), (
        "haloemu.campaigns must stay out of the wheel")


@pytest.mark.parametrize("directory", ["properties", "campaigns"])
def test_no_stale_module_paths_in_the_tree(directory):
    """Nothing may still point at the pre-move location of a moved module."""
    moved = {p.stem for p in CAMPAIGNS.glob("*.py")} - {"__init__"}
    stale = []
    for path in sorted((HALOEMU / directory).rglob("*.py")):
        text = path.read_text()
        for name in moved:
            # whole dotted name only: ``velocity_nbar`` moved, but
            # ``haloemu.properties.velocity_nbar_massbin`` is a library
            # module whose name merely starts with it
            pattern = rf"haloemu\.properties\.{re.escape(name)}(?![A-Za-z0-9_])"
            if re.search(pattern, text):
                stale.append(f"{path.relative_to(HALOEMU)}: {name}")
    assert not stale, "stale haloemu.properties paths: " + ", ".join(stale)
