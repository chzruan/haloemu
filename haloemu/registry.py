"""Artifact registry: ``(property, gravity, z)`` → artifact; predict dispatch.

Layout::

    haloemu/artifacts/<property>/<gravity>/z<z:.2f>/{emulator.pkl, meta.json}

indexed by ``haloemu/manifest.json``. Key string: ``"b_cum/LCDM/z0.25"``.

Two kinds of manifest entry, mirroring the plugin ABCs:

- ``kind="trained"`` — a pickled artifact with weights. Its ``depends`` are
  TRAIN-time data deps (upstream halocat product changed ⇒ retrain).
- ``kind="derived"`` — a recipe with no weights; ``predict()`` resolves its
  ``depends_on`` artifacts through the registry and runs ``plugin.derive()``.
  Its ``depends`` are PREDICT-time recipe deps, each pinned to the upstream
  artifact's content hash (upstream changed ⇒ re-pin + re-validate).

External dependencies (e.g. **colossus** supplying the EH98 baseline to
``pk_mm``/``xi_mm``) are recorded in entries/meta but never resolved by the
registry. (``b_diff`` no longer has any: its n̄ now comes from the in-suite
``hmf`` artifact — the gated freyja→hmf swap; freyja remains only an optional
cross-check in :mod:`.bias_differential.nbar`.)

Float redshifts are snapped to the nearest registered key within ``Z_TOL`` —
no exact-float matching. Three properties are also served between their
registered redshifts, from z = 0.25 to 1.00, where z is the true redshift:
``hmf`` (:mod:`haloemu.properties.hmf_redshift`) and, since 2026-12-19, the
density-threshold labels ``b_nbar_pt`` and ``xi_hh_nbar_pt``
(:mod:`haloemu.properties.pt_backbone.threshold_redshift`). One recipe built
on them is served there too, without an entry of its own at those redshifts:
``xi_hh_massbin`` (the halo correlation function in mass bins: the same recipe
on the three labels at the redshift asked for; tested against measured mass
bins on 2026-12-19). The other recipes built on the two threshold labels alone
(``b_nbar``, ``xi_hh_nbar``) stay at z = 0.25.

Since 2026-12-21 the density-threshold velocity labels (``vel_nbar_pt_m10``
and the second, third and fourth moments) also answer at any true redshift
from 0.25 to 1.00
(:mod:`haloemu.properties.pt_backbone.velocity_redshift`): within 0.002 of
the trained redshifts 0.5054, 0.7482 and 0.9990 the emulators trained there
(the entries ``vel_nbar_pt_*_node``), elsewhere the interpolation between the
four trained redshifts at fixed number density (the method of
``xi_hh_nbar_pt``, applied to every moment about zero). Outside the range
they raise. The ``*_mixed37`` labels stay at z = 0.25.

Since later on 2026-12-21 the thirteen mass-bin velocity labels
``vel_massbin_*`` are served from z = 0.25 to 1.00 too, without an entry of
their own at those redshifts: the recipe of z = 0.25
(:func:`haloemu.properties.vel_massbin.convert`, not changed) on the
threshold velocity labels, ``xi_hh_nbar_pt`` and ``hmf`` at the redshift
asked for, as ``xi_hh_massbin`` (``VEL_RECIPES_AT_REDSHIFT``; tested against
measured mass bins on 2026-12-21). Within 0.005 of 0.25 they answer as
before, in every number and every text.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle

PKG_ROOT = os.path.dirname(os.path.abspath(__file__))
#: the trained emulator files are not in the git repository: ``haloemu download`` puts them here, or
#: ``HALOEMU_ARTIFACTS`` (set before importing haloemu) names another folder that holds them
DEFAULT_ROOT = os.environ.get("HALOEMU_ARTIFACTS") or os.path.join(PKG_ROOT, "artifacts")
DEFAULT_MANIFEST = os.path.join(PKG_ROOT, "manifest.json")
Z_TOL = 0.005
#: labels that are also served at a true redshift between their registered ones
#: (haloemu.properties.pt_backbone.threshold_redshift; ``hmf`` has its own hook)
PT_THRESHOLD_AT_REDSHIFT = ("b_nbar_pt", "xi_hh_nbar_pt")
#: recipes built on those labels (and ``hmf``) that are served at the same redshifts, from the ingredients at the redshift
#: asked for. Every other recipe built on them is refused away from z = 0.25 (``Registry.load_dependency``)
RECIPES_AT_REDSHIFT = ("xi_hh_massbin",)
#: the density-threshold velocity labels that also answer at any redshift from 0.25 to 1.00 (the trained redshifts 0.5054, 0.7482,
#: 0.9990 and the interpolation between the four trained ones), and the labels kept at z = 0.25 that are refused away from it with
#: a sentence (haloemu.properties.pt_backbone.velocity_redshift)
VEL_THRESHOLD_AT_REDSHIFT = (
    "vel_nbar_pt_m10", "vel_nbar_pt_msum_mdif", "vel_nbar_pt_c20", "vel_nbar_pt_c02", "vel_nbar_pt_m30_m12", "vel_nbar_pt_m30",
    "vel_nbar_pt_m12", "vel_nbar_pt_c30", "vel_nbar_pt_c12", "vel_nbar_pt_m40_m22_m04", "vel_nbar_pt_m40", "vel_nbar_pt_m22",
    "vel_nbar_pt_m04", "vel_nbar_pt_c40", "vel_nbar_pt_c22", "vel_nbar_pt_c04")
VEL_THRESHOLD_KEPT_AT_Z025 = ("vel_nbar_pt_m10_mixed37", "vel_nbar_pt_c20_mixed37", "vel_nbar_pt_c02_mixed37")
#: the recipes built on the threshold velocity labels, ``xi_hh_nbar_pt`` and ``hmf`` that are served at the same redshifts, from
#: the ingredients at the redshift asked for (2026-12-21): the thirteen mass-bin velocity labels (haloemu.properties.vel_massbin).
#: Kept apart from ``RECIPES_AT_REDSHIFT``, the recipes on the two threshold labels of the correlation function alone
VEL_RECIPES_AT_REDSHIFT = (
    "vel_massbin_m10", "vel_massbin_c20", "vel_massbin_c02", "vel_massbin_m30", "vel_massbin_m12", "vel_massbin_c30", "vel_massbin_c12",
    "vel_massbin_m40", "vel_massbin_m22", "vel_massbin_m04", "vel_massbin_c40", "vel_massbin_c22", "vel_massbin_c04")


class MassPredictionNotSupportedError(TypeError):
    """Artifact has no public arbitrary-mass prediction interface."""


def key(prop: str, gravity: str, z: float) -> str:
    """Canonical addressing key, e.g. ``"b_cum/LCDM/z0.25"``."""
    return f"{prop}/{gravity}/z{float(z):.2f}"


def artifact_dir(prop: str, gravity: str, z: float, root: str | None = None) -> str:
    return os.path.join(root or DEFAULT_ROOT, prop, gravity,
                        f"z{float(z):.2f}")


def artifact_path(prop: str, gravity: str, z: float, root: str | None = None) -> str:
    return os.path.join(artifact_dir(prop, gravity, z, root), "emulator.pkl")


def meta_path(prop: str, gravity: str, z: float, root: str | None = None) -> str:
    return os.path.join(artifact_dir(prop, gravity, z, root), "meta.json")


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


#: paths already checked this process, keyed by (path, mtime_ns, size) — so
#: the several Registry instances the suite creates hash each file once.
_VERIFIED: set = set()


class ArtifactIntegrityError(OSError):
    """A registered artifact does not match its recorded content hash."""


def _jsonable(obj):
    """Best-effort conversion of meta values to JSON-serializable types."""
    import numpy as np
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj



def embedded_base_problems(key_: str, art, live, dep: dict) -> list:
    """Compare the emulator embedded in ``art`` with the released one.

    ``art.base_artifact`` is the embedded copy, ``live`` the released
    emulator it was copied from. Both are evaluated at one point on the
    frozen-seed convention. A composed emulator rebuilt on an out-of-date
    base and installed with consistent checksums is caught here and nowhere
    else (review of 2026-09-18, finding F10).
    """
    import numpy as np

    from .core import debias
    base = art.base_artifact
    try:
        th = getattr(live, "x_mean", getattr(live, "x_mean_", None))
        if th is None:
            # a base without a design centre of its own (the
            # density-threshold bias): the embedding emulator supplies the
            # point to compare at
            th = getattr(art, "base_check_theta", None)
        th = np.asarray(th, dtype=float)
        a = np.asarray(debias.call_frozen_seed(base, "predict", th))
        b = np.asarray(debias.call_frozen_seed(live, "predict", th))
    except Exception as exc:                               # noqa: BLE001
        return [{"kind": "embedded", "key": key_,
                 "detail": f"could not compare: {exc}"}]
    problems = []
    if a.shape != b.shape or not np.allclose(a, b, rtol=1e-12, atol=0.0,
                                             equal_nan=True):
        problems.append({
            "kind": "embedded", "key": key_,
            "detail": f"embedded {type(base).__name__} predicts "
                      f"differently from the registered "
                      f"{dep['property']}/{dep.get('gravity')} it is "
                      f"pinned to"})
    if (debias.get_block(base) is None) != (debias.get_block(live) is None):
        problems.append({
            "kind": "embedded", "key": key_,
            "detail": "embedded base and registered base disagree on "
                      "whether a seed-debias block is attached"})
    return problems

class Registry:
    """Load, list, register, and predict suite artifacts."""

    def __init__(self, root: str | None = None,
                 manifest_path: str | None = None, *, verify: bool = True):
        #: verify each artifact's sha256 against the manifest on first load
        #: (once per file per process). ``False`` skips it — the hash of a
        #: 7 MB pickle costs ~20 ms, paid once on the cold path.
        self.verify = bool(verify)
        self.root = root or DEFAULT_ROOT
        self.manifest_path = manifest_path or (
            DEFAULT_MANIFEST if root is None
            else os.path.join(root, "manifest.json"))
        self._cache: dict[str, object] = {}
        self._man: dict | None = None
        self._man_stamp = None

    # ---------------- manifest ----------------

    def manifest(self) -> dict:
        """The parsed manifest, cached against the file's (mtime, size).

        Every ``load``/``entry``/``predict`` resolves a redshift through
        ``_snap_z``, which reads this — eight JSON re-parses per ``xi_hh``
        prediction before the cache. An external edit is still picked up,
        because the stamp changes with it.
        """
        try:
            st = os.stat(self.manifest_path)
        except OSError:
            self._man, self._man_stamp = None, None
            return {"artifacts": []}
        stamp = (st.st_mtime_ns, st.st_size)
        if self._man is None or self._man_stamp != stamp:
            with open(self.manifest_path) as f:
                self._man = json.load(f)
            self._man_stamp = stamp
        return self._man

    def _write_manifest(self, man: dict) -> None:
        tmp = self.manifest_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(man, f, indent=2, sort_keys=False)
            f.write("\n")
        os.replace(tmp, self.manifest_path)
        self._man, self._man_stamp = None, None       # force a re-read

    def list(self) -> list[dict]:
        """Manifest entries, sorted by key."""
        return sorted(self.manifest()["artifacts"], key=lambda e: e["key"])

    def entry(self, prop: str, gravity: str, z: float) -> dict | None:
        z = self._snap_z(prop, gravity, z)
        k = key(prop, gravity, z)
        for e in self.manifest()["artifacts"]:
            if e["key"] == k:
                return e
        return None

    def _snap_z(self, prop: str, gravity: str, z: float) -> float:
        """Snap a float z to the nearest registered redshift within Z_TOL."""
        zs = [e["redshift"] for e in self.manifest()["artifacts"]
              if e["property"] == prop and e["gravity"] == gravity]
        if not zs:
            return float(z)
        best = min(zs, key=lambda ze: abs(ze - z))
        return best if abs(best - z) <= Z_TOL else float(z)

    # ---------------- integrity ----------------

    def _verify_file(self, path: str, k: str) -> None:
        """Check one artifact against the sha256 the manifest recorded.

        The manifest hashes each pickle at registration and nothing ever
        checked it again, so an edited or truncated artifact loaded and
        predicted without complaint. Verified once per (path, mtime, size)
        per process.
        """
        want = None
        for e in self.manifest()["artifacts"]:
            if e["key"] == k:
                want = e.get("sha256")
                break
        self._verify_hash(path, want, k)

    def _verify_hash(self, path, want, k):
        st = os.stat(path)
        # Include the expected identity: two registries may pin the same path
        # differently, even when its bytes have not changed.
        stamp = (path, st.st_mtime_ns, st.st_size, want)
        if stamp in _VERIFIED:
            return
        if want:
            got = _sha256(path)
            if got != want:
                raise ArtifactIntegrityError(
                    f"{k}: {path} does not match the manifest sha256 "
                    f"(recorded {want[:16]}…, found {got[:16]}…). The "
                    f"artifact was modified after registration — re-register "
                    f"it, or load with Registry(verify=False) if you know "
                    f"why it differs.")
        _VERIFIED.add(stamp)

    def check(self) -> dict:
        """Audit the whole registry: file hashes, pins, embedded bases.

        Three classes of problem, all previously invisible:

        - ``file`` — a trained artifact whose bytes no longer match its
          recorded ``sha256``.
        - ``pin`` — a predict-time dependency whose ``pinned_sha256`` no
          longer matches the upstream artifact on disk. Audited for
          trained AND derived entries: a recipe's pins (``b_diff`` →
          ``hmf``, ...) are the only record of what it was validated
          against. (Until R4 of the HMF review the loop skipped derived
          entries, so six of the ten hmf pins refreshed by the 2026-09-03
          promotion were never checked.)
        - ``embedded`` — a cross-gravity boost whose EMBEDDED copy of its
          base artifact predicts differently from the registered base it is
          pinned to. The pin hashes the upstream file, not the copy that is
          actually used, so this drift is exactly what it cannot see.

        Files are resolved against THIS registry's root, like ``load``, so
        a scratch copy of the registry is audited on its own files rather
        than the package's.

        Returns ``{"checked": n, "problems": [ ... ]}`` with ``n`` the
        number of trained artifacts.
        """
        import numpy as np
        problems = []
        n = 0
        for e in self.manifest()["artifacts"]:
            if e["kind"] == "trained":
                n += 1
                p = artifact_path(e["property"], e["gravity"],
                                  float(e["redshift"]), self.root)
                if os.path.exists(p) and e.get("sha256"):
                    got = _sha256(p)
                    if got != e["sha256"]:
                        problems.append({"kind": "file", "key": e["key"],
                                         "detail": f"sha256 {got[:16]}… != "
                                                   f"{e['sha256'][:16]}…"})
                elif not os.path.exists(p):
                    problems.append({"kind": "file", "key": e["key"],
                                     "detail": "artifact file missing"})
            for dep in e.get("depends", []):
                if not dep.get("pinned_sha256"):
                    continue
                if dep.get("component") is not None:
                    try:
                        self.load_dependency(e["property"], dep["property"],
                                             e["gravity"], e["redshift"])
                    except Exception as exc:
                        problems.append({"kind": "pin", "key": e["key"],
                                         "detail": str(exc)})
                    continue
                up = artifact_path(dep["property"],
                                   dep.get("gravity", e["gravity"]),
                                   float(dep.get("redshift", e["redshift"])),
                                   self.root)
                if not os.path.exists(up):
                    problems.append({"kind": "pin", "key": e["key"],
                                     "detail": f"upstream {dep['property']} "
                                               f"missing"})
                elif _sha256(up) != dep["pinned_sha256"]:
                    problems.append({"kind": "pin", "key": e["key"],
                                     "detail": f"{dep['property']} changed "
                                               f"since it was pinned"})
            if e.get("meta_sha256"):
                mp = meta_path(e["property"], e["gravity"], e["redshift"], self.root)
                if not os.path.exists(mp) or _sha256(mp) != e["meta_sha256"]:
                    problems.append({"kind": "metadata", "key": e["key"],
                                     "detail": "metadata sidecar does not match its manifest sha256"})
        for e in self.manifest()["artifacts"]:
            if e["kind"] != "trained":
                continue
            try:
                art = self.load(e["property"], e["gravity"], e["redshift"])
            except Exception as exc:                       # noqa: BLE001
                problems.append({"kind": "file", "key": e["key"],
                                 "detail": f"load failed: {exc}"})
                continue
            base = getattr(art, "base_artifact", None)
            if base is None:
                continue
            # an emulator that embeds a copy of another one records it as
            # an "embedded-base" dependency (the composed fRn1 density
            # chain, 2026-09-18); older cross-gravity boosts record their
            # base as their first predict-time dependency
            dep = next((d for d in e.get("depends", [])
                        if d.get("dep_kind") == "embedded-base"), None) \
                or next((d for d in e.get("depends", [])
                         if d.get("dep_kind", "").startswith("predict-time")),
                        None)
            if dep is None:
                continue
            try:
                live = self.load(dep["property"], dep.get("gravity", "LCDM"),
                                 float(dep.get("redshift", e["redshift"])))
            except Exception as exc:                       # noqa: BLE001
                problems.append({"kind": "embedded", "key": e["key"],
                                 "detail": f"could not compare: {exc}"})
                continue
            problems.extend(embedded_base_problems(e["key"], art, live, dep))
        return {"checked": n, "problems": problems}

    # ---------------- load / predict ----------------

    def load(self, prop: str, gravity: str, z: float):
        """Unpickle (and cache) the trained artifact for one key."""
        z = self._snap_z(prop, gravity, z)
        if prop == "hmf" and self.entry(prop, gravity, z) is None:
            between = self._hmf_between(gravity, z)
            if between is not None:
                return between
        if prop in PT_THRESHOLD_AT_REDSHIFT and self.entry(prop, gravity, z) is None:
            between = self._pt_threshold_between(prop, gravity, z)
            if between is not None:
                return between
        if prop in VEL_THRESHOLD_AT_REDSHIFT + VEL_THRESHOLD_KEPT_AT_Z025 and self.entry(prop, gravity, z) is None:
            at = self._vel_threshold_at(prop, gravity, z)
            if at is not None:
                return at
        k = key(prop, gravity, z)
        if k in self._cache:
            return self._cache[k]
        p = artifact_path(prop, gravity, z, self.root)
        if not os.path.exists(p):
            if self.entry(prop, gravity, z) is not None:
                raise FileNotFoundError(
                    f"{k} is released but its file is missing (expected {p}). The trained emulator files are "
                    f"downloaded separately: run `haloemu download` (or set HALOEMU_ARTIFACTS to the folder "
                    f"that holds them)")
            raise FileNotFoundError(
                f"no artifact for {k} (expected {p}); see `haloemu list`")
        if self.verify:
            self._verify_file(p, k)
        with open(p, "rb") as f:
            art = pickle.load(f)
        # The JSON sidecar is the registry's human- and machine-readable
        # metadata authority. Merge it into artifacts that expose ``.meta`` so
        # programmatic callers see support changes made without repickling the
        # numerical weights. Pickle-only keys remain available as fallbacks.
        mp = meta_path(prop, gravity, z, self.root)
        entry = self.entry(prop, gravity, z) or {}
        if self.verify and entry.get("meta_sha256"):
            self._verify_hash(mp, entry["meta_sha256"], k + " metadata")
        if os.path.exists(mp) and isinstance(getattr(art, "meta", None), dict):
            with open(mp) as f:
                sidecar = json.load(f)
            art.meta = {**art.meta, **sidecar}
        bind_registry = getattr(art, "bind_registry", None)
        if callable(bind_registry):
            bind_registry(self)
        hmf_dep = self.dependency_info(prop, "hmf", gravity, z)
        if (hmf_dep and hmf_dep.get("component")
                and isinstance(getattr(art, "meta", None), dict)):
            art.meta["hmf_dependency"] = hmf_dep
        self._cache[k] = art
        return art

    def _hmf_between(self, gravity: str, z: float):
        """The mass function at a redshift without an emulator of its own, or ``None`` if it is not served there."""
        from .properties import hmf_redshift
        if (gravity not in hmf_redshift.THETA_KEYS or not hmf_redshift.served_redshift(z)
                or any(self.entry(hmf_redshift.NODE_PROPERTY, g, label) is None
                       for g in hmf_redshift.THETA_KEYS for label in (0.50, 0.75, 1.00))):
            return None
        shared = self._cache.get("hmf between redshifts")
        if shared is None:
            shared = self._cache["hmf between redshifts"] = hmf_redshift.RedshiftInterpolator(self)
        return hmf_redshift.HMFAtRedshift(shared, gravity, z)

    def _pt_threshold_between(self, prop: str, gravity: str, z: float):
        """``b_nbar_pt`` / ``xi_hh_nbar_pt`` at a redshift without an emulator released under that label: the object that
        answers at the true redshift ``z`` (0.25 to 1.00), or ``None`` where the emulators of the redshifts 0.50, 0.75 and
        1.00 are not released in this registry. A redshift outside the range raises (a ``FileNotFoundError`` that says so)."""
        from .properties.pt_backbone import threshold_redshift
        return threshold_redshift.at_redshift(self, prop, gravity, z)

    def _vel_threshold_at(self, prop: str, gravity: str, z: float):
        """A density-threshold velocity label at a redshift without an emulator released under that label: the object that
        answers at the true redshift ``z`` (0.25 to 1.00: a trained redshift's own emulator within 0.002 of 0.5054, 0.7482,
        0.9990, the interpolation between the trained redshifts elsewhere), or ``None`` where the emulators of those
        redshifts are not released in this registry. A redshift outside the range raises (a ``FileNotFoundError`` that says
        so), and so do the labels kept at z = 0.25."""
        from .properties.pt_backbone import velocity_redshift
        return velocity_redshift.at_redshift(self, prop, gravity, z)

    def _recipe_redshift_served(self, consumer: str, prop: str, gravity: str, z: float) -> None:
        """Raise the error of the threshold labels, naming the recipe, for a redshift at which a recipe of
        ``RECIPES_AT_REDSHIFT`` or ``VEL_RECIPES_AT_REDSHIFT`` is not served: outside z = 0.25 to 1.00, the range in which
        all its ingredients (the threshold labels and ``hmf``) answer. ``prop``: the threshold label being loaded for it.
        Nothing is raised where the emulators of the other redshifts are not released in this registry: the missing emulator
        is then reported as it always was."""
        from .properties import hmf_redshift
        from .properties.pt_backbone import threshold_redshift
        if prop in VEL_THRESHOLD_AT_REDSHIFT:
            from .properties.pt_backbone import velocity_redshift
            if not velocity_redshift.released(self, prop, gravity):
                return
        elif not threshold_redshift.released(self, prop, gravity):
            return
        if not (threshold_redshift.served_redshift(z) and hmf_redshift.served_redshift(z)):
            lo, hi = threshold_redshift.Z_RANGE
            raise threshold_redshift.RedshiftNotServed(f"{consumer} is served from z = {lo} to {hi} (true redshift), got z = {z}")

    def dependency_info(self, consumer: str, prop: str, gravity: str, z: float):
        """The explicit manifest dependency used by a registered recipe.

        A consumer may list one property twice: its recipe dependency and a
        second one for a single method, marked ``"use"`` (``b_nbar_k0``'s
        ``predict_diff`` reads the default mass function). The entry without
        ``"use"`` is the recipe's, whatever the order."""
        import copy
        entry = self.entry(consumer, gravity, z) or {}
        deps = [d for d in entry.get("depends", []) if d.get("property") == prop]
        dep = next((d for d in deps if "use" not in d), deps[0] if deps else None)
        return copy.deepcopy(dep)

    def load_dependency(self, consumer: str, prop: str, gravity: str, z: float):
        """Resolve a recipe ingredient, including pinned earlier HMFs.

        An earlier HMF emulator kept inside the current one is selected only
        by an explicit manifest declaration: the historical raw emulator
        (``component="historical_raw"``) or the cleaned direct emulator of
        2026-09-09 (``component="previous_default"``). Its original pickle
        checksum must equal the consumer's existing pin. Ordinary
        ``load('hmf', ...)`` remains the current cleaned default.
        """
        dep = self.dependency_info(consumer, prop, gravity, z) or {}
        if (prop in PT_THRESHOLD_AT_REDSHIFT and consumer != prop
                and self.entry(prop, dep.get("gravity", gravity), dep.get("redshift", z)) is None):
            # the two threshold labels answer at any redshift from 0.25 to 1.00 on their own (2026-12-19); what is built
            # on them alone (the plain labels) was released and tested at z = 0.25 only. The mass bins of xi_hh and
            # (2026-12-21) of the velocity moments are the exception: tested against measured mass bins at the other
            # redshifts, served there
            if consumer not in RECIPES_AT_REDSHIFT + VEL_RECIPES_AT_REDSHIFT:
                raise FileNotFoundError(
                    f"{consumer} is released at z = 0.25 only (asked: z = {z}); between z = 0.25 and 1.00 "
                    f"{prop} itself is served: Registry.predict({prop!r}, {gravity!r}, z, theta)")
            self._recipe_redshift_served(consumer, prop, gravity, z)
        if (prop in VEL_THRESHOLD_AT_REDSHIFT and consumer != prop
                and self.entry(prop, dep.get("gravity", gravity), dep.get("redshift", z)) is None):
            # the threshold velocity labels answer at any redshift from 0.25 to 1.00 on their own (2026-12-21). The
            # mass-bin velocity moments built on them follow since later that day (tested against measured mass bins at
            # the other redshifts); anything else built on them stays at z = 0.25
            if consumer not in VEL_RECIPES_AT_REDSHIFT:
                raise FileNotFoundError(
                    f"{consumer} is released at z = 0.25 only (asked: z = {z}); between z = 0.25 and 1.00 "
                    f"{prop} itself is served: Registry.predict({prop!r}, {gravity!r}, z, theta)")
            self._recipe_redshift_served(consumer, prop, gravity, z)
        art = self.load(prop, dep.get("gravity", gravity), dep.get("redshift", z))
        if dep.get("component") is None:
            return art
        return self._dependency_component(consumer, prop, art, dep)

    @staticmethod
    def _dependency_component(consumer, prop, art, dep):
        from haloemu.properties.hmf_strict_routes import HMFStrictRouter
        if prop == "hmf" and isinstance(art, HMFStrictRouter):
            if (dep.get("component") == "historical_raw"
                    and dep.get("cleaning") == "raw" and dep.get("route") == "legacy"):
                return art.pinned_historical_raw(dep.get("pinned_sha256"))
            if (dep.get("component") == "previous_default"
                    and dep.get("cleaning") == "strict" and dep.get("route") == "direct"):
                from haloemu.properties.hmf_ratio import HMFRatioRouter
                if isinstance(art, HMFRatioRouter):
                    return art.pinned_previous_default(dep.get("pinned_sha256"))
        raise ArtifactIntegrityError(f"{consumer}: unsupported dependency component {dep}")

    def predict(self, prop: str, gravity: str, z: float, theta, **kw):
        """Dispatch a prediction at raw θ.

        Trained property → ``artifact.predict(theta, **kw)``.
        Derived property → resolve ``depends_on`` artifacts via the registry
        and run ``plugin.derive(deps, theta, **kw)``.
        """
        from .core import memo
        from .core import theta as theta_mod
        from .properties import DerivedProperty, get_plugin_class
        cls = get_plugin_class(prop)
        if issubclass(cls, DerivedProperty):
            # load() snaps z per dependency; bind the plugin to the snapped
            # z of its first dependency (informational — recipes read the
            # authoritative z from their upstream artifacts).
            #
            # The memo scope lives exactly as long as the recipe: a recipe
            # evaluates the same ingredient at the same theta repeatedly
            # (xi_hh: b_cum, hmf and xi_mm six times each), and outside the
            # scope memoisation is off, so nothing else in the suite can be
            # served a stale prediction.
            with memo.scope():
                deps = {d: self.load_dependency(prop, d, gravity, z)
                        for d in cls.depends_on}
                for d in cls.optional_depends:
                    try:
                        deps[d] = self.load_dependency(prop, d, gravity, z)
                    except FileNotFoundError:
                        deps[d] = None
                z_eff = (self._snap_z(cls.depends_on[0], gravity, z)
                         if cls.depends_on else float(z))
                # a recipe has no theta_keys of its own; a named theta is
                # resolved against its first dependency's, which is the
                # same set the recipe echoes back in its result
                if cls.depends_on:
                    theta = theta_mod.normalize(
                        theta, deps[cls.depends_on[0]].theta_keys)
                result = cls(gravity, z_eff).derive(deps, theta, **kw)
                # report the HMF the recipe's inventory entry declares
                hmf_dep = self.dependency_info(prop, "hmf", gravity, z)
                if isinstance(result, dict) and hmf_dep is not None:
                    result["hmf_dependency"] = hmf_dep
                return result
        return self.load(prop, gravity, z).predict(theta, **kw)

    def predict_mass(self, prop: str, gravity: str, z: float, theta,
                     log10M, *, extrapolate: bool | str | None = None, **kw):
        """Predict a mass-coordinate property at arbitrary ``log10M``.

        This is the public registry route to the cumulative linear-bias
        emulator's guarded empirical continuation above its trained mass cap.
        Artifacts without a ``predict_mass`` interface fail explicitly rather
        than silently interpolating or extrapolating the wrong coordinate.
        """
        art = self.load(prop, gravity, z)
        fn = getattr(art, "predict_mass", None)
        if not callable(fn):
            raise MassPredictionNotSupportedError(
                f"{key(prop, gravity, self._snap_z(prop, gravity, z))} "
                "does not support arbitrary-mass prediction")
        # extra keywords (e.g. the hmf router's ``route``) go to the artifact
        if extrapolate is not None:
            kw["extrapolate"] = extrapolate
        return fn(theta, log10M, **kw)

    # ---------------- register ----------------

    def register(self, prop: str, gravity: str, z: float, *,
                 artifact=None, meta: dict | None = None,
                 kind: str = "trained", depends: list | None = None,
                 accuracy: dict | None = None, pin_meta: bool = False) -> dict:
        """Persist an artifact (trained) or recipe (derived) + manifest entry.

        ``pin_meta=True`` records the metadata sidecar's sha256 in the entry
        (always done for the HMF routers), so that ``check()`` notices an
        edited sidecar.

        ``depends`` entries: ``{"property"|"external": name, "dep_kind":
        "train-time"|"predict-time", ...}``; predict-time deps on registry
        artifacts are pinned to the upstream pickle's sha256 automatically.
        """
        from . import __version__

        if kind not in ("trained", "derived"):
            raise ValueError(f"kind must be trained|derived, got {kind!r}")
        z = float(z)
        k = key(prop, gravity, z)
        d = artifact_dir(prop, gravity, z, self.root)
        entry: dict = {
            "key": k, "property": prop, "gravity": gravity, "redshift": z,
            "kind": kind, "code_version": __version__,
            "depends": [], "accuracy": _jsonable(accuracy or {}),
        }

        if kind == "trained":
            if artifact is None:
                raise ValueError("trained registration requires artifact=")
            os.makedirs(d, exist_ok=True)
            p = artifact_path(prop, gravity, z, self.root)
            with open(p, "wb") as f:
                pickle.dump(artifact, f)
            entry["path"] = os.path.relpath(p, PKG_ROOT)
            entry["sha256"] = _sha256(p)
            entry["artifact_class"] = (type(artifact).__module__ + "."
                                       + type(artifact).__qualname__)
        else:
            os.makedirs(d, exist_ok=True)

        for dep in (depends or []):
            dep = dict(dep)
            if ("property" in dep
                    and str(dep.get("dep_kind", "")).startswith("predict-time")):
                # cross-gravity/-z deps (e.g. an fRn1 MG-boost composing
                # with its LCDM base artifact) carry explicit keys
                up = artifact_path(dep["property"],
                                   dep.get("gravity", gravity),
                                   float(dep.get("redshift", z)), self.root)
                if dep.get("component") is not None:
                    upstream = self.load(dep["property"], dep.get("gravity", gravity),
                                         float(dep.get("redshift", z)))
                    self._dependency_component(prop, dep["property"], upstream, dep)
                elif os.path.exists(up):
                    dep["pinned_sha256"] = _sha256(up)
            entry["depends"].append(dep)

        if meta is not None:
            mp = meta_path(prop, gravity, z, self.root)
            with open(mp, "w") as f:
                # compact on purpose: velocity meta blocks carry O(1e6)
                # numbers, and indent=2 put one per line (15 MB files,
                # ~500k-line git diffs per re-registration). Read with
                # json.load / python3 -m json.tool as before.
                json.dump(_jsonable(meta), f, separators=(",", ":"))
                f.write("\n")
            entry["meta_path"] = os.path.relpath(mp, PKG_ROOT)
            if pin_meta or type(artifact).__name__ in ("HMFStrictRouter", "HMFRatioRouter"):
                entry["meta_sha256"] = _sha256(mp)

        # rebuild rather than mutate: manifest() hands back its cached dict
        man = dict(self.manifest())
        man["artifacts"] = sorted(
            [e for e in man["artifacts"] if e["key"] != k] + [entry],
            key=lambda e: e["key"])
        self._write_manifest(man)
        self._cache.pop(k, None)
        if prop in ("hmf", "hmf_node"):
            self._cache.pop("hmf between redshifts", None)
        return entry
