#!/usr/bin/env python3
"""haloemu CLI: ``haloemu {download,list,check,predict,train,validate} ...``.

Examples::

    haloemu download          # the trained emulator files (once, after installing)
    haloemu list
    haloemu check
    haloemu predict b_cum --gravity LCDM --redshift 0.25 \
        --theta 0.31,0.677,0.967,0.83
    haloemu predict xi_mm --theta Omega_m=0.31,h=0.677,n_s=0.967,S_8=0.83
    haloemu predict b_diff --theta 0.31,0.677,0.967,0.83 --out b_diff.hdf5
    haloemu train b_cum --gravity LCDM --redshift 0.25 --imodels 1-64
    haloemu validate b_cum --gravity LCDM --redshift 0.25
"""

from __future__ import annotations

import argparse
import json
import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # noqa: E402


def _theta(spec: str):
    """Parse ``0.31,0.677,0.967,0.83`` or ``Omega_m=0.31,h=0.677,...``.

    The named form is checked against the artifact's ``theta_keys``
    downstream, so a mis-ordered vector fails instead of predicting a
    plausible wrong curve.
    """
    parts = [p.strip() for p in str(spec).split(",") if p.strip()]
    named = [p for p in parts if "=" in p]
    if named and len(named) != len(parts):
        raise ValueError(
            "--theta must be all positional (0.31,0.677,...) or all named "
            "(Omega_m=0.31,h=0.677,...), not a mix")
    if named:
        out = {}
        for p in parts:
            k, v = p.split("=", 1)
            out[k.strip()] = float(v)
        return out
    return [float(p) for p in parts]


def _theta_list(spec: str):
    """Positional-only float list (for ``--log10M``)."""
    return [float(v) for v in str(spec).split(",") if v.strip()]


def cmd_list(args) -> int:
    from .registry import Registry
    reg = Registry(args.root)
    entries = reg.list()
    if not entries:
        print(f"no artifacts registered (manifest: {reg.manifest_path})")
        return 0
    wk = max(len(e["key"]) for e in entries) + 2
    print(f"{'key':<{wk}}{'kind':<9}{'class/deps':<46}accuracy")
    for e in entries:
        if e["kind"] == "trained":
            desc = e.get("artifact_class", "?")
        else:
            deps = [d.get("property") or d.get("external", "?")
                    for d in e["depends"]]
            desc = "recipe(" + ", ".join(deps) + ")"
        acc = e.get("accuracy") or {}

        def _fmt(k, v):
            if isinstance(v, float):
                # only fractional/ratio metrics are percentages; chi and
                # absolute residuals (km/s, km^2/s^2, ...) are not
                if "frac" in k or "ratio" in k:
                    return f"{k}={v:.3%}"
                return f"{k}={v:.4g}"
            return f"{k}={v}"

        acc_s = ", ".join(_fmt(k, v)
                          for k, v in list(acc.items())[:2]) or "-"
        print(f"{e['key']:<{wk}}{e['kind']:<9}{desc:<46}{acc_s}")
    return 0


def cmd_download(args) -> int:
    """Download, check and install the trained emulator files (they are not in the git repository)."""
    from .download import fetch
    dest = fetch(url=args.url, dest=args.dest, archive=args.archive, force=args.force)
    if args.dest:
        print(f"set HALOEMU_ARTIFACTS={dest} before importing haloemu to use these files")
    return 0


def cmd_check(args) -> int:
    """Audit artifact integrity: hashes, pins, embedded bases."""
    from .registry import Registry
    rep = Registry(args.root).check()
    problems = rep["problems"]
    print(f"checked {rep['checked']} trained artifacts")
    if not problems:
        print("no problems found")
        return 0
    width = max(len(p["key"]) for p in problems) + 2
    for p in problems:
        print(f"  {p['kind']:<10}{p['key']:<{width}}{p['detail']}")
    print(f"\n{len(problems)} problem(s). 'embedded' means a boost's built-in "
          f"copy of its base artifact differs from the registered base it is "
          f"pinned to — the manifest pin hashes the upstream file, not the "
          f"copy that is used.")
    return 1


def cmd_predict(args) -> int:
    """Report unsupported prediction requests as CLI errors, without a traceback."""
    from .registry import MassPredictionNotSupportedError
    try:
        return _predict(args)
    except (ValueError, MassPredictionNotSupportedError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except KeyError as exc:
        # a label that is not served (for instance one removed on 2026-11-12): one line, not a Python error listing
        if exc.args and str(exc.args[0]).startswith("unknown property"):
            print(str(exc.args[0]), file=sys.stderr)
            return 2
        raise


def _predict(args) -> int:
    import numpy as np
    from .registry import MassPredictionNotSupportedError, Registry
    reg = Registry(args.root)
    theta = _theta(args.theta)
    if args.log10m is not None:
        mass = _theta_list(args.log10m)
        if not mass:
            print("--log10M requires at least one comma-separated value",
                  file=sys.stderr)
            return 2
        try:
            res = reg.predict_mass(
                args.property, args.gravity, args.redshift, theta, mass,
                extrapolate=False if args.no_extrapolate else None)
        except MassPredictionNotSupportedError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        values = np.asarray(res, dtype=float)
        if values.ndim != 1 or values.shape != (len(mass),):
            raise ValueError(
                "CLI arbitrary-mass prediction expects one theta vector and "
                "one output value per requested mass")
        art = reg.load(args.property, args.gravity, args.redshift)
        # an emulator may state its own mass support (halo_dispersion: the trained masses only from this command)
        branch = art.meta.get("mass_branch_label") or (
            "bounded strict support" if art.meta.get("default_cleaning") == "strict"
            else "clamped" if args.no_extrapolate else "guarded high-mass continuation")
        print(f"# {args.property} {args.gravity} z~{args.redshift:g} "
              f"theta={theta} ({branch})")
        print("# log10M  value")
        for m, value in zip(mass, values):
            print(f"{m:8.3f}  {value:9.5f}")
        if args.out:
            np.savez(args.out, log10M=np.asarray(mass), value=values,
                     theta=theta, extrapolate=not args.no_extrapolate)
            print(f"wrote {args.out}")
        return 0
    res = reg.predict(args.property, args.gravity, args.redshift, theta)
    if isinstance(res, dict) and res.get("hmf_dependency", {}).get("component"):
        dep = res["hmf_dependency"]
        print(f"# HMF ingredient: cleaning={dep['cleaning']}, route={dep['route']}, "
              f"pinned_sha256={dep['pinned_sha256']}")
    if isinstance(res, dict) and "b_diff" in res:     # b_diff result dict
        if args.out:
            from .properties.bias_differential.driver import write_hdf5
            write_hdf5(res, args.out, attrs={"gravity": args.gravity})
            print(f"wrote {args.out}")
        x, b, e = res["x_grid"], res["b_diff"], res["b_err"]
        print(f"# {args.property} {args.gravity} z={res['redshift']:g} "
              f"theta={theta}")
        print(f"# checks: {res['checks']['b_le_bcum']=} "
              f"{res['checks']['monotonic']=} {res['checks']['boundary_ok']=}")
        if res.get("r_ab_available"):
            print(f"# r_ab guard: ok={res['r_ab_ok']} "
                  f"max|r_ab-1|={res['r_ab_max_dev']:.4f} "
                  f"(tol {res['r_ab_tol']:g})")
        for i in range(0, x.size, max(1, x.size // 12)):
            print(f"{x[i]:8.3f}  {b[i]:9.5f}  ± {e[i]:.5f}")
        return 0
    if isinstance(res, dict):
        # a product that returns a dictionary and has no printed form here
        # (b_nbar_pt, xi_hh_nbar_pt): the arrays can be saved, the rest is a
        # Python call
        if args.out:
            numbers = (int, float, np.integer, np.floating)
            np.savez(args.out, **{k: v for k, v in res.items()
                                  if isinstance(v, np.ndarray)
                                  or (isinstance(v, numbers) and not isinstance(v, bool))})
            print(f"wrote {args.out} (the arrays and numbers; the 'validity' "
                  "record with the limits is not in the file)")
        print(f"# {args.property} {args.gravity} z={args.redshift:g} "
              f"theta={theta}: a dictionary with the keys "
              f"{sorted(res)}; use Registry.predict in Python"
              + ("" if args.out else " (or --out to save its arrays and numbers)"))
        return 0
    arr = np.asarray(res)
    art = reg.load(args.property, args.gravity, args.redshift)
    print(f"# {args.property} {args.gravity} z~{args.redshift:g} theta={theta}")
    if arr[0].ndim == 1:                              # 1-D curve artifacts
        coord = np.asarray(getattr(art, "coord",
                                   getattr(art, "thresholds", [])))
        for c, v in zip(coord, arr[0]):
            print(f"{c:8.3f}  {v:9.5f}")
    else:                                             # surfaces (pairs x r, ...)
        coord = np.asarray(getattr(art, "r", []))
        print(f"# surface {arr[0].shape}; "
              f"finite {np.isfinite(arr[0]).mean():.0%}; "
              f"range [{np.nanmin(arr[0]):.4g}, {np.nanmax(arr[0]):.4g}]")
        if hasattr(art, "pair_keys"):
            for ip, pk in enumerate(art.pair_keys):
                row = arr[0][ip]
                print(f"  M{pk[0]}xM{pk[1]}: "
                      f"[{np.nanmin(row):.4g}, {np.nanmax(row):.4g}]")
    if args.out:
        np.savez(args.out, coord=coord, value=arr, theta=theta)
        print(f"wrote {args.out}")
    return 0


def _routed_entry(reg, prop: str, gravity: str, z: float):
    """The manifest entry for ``(prop, gravity, z)`` if the registered
    artifact is a known HMF router, any artifact whose meta sidecar
    declares ``routes``, or a release whose sidecar carries a ``release``
    block, else ``None``.

    A plugin's ``build`` knows nothing about routers: re-training such a
    key would overwrite the router with a plain artifact and silently
    drop the adopted default and its preserved historical routes (the
    ``retrain_warning`` in the router meta was, until R4, the only
    guard). ``cmd_train`` refuses unless ``--force-legacy`` is given.
    """
    from .registry import PKG_ROOT
    e = reg.entry(prop, gravity, z)
    if e is None:
        return None
    if str(e.get("artifact_class", "")).endswith(
            (".HMFRoutedEmulator", ".HMFBracketRouter", ".HMFStrictRouter",
             ".HMFRatioRouter")):
        return e
    mp = e.get("meta_path")
    if mp:
        try:
            with open(os.path.join(PKG_ROOT, mp)) as f:
                meta = json.load(f)
        except (OSError, ValueError):
            return None
        if isinstance(meta, dict) and (meta.get("routes") or meta.get("release")):
            # ``release``: an emulator released by a user decision after a
            # frozen acceptance specification (env_bias_ratio, 2026-10-07);
            # a routine retrain would replace it with an unjudged fit.
            return e
    return None


def _seed_treatment(reg, prop: str, gravity: str, z: float, field: str = "treatment"):
    """``accuracy.seed_treatment.<field>`` of the registered entry (``treatment`` is ``"data-side"`` for an emulator
    trained on halocat's seed-corrected data; ``boost_legs`` is ``"raw"`` for an f(R) boost fitted on the raw
    seed-paired ratio and composed on a corrected base, decision D2.7), or ``None``."""
    e = reg.entry(prop, gravity, z)
    st = ((e or {}).get("accuracy") or {}).get("seed_treatment")
    return st.get(field) if isinstance(st, dict) else None


def cmd_train(args) -> int:
    from .core.util import parse_int_list
    from .properties import DerivedProperty, get_plugin_class
    from .registry import Registry

    cls = get_plugin_class(args.property)
    if issubclass(cls, DerivedProperty):
        print(f"'{args.property}' is a DERIVED property — a recipe over "
              f"{cls.depends_on} (+ external {cls.external_deps}); there is "
              f"nothing to train. Use `haloemu predict {args.property} ...` "
              f"or `haloemu validate {args.property} ...`.", file=sys.stderr)
        return 2

    reg = Registry(args.root)
    routed = _routed_entry(reg, args.property, args.gravity, args.redshift)
    if routed is not None and not getattr(args, "force_legacy", False):
        print(f"refusing to overwrite {routed['key']}: the registered "
              f"artifact is a routed emulator or a release judged under a "
              f"frozen acceptance specification "
              f"({routed.get('artifact_class', '?')}). Training would "
              f"replace its routes, verdicts and provenance with a plain "
              f"artifact. To intentionally discard them pass "
              f"--force-legacy. Cleaned HMF retraining uses the explicit "
              f"compact-target campaign documented in docs/hmf-clean-retrain.md.",
              file=sys.stderr)
        return 2

    seed_correction = getattr(args, "seed_correction", None)
    recipe = _seed_treatment(reg, args.property, args.gravity, args.redshift,
                             "recipe_of_record")
    if recipe:
        # review finding 5 of session 2b (2026-10-26): a command-line retrain
        # builds another recipe (the CLI's default models, the plugin's
        # defaults, no fiducial row) over an emulator a release script built
        script = (recipe.get("script") if isinstance(recipe, dict)
                  else str(recipe))
        call = (f"{script} {recipe.get('arguments', '')}".strip()
                if isinstance(recipe, dict) else script)
        print(f"refusing to retrain {args.property}/{args.gravity}/"
              f"z{args.redshift:.2f}: the registered emulator was built by "
              f"{script}, its recipe of record (accuracy.seed_treatment."
              f"recipe_of_record: {call}); haloemu train would build "
              f"another recipe (its default models, the plugin's defaults, "
              f"no fiducial row) with or without --seed-correction. Rebuild "
              f"it with that script.", file=sys.stderr)
        return 2
    if _seed_treatment(reg, args.property, args.gravity, args.redshift,
                       "boost_legs") == "raw":
        print(f"refusing to retrain {args.property}/{args.gravity}/"
              f"z{args.redshift:.2f}: the registered boost is fitted on the "
              f"raw seed-paired ratio and composed on the seed-corrected "
              f"LCDM base (accuracy.seed_treatment.boost_legs = 'raw', "
              f"decision D2.7); a retrain with --seed-correction would "
              f"correct both legs with the LCDM term and one without would "
              f"drop the record of the treatment. Retrain it with "
              f"haloemu/campaigns/matter_seedcorr_release.py "
              f"--seed-correction v2, the recipe of record.",
              file=sys.stderr)
        return 2
    if (_seed_treatment(reg, args.property, args.gravity, args.redshift)
            == "data-side" and not seed_correction):
        recorded = _seed_treatment(reg, args.property, args.gravity,
                                   args.redshift, "release")
        print(f"refusing to retrain {args.property}/{args.gravity}/"
              f"z{args.redshift:.2f}: the registered emulator was trained "
              f"on halocat's seed-corrected data (accuracy.seed_treatment."
              f"treatment = 'data-side'); a plain retrain would fit the raw "
              f"training rows instead. Pass --seed-correction <release>, the "
              f"release the entry records in accuracy.seed_treatment.release "
              f"({recorded}), to retrain on the corrected data.",
              file=sys.stderr)
        return 2

    plugin = cls(args.gravity, args.redshift)
    kw = {"seed_correction": seed_correction} if seed_correction else {}
    bundle = plugin.assemble(parse_int_list(args.imodels),
                             parse_int_list(args.iboxes), **kw)
    block = bundle.meta.get("seed_correction") if seed_correction else None
    if seed_correction and block is None:
        print(f"refusing to register: the {args.property} training bundle "
              f"carries no seed-correction block for release "
              f"{seed_correction}", file=sys.stderr)
        return 2
    artifact = plugin.build(bundle)
    accuracy = plugin.validate(artifact, bundle)
    if block is not None:
        # keeps the guard on the new entry: a later plain retrain is refused
        from .properties.seed_correction import treatment_entry
        accuracy["seed_treatment"] = treatment_entry(
            block, applied_to="every training box (haloemu train)",
            truth="none: a command-line retrain is not validated")
    # bundle-meta keys that are register plumbing / bulk arrays, not meta
    _skip = {"Y_data", "Y_data_err", "Y_base", "base_cols",
             "register_depends"}
    entry = reg.register(
        args.property, args.gravity, args.redshift,
        artifact=artifact, kind="trained",
        meta={**{k: v for k, v in bundle.meta.items() if k not in _skip},
              "theta_keys": list(bundle.theta_keys),
              "imodels": [int(m) for m in bundle.imodels],
              "representation": bundle.meta.get("representation",
                                                plugin.representation),
              "train_depends": list(plugin.train_depends)},
        depends=[{"property": d, "dep_kind": "train-time"}
                 for d in plugin.train_depends]
                + list(bundle.meta.get("register_depends", [])),
        accuracy=accuracy)
    print(f"registered {entry['key']} ({entry['artifact_class']}) "
          f"accuracy={entry['accuracy']}")
    return 0


def cmd_validate(args) -> int:
    from .properties import DerivedProperty, get_plugin_class
    from .registry import Registry
    reg = Registry(args.root)
    cls = get_plugin_class(args.property)
    e = reg.entry(args.property, args.gravity, args.redshift)
    if e is None:
        print(f"no manifest entry for "
              f"{args.property}/{args.gravity}/z{args.redshift:.2f}",
              file=sys.stderr)
        return 2
    print(json.dumps(e, indent=2))
    if issubclass(cls, DerivedProperty):
        # structural check: all deps resolvable, then the recipe's own
        # acceptance metrics (DerivedProperty.validate)
        deps = {d: reg.load_dependency(args.property, d, args.gravity, args.redshift)
                for d in cls.depends_on}
        for d in cls.optional_depends:
            try:
                deps[d] = reg.load_dependency(args.property, d, args.gravity, args.redshift)
            except FileNotFoundError:
                deps[d] = None
        print(f"deps {cls.depends_on} resolvable; external deps "
              f"{cls.external_deps} (not resolved by the registry)")
        acc = cls(args.gravity, args.redshift).validate(deps)
        if acc:
            print("recipe acceptance at the design centroid:")
            print(json.dumps(acc, indent=2, default=str))
        else:
            print("recipe records no acceptance metrics "
                  "(DerivedProperty.validate not implemented)")
        return 0
    art = reg.load(args.property, args.gravity, args.redshift)
    import numpy as np
    tk = getattr(art, "theta_keys", ())
    print(f"artifact loads: {type(art).__module__}.{type(art).__qualname__}; "
          f"theta_keys={tuple(tk)}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="haloemu", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=None,
                   help="artifact root (default: haloemu/artifacts)")
    sub = p.add_subparsers(dest="cmd", required=True)

    dl = sub.add_parser("download", help="download, check and install the trained emulator files")
    dl.add_argument("--url", default=None,
                    help="archive URL (default: HALOEMU_DOWNLOAD_URL or the GitHub release of this version)")
    dl.add_argument("--archive", default=None,
                    help="install from an archive already on disk instead of downloading it")
    dl.add_argument("--dest", default=None,
                    help="install into this folder (default: HALOEMU_ARTIFACTS or haloemu/artifacts)")
    dl.add_argument("--force", action="store_true", help="replace a non-empty destination folder")
    sub.add_parser("list", help="list registered artifacts")
    sub.add_parser("check",
                   help="verify artifact hashes, dependency pins and "
                        "embedded base artifacts")

    for name, fn in (("predict", cmd_predict), ("train", cmd_train),
                     ("validate", cmd_validate)):
        sp = sub.add_parser(name)
        sp.add_argument("property")
        sp.add_argument("--gravity", default="LCDM")
        sp.add_argument("--redshift", type=float, default=0.25)
        if name == "predict":
            sp.add_argument("--theta", required=True,
                            help="comma-separated raw θ in theta_keys "
                                 "order, or named as "
                                 "Omega_m=0.31,h=0.677,... (validated "
                                 "against the artifact's theta_keys)")
            sp.add_argument(
                "--log10M", dest="log10m", default=None,
                help="comma-separated log10 masses for an artifact with a "
                     "predict_mass interface (b_cum uses a guarded empirical "
                     "continuation above its trained cap, through log10M=15)")
            sp.add_argument(
                "--no-extrapolate", action="store_true",
                help="with --log10M, clamp outside the trained mass range")
            sp.add_argument("--out", default=None,
                            help="write result (npz, or hdf5 for b_diff)")
        if name == "train":
            sp.add_argument("--imodels", default="1-64")
            sp.add_argument("--iboxes", default="1-5")
            sp.add_argument(
                "--seed-correction", default=None,
                help="halocat seed-correction release the training data "
                     "are corrected with; required to retrain an entry "
                     "whose accuracy.seed_treatment is data-side (the "
                     "entry records its release); an entry that names a "
                     "recipe of record (accuracy.seed_treatment."
                     "recipe_of_record, the release scripts of the "
                     "seed-corrected retrain) is refused")
            sp.add_argument(
                "--force-legacy", action="store_true",
                help="overwrite a ROUTED artifact (e.g. the promoted hmf "
                     "router) with the plugin's plain artifact; refused "
                     "otherwise, because the router's extrap default and "
                     "embedded legacy leg would be lost")

    args = p.parse_args(argv)
    return {"download": cmd_download, "list": cmd_list, "check": cmd_check, "predict": cmd_predict,
            "train": cmd_train, "validate": cmd_validate}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
