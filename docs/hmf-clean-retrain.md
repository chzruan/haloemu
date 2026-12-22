> **Update, 2026-11-12.** The old xi_hh emulators (`xi_hh`, `xi_hh_nbar`, `b_nbar`,
> `xi_hh_excl`, ...), `b_nbar_k0` and the velocity recipes (`vel_binned`, ...) were removed from the suite
> (the git tag `v0.2.0` is the last state with them). Where this page names them as readers of a stored mass
> function it describes the state at its date; the one such reader left is `b_diff` (the historical raw emulator).
>
> **Update, 2026-10-01.** At z=0.25 the HMF is now the ratio emulator
> described in [the ratio guide](hmf-ratio-release.md), trained on the same
> cleaned measurements as the direct fit described on this page. At z=0.25
> this page is history: the direct fit and the raw replay
> (`cleaning="raw"`) can no longer be called there, and `extrapolate=True`
> is served above the highest trained mass (up to log10 M = 15.3). The
> direct fit is still what `b_nbar_k0` reads for its mass cuts, as a stored
> input declared in its own entry (`b_nbar` read it until the retrain of its
> chain on 2026-10-27 and now reads the current ratio emulator; from
> 2026-10-27 to 2026-11-01 `b_nbar_k0` followed `b_nbar`'s entry, restored by
> decision D5.1). At z=0 everything on this page
> still holds.
>
> **Update, 2026-10-24.** The z=0.25 ratio emulators are trained on
> seed-corrected counts of models 1-64 and 68-72 (halocat release v1); the
> cleaning described here is unchanged and applies to those counts too.
> See [the ratio guide](hmf-ratio-release.md) and
> `FROZEN_SEED_CORRECTION.md`.

The default Haloemu registry now serves the strict HMF emulators for LCDM
and fRn1 at z=0 and z=0.25. The maintainer explicitly requested this switch
on 2026-09-09 after reviewing the retraining results. The four serving
artifacts contain the strict fits and preserved historical raw routes;
exact fits remain archived and are not available through these defaults.

Use `get_registry()` or `Registry()` without an experimental root. Restart
Python processes holding an existing Registry, a cached nbar artifact, or a
lazy HMF base so they load the new defaults.

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
JAX_PLATFORMS=cpu HALOEMU_GP_JIT=0 \
python -B - <<'PY'
from haloemu import get_registry

reg = get_registry()
art = reg.load("hmf", "fRn1", 0.25)
theta = dict(zip(art.theta_keys, art.x_mean))

strict = reg.predict("hmf", "fRn1", 0.25, theta)
n = reg.predict_mass("hmf", "fRn1", 0.25, theta, [13.0, 14.0])
recovered_mass = art.mass_from_abundance(theta, n)

# Explicit access to the preserved historical models.
historical_raw = reg.predict(
    "hmf", "fRn1", 0.25, theta, cleaning="raw", route="legacy")
historical_extrap = reg.predict_mass(
    "hmf", "fRn1", 0.25, theta, [15.0],
    cleaning="raw", route="extrap")
print(art.meta["default_cleaning"], art.meta["release_status"])
print(strict.shape, recovered_mass)
PY
```

The default and `cleaning="strict"` use the same fitted model. Native-grid
prediction, conditional variance/covariance, bounded mass interpolation and
abundance inversion support named cosmologies and numeric arrays in the
recorded parameter order. The existing first-64 design bounds are enforced.
The fRn1 fits retain their corresponding strict LCDM bases; fRn1 predictive
variance excludes uncertainty in that base.

| Endpoint | Strict all-64 LOO RMS | Strict historical-56 LOO RMS | Native log10 mass support |
|---|---:|---:|---|
| LCDM, z=0 | 0.905847% | 0.788214% | 12.5–14.9, 25 thresholds |
| LCDM, z=0.25 | 0.767230% | 0.511822% | 12.5–14.7, 23 thresholds |
| fRn1, z=0 | 1.402605% | 1.279550% | 12.5–14.9, 25 thresholds |
| fRn1, z=0.25 | 1.176020% | 0.942675% | 12.5–14.7, 23 thresholds |

Masses use log10(M/[Msun/h]). The statistic named `n_gt_M` is the cumulative
histogram at or above each left edge, bounded above by inclusive log10 mass
15.5, with density units (h/Mpc)^3. This histogram ceiling is distinct from
the retained prediction intervals in the table. Strict interpolation and
inversion refuse values outside native support; they do not add a tail.
Explicit `extrapolate=True` is rejected for strict HMFs; omit the argument
or pass `False` for bounded interpolation. Since 2026-12-17
`extrapolate="low"` serves the LCDM abundance from 12.5 down to 11, returning
smoothly to the Tinker et al. (2008) formula (see the
[ratio guide](hmf-ratio-release.md)).
Historical raw fine-grid/extrapolation routes retain their 16.5 ceiling and
serve arbitrary log10 masses from 11 to 16 with `route="extrap"`. They
require explicit `cleaning="raw"`. Selecting `cleaning="exact"`, or requesting
an implicit historical `route="legacy"`/`"extrap"`, raises an error.

The adoption follows the user's instruction. Endpoint-specific absolute
accuracy budgets remain unspecified. Grouped leave-one-cosmology-out tests
exclude the held-out cosmology from preprocessing and every coupled
component, including the fRn1 LCDM base. These scores use strict direct-density
truth and are conditional on the five phase seeds shared across cosmologies
in the current input tables. Historical execution identities and independent
seed validation are unavailable. High-mass and boundary errors, conditional
iid-box SEM assumptions, and unmeasured strict-rule physical purity remain
as documented in the original campaign. Original mirror/index 923 remains
unavailable outside the complete training cohort.

The Haloemu nbar adapter now uses guarded interpolation for bounded HMFs
(software protocol 4), including when an old tail specification was cached.
The historical raw Schechter-tail implementation remains version 3 with its
original numerical behavior. Ordinary `train hmf` refuses to overwrite the
routed default before invoking measurement-capable assembly; compact-target
retraining remains the separate `haloemu.campaigns.hmf_clean_retrain` path.

The default registry integrity command is:

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
JAX_PLATFORMS=cpu HALOEMU_GP_JIT=0 \
python -B -m haloemu.cli check
```

The registry now resolves ten explicit historical HMF dependencies:
`b_diff`, `b_nbar`, `vel_binned`, `xi_hh` and `xi_hh_excl`, for both gravities
at z=0.25. The maintainer authorized this compatibility choice after review.
Their existing checksums are retained and identify the preserved raw component
inside each strict router (`component="historical_raw"`, `cleaning="raw"`,
`route="legacy"`). The component must match its original checksum; a wrong
pin or unavailable component raises. `check` audits these bindings as well
as the four strict pickle and metadata checksums.

This restores the historical ingredient when serving the bias, exclusion,
small-scale correlation and velocity recipes, including the HMF inversion
inside `b_nbar`. The derived result's `hmf_dependency` and trained consumer
metadata record the declared recipe ingredient. For the `b_diff` cross-check
with `nbar_source="freyja"`, this field still carries the manifest declaration
even though Freyja supplies the abundance; read `nbar_source` to identify that
cross-check. Existing integrations through 15.0–15.2 keep their
original meaning and raw Schechter continuation. These are compatibility
predictions with the original consumer validation scope. A scientifically
validated migration of those recipes to strict counts remains future work.
Their `route="exact"` has no connection to HMF `cleaning="exact"`.

When composing these same recipes manually, resolve their declared ingredient:

```python
hmf_for_bias = reg.load_dependency("b_diff", "hmf", "LCDM", 0.25)
print(reg.dependency_info("b_diff", "hmf", "LCDM", 0.25))
```

`reg.load("hmf", ...)`, `nbar_cumulative` without an explicit artifact, and a
helper given that strict handle use strict predictions and retain strict
bounds. This also changes the abundance inside the supported interval
relative to the historical raw default. For historical recipe composition,
pass the handle from `load_dependency` as `hmf_artifact`; a support error
never triggers raw selection.

This compatibility restoration covers serving. The assembly helper
`xi_hh_excl.extract_s_samples` and `xi_hh_nbar_companions.run_training` still
load the direct strict default. Before rebuilding those non-HMF products,
their HMF component must be made explicit and their validation revisited;
the current serving pins do not establish rebuild compatibility.
Annyun's derivative stencil at the upper endpoint
and Freyja/Annyun deployment remain outside this repository's compatibility fix.

The original promotion record at
`analysis/hmf_strict_default_20260909_v1/RESULTS.md`
and its `ACCEPTANCE.json` contain the adoption-time artifact and metadata hashes, source
pins, independent staged/live reviews, preservation evidence and activation
journal. The original campaign at `analysis/hmf_clean_retrain_20260909_v1/RESULTS.md`
retains all 780 full/held-out fits and the complete raw/strict/exact evaluation.
Its earlier experimental-only status records the decision before this later
user-directed adoption. Original strict full-fit bytes and fitted states were
reused unchanged; this promotion made no new fits, catalogue reads,
measurements or Slurm submissions.

The review response, current serving hashes, exact full-suite command and
consumer replay results are in `analysis/hmf_review_fixes_20260909_v1/`.
The earlier reported 192 passes covered a focused subset, not the full
suite. Independent review of that commit found 25 introduced failures and
one pre-existing failure; its evidence is preserved separately. Training-time
`source_identity` is explicitly labelled as a historical working-tree snapshot.

The independent follow-up at `d4d365e` approved the documented compatibility
scope and reproduced **669 passed, 4 skipped, 1 pre-existing failure**. Its
evidence is in `analysis/hmf_review_followup_20260909_v1/`. Independent
bitwise equality against the pre-strict **code and artifacts** was checked
at one cosmology, theta=[0.31, 0.677, 0.967, 0.83] (plus −5 for fRn1).
The fix's comparisons at interior models 2 and 55 use current code on both
sides with preserved parent artifacts; they do not extend the independent
parent-code comparison to more cosmologies.

The LCDM `vel_binned` density-threshold route was also verified bitwise
against the parent once its untracked candidate pickles were supplied
read-only from the shared tree. Their absence from a clean checkout is a
pre-existing packaging gap. The review audited the three `check_*.py`
scripts by reading and independent re-derivation; running them in place
would overwrite their adjacent committed JSON receipts. Preserve those
receipts when reproducing checks. Documentation corrections and remaining
non-blocking findings are recorded in `analysis/hmf_review_docs_20260910_v1/`.

For historical replay without changing defaults, the four original raw
artifact/metadata pairs are copied byte-for-byte into
`analysis/hmf_strict_default_20260909_v1/legacy-registry`. Pass its absolute
path to `Registry(root=...)`. The stage comparison registry is a validation
view whose non-HMF files point to the live artifacts; do not register into it.

A recorded rollback is available from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 python -B \
analysis/hmf_strict_default_20260909_v1/rollback.py
```

This script has not been executed. Its adoption-time guard now refuses the
later compatibility manifest and metadata changes. It restores the original HMF files and
manifest from the verified pre-promotion archive, and refuses intervening
changes to those paths. It retains the bounded-aware nbar adapter, whose raw
behavior was verified unchanged. Restart cached processes after any rollback.
The archive also preserves the prior source, tests and documentation; do not
extract it over subsequent peer work.
