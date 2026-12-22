# Getting started

## Install

```bash
git clone https://github.com/chzruan/haloemu.git
cd haloemu
pip install -e .
haloemu download        # the trained emulator files
```

The trained emulator files are not kept in the git repository. `haloemu
download` fetches the archive attached to the GitHub release of the installed
version, checks every file against its recorded checksum and installs the files
in `haloemu/artifacts/`. To keep them elsewhere, run `haloemu download --dest
<folder>` and set `HALOEMU_ARTIFACTS=<folder>` before importing `haloemu`. An
archive already on disk is installed with `haloemu download --archive <file>`.

Every dependency is on PyPI. Training and validating the emulators need the
simulation catalogues and the measurement package `halocat`, which are not
public; prediction needs neither.

!!! tip "Silence the CUDA probe"
    Set `JAX_PLATFORMS=cpu` before importing. On a machine without a GPU, jax
    otherwise prints a harmless CUDA error.
    ```python
    import os; os.environ.setdefault("JAX_PLATFORMS", "cpu")
    ```

## First prediction

```python
import os; os.environ.setdefault("JAX_PLATFORMS", "cpu")
from haloemu import get_registry

reg = get_registry()

theta = [0.31, 0.677, 0.967, 0.83]                 # [Omega_m, h, n_s, S_8]
n = reg.predict("hmf", "LCDM", 0.25, theta)        # shape (1, 23): n(>M)
```

This HMF call loads the strict default. Confirm
`reg.load("hmf", "LCDM", 0.25).meta["default_cleaning"] == "strict"` when
checking a new installation. The mass function is also served at z=0 and at
[any redshift from 0.25 to 1.00](properties/hmf.md#any-redshift-from-025-to-100). Use the
current package and restart cached processes; do not select an old campaign
root. Mass predictions remain within the artifact's native grid. See the
[HMF guide](hmf-clean-retrain.md) for support and remaining consumer limits.

Every prediction is `reg.predict(property, gravity, redshift, theta)`. The
return shape and units depend on the property — see
[Predicting](guides/predicting.md).

!!! warning "θ uses S_8, not σ_8"
    `theta = [Omega_m, h, n_s, S_8]` for ΛCDM, plus `logf_R0` for `fRn1`.
    `S_8 = sigma_8 * sqrt(Omega_m / 0.3)`. The GR fiducial has
    σ₈ = 0.8159 ⇒ S_8 = 0.827914. See [Concepts → The registry](concepts/registry.md#theta).

## CLI

```bash
# List every registered emulator
haloemu list

# Check the installed emulator files against their recorded checksums
haloemu check

# Predict
haloemu predict xi_mm --gravity fRn1 --redshift 0.25 --theta 0.31,0.677,0.967,0.83,-5
```

`python -m haloemu.cli ...` does the same.

## Run the tests

```bash
pip install -e ".[test]"
pytest -q
```
