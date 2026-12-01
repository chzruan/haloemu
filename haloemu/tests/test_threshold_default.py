"""The plain labels b_nbar and xi_hh_nbar (2026-11-12): recipes that forward to the PT-backbone threshold emulators
b_nbar_pt and xi_hh_nbar_pt and return their dictionaries with validity["plain_label"] added.

Light: the forwarding with a stand-in emulator, the inventory entries and their recorded checksums, and the real
emulators at the three 100-box fiducials with the stored inputs of ptbackbone (the linear P(k) of the bias anchor and the
backbone tables of `source/reference_<gravity>.npz`), so that no CAMB or velocileptors run is needed.
"""

import os

import numpy as np
import pytest

from haloemu.registry import Registry, artifact_dir

Z = 0.25
GRAVITIES = ("LCDM", "fRn1")
PLAIN = {"b_nbar": "b_nbar_pt", "xi_hh_nbar": "xi_hh_nbar_pt"}
#: case of the reference -> gravity
CASES = {"fid": "LCDM", "F5": "fRn1", "F6": "fRn1"}


@pytest.fixture(scope="module")
def reg():
    registry = Registry()
    if any(registry.entry(lab, g, Z) is None for lab in (*PLAIN, *PLAIN.values()) for g in GRAVITIES):
        pytest.skip("the plain labels or the threshold pt emulators are not released in this checkout")
    return registry


@pytest.fixture(scope="module")
def ref():
    out = {}
    for g in GRAVITIES:
        path = os.path.join(artifact_dir("xi_hh_nbar_pt", g, Z), "source", f"reference_{g}.npz")
        with np.load(path) as a:
            out[g] = {k: a[k] for k in a.files}
    return out


@pytest.fixture()
def stored_inputs(reg, ref):
    """Give the emulators ptbackbone's stored inputs at the three fiducials (anchor and backbone tables), and forget them
    afterwards."""
    from haloemu.properties.pt_backbone import threshold as TH
    TH.clear_threshold_cache()
    for case, g in CASES.items():
        R = ref[g]
        art = reg.load("xi_hh_nbar_pt", g, Z)
        TH.set_anchor_from_linear_pk(art.state, R[case + "__theta"], R[case + "__pk_k"], R[case + "__pk"])
        tab = TH.as_tables({k: R[f"{case}__stored__tab_{k}"] for k in ("rl", "T", "C", "rlin", "xlin")})
        TH._TABLE_CACHE[(g,) + TH._theta_key(R[case + "__theta"])] = tab
    yield
    TH.clear_threshold_cache()


def _same(a, b):
    """Two result dictionaries hold the same numbers: every array and scalar equal, bit for bit; 'validity' apart."""
    assert set(a) == set(b)
    for k in a:
        if k == "validity":
            continue
        x, y = a[k], b[k]
        if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
            x, y = np.asarray(x), np.asarray(y)
            assert x.dtype == y.dtype and x.shape == y.shape, k
            assert x.tobytes() == y.tobytes(), k
        else:
            assert x == y or (x is None and y is None), k


def test_the_recipes_forward_everything_and_label_the_result():
    from haloemu.properties import get_plugin_class
    from haloemu.properties.threshold_default import DIFFERS, SERVED_BY, SINCE

    assert SERVED_BY == PLAIN

    class StandIn:
        theta_keys = ("Omega_m", "h", "n_s", "S_8")

        def __init__(self):
            self.calls = []

        def predict(self, theta, **kw):
            self.calls.append((tuple(theta), dict(kw)))
            return {"xi": np.arange(3.0), "validity": {"version": "thr-v2.1"}, "route": "pt_threshold"}

    for label, target in PLAIN.items():
        cls = get_plugin_class(label)
        assert cls.name == label and cls.depends_on == (target,) and cls.optional_depends == () and cls.external_deps == ()
        dep = StandIn()
        out = cls("LCDM", Z).derive({target: dep}, [0.3, 0.7, 0.96, 0.8], r=[1.0, 5.0], lg_nbar=[-3.0], extrapolate=True)
        assert dep.calls == [((0.3, 0.7, 0.96, 0.8), {"r": [1.0, 5.0], "lg_nbar": [-3.0], "extrapolate": True})]
        assert out["route"] == "pt_threshold" and np.array_equal(out["xi"], np.arange(3.0))
        note = out["validity"]["plain_label"]
        assert out["validity"]["version"] == "thr-v2.1"                        # the emulator's own record is kept
        assert note == {"label": label, "served_by": target, "since": SINCE, "same_numbers_as": target,
                        "differs_from_the_removed_emulator": DIFFERS}
        assert "densest first" in DIFFERS and "v0.2.0" in DIFFERS and "2.03" in DIFFERS
        with pytest.raises(TypeError, match="did not return a dictionary"):
            class Curve(StandIn):
                def predict(self, theta, **kw):
                    return np.zeros(3)
            cls("LCDM", Z).derive({target: Curve()}, [0.3, 0.7, 0.96, 0.8])


@pytest.mark.parametrize("gravity", GRAVITIES)
def test_inventory_entries_record_the_emulators_they_serve(reg, gravity):
    for label, target in PLAIN.items():
        entry, served = reg.entry(label, gravity, Z), reg.entry(target, gravity, Z)
        assert entry["kind"] == "derived" and "path" not in entry and "sha256" not in entry
        deps = [d for d in entry["depends"] if d.get("property")]
        assert [d["property"] for d in deps] == [target] and deps[0]["dep_kind"] == "predict-time"
        assert deps[0]["pinned_sha256"] == served["sha256"]                    # the recorded checksum of the served file
        assert entry["accuracy"]["served_by"] == target and entry["accuracy"]["since"] == "2026-11-12"
        assert reg.dependency_info(label, target, gravity, Z)["pinned_sha256"] == served["sha256"]
        with pytest.raises(FileNotFoundError):                                 # a recipe has no file of its own
            reg.load(label, gravity, Z)
    assert reg.check()["problems"] == []


@pytest.mark.parametrize("case", list(CASES))
def test_plain_labels_return_the_numbers_of_the_pt_emulators(reg, ref, stored_inputs, case):
    g = CASES[case]
    theta = ref[g][case + "__theta"]
    art = reg.load("xi_hh_nbar_pt", g, Z)
    sparse = float(art.lg_nbar[-1])
    calls = {"b_nbar": [{}, {"lg_nbar": [-3.0, -4.5, sparse]}, {"lg_nbar": [-5.8, -6.2], "extrapolate": True}],
             "xi_hh_nbar": [{}, {"r": [1.0, 5.0, 20.0, 80.0]}, {"lg_nbar": [float(art.lg_nbar[2]), sparse, -6.0]},
                            {"lg_nbar": [float(art.lg_nbar[0]), sparse], "pairs": ([0], [1])}]}
    for label, target in PLAIN.items():
        for kw in calls[label]:
            plain = reg.predict(label, g, Z, theta, **kw)
            direct = reg.predict(target, g, Z, theta, **kw)
            _same(plain, direct)
            note = plain["validity"].pop("plain_label")
            assert note["served_by"] == target and plain["validity"].keys() == direct["validity"].keys()
            assert plain["validity"]["versions"] == direct["validity"]["versions"]
    x = reg.predict("xi_hh_nbar", g, Z, theta)
    assert x["xi"].shape == (406, 40) and x["xi_hh"].shape == (28, 28, 40) and x["lg_nbar"][0] > x["lg_nbar"][-1]
    b = reg.predict("b_nbar", g, Z, dict(zip(art.theta_keys, np.asarray(theta, float).tolist())))   # a named theta
    assert np.array_equal(b["b1E"], reg.predict("b_nbar_pt", g, Z, theta)["b1E"]) and b["b1E"].shape == (28,)


@pytest.mark.parametrize("gravity", GRAVITIES)
def test_refusals_are_those_of_the_pt_emulators(reg, ref, stored_inputs, gravity):
    case = "fid" if gravity == "LCDM" else "F5"
    theta = np.asarray(ref[gravity][case + "__theta"], float)
    outside = theta.copy()
    outside[0] = 0.60                                                           # Omega_m beyond the training design
    for label in PLAIN:
        with pytest.raises(ValueError):
            reg.predict(label, gravity, Z, outside)
        with pytest.raises(ValueError):
            reg.predict(label, gravity, Z, theta[:-1])                          # a wrong number of parameters
    with pytest.raises(ValueError):
        reg.predict("xi_hh_nbar", gravity, Z, theta, lg_nbar=[-3.05])           # a density between two trained levels
    with pytest.raises(NotImplementedError):
        reg.predict("xi_hh_nbar", gravity, Z, theta, return_var=True)
    with pytest.raises(ValueError):
        reg.predict("b_nbar", gravity, Z, theta, lg_nbar=[-5.8])                # sparser than the edge without extrapolate=True
    with pytest.raises(ValueError):
        reg.predict("xi_hh_nbar", gravity, Z, theta, r=[0.3])                   # below the first shell


def _arrays(obj, seen=None, depth=0):
    """Every numpy array reachable from an object (dicts, lists, tuples, named tuples, attributes), a few levels deep."""
    seen = set() if seen is None else seen
    if id(obj) in seen or depth > 6:
        return []
    seen.add(id(obj))
    if isinstance(obj, np.ndarray):
        return [obj]
    out = []
    if isinstance(obj, dict):
        items = list(obj.values())
    elif isinstance(obj, (list, tuple)):
        items = list(obj)
    elif hasattr(obj, "__dict__") and not isinstance(obj, type):
        items = list(vars(obj).values())
    else:
        items = []
    for item in items:
        out.extend(_arrays(item, seen, depth + 1))
    return out


@pytest.mark.parametrize("case", list(CASES))
def test_a_result_cannot_change_the_emulator(reg, ref, stored_inputs, case):
    """Review of 2026-11-12, finding M1: the dictionaries handed out the emulator's own grid arrays, so `res["r"] /= h`
    changed every later prediction. No array of a result may share memory with the loaded emulators, their predictors or
    the cached tables, and a caller's in-place changes must leave the next prediction as it was."""
    from haloemu.properties.pt_backbone import threshold as TH
    g = CASES[case]
    theta = ref[g][case + "__theta"]
    art, bart = reg.load("xi_hh_nbar_pt", g, Z), reg.load("b_nbar_pt", g, Z)
    held = (_arrays(vars(art)) + _arrays(vars(bart)) + _arrays(vars(art.predictor())) + _arrays(dict(TH._TABLE_CACHE)))
    assert len(held) > 20
    sparse = float(art.lg_nbar[-1])
    calls = [("xi_hh_nbar", {}), ("xi_hh_nbar", {"r": [1.0, 5.0, 20.0, 80.0]}), ("xi_hh_nbar", {"lg_nbar": [sparse, -6.0]}),
             ("xi_hh_nbar_pt", {}), ("b_nbar", {}), ("b_nbar", {"lg_nbar": [-3.0, sparse]}), ("b_nbar_pt", {})]
    for label, kw in calls:
        first = reg.predict(label, g, Z, np.array(theta, float), **kw)        # a copy: 'theta' in the result may be the input
        keep = {k: np.array(v) for k, v in first.items() if isinstance(v, np.ndarray)}
        for k, v in first.items():
            if isinstance(v, np.ndarray):
                assert not any(np.shares_memory(v, h) for h in held), (label, kw, k)
                if v.dtype.kind == "f":
                    v *= 1.37                                   # what a caller converting units in place would do
                elif v.dtype.kind in "iu":
                    v += 1
                elif v.dtype.kind == "b":
                    v[...] = ~v
        again = reg.predict(label, g, Z, np.array(theta, float), **kw)
        for k, v in keep.items():
            assert again[k].dtype == v.dtype and again[k].shape == v.shape and again[k].tobytes() == v.tobytes(), (label, kw, k)
