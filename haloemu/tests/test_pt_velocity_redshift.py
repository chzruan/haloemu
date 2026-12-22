"""The pairwise-velocity emulators of the density-threshold samples at the trained redshifts 0.5054, 0.7482 and 0.9990 (released
2026-12-21; labels 0.50, 0.75, 1.00): the entries, the copied code, the comparison with ptbackbone's own predictions (the reference
stored with the m10 entries), the refusals, and the checks that a redshift's table, bias file or virial-radius redshift cannot be
taken from another redshift. The redshifts between the trained ones (interpolated since later that day) are tested in
test_pt_velocity_zinterp.py; one test of this file changed with it (test_redshifts_between_answer_and_outside_are_refused), and
another when the mass-bin labels followed to these redshifts (test_mass_bins_follow_and_kept_labels_stay_at_z025).
After the review of 2026-12-22 three of the ten copied files were copied again from the fixed ptbackbone: the comparison reads the
reference made from it that day (haloemu/tests/reference_pt_velocity_redshift_20261222/; the references stored with the m10
entries are the ones of the release and stay as they are), and test_no_negative_second_moments_of_sparser_samples is new."""
import hashlib
import io
import json
import os
import re

import numpy as np
import pytest

from haloemu.registry import PKG_ROOT, Registry, artifact_dir

GRAVITIES = ("LCDM", "fRn1")
LABELS = (0.50, 0.75, 1.00)
Z = {0.50: 0.5053892936713436, 0.75: 0.7481906227055, 1.00: 0.9989605405189299}
NODES = ("vel_nbar_pt_m10_node", "vel_nbar_pt_msum_mdif_node", "vel_nbar_pt_m30_m12_node", "vel_nbar_pt_m40_m22_m04_node")
KIND = {"m10": "vel_nbar_pt_m10", "second": "vel_nbar_pt_msum_mdif", "third": "vel_nbar_pt_m30_m12", "fourth": "vel_nbar_pt_m40_m22_m04"}
SERVED = (["vel_nbar_pt_m10", "vel_nbar_pt_msum_mdif", "vel_nbar_pt_c20", "vel_nbar_pt_c02", "vel_nbar_pt_m30_m12", "vel_nbar_pt_m30",
           "vel_nbar_pt_m12", "vel_nbar_pt_c30", "vel_nbar_pt_c12", "vel_nbar_pt_m40_m22_m04"]
          + [f"vel_nbar_pt_{m}" for m in ("m40", "m22", "m04", "c40", "c22", "c04")])
FID = [0.3089, 0.6774, 0.9667, 0.827914]
THETA = {"LCDM": FID, "fRn1": FID + [-5.0]}
OFF = {"LCDM": [0.30, 0.70, 0.965, 0.80], "fRn1": [0.30, 0.70, 0.965, 0.80, -5.5]}
EDGE = -5.542349153419
LGN_SERVED = -7.377687356144
TOL = 1e-10
#: ptbackbone's name of an array -> haloemu's
RENAME = {"b1": "b1E", "below_floor": "not_emulated", "edges": "r_edges", "lgM_cut_abundance_matched": "lg_mass_cut"}
SKIP = ("key", "b1_sigma_frac")
CASES = [(g, k) for g in GRAVITIES for k in LABELS]


@pytest.fixture(scope="module")
def reg():
    return Registry()


#: ptbackbone's own predictions after the fixes of 2026-12-22, the part the tests read (made as the part stored with the m10
#: entries was: analysis/pt_velocity_redshift_release_20261221_v1/ptbb_reference.py, then reduced_reference of the release script;
#: analysis/pt_velocity_redshift_release_20261221_v1/make_test_reference_20261222.py)
REFERENCE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference_pt_velocity_redshift_20261222")


@pytest.fixture(scope="module")
def refs():
    out = {}
    for g, k in CASES:
        with np.load(os.path.join(REFERENCE_DIR, f"reference_{g}_z{k:.2f}.npz")) as z:
            out[(g, k)] = ({key: z[key] for key in z.files}, json.load(open(os.path.join(REFERENCE_DIR, f"reference_{g}_z{k:.2f}.json"))))
    return out


def _close(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    if a.dtype.kind in "biu" or b.dtype.kind in "biu":
        return bool(np.array_equal(a, b))
    fa, fb = np.isfinite(a), np.isfinite(b)
    return bool(np.array_equal(fa, fb)) and bool(np.all(np.abs(a[fa] - b[fa]) <= TOL * np.abs(b[fa])))


def _sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


# ---------------------------------------------------------------- the entries and the copied code
def test_entries_hold_the_recorded_files(reg):
    from haloemu.properties import pt_backbone as PB
    from haloemu.properties.pt_backbone import velocity_redshift as VZ
    assert VZ.LABELS == LABELS and tuple(VZ.NODE_LABELS) == NODES and VZ.PTBACKBONE_COMMIT == PB.VELOCITY_REDSHIFT_PTBACKBONE_COMMIT == "5664a08"
    assert len(PB.VELOCITY_REDSHIFT_TRAINED_SHA256) == 24 and len(set(PB.VELOCITY_REDSHIFT_TRAINED_SHA256.values())) == 24
    for g, k in CASES:
        for node in NODES:
            e = reg.entry(node, g, k)
            assert e is not None and e["kind"] == "trained" and e["redshift"] == k and e.get("meta_sha256"), (node, g, k)
            art = reg.load(node, g, k)
            assert art.label == k and art.redshift == k and abs(art.z_exact - Z[k]) < 1e-12 and art.gravity == g
            key = PB.VELOCITY_REDSHIFT_TRAINED_FILE[node][g].format(tag=VZ.product_tag(k))
            held = art.velocity_sha256 if node == NODES[0] else art.npz_sha256
            assert held == PB.VELOCITY_REDSHIFT_TRAINED_SHA256[key] == VZ.recorded_sha256(node, g, k)
            trained = next(d for d in e["depends"] if str(d.get("external", "")).startswith(f"ptbackbone {key}"))
            assert trained["sha256"] == held
            code = next(d for d in e["depends"] if "velocity code copied" in str(d.get("external", "")))
            assert code["sha256_by_file"] == PB.VELOCITY_REDSHIFT_SOURCE_SHA256 and code["ptbackbone_commit"] == "5664a08"
            pins = {(d["property"], d.get("gravity", g), d.get("redshift", k)) for d in e["depends"] if d.get("pinned_sha256")}
            assert ("tabemu_pt", "LCDM", 0.25) in pins and ("tabemu_pt_low_s8", "LCDM", 0.25) in pins
            assert (("tabemu_pt_node", "fRn1", k) in pins) == (g == "fRn1")
            if node != NODES[0]:
                assert (NODES[0], g, k) in pins and (((node, "LCDM", k) in pins) == (g == "fRn1"))
            assert art.meta["z_exact"] == Z[k] and art.meta["known_limits"] and "no_leave_one_out" in art.meta["accuracy_statement"]
            assert len(art.training_models) == 68
        m10 = reg.load(NODES[0], g, k)
        bias = reg.load("b_nbar_pt_node", g, k)
        from haloemu.properties.pt_backbone import velocity as V
        rec = V.npz_record(m10.velocity_npz)
        assert rec["bias_sha256"] == PB.REDSHIFT_TRAINED_SHA256[f"reports/EMU_thr{VZ.product_tag(k)}/final_emulator_{g}.pkl"]
        assert rec["settings"]["seed_release"] == VZ.seed_release(k) and rec["settings"]["velocity_grid"] == "grid59"
        assert np.array_equal(m10.lg_nbar, bias.lg_nbar) and np.array_equal(m10.levels, bias.levels) and m10.r.size == 59
        z025 = reg.load("vel_nbar_pt_m10", g, 0.25)
        assert np.array_equal(m10.r_edges, z025.r_edges) and np.array_equal(m10.lg_nbar, z025.lg_nbar)        # the same shells and samples
    keys = [f"{n}/{g}/z{k:.2f}" for n in NODES for g, k in CASES]
    assert [p for p in reg.check()["problems"] if p.get("key") in keys] == []


def test_the_copied_code_is_ptbackbones():
    """each of the ten copies, with its marked lines put back, is ptbackbone's file (the sha256 its header and the package record);
    the older copies that z = 0.25 runs on are still the recorded ones. Seven are the copies of the release (commit 5664a08);
    three were copied again on 2026-12-22 (the record VELOCITY_REDSHIFT_SOURCE_RECOPIED_20261222): their headers name the base
    commit, the new sha256 and the sha256 of the copy they replace, and say nothing about what is committed in ptbackbone"""
    from haloemu.properties import pt_backbone as PB
    folder = os.path.dirname(PB.__file__)
    mark, off = "  # haloemu: relative import", "  # haloemu: not run"
    end = "# ---- end of the header written for haloemu; below it the file is ptbackbone's but for the marked lines ----\n"
    whole = {
        "from . import velthr_source as data, velthr_extrap as extrap, velthr_model as model": "from ptbb.velthr import data, extrap, model",
        "from . import velthr_source as data, velthr_extrap as extrap, velthr_model as model; from .source import zsource":
            "from ptbb.velthr import data, extrap, model, zsource",
        "from . import zvelthr_zmeasured as zmeasured": "from ptbb.velthr import zmeasured",
        "from . import zvelthr_zcontinuation_table as T": "from ptbb.velthr import zcontinuation_table as T",
        "from . import velthr_extrap as extrap": "from ptbb.velthr import extrap", "from . import thrbias": "from ptbb.emu import thrbias",
        "from . import tabemu_api as api": "from ptbb.tabemu import api", "from . import tabemu_exact as exact": "from ptbb.tabemu import exact",
        "from . import tabemu_emulator as tab": "from ptbb.tabemu import emulator as tab",
        "from .source import load_config; from .redshifts import redshift_key": "from ptbb.config import load_config, redshift_key",
        "from .redshifts import REDSHIFTS, product_set, ztag; from .source import load_config":
            "from ptbb.config import REDSHIFTS, load_config, product_set, ztag",
        "from .redshifts import ztag": "from ptbb.config import ztag"}
    module = {".zvelthr_zpredict": "ptbb.velthr.zpredict", ".zvelthr_predict": "ptbb.velthr.predict",
              ".zvelthr_zcontinuation_record": "ptbb.velthr.zcontinuation_record", ".velthr_emulator": "ptbb.velthr.emulator",
              ".velthr_model": "ptbb.velthr.model", ".velthr_source": "ptbb.velthr.data", ".smallscale_emulator": "ptbb.smallscale.emulator",
              ".smallscale_model": "ptbb.smallscale.model", ".pieces": "ptbb.emu.final", ".tabemu_zlcdm": "ptbb.tabemu.zlcdm",
              ".zvelthr_msum_mdif": "vel_msum_mdif_predict", ".zvelthr_m3": "vel_m3_predict", ".zvelthr_m3_levels": "vel_m3_levels",
              ".zvelthr_m4": "vel_m4_predict"}
    assert len(PB.VELOCITY_REDSHIFT_SOURCE_SHA256) == 10 and set(PB.VELOCITY_REDSHIFT_SOURCE_MODULE) == set(PB.VELOCITY_REDSHIFT_SOURCE_SHA256)
    again = PB.VELOCITY_REDSHIFT_SOURCE_RECOPIED_20261222
    assert set(again) == {"scripts/vel_msum_mdif_predict.py", "ptbb/velthr/zpredict.py", "ptbb/velthr/zcontinuation_record.py"}
    assert PB.VELOCITY_REDSHIFT_CURRENT_SOURCE_SHA256 == {**PB.VELOCITY_REDSHIFT_SOURCE_SHA256, **again} and PB.VELOCITY_REDSHIFT_RECOPY_BASE_COMMIT == "38e754a"
    for rel, sha in PB.VELOCITY_REDSHIFT_CURRENT_SOURCE_SHA256.items():
        name = PB.VELOCITY_REDSHIFT_SOURCE_MODULE[rel]
        assert name.startswith("zvelthr_")
        text = open(os.path.join(folder, name)).read()
        head, body = text.split(end)
        assert sha in head and "commit 5664a08" in head and rel in head, rel
        assert "not committed" not in head and "uncommitted" not in head, rel                          # (no statement that goes stale)
        if rel in again:                              # the base commit, and the sha256 of the copy of the release it replaces
            assert sha != PB.VELOCITY_REDSHIFT_SOURCE_SHA256[rel] and PB.VELOCITY_REDSHIFT_SOURCE_SHA256[rel] in head, rel
            assert f"base commit {PB.VELOCITY_REDSHIFT_RECOPY_BASE_COMMIT}" in head and "2026-12-22" in head, rel
        else:
            assert sha == PB.VELOCITY_REDSHIFT_SOURCE_SHA256[rel], rel
        lines = []
        for ln in body.split("\n"):
            if ln.endswith(mark):
                s = ln[: -len(mark)]
                ind, s = s[: len(s) - len(s.lstrip())], s.strip()
                code = s.split("#", 1)[0].rstrip()
                tail = s[len(code):]
                if code in whole:
                    code = whole[code]
                else:
                    m = re.match(r"from (\S+) import (.+)$", code)
                    code = f"from {module[m.group(1)]} import {m.group(2)}"
                ln = ind + code + tail
            elif ln.endswith(off):
                ln = ln[2: -len(off)]
            lines.append(ln)
        # the public copy: zvelthr_predict.py takes the three halocat names from haloemu.core.halocat_copy and two folder names in
        # it read <data>, so its text is no longer ptbackbone's byte for byte; the other nine copies are compared as they are
        public_copy = rel == "ptbb/velthr/predict.py" and "from haloemu.core.halocat_copy import" in body
        assert public_copy or hashlib.sha256("\n".join(lines).encode()).hexdigest() == sha, rel
        assert not any(ln.lstrip().startswith(("from ptbb", "import ptbb", "from vel_")) for ln in body.split("\n")[60:] if not ln.startswith(" " * 4 + "from ptbb.velthr.zpredict import VelThrz")), rel
    # the older copies of six of the files are the ones recorded at the z = 0.25 releases, and are named in the new headers
    recorded = {**PB.VELOCITY_SOURCE_SHA256, **PB.MSUM_MDIF_SOURCE_SHA256, **PB.M3_SOURCE_SHA256, **PB.M4_SOURCE_SHA256}
    assert set(PB.VELOCITY_REDSHIFT_OLDER_COPY) == {"ptbb/velthr/predict.py", "scripts/vel_msum_mdif_predict.py", "scripts/vel_m3_predict.py",
                                                    "scripts/vel_m3_levels.py", "scripts/vel_m4_predict.py", "scripts/vel_m4_levels.py"}
    for rel, old in PB.VELOCITY_REDSHIFT_OLDER_COPY.items():
        assert old["sha256"] == recorded[rel] != PB.VELOCITY_REDSHIFT_SOURCE_SHA256[rel] and old["sha256"] != PB.VELOCITY_REDSHIFT_CURRENT_SOURCE_SHA256[rel]
        assert old["sha256"] in open(os.path.join(folder, old["module"])).read(600)                       # the older copy, untouched
        assert old["sha256"] in open(os.path.join(folder, PB.VELOCITY_REDSHIFT_SOURCE_MODULE[rel])).read(1500)


# ---------------------------------------------------------------- against ptbackbone
@pytest.mark.parametrize("gravity,label", CASES)
def test_reproduces_ptbackbone(reg, refs, gravity, label):
    """every array of ptbackbone's calls with chosen samples (trained ones; one and several sparser than the trained edge, down to
    lg n = -7.378; both continuations) and m10 of the 406 trained pairs, at a cosmology off the fiducial; at the fiducial the set
    with several sparser samples. The reference is ptbackbone's after the fixes of 2026-12-22 (made with the ten source files as
    they are copied here now); it holds the mark c20_edge_not_positive, and its second moments are positive where they have a value"""
    from haloemu.properties import pt_backbone as PB
    R, info = refs[(gravity, label)]
    assert info["ptbackbone"]["git_head"].startswith(PB.VELOCITY_REDSHIFT_RECOPY_BASE_COMMIT)
    assert {rel: info["source_sha256"][rel] for rel in PB.VELOCITY_REDSHIFT_CURRENT_SOURCE_SHA256} == PB.VELOCITY_REDSHIFT_CURRENT_SOURCE_SHA256
    marks = [key for key in R if key.endswith("_measured__c20_edge_not_positive")]
    assert len(marks) == 2 * 2                    # two cosmologies, the two sets with a sparser sample (ptbackbone returns it there)
    with np.errstate(invalid="ignore"):
        for key in R:
            if "__second__" in key and key.rsplit("__", 1)[1] in ("m20", "msum", "rule.m20", "rule.msum"):
                assert not (np.isfinite(R[key]) & (R[key] <= 0)).any(), key
    z, n = Z[label], 0
    fiducial = next(iter(info["cases"]))
    for case, c in info["cases"].items():
        th = np.asarray(c["theta"], float)
        o = reg.predict("vel_nbar_pt_m10", gravity, z, th)
        assert _close(o["m10"], R[f"{case}__m10__trained__m10"]) and np.array_equal(o["inside_r_min"], R[f"{case}__m10__trained__inside_r_min"])
        assert o["m10"].shape == (406, 59) and o["redshift"] == z and o["redshift_exact"] == z and o["method"] == "the emulator of this redshift"
        for kind, lab in KIND.items():
            for sname, S in info["sets"].items():
                if case == fiducial and sname != "two":
                    continue
                for cont in info["continuations"]:
                    pre = f"{case}__{kind}__{sname}_{cont if kind in ('m10', 'second') else 'rule'}"
                    o = reg.predict(lab, gravity, z, th, lg_nbar=S, continuation=cont)
                    assert o["continuation"] == cont
                    for key in (q for q in R if q.startswith(pre + "__")):
                        name = key[len(pre) + 2:]
                        if name in SKIP or (name == "m10_held" and kind in ("third", "fourth") and cont == "measured"):
                            continue                        # (there haloemu gives the mark of the served m10)
                        if name.startswith("rule."):
                            mine = o["rule"][name[5:]]
                        elif name == "m10" and kind in ("third", "fourth") and "m10_rule" in o:
                            mine = o["m10_rule"]            # ptbackbone's third- and fourth-moment calls return the rule's m10
                        else:
                            mine = o[RENAME.get(name, name)]
                        assert _close(mine, R[key]), key
                        n += 1
    assert n > 800


@pytest.mark.parametrize("gravity", GRAVITIES)
def test_every_label_answers_with_its_entry(reg, gravity):
    from haloemu.properties.pt_backbone import velocity_redshift as VZ
    k, th, S = 0.75, THETA[gravity], [-3.1, EDGE, -6.4]
    assert set(VZ.SERVED) == set(SERVED)
    for label in SERVED:
        node, moment = VZ.SERVED[label]
        art = reg.load(label, gravity, Z[k])
        assert isinstance(art, VZ.VelocityAtRedshift) and art.node() is reg.load(node, gravity, k) and art.r.size == 59 and art.lg_nbar.size == 28
        o = art.predict(th, lg_nbar=S)
        assert o["redshift"] == Z[k] and o["from_redshifts"] == [Z[k]] and o["gravity"] == gravity and o["continuation"] == "measured"
        m = moment or {"vel_nbar_pt_msum_mdif": "msum", "vel_nbar_pt_m30_m12": "m30", "vel_nbar_pt_m40_m22_m04": "m40"}[label]
        assert o[m].shape == (6, 59) and o["validity"]["redshift"]["z_exact"] == Z[k]
        if moment is not None:
            assert o["moment"] == moment and np.array_equal(o["cube"][o["pair_i"], o["pair_j"]], o[moment], equal_nan=True)
    # within 0.002 of a trained redshift the emulator of that redshift answers; named parameters work
    a = reg.predict("vel_nbar_pt_m10", gravity, Z[k] + 0.0015, th)["m10"]
    b = reg.predict("vel_nbar_pt_m10", gravity, Z[k], dict(zip(reg.load("vel_nbar_pt_m10", gravity, Z[k]).theta_keys, th)))["m10"]
    assert np.array_equal(a, b, equal_nan=True)


# ---------------------------------------------------------------- the continuation to sparser samples
@pytest.mark.parametrize("gravity,label", [("LCDM", 0.50), ("fRn1", 1.00)])
def test_sparser_samples_follow_the_measured_ratio_of_their_redshift(reg, gravity, label):
    """m10 and c20 of a pair with a sparser sample = the edge pair's emulated value times the ratio of THIS redshift's table (another
    redshift's table gives other numbers); m02 and the higher moments about zero are the rule's; the central moments are built
    from the served m10, m20, m02"""
    from haloemu.properties.pt_backbone import zvelthr_zmeasured as ZM
    z, th = Z[label], OFF[gravity]
    lg = [-3.1, EDGE, -6.4, -7.378]
    full = reg.predict("vel_nbar_pt_msum_mdif", gravity, z, th)
    row = {(int(a), int(b)): q for q, (a, b) in enumerate(zip(full["pair_i"], full["pair_j"]))}
    i0 = int(np.argmin(np.abs(full["lg_nbar"] - lg[0])))
    with np.errstate(invalid="ignore"):
        c20_t = full["m20"] - full["m10"] ** 2
    m = reg.predict("vel_nbar_pt_m10", gravity, z, th, lg_nbar=lg)
    s = reg.predict("vel_nbar_pt_c20", gravity, z, th, lg_nbar=lg)
    r = reg.predict("vel_nbar_pt_m10", gravity, z, th, lg_nbar=lg, continuation="rule")
    sr = reg.predict("vel_nbar_pt_c20", gravity, z, th, lg_nbar=lg, continuation="rule")
    pair = {(int(a), int(b)): q for q, (a, b) in enumerate(zip(m["pair_i"], m["pair_j"]))}
    rr = m["r"]
    assert np.array_equal(m["m10_rule"], r["m10"], equal_nan=True) and np.array_equal(m["rule_held"], r["held"]) and "m10_rule" not in r
    assert np.array_equal(s["m10"], m["m10"], equal_nan=True) and np.array_equal(s["m02"], sr["m02"], equal_nan=True)     # m02: the rule under both
    for (a, b), e in (((0, 2), (i0, 27)), ((1, 3), (27, 27)), ((2, 3), (27, 27))):
        q, use = pair[(a, b)], None
        use = np.isfinite(m["m10"][q]) & (rr > 3)
        assert use.sum() > 20
        for other in LABELS:
            want = full["m10"][row[e]] * np.exp(ZM.ln_rho_pair("m10", other, lg[a], lg[b]))
            want20 = c20_t[row[e]] * np.exp(ZM.ln_rho_pair("c20", other, lg[a], lg[b]))
            d10, d20 = np.abs(m["m10"][q] / want - 1)[use].max(), np.abs((s["m20"][q] - s["m10"][q] ** 2) / want20 - 1)[use].max()
            assert (d10 < 1e-9 and d20 < 1e-9) if other == label else (d10 > 1e-3 and d20 > 1e-3), (a, b, other)
        assert np.abs(m["m10"][q] / r["m10"][q] - 1)[use].max() > 1e-3                                # not the rule
        assert not m["held"][q].any() and not m["clipped"][q].any() and not s["held"][q].any() and not s["m10_held"][q].any()
        inner = rr < ZM.T.TABLES["m10"][f"{label:.2f}"]["r_first_full"] * (1 - 1e-9)
        assert np.array_equal(m["ratio_held"][q], np.isfinite(m["m10"][q]) & inner)
    for a, b in ((0, 0), (0, 1), (1, 1)):                                                             # trained pairs: untouched
        assert np.array_equal(m["m10"][pair[(a, b)]], r["m10"][pair[(a, b)]], equal_nan=True)
        assert np.array_equal(s["c20"][pair[(a, b)]], sr["c20"][pair[(a, b)]], equal_nan=True)
    # the higher moments about zero are the rule's under both names; the central ones follow the served lower moments
    for cont in ("measured", "rule"):
        t = reg.predict("vel_nbar_pt_c30", gravity, z, th, lg_nbar=lg, continuation=cont)
        f = reg.predict("vel_nbar_pt_c40", gravity, z, th, lg_nbar=lg, continuation=cont)
        low = reg.predict("vel_nbar_pt_msum_mdif", gravity, z, th, lg_nbar=lg, continuation=cont)
        for o in (t, f):
            for key in ("m10", "m20", "m02"):
                assert np.array_equal(o[key], low[key], equal_nan=True), (cont, key)
        with np.errstate(invalid="ignore"):
            assert np.array_equal(t["c30"], t["m30"] - 3.0 * t["m10"] * (t["m20"] - t["m10"] ** 2) - t["m10"] ** 3, equal_nan=True)
            assert np.array_equal(t["c12"], t["m12"] - t["m10"] * t["m02"], equal_nan=True)
            assert np.array_equal(f["c40"], f["m40"] - 4.0 * f["m10"] * f["m30"] + 6.0 * f["m10"] ** 2 * f["m20"] - 3.0 * f["m10"] ** 4, equal_nan=True)
            assert np.array_equal(f["c22"], f["m22"] - 2.0 * f["m10"] * f["m12"] + f["m10"] ** 2 * f["m02"], equal_nan=True)
        assert np.array_equal(f["c04"], f["m04"], equal_nan=True) and np.array_equal(f["m30"], t["m30"], equal_nan=True)
        if cont == "measured":
            keep = {"m30": t["m30"], "m12": t["m12"], "m40": f["m40"], "m22": f["m22"], "m04": f["m04"]}
            assert np.array_equal(t["m10_rule"], r["m10"], equal_nan=True) and np.array_equal(f["m10_rule"], r["m10"], equal_nan=True)
        else:
            assert all(np.array_equal(v, {**t, **f}[key], equal_nan=True) for key, v in keep.items()) and "m10_rule" not in t
    v = s["validity"]["continuation"]
    assert v["name"] == "measured" and v["applied"] == "measured" and v["served_to"] == f"lg n >= {LGN_SERVED}"
    assert v["tested_beyond"].startswith("lg n -6.031 to -7.378: ") and len(v["other_cosmologies"]) > 60 and "ratios measured" in v["scheme"]
    # (review of 2026-12-22) the accuracy of the default continuation just beyond the trained edge, and the shells no test scores
    assert v["tested_measured"].startswith("lg n -5.640 to -6.031") and "the 1000-2459 most massive haloes" in v["tested_measured"]
    assert "scored by no test" in v["not_tested"] and "scored by no test" in m["validity"]["extrapolation"]["not_tested"]
    assert m["validity"]["extrapolation"]["tested_measured"].startswith("lg n -5.640 to -6.031")
    assert "c20_edge_not_positive" in v["marks"] and any("c20_edge_not_positive" in x for x in s["validity"]["known_limits"])
    assert m["validity"]["extrapolation"]["scheme"].startswith("samples sparser than the trained edge") and "rule" in m["validity"]["extrapolation"]
    assert m["beyond_validated"].tolist() == [False, False, True, True] and m["extrapolated"].tolist() == [False, False, True, True]


@pytest.mark.parametrize("gravity,label", [("LCDM", 0.50), ("fRn1", 0.75)])
def test_no_negative_second_moments_of_sparser_samples(reg, gravity, label):
    """Review of 2026-12-22 (finding A1). Under the default continuation m20 and m_sum of a pair with a sparser sample are positive
    wherever they have a value (the measured ratio used to multiply an edge-pair c20 that was not positive: m20 and m_sum came
    out negative in a few cells). The cells where the edge pair's emulated c20 is not positive carry the rule's m20 and the mark
    c20_edge_not_positive; the third- and fourth-moment labels return the mark as second_c20_edge_not_positive; a call without a
    sparser sample, or on the rule, marks nothing; a selection of pairs selects the mark."""
    z = Z[label]
    th = [0.3089 * 1.04, 0.6774, 0.9667, 0.827914 * 0.97] + ([-5.3] if gravity == "fRn1" else [])      # ptbackbone's test cosmology: it has such cells
    lg = [-3.1, EDGE, -5.640141341180719, -6.4, -7.0, -7.378]
    s = reg.predict("vel_nbar_pt_msum_mdif", gravity, z, th, lg_nbar=lg)
    r = reg.predict("vel_nbar_pt_msum_mdif", gravity, z, th, lg_nbar=lg, continuation="rule")
    mark, new = s["c20_edge_not_positive"], s["pair_extrapolated"]
    assert mark.dtype == bool and mark.shape == s["m20"].shape and mark.sum() > 0 and not mark[~new].any() and not r["c20_edge_not_positive"].any()
    with np.errstate(invalid="ignore"):
        for q in ("m20", "msum"):
            assert not (np.isfinite(s[q]) & (s[q] <= 0)).any() and not (np.isfinite(r[q]) & (r[q] <= 0)).any(), q
    assert np.array_equal(s["m20"][mark], r["m20"][mark]) and np.array_equal(s["rule"]["m20"], r["m20"], equal_nan=True)
    assert not (mark & s["measured_ratio_held"]).any() and s["validity"]["n_cells"]["c20_edge_not_positive"] == int(mark.sum())
    # the edge pair's emulated c20, from the 406 trained pairs (another route): not positive exactly in the marked cells
    full = reg.predict("vel_nbar_pt_msum_mdif", gravity, z, th)
    row = {(int(a), int(b)): q for q, (a, b) in enumerate(zip(full["pair_i"], full["pair_j"]))}
    lev = [int(np.argmin(np.abs(full["lg_nbar"] - x))) if x > EDGE - 3e-3 else 27 for x in lg]
    with np.errstate(invalid="ignore"):
        c20_t = full["m20"] - full["m10"] ** 2
        edge = np.array([c20_t[row[tuple(sorted((lev[int(a)], lev[int(b)])))]] for a, b in zip(s["pair_i"], s["pair_j"])])
        assert np.array_equal(mark, new[:, None] & np.isfinite(r["m20"]) & np.isfinite(edge) & (edge <= 0))
    for lab in ("vel_nbar_pt_m30_m12", "vel_nbar_pt_m40_m22_m04", "vel_nbar_pt_c30", "vel_nbar_pt_c40"):
        o = reg.predict(lab, gravity, z, th, lg_nbar=lg)
        assert np.array_equal(o["second_c20_edge_not_positive"], mark) and np.array_equal(o["m20"], s["m20"], equal_nan=True), lab
    assert not reg.predict("vel_nbar_pt_msum_mdif", gravity, z, th, lg_nbar=lg[:2])["c20_edge_not_positive"].any()
    assert not full["c20_edge_not_positive"].any() and full["c20_edge_not_positive"].shape == (406, 59)
    pick = ([5, 4, 0], [5, 5, 1])
    p = reg.predict("vel_nbar_pt_c20", gravity, z, th, lg_nbar=lg, pairs=pick)
    rows = [int(np.flatnonzero((s["pair_i"] == min(a, b)) & (s["pair_j"] == max(a, b)))[0]) for a, b in zip(*pick)]
    assert np.array_equal(p["c20_edge_not_positive"], mark[rows]) and np.array_equal(p["m20"], s["m20"][rows], equal_nan=True)


def test_z025_keeps_its_own_default(reg):
    """at z = 0.25 the measured ratio replaces c20 only and m10 stays on the rule (user's decision of 2026-12-08); the labels there
    are the emulators released there, not the new classes"""
    from haloemu.properties.pt_backbone import velocity as V
    from haloemu.properties.pt_backbone import velocity_redshift as VZ
    from haloemu.properties.pt_backbone import velocity_second as VS2
    lg = [-3.1, EDGE, -6.4]
    for z in (0.25, 0.2538, 0.2545):
        art = reg.load("vel_nbar_pt_m10", "LCDM", z)
        assert type(art) is V.VelNbarPTM10Emulator and not isinstance(art, VZ.VelNbarPTM10NodeEmulator) and art.redshift == 0.25
        assert type(reg.load("vel_nbar_pt_msum_mdif", "LCDM", z)) is VS2.VelNbarPTMsumMdifEmulator
    a = reg.predict("vel_nbar_pt_c20", "LCDM", 0.25, FID, lg_nbar=lg)
    b = reg.predict("vel_nbar_pt_c20", "LCDM", 0.25, FID, lg_nbar=lg, continuation="rule")
    new = a["pair_extrapolated"]
    assert a["continuation"] == "measured" and np.array_equal(a["m10"], b["m10"], equal_nan=True)                      # m10: the rule
    assert not np.array_equal(a["c20"][new], b["c20"][new], equal_nan=True) and "rule" not in a and "redshift_exact" not in a
    with pytest.raises(TypeError):
        reg.predict("vel_nbar_pt_m10", "LCDM", 0.25, FID, lg_nbar=lg, continuation="rule")           # no such keyword for m10 at z = 0.25


@pytest.mark.parametrize("gravity", GRAVITIES)
def test_redshifts_do_not_disturb_each_other(reg, gravity):
    """calls at z = 0.25 and at the three trained redshifts in one process, in any order, return the same numbers (they share the
    cache of bias anchors and the table emulators in use)"""
    th, lg = OFF[gravity], [-3.1, EDGE, -6.4]
    zs = (0.25, Z[0.75], Z[0.50], 0.25, Z[1.00], Z[0.75], 0.25, Z[0.50], Z[1.00])
    first = {}
    for z in zs:
        for label, key in (("vel_nbar_pt_m10", "m10"), ("vel_nbar_pt_c20", "c20"), ("vel_nbar_pt_m30", "m30"), ("vel_nbar_pt_c40", "c40")):
            for kw in ({}, {"lg_nbar": lg}):
                o = reg.predict(label, gravity, z, th, **kw)
                tag = (z, label, bool(kw))
                if tag in first:
                    assert np.array_equal(o[key], first[tag][0], equal_nan=True) and np.array_equal(o["b1E"], first[tag][1]), tag
                else:
                    first[tag] = (o[key].copy(), o["b1E"].copy())
    assert len(first) == 4 * 4 * 2
    a, b = first[(0.25, "vel_nbar_pt_m10", False)][0], first[(Z[0.75], "vel_nbar_pt_m10", False)][0]
    both = np.isfinite(a) & np.isfinite(b)
    assert both.sum() > 15000 and np.abs(b / a - 1)[both].max() > 0.05                                # (and the redshifts do differ)


# ---------------------------------------------------------------- the refusals
def test_redshifts_between_answer_and_outside_are_refused(reg):
    """(until the interpolation between redshifts was released, later on 2026-12-21, this test was test_other_redshifts_are_refused:
    every redshift away from 0.25 and the trained ones was refused. Now the redshifts between the trained ones answer, by
    interpolation (haloemu/tests/test_pt_velocity_zinterp.py tests those answers), and only the redshifts outside 0.25-1.00 are
    refused.)"""
    from haloemu.properties.pt_backbone import velocity_redshift as VZ
    labels = ("vel_nbar_pt_m10", "vel_nbar_pt_c20", "vel_nbar_pt_c02", "vel_nbar_pt_m30", "vel_nbar_pt_c12", "vel_nbar_pt_m40",
              "vel_nbar_pt_c22", "vel_nbar_pt_msum_mdif")
    # outside the range: refused, with a sentence that names the range
    for z in (0.20, 1.05, 0.9990 + 0.003):
        for label in labels:
            for g in GRAVITIES:
                with pytest.raises(FileNotFoundError, match="is served from z = 0.25 to 1.0"):
                    reg.predict(label, g, z, THETA[g])
    with pytest.raises(VZ.RedshiftNotServed, match="got z = 1.05"):
        reg.load("vel_nbar_pt_m10", "LCDM", 1.05)
    # (z is the true redshift: 0.50 is 0.0054 from the trained 0.5054 and is interpolated; 0.75 and 1.00 are within 0.002 of 0.7482
    # and 0.9990 and are answered by those emulators)
    for z in (0.40, 0.62, 0.88, 0.50, 0.5054 + 0.003, 0.7482 - 0.003):
        for label in labels:
            for g in GRAVITIES:
                art = reg.load(label, g, z)
                assert isinstance(art, VZ.VelocityAtRedshift) and art.label is None and len(art.from_redshifts) == 4 and art.redshift == z
    for label in SERVED:                                    # every served label, one redshift between the trained ones
        assert reg.load(label, "fRn1", 0.62).meta["from_labels"] == [0.25, 0.50, 0.75, 1.00]
    for g in GRAVITIES:
        o = reg.predict("vel_nbar_pt_m10", g, 0.62, THETA[g], lg_nbar=[-3.1, EDGE])
        assert o["redshift"] == 0.62 and len(o["from_redshifts"]) == 4 and np.isfinite(o["m10"]).sum() > 100 and "interpolated" in o["method"]
    # the entries of the new redshifts are addressed by their label, as the xi entries
    with pytest.raises(FileNotFoundError):
        reg.load("vel_nbar_pt_m10_node", "LCDM", 0.5054)
    for z, k in ((0.75, 0.75), (1.00, 1.00), (0.5054, 0.50)):
        assert reg.load("vel_nbar_pt_m10", "LCDM", z).label == k and reg.load("vel_nbar_pt_m40", "fRn1", z).z_exact == Z[k]


def test_mass_bins_follow_and_kept_labels_stay_at_z025(reg):
    """Until later on 2026-12-21 the mass-bin labels were refused away from z = 0.25 and this test asserted it. Since then they
    read the threshold labels at the redshift asked for (haloemu/tests/test_vel_massbin_redshift.py); the 37-shell labels stay."""
    from haloemu.properties import vel_massbin
    edges = [13.0, 13.4, 13.8]
    for z in (Z[0.50], Z[0.75], Z[1.00], 0.62):
        for label in ("vel_nbar_pt_m10_mixed37", "vel_nbar_pt_c20_mixed37", "vel_nbar_pt_c02_mixed37"):
            with pytest.raises(FileNotFoundError, match="kept at z = 0.25 only"):
                reg.predict(label, "LCDM", z, FID)
    for z in (Z[0.50], Z[0.75], Z[1.00]):                                                             # the trained redshifts: the mass bins answer
        o = reg.predict("vel_massbin_m10", "LCDM", z, FID, edges=edges)
        assert o["redshift"] == z and o["from_redshifts"] == [z] and np.isfinite(o["m10"]).any()
    c = reg.predict("vel_massbin_c22", "LCDM", Z[0.75], FID, edges=edges)
    assert c["redshift"] == Z[0.75] and np.isfinite(c["c22"]).any() and c["validity"]["accuracy"] == vel_massbin.ACCURACY_REDSHIFT
    u = vel_massbin.predict_unregistered(reg, "fRn1", THETA["fRn1"], moment="m10", redshift=Z[0.75], edges=edges)
    assert np.array_equal(u["m10"], reg.predict("vel_massbin_m10", "fRn1", Z[0.75], THETA["fRn1"], edges=edges)["m10"], equal_nan=True)
    # (the public release leaves out the 37-shell emulators; where they are released, they are still there)
    assert reg.entry("vel_nbar_pt_m10_mixed37", "LCDM", 0.25) is None or reg.load("vel_nbar_pt_m10_mixed37", "LCDM", 0.25).r.size == 37
    assert np.isfinite(reg.predict("vel_massbin_m10", "LCDM", 0.25, FID)["m10"]).any()                # z = 0.25: as before


@pytest.mark.parametrize("gravity", GRAVITIES)
def test_refused_requests(reg, gravity):
    from haloemu.properties.pt_backbone import velocity_redshift as VZ
    z, th = Z[0.75], THETA[gravity]
    for label in ("vel_nbar_pt_m10", "vel_nbar_pt_c20", "vel_nbar_pt_m30", "vel_nbar_pt_m40"):
        with pytest.raises(ValueError, match="sparsest sample the continuation"):
            reg.predict(label, gravity, z, th, lg_nbar=[-3.1, -7.5])                                   # sparser than lg n = -7.378
        assert np.isfinite(reg.predict(label, gravity, z, th, lg_nbar=[-3.1, -7.378])[label.rsplit("_", 1)[1]]).any()
        with pytest.raises(ValueError, match="not one of the 28 trained levels"):
            reg.predict(label, gravity, z, th, lg_nbar=[-3.15])
        with pytest.raises(VZ.RangeError, match="extrapolate=False"):
            reg.predict(label, gravity, z, th, lg_nbar=[-3.1, -6.0], extrapolate=False)
        with pytest.raises(ValueError, match="continuation must be one of"):
            reg.predict(label, gravity, z, th, lg_nbar=[-3.1, -6.0], continuation="table")
        for kw in ({"tables": "runtime"}, {"far_line": False}, {"linear_pk": (np.ones(3), np.ones(3))}):
            with pytest.raises(ValueError, match="not served at this redshift"):
                reg.predict(label, gravity, z, th, **kw)
        with pytest.raises(NotImplementedError):
            reg.predict(label, gravity, z, th, return_var=True)
        outside = list(th)
        outside[0] = 0.05
        with pytest.raises(VZ.RangeError):
            reg.predict(label, gravity, z, outside)
    with pytest.raises(NotImplementedError, match="predict_from_tables is not served"):
        reg.load("vel_nbar_pt_m10_node", gravity, 0.75).predict_from_tables(th, {})
    # through the served labels too (review of 2026-12-22: it was an AttributeError), with the redshift in the sentence
    for label in ("vel_nbar_pt_m10", "vel_nbar_pt_c20", "vel_nbar_pt_m40"):
        with pytest.raises(NotImplementedError, match="predict_from_tables is not served at z = 0.748.*at the trained redshift 0.7482"):
            reg.load(label, gravity, z).predict_from_tables(th, {})


# ---------------------------------------------------------------- a redshift's ingredients cannot come from another redshift
@pytest.mark.parametrize("gravity", GRAVITIES)
def test_bias_file_and_trained_file_of_another_redshift_are_refused(reg, gravity):
    from haloemu.properties.pt_backbone import velocity_redshift as VZ
    a, b = reg.load("vel_nbar_pt_m10_node", gravity, 0.50), reg.load("vel_nbar_pt_m10_node", gravity, 0.75)
    kw = dict(gravity=gravity, meta=a.meta, grid=a.grid, levels=a.levels)
    ok = VZ.VelNbarPTM10NodeEmulator(a.state, velocity_npz=a.velocity_npz, label=0.50, **kw)
    assert ok.z_exact == Z[0.50] and ok.velocity_sha256 == a.velocity_sha256
    with pytest.raises(ValueError, match="the bias file is of z"):                                    # the bias state of another redshift
        VZ.VelNbarPTM10NodeEmulator(b.state, velocity_npz=a.velocity_npz, label=0.50, **kw)
    with pytest.raises(ValueError, match="data release"):                                             # the trained file of another redshift
        VZ.VelNbarPTM10NodeEmulator(a.state, velocity_npz=b.velocity_npz, label=0.50, **kw)
    with pytest.raises(ValueError, match="the bias file is of z"):                                    # the whole entry under another label
        VZ.VelNbarPTM10NodeEmulator(a.state, velocity_npz=a.velocity_npz, label=0.75, **kw)
    # ptbackbone's own refusals, on the stored objects: another redshift's bias state, and a file trained against another bias file
    sv = a.saved(True)
    with pytest.raises(AssertionError, match="bias emulator of another redshift"):
        VZ._PredictorZ(gravity, 0.50, saved=sv, grid=a._grid_dict(), bias_state=b.state, label="test")
    with pytest.raises(AssertionError, match="this redshift's data are"):
        VZ._PredictorZ(gravity, 0.75, saved=sv, grid=a._grid_dict(), bias_state=b.state, label="test")
    import copy
    other = copy.copy(sv)
    other.bias_sha256 = b.saved(True).bias_sha256
    with pytest.raises(RuntimeError, match="trained against another bias emulator"):
        VZ._PredictorZ(gravity, 0.50, saved=other, grid=a._grid_dict(), bias_state=a.state, label="test")
    # the bias the entry holds is the bias of b_nbar_pt_node at the same redshift, to the last digit
    th = np.asarray(THETA[gravity], float)
    for k in LABELS:
        m10 = reg.load("vel_nbar_pt_m10_node", gravity, k)
        bias = reg.predict("b_nbar_pt", gravity, Z[k], th)
        o = m10.predict(th)
        assert np.array_equal(o["b1E"], bias["b1E"]) and o["alpha0"] == bias["alpha0"] and np.array_equal(o["b1E_err_frac"], bias["b1E_err_frac"])
    # the files of the higher moments carry no redshift inside: each entry checks its file against the sha256 recorded for its label
    for node in NODES[1:]:
        x, y = reg.load(node, gravity, 0.50), reg.load(node, gravity, 0.75)
        cls = type(x)
        with pytest.raises(ValueError, match="not the one recorded"):
            cls(gravity=gravity, meta=x.meta, npz=y.npz, lcdm_npz_sha256=y.lcdm_npz_sha256, label=0.50)
        assert cls(gravity=gravity, meta=x.meta, npz=x.npz, lcdm_npz_sha256=x.lcdm_npz_sha256, label=0.50).npz_sha256 == x.npz_sha256


@pytest.mark.parametrize("gravity", GRAVITIES)
def test_virial_radius_at_the_snapshots_redshift(reg, gravity):
    """the minimum pair separation takes the virial radius at the snapshot's own redshift: larger (comoving) at a fixed mass than at
    z = 0.25 and different for each redshift; with another redshift's value the mask would move"""
    from haloemu.core.halocat_copy import RC_OVER_RVIR, r_vir_bryan_norman
    th = np.asarray(THETA[gravity], float)
    lg = [-3.1, EDGE, -6.4, -7.378]
    r_c = {}
    for k in LABELS:
        art = reg.load("vel_nbar_pt_m10_node", gravity, k)
        P = art.predictor()
        assert P.Z_RVIR == P.z == art.z_exact == Z[k] and P.key == k
        o = reg.predict("vel_nbar_pt_m10", gravity, Z[k], th, lg_nbar=lg)
        new = o["extrapolated"]
        want = RC_OVER_RVIR * r_vir_bryan_norman(o["lg_mass_cut"][new], float(th[0]), z=Z[k])
        np.testing.assert_allclose(o["r_c"][new], want, rtol=1e-12)
        assert np.all(o["r_c"][new] > 1.01 * RC_OVER_RVIR * r_vir_bryan_norman(o["lg_mass_cut"][new], float(th[0])))   # not z = 0.25's
        lgm = np.array([13.0, 14.5])
        r_c[k] = P.exclusion(th, art.lg_nbar[:2], [0, 0, 1], [0, 1, 1], "tabemu", lgM_cut=lgm)[0]
        np.testing.assert_allclose(r_c[k], RC_OVER_RVIR * r_vir_bryan_norman(lgm, float(th[0]), z=Z[k]), rtol=1e-12)
        assert "the snapshot's own redshift" in o["validity"]["minimum_separation"]["rule"]
    assert np.all(r_c[0.50] < r_c[0.75]) and np.all(r_c[0.75] < r_c[1.00])                             # one value per redshift
    # with the virial radius of another redshift the mask of the same call moves
    art = reg.load("vel_nbar_pt_m10_node", gravity, 1.00)
    P = art.predictor()
    full = art.predict(th)
    try:
        P.Z_RVIR = Z[0.50]
        moved = art.predict(th)
    finally:
        P.Z_RVIR = P.z
    assert not np.array_equal(full["inside_r_min"], moved["inside_r_min"]) and moved["inside_r_min"].sum() < full["inside_r_min"].sum()
    assert np.array_equal(art.predict(th)["inside_r_min"], full["inside_r_min"])


def test_theory_tables_are_those_of_the_redshift(reg, monkeypatch):
    """LCDM: the inputs are read at the redshift of the entry; f(R): the table emulator given to ptbackbone's predictor is the one of
    the entry's redshift, and another redshift's is refused"""
    from haloemu.properties.pt_backbone import tabemu_redshift as TR
    th4, th5 = np.asarray(FID, float), np.asarray(THETA["fRn1"], float)
    u = {}
    for k in LABELS:
        L, F = reg.load("vel_nbar_pt_m10_node", "LCDM", k), reg.load("vel_nbar_pt_m10_node", "fRn1", k)
        L._fast(th4)
        inp = L.predictor().inputs_at(th4)
        assert abs(inp["z"] - Z[k]) < 1e-12
        u[k] = float(inp["u"])
        F._fast(th5)
        tab = reg.load("tabemu_pt_node", "fRn1", k)
        assert F.predictor()._tabem is tab.emulator() and abs(float(F.predictor()._tabem.meta["z"]) - Z[k]) < 1e-9
        tb, _ = F.emulated_tables(th5)
        assert abs(tb.u / u[k] - 1) < 1e-9                                                             # aHf of the same redshift
    assert len({round(v, 6) for v in u.values()}) == 3
    F = reg.load("vel_nbar_pt_m10_node", "fRn1", 0.75)
    real = TR.in_use
    monkeypatch.setattr(TR, "in_use", lambda consumer, gravity, label: real(consumer, gravity, 0.50 if gravity == "fRn1" else label))
    with pytest.raises(RuntimeError, match="the table emulator in use is of z"):
        F.predict(th5)
    monkeypatch.undo()
    assert np.isfinite(F.predict(th5)["m10"]).any()
    # a cosmology the fast tables do not cover at z = 1 (the corner of low amplitude and high Omega_m) is refused, with a sentence
    from haloemu.properties.pt_backbone import velocity_redshift as VZ
    L = reg.load("vel_nbar_pt_m10_node", "LCDM", 1.00)
    corner = [min(0.36, float(L.theta_hi[0])), 0.70, 0.965, float(L.theta_lo[3]) + 0.005]
    with pytest.raises(VZ.RangeError, match="do not cover this cosmology"):
        reg.predict("vel_nbar_pt_c20", "LCDM", Z[1.00], corner)


def test_pickles_hold_no_built_objects(reg):
    import pickle
    for node in NODES:
        art = reg.load(node, "LCDM", 0.75)
        art.predict(FID) if node == NODES[0] else art.predict(FID, moment=None)
        back = pickle.loads(pickle.dumps(art))
        assert back.label == 0.75 and back.z_exact == Z[0.75] and getattr(back, "_registry", None) is None
        assert getattr(back, "_predictor_obj", None) is None and getattr(back, "_obj", None) is None
        held = (back.velocity_npz, art.velocity_npz) if node == NODES[0] else (back.npz, art.npz)
        assert held[0] == held[1] and io.BytesIO(held[0]).read(2) == b"PK"
    assert os.path.exists(os.path.join(PKG_ROOT, "artifacts", "vel_nbar_pt_m10_node", "LCDM", "z0.75", "source", "grid.npz"))
