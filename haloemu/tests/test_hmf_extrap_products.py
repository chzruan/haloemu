"""Tests for the hmf_extrap products file and fixed-z HMFModel API."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from haloemu.properties.hmf_extrap import products as pr  # noqa: E402
from haloemu.properties.hmf_extrap import ratio as rt  # noqa: E402


def _synthetic_product(gravity, label, z_label, *, a=12.0, b=1.1):
    lnm = pr.ratio.PRODUCT_LOG10M * np.log(10.0)
    dnd = np.exp(a - b * lnm)
    seg = 0.5 * (dnd[1:] + dnd[:-1]) * np.diff(lnm)
    ngt = np.concatenate([seg[::-1].cumsum()[::-1], [0.0]])
    return {
        "gravity": gravity, "imodel": 1, "z_label": z_label,
        "label": label,
        "dnd_q": np.stack([0.9 * dnd, dnd, 1.1 * dnd]),
        "ngt_q": np.stack([0.9 * ngt, ngt, 1.1 * ngt]),
        "meta": {"kind": "synthetic", "theta": [0.3, 0.68, 0.96, 0.8],
                 "n_min": 500}}


@pytest.fixture()
def synthetic_root(tmp_path):
    path = pr.product_path(str(tmp_path))
    f = pr.ensure_product_file(path)
    pr.write_product_group(f, _synthetic_product("LCDM", "design_m01",
                                                 0.25))
    pr.write_product_group(f, _synthetic_product("LCDM", "design_m01",
                                                 0.50, b=1.3))
    pr.write_product_group(f, _synthetic_product("fRn1", "design_m01",
                                                 0.25, a=12.1))
    f.close()
    return str(tmp_path)


def test_model_lookup_and_fixed_z_contract(synthetic_root):
    model = pr.HMFModel.load(synthetic_root)
    assert model.nodes("LCDM") == [("LCDM", "design_m01")]
    assert model.redshifts("LCDM", "design_m01") == [0.25, 0.5]
    lnm = np.log(10.0) * np.array([12.0, 14.5])
    vals = model.dndlnM(lnm, "design_m01", 0.25)
    expected = np.exp(12.0 - 1.1 * lnm)
    assert np.allclose(vals, expected, rtol=1e-10)
    # snapping tolerance works; anything else raises the fixed-z error
    assert np.allclose(model.dndlnM(lnm, "design_m01", 0.2501), vals)
    with pytest.raises(KeyError, match="fixed-redshift"):
        model.dndlnM(lnm, "design_m01", 0.30)
    with pytest.raises(ValueError, match="refusing to extrapolate"):
        model.dndlnM(np.array([np.log(10.0) * 16.5]), "design_m01",
                     0.25)
    p16 = model.dndlnM(lnm, "design_m01", 0.25, variant="p16")
    p84 = model.dndlnM(lnm, "design_m01", 0.25, variant="p84")
    assert np.all(p16 < vals) and np.all(vals < p84)
    with pytest.raises(KeyError, match="unknown variant"):
        model.dndlnM(lnm, "design_m01", 0.25, variant="mean")


def test_n_gt_matches_analytic_integral(synthetic_root):
    model = pr.HMFModel.load(synthetic_root)
    b = 1.1
    for mark in (11.5, 13.0, 15.0):
        lnm = mark * np.log(10.0)
        top = model.lnm[-1]
        expected = (np.exp(12.0 - b * lnm)
                    - np.exp(12.0 - b * top)) / b
        got = model.n_gt(np.array([10.0**mark]), "design_m01", 0.25)[0]
        assert got == pytest.approx(expected, rel=2e-3)
    curve = model.n_gt_table("design_m01", 0.25)
    assert np.all(np.diff(curve) <= 0)


def test_hod_adapter_and_cache(synthetic_root):
    model = pr.load_model(synthetic_root)
    assert pr.load_model(synthetic_root) is model     # cached
    adapter = model.hod_adapter("design_m01", 0.25, gravity="fRn1")
    lnm = np.log(10.0) * np.linspace(11.2, 15.8, 50)
    vals = adapter(lnm)
    assert vals.shape == lnm.shape and np.all(vals > 0)
    with pytest.raises(KeyError):
        model.hod_adapter("design_m01", 0.75)


def test_plugin_derive_serves_and_guards(synthetic_root):
    from haloemu.properties import get_plugin_class

    plugin = get_plugin_class("hmf_extrap")("LCDM", 0.25)
    out = plugin.derive({}, None, node="design_m01",
                        out_root=synthetic_root)
    assert out["fixed_redshift"] is True
    assert out["dndlnM"]["median"].size == pr.ratio.PRODUCT_LOG10M.size
    with pytest.raises(ValueError, match="pass\\s+node="):
        plugin.derive({}, None, out_root=synthetic_root)
    with pytest.raises(ValueError, match="does not match node"):
        plugin.derive({}, [0.9, 0.9, 0.9, 0.9], node="design_m01",
                      out_root=synthetic_root)
    out2 = plugin.derive({}, [0.3, 0.68, 0.96, 0.8],
                         node="design_m01", out_root=synthetic_root)
    assert np.array_equal(out2["n_gt"]["median"],
                          out["n_gt"]["median"])


def test_group_overwrite_and_root_attrs(synthetic_root):
    path = pr.product_path(synthetic_root)
    f = pr.ensure_product_file(path)
    try:
        assert "redshift_convention" in f.attrs
        pr.write_product_group(f, _synthetic_product(
            "LCDM", "design_m01", 0.25, a=13.0))
    finally:
        f.close()
    model = pr.HMFModel(path)
    lnm = np.array([np.log(10.0) * 12.0])
    assert model.dndlnM(lnm, "design_m01", 0.25)[0] == pytest.approx(
        np.exp(13.0 - 1.1 * lnm[0]), rel=1e-10)


ON_COSMA_EMU = os.path.isfile(
    "<data>/degrace_pilot/hmf/emu/"
    "hmf_extrap_emu_LCDM_z0.25.pkl")


@pytest.mark.skipif(not ON_COSMA_EMU, reason="emulators not trained")
def test_predict_theta_backend_and_guards():
    root = "<data>/degrace_pilot/hmf"
    from halocat.cosmology import get_cosmology, theta_keys
    th4 = [get_cosmology("LCDM", 0)[k] for k in theta_keys("LCDM")]
    out = pr.predict_theta(th4, gravity="LCDM", z=0.25, out_root=root)
    assert out["fixed_redshift"] and np.all(out["n_gt"] >= 0)
    assert np.all(np.diff(out["n_gt"]) <= 1e-30)
    # out-of-sample: the fiducial theta was never in training; its
    # 100-box product is the independent reference (sub-% at 14.5)
    model = pr.load_model(root)
    fid = model.n_gt_table("fid_gr", 0.25)
    i145 = int(round((14.5 - 11.0) / 0.02))
    assert abs(out["n_gt"][i145] / fid[i145] - 1.0) < 0.05
    th5 = [get_cosmology("fRn1", 0)[k] for k in theta_keys("fRn1")]
    out5 = pr.predict_theta(th5, gravity="fRn1", z=0.25, out_root=root)
    f5 = model.n_gt_table("fid_f5n1", 0.25, gravity="fRn1")
    assert abs(out5["n_gt"][i145] / f5[i145] - 1.0) < 0.08
    with pytest.raises(ValueError, match="design hull"):
        pr.predict_theta([0.5, 0.7, 0.96, 0.8], out_root=root)
    with pytest.raises(FileNotFoundError, match="fixed-redshift"):
        pr.predict_theta(th4, z=0.30, out_root=root)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
