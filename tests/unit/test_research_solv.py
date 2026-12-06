import json

import numpy as np
import pandas as pd
import pytest
import torch

from minimol.research_b3db_screen import batch, representation
from minimol.research_lipo import features
from minimol.research_solv import Solv, control_predict, controls, normalize
from minimol.research_solv_assessment import paired_mae_interval
from minimol.research_solv_data import connectivity
from minimol.tracking import sha256_file


def test_connectivity_collapses_stereo_but_preserves_connectivity():
    assert connectivity("C[C@H](O)F") == connectivity("C[C@@H](O)F")
    assert connectivity("CCO") != connectivity("COC")
    assert connectivity("invalid") is None


@pytest.mark.parametrize("family", ["count_mlp", "stereo_dmpnn"])
def test_scalar_regressor_batch_permutation(family):
    torch.manual_seed(11)
    model = Solv(family, "small").eval()
    x, graphs = representation(["CCO", "c1ccccc1"])
    with torch.no_grad():
        a = batch(model, x, graphs, [0, 1], "cpu")
        b = batch(model, x, graphs, [1, 0], "cpu")
    assert a.shape == (2,)
    torch.testing.assert_close(a, b.flip(0), atol=1e-5, rtol=1e-5)
    assert sum(p.numel() for p in model.parameters()) < 1_500_000


def test_control_numeric_payload_roundtrip_matches_original_predictions(tmp_path):
    smiles = ["CCO", "CCCO", "c1ccccc1", "CCN", "CCCC", "CC(=O)O"]
    frame = pd.DataFrame(dict(canonical=smiles, Y=[-.5, -.8, -2., -.7, -2.5, -.3], source_row=range(6)))
    parts = dict(train=frame.iloc[:4], validation=frame.iloc[4:])
    x = {role: representation(f.canonical.tolist(), graphs=False)[0] for role, f in parts.items()}
    state = dict(descriptor_mean=x["train"][:, 2048:].mean(0).tolist(),
                 descriptor_scale=np.maximum(x["train"][:, 2048:].std(0), 1e-6).tolist(),
                 target_mean=-1., target_scale=.5, train_median=-.75)
    x = {k: normalize(v, state) for k, v in x.items()}
    results = controls(parts, x, state, tmp_path)
    assert set(results) == {"ridge_bit", "ridge_count", "extra_trees_bit", "extra_trees_count"}
    with np.load(tmp_path / "controls.npz", allow_pickle=False) as arrays:
        for name in results:
            vx = x["validation"] if name.endswith("count") else normalize(features(parts["validation"].canonical.tolist())[0], state)
            actual = control_predict(arrays, vx, name, state)
            with np.load(tmp_path / f"{name}_validation.npz", allow_pickle=False) as reference:
                np.testing.assert_array_equal(actual, reference["prediction"])


def test_paired_mae_bootstrap_sign_and_family_weighting():
    truth = np.zeros(6)
    family = np.array(["a", "a", "a", "b", "b", "b"])
    result = paired_mae_interval(truth, np.ones(6), np.full(6, 2.), family, repeats=40)
    assert result["mae_difference"] == -1
    assert result["ci95"] == [-1., -1.]


def test_inference_preserves_rows_units_and_fixed_training_fallback(monkeypatch):
    from minimol import solv_inference as native

    class Constant(torch.nn.Module):
        family = "count_mlp"

        def forward(self, x, graph=None):
            return x[:, 0] * 0

    state = dict(descriptor_mean=[0.] * 8, descriptor_scale=[1.] * 8,
                 target_mean=-2., target_scale=3., train_median=-1.)
    monkeypatch.setattr(native, "load", lambda _: (
        dict(family="count_mlp", max_atoms=256, units="log10(mol/L)"), [Constant()], state))
    rows = native.predict("unused", [dict(smiles="CCO"), dict(smiles="invalid"), dict(smiles="C" * 257)])
    assert [r["value"] for r in rows] == [-2., -1., -1.]
    assert rows[0]["units"] == "log10(mol/L)"
    assert rows[1]["fallback"] == "fixed_train_median"
    assert rows[2]["reason"] == "over_atom_bound"


def test_data_cleanup_removes_stereo_connectivity_leak_without_opening_test_labels(tmp_path, monkeypatch):
    from minimol import research_solv_data as data
    from minimol.hub import core

    monkeypatch.setattr(data, "WORKSPACE", tmp_path)
    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    monkeypatch.setattr(data, "check", lambda _: dict(status="TEST_ONLY"))
    root = tmp_path / "artifacts/source"
    root.mkdir(parents=True)
    for role, base, stereo in [("train", "CCO", "C[C@H](O)F"), ("validation", "CCN", "C[C@@H](O)F")]:
        smiles = [base] * 500 + [stereo]
        pd.DataFrame(dict(Drug=smiles, canonical=smiles, group=[role] * 501,
                          source_row=range(501), Y=[-1.] * 501)).to_csv(root / f"{role}.csv", index=False)
    pd.DataFrame(dict(Drug=["CCC"])).to_csv(root / "test_inputs.csv", index=False)
    # There is deliberately no test_reference.csv: a preparation path opening it must fail.
    report = dict(files={p.name: sha256_file(p) for p in root.iterdir()}, source_test_rows=1)
    report["files"]["test_reference.csv"] = "0" * 64
    (root / "report.json").write_text(json.dumps(report))
    config = tmp_path / "config.json"
    config.write_text(json.dumps(dict(schema="minimol_solv_data_config_v1", endpoint="solubility_aqsoldb",
                                     source="artifacts/source", source_report_sha256=sha256_file(root / "report.json"))))
    result = data.prepare(config, tmp_path / "artifacts/repaired")
    assert result["counts"] == dict(train=500, validation=501)
    assert result["exclusions"] == [dict(role="train", source_index=500, reason="validation_connectivity")]
    assert result["test_labels_read"] is False
