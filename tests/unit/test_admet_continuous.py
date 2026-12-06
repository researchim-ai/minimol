import json

import numpy as np
import pandas as pd
import pytest
import torch

from minimol import admet_continuous_inference as native
from minimol import research_admet_continuous as reg
from minimol import research_admet_continuous_assessment as assessment
from minimol import research_admet_continuous_checks as checks
from minimol.tracking import sha256_file


def test_target_transform_is_direct_and_train_only():
    x, _ = reg.features(["CCO", "CCN", "c1ccccc1"])
    y = np.array([-4., -1., 2.])
    state = reg.state_from_train(x, y)
    assert state["target_mean"] == -1 and "residual_mean" not in state
    target = (y - state["target_mean"]) / state["target_scale"]
    np.testing.assert_allclose(reg.decode(target, state), y)
    foreign, _ = reg.features(["CCCCCCCCCCCCCCCCCCCCCC"])
    unchanged = json.dumps(state, sort_keys=True)
    reg.normalize(foreign, state)
    assert json.dumps(state, sort_keys=True) == unchanged


def test_development_never_reads_test_reference(tmp_path, monkeypatch):
    frames = [pd.DataFrame(dict(Drug=["CCO", "CCN"], Y=[-1., 2.], canonical=["CCO", "CCN"], group=["a", "b"])),
              pd.DataFrame(dict(Drug=["CCCl", "CCBr"], Y=[-3., 1.], canonical=["CCCl", "CCBr"], group=["c", "d"]))]
    for split, frame in zip(["train", "validation"], frames, strict=True):
        frame.to_csv(tmp_path / f"{split}.csv", index=False)
    source = dict(files={f"{s}.csv": sha256_file(tmp_path / f"{s}.csv") for s in ["train", "validation"]})
    monkeypatch.setattr(reg, "protocol", lambda _: ({}, tmp_path, source))
    original = pd.read_csv
    observed = []

    def guarded(path, **kwargs):
        assert path.name in {"train.csv", "validation.csv"}
        observed.append(path.name)
        return original(path, **kwargs)

    monkeypatch.setattr(pd, "read_csv", guarded)
    reg.development("unused")
    assert observed == ["train.csv", "validation.csv"]


@pytest.mark.parametrize("kind", ["neural", "ridge", "extra_trees"])
def test_every_portable_kind_uses_same_train_median_for_invalid_structure(tmp_path, kind):
    x, _ = reg.features(["CCO", "CCN"])
    state = reg.state_from_train(x, np.array([-5., -1.]))
    if kind == "neural":
        filename = "seed11.pt"
        torch.save(reg.Network().state_dict(), tmp_path / filename)
    else:
        filename = "weights.npz"
        arrays = (dict(coefficient=np.zeros(2056), intercept=np.zeros(1)) if kind == "ridge" else
                  dict(forest_left=np.array([-1]), forest_right=np.array([-1]),
                       forest_feature=np.array([-2]), forest_threshold=np.zeros(1),
                       forest_value=np.zeros(1), forest_roots=np.array([0])))
        np.savez(tmp_path / filename, **arrays)
    report = dict(schema="minimol_admet_continuous_bundle_v1", kind=kind, state=state,
                  endpoint="solubility_aqsoldb", code_sha256=sha256_file(native.__file__),
                  network_code_sha256=sha256_file(reg.__file__), helper_code_sha256=sha256_file(reg.shared.__file__),
                  members=[dict(file=filename, sha256=sha256_file(tmp_path / filename), seed=11)])
    (tmp_path / "report.json").write_text(json.dumps(report))
    values = native.predict(tmp_path, [dict(smiles="invalid"), dict(smiles="CCO")])
    assert len(values) == 2 and values[0]["value"] == -3
    assert values[0]["fallback"] == "fixed_train_median" and not values[0]["valid_structure"]
    assert values[0]["endpoint"] == "solubility_aqsoldb"
    with pytest.raises(ValueError, match="only smiles"):
        native.predict(tmp_path, [dict(smiles="CCO", Y=2)])
    (tmp_path / filename).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="hash changed"):
        native.load(tmp_path)


def test_paired_metric_preserves_error_difference_sign():
    y = np.array([-4., -3., -2., -1.])
    predictions = {name: y + 1 for name in ["ridge", "extra_trees", "tanimoto5", "median"]}
    predictions["ensemble"] = y.copy()
    result = assessment.paired_intervals(y, predictions, ["a", "a", "b", "b"], repeats=20)
    assert all(value["ci95"] == [-1., -1.] for value in result.values())


def test_constant_correlation_is_null_even_with_nonzero_roundoff_variance():
    values = np.full(3088, -2.95)
    result = checks.metrics(np.arange(3088), values)
    assert result["spearman"] is None
    json.dumps(result, allow_nan=False)


def test_control_recovery_preserves_numeric_files_without_refitting(tmp_path, monkeypatch):
    from minimol.hub import core

    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    monkeypatch.setattr(reg, "artifact", lambda p: p)
    source = tmp_path / "artifacts/failed/controls"
    source.mkdir(parents=True)
    x, _ = reg.features(["CCO", "CCN"])
    y = np.array([-3., -1.])
    scores = {name: np.array([-2., -2.]) for name in ["ridge", "extra_trees", "tanimoto5", "median"]}
    np.savez(source / "controls.npz", forest_left=np.array([-1]))
    np.savez(source / "validation_prediction.npz", **scores)
    monkeypatch.setattr(reg, "development", lambda _: (dict(endpoint="solubility_aqsoldb"), [(x, y, None), (x, y, None)]))
    monkeypatch.setattr(reg, "control_predict", lambda *a: scores)
    out = tmp_path / "artifacts/recovered"
    result = checks.recover(source, "unused", out)
    assert not result["model_refitted"] and not result["numerical_weights_changed"]
    assert result["validation"]["median"]["spearman"] is None
    assert (source / "controls.npz").read_bytes() == (out / "controls.npz").read_bytes()


def test_full_row_predictions_exist_before_reference_decode_including_invalid(tmp_path, monkeypatch):
    from minimol.hub import core

    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    monkeypatch.setattr(reg.shared, "WORKSPACE", tmp_path)
    data = tmp_path / "artifacts/data"
    data.mkdir(parents=True)
    frame = pd.DataFrame(dict(Drug_ID=["a", "b", "c"], Drug=["CCO", "CCN", "invalid"], Y=[1., 2., 1000.]))
    frame.to_csv(data / "test_reference.csv", index=False)
    frame.drop(columns="Y").assign(source_row=[0, 1, 2]).to_csv(data / "test_inputs.csv", index=False)
    source = dict(files={"test_inputs.csv": sha256_file(data / "test_inputs.csv")},
                  source_pins={"test.csv": sha256_file(data / "test_reference.csv")})
    (data / "report.json").write_text(json.dumps(source))
    protocol = dict(data=str(data), data_report_sha256=sha256_file(data / "report.json"))
    models = []
    for seed in reg.SEEDS:
        root = tmp_path / f"artifacts/model{seed}"
        root.mkdir()
        report = dict(seed=seed, protocol=protocol)
        (root / "report.json").write_text(json.dumps(report))
        models.append(dict(run=str(root), report_sha256=sha256_file(root / "report.json")))
    controls = tmp_path / "artifacts/controls"
    controls.mkdir()
    control_report = dict(protocol=protocol, state=dict(train_median=-3.), endpoint="solubility_aqsoldb")
    (controls / "report.json").write_text(json.dumps(control_report))
    control_member = dict(run=str(controls), report_sha256=sha256_file(controls / "report.json"))
    config = tmp_path / "config.json"
    config.write_text(json.dumps(dict(schema="minimol_admet_continuous_assessment_config_v1", models=models,
        controls=control_member, bundles={name: control_member for name in ["single", "ensemble", "ridge", "extra_trees"]})))
    monkeypatch.setattr(reg, "load", lambda path: (path, json.loads((path / "report.json").read_text()), None))
    monkeypatch.setattr(reg, "predict", lambda *a: [dict(value=v) for v in [1., 2., -3.]])
    monkeypatch.setattr(native, "predict", lambda *a: [dict(value=v) for v in [1., 2., -3.]])
    monkeypatch.setattr(reg, "control_predict", lambda *a: {name: np.array([1., 2., 9999.]) for name in
                                                         ["ridge", "extra_trees", "tanimoto5", "median"]})
    monkeypatch.setattr(assessment, "paired_intervals", lambda *a: {"ridge": dict(ci95=[0., 0.])})
    output = tmp_path / "artifacts/output"
    original = pd.read_csv
    observed = []

    def guarded(path, **kwargs):
        if path.name == "test_reference.csv":
            with np.load(output / "predictions_before_labels.npz", allow_pickle=False) as predictions:
                np.testing.assert_array_equal(predictions["source_row"], [0, 1, 2])
                for name in ["ensemble", "ridge", "extra_trees", "tanimoto5", "median"]:
                    assert predictions[name][2] == -3.
            observed.append(path.name)
        return original(path, **kwargs)

    monkeypatch.setattr(pd, "read_csv", guarded)
    result = assessment.assess(config, output)
    assert observed == ["test_reference.csv"]
    assert result["test_rows"] == 3 and result["fallback_source_rows"] == [2]
