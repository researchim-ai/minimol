import json

import numpy as np
import pandas as pd
import pytest
import torch

from minimol import research_bbb as bbb
from minimol.research_bbb_assessment import paired_intervals
from minimol.tracking import sha256_file


def test_fingerprint_identity_and_invalid_structure_mask():
    values, valid = bbb.features(["CCO", "OCC", "bad-smiles", ""])
    assert valid.tolist() == [True, True, False, False]
    np.testing.assert_array_equal(values[0], values[1])
    assert not values[2:].any()


def test_metrics_use_auroc_and_probability_errors_separately():
    y = np.array([0, 1, 0, 1])
    result = bbb.metrics(y, [.1, .9, .2, .8])
    assert result["auroc"] == 1
    assert result["brier"] == pytest.approx(.025)
    with pytest.raises(ValueError):
        bbb.metrics(y, [.1, .9, 2., .8])


def test_development_does_not_read_original_test(tmp_path, monkeypatch):
    frames = [pd.DataFrame(dict(Drug=["CCO", "CCN"], Y=[0, 1], canonical=["CCO", "CCN"],
                                group=["a", "b"], source_row=[0, 1])),
              pd.DataFrame(dict(Drug=["CCCl", "CCBr"], Y=[0, 1], canonical=["CCCl", "CCBr"],
                                group=["c", "d"], source_row=[2, 3]))]
    for split, frame in zip(["train", "validation"], frames, strict=True):
        frame.to_csv(tmp_path / f"{split}.csv", index=False)
    report = dict(files={f"{s}.csv": sha256_file(tmp_path / f"{s}.csv") for s in ["train", "validation"]})
    monkeypatch.setattr(bbb, "protocol", lambda _: ({}, tmp_path, report))
    original = pd.read_csv
    opened = []

    def guarded(path, **kwargs):
        assert path.name in {"train.csv", "validation.csv"}
        opened.append(path.name)
        return original(path, **kwargs)

    monkeypatch.setattr(pd, "read_csv", guarded)
    _, parts = bbb.development("unused")
    assert len(parts) == 2 and opened == ["train.csv", "validation.csv"]


def test_native_invalid_fallback_and_weight_tamper(tmp_path, monkeypatch):
    monkeypatch.setattr(bbb, "WORKSPACE", tmp_path)
    root = tmp_path / "artifacts/model"
    root.mkdir(parents=True)
    torch.save(bbb.BBB().state_dict(), root / "weights.pt")
    (root / "report.json").write_text(json.dumps(dict(schema="minimol_bbb_model_v1",
        code_sha256=sha256_file(bbb.__file__), train_prior=.75,
        files={"weights.pt": sha256_file(root / "weights.pt")})))
    result = bbb.predict(root, [dict(smiles="invalid")])
    assert result[0]["probability"] == .75 and not result[0]["valid_structure"]
    with pytest.raises(ValueError, match="only smiles"):
        bbb.predict(root, [dict(smiles="CCO", Y=1)])
    (root / "weights.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="artifact changed"):
        bbb.predict(root, [dict(smiles="CCO")])


def test_tanimoto_control_uses_reference_labels_only(tmp_path):
    x, _ = bbb.features(["CCO", "CCN", "CCCl", "CCBr", "CCC"])
    path = tmp_path / "controls.npz"
    np.savez(path, coefficient=np.zeros((1, 2048)), intercept=np.zeros(1),
             train_x=x, train_y=np.array([0, 1, 0, 1, 1], np.float32))
    result = bbb.control_predict(path, x[:2], .6)
    np.testing.assert_allclose(result["tanimoto5"], [.6, .6])
    np.testing.assert_allclose(result["logistic"], [.5, .5])


def test_identical_models_have_zero_paired_cluster_difference():
    y = np.array([0, 1, 0, 1])
    predictions = {name: np.array([.1, .9, .2, .8])
                   for name in ["ensemble", "logistic", "tanimoto5", "prior"]}
    results = paired_intervals(y, predictions, ["a", "a", "b", "b"], repeats=30)
    assert all(value["ci95"] == [0., 0.] for value in results.values())


def test_assessment_persists_predictions_before_decoding_reference(tmp_path, monkeypatch):
    from minimol import research_bbb_assessment as assessment
    from minimol.hub import core

    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    monkeypatch.setattr(bbb, "WORKSPACE", tmp_path)
    data = tmp_path / "artifacts/data"
    data.mkdir(parents=True)
    frame = pd.DataFrame(dict(Drug_ID=["a", "b"], Drug=["CCO", "CCN"], Y=[0, 1]))
    frame.to_csv(data / "test_reference.csv", index=False)
    frame.drop(columns="Y").assign(source_row=[0, 1]).to_csv(data / "test_inputs.csv", index=False)
    source = dict(files={"test_inputs.csv": sha256_file(data / "test_inputs.csv")},
                  source_pins={"test.csv": sha256_file(data / "test_reference.csv")})
    (data / "report.json").write_text(json.dumps(source))
    protocol = dict(data=str(data), data_report_sha256=sha256_file(data / "report.json"))
    models = tmp_path / "artifacts/models"
    models.mkdir()
    (models / "report.json").write_text(json.dumps(dict(seed=11)))
    ensemble = tmp_path / "artifacts/ensemble"
    ensemble.mkdir()
    ensemble_report = dict(schema="minimol_bbb_ensemble_v1", protocol=protocol, parameters=198339,
                           members=[dict(run=str(models))])
    (ensemble / "report.json").write_text(json.dumps(ensemble_report))
    control = tmp_path / "artifacts/control"
    control.mkdir()
    (control / "report.json").write_text("{}")
    config = tmp_path / "config.json"
    config.write_text(json.dumps(dict(schema="minimol_bbb_assessment_config_v1", ensemble=str(ensemble),
        ensemble_report_sha256=sha256_file(ensemble / "report.json"), controls=str(control),
        controls_report_sha256=sha256_file(control / "report.json"))))
    monkeypatch.setattr(bbb, "load", lambda _: (control, dict(protocol=protocol, train_prior=.5), None))
    monkeypatch.setattr(bbb, "predict", lambda *a: [dict(probability=.1), dict(probability=.9)])
    monkeypatch.setattr(bbb, "control_predict", lambda *a: {name: np.array([.1, .9]) for name in
                                                         ["logistic", "tanimoto5", "prior"]})
    monkeypatch.setattr(assessment, "paired_intervals", lambda *a: {"logistic": dict(ci95=[0., 0.])})
    output = tmp_path / "artifacts/output"
    original = pd.read_csv
    observed = []

    def guarded(path, **kwargs):
        if path.name == "test_reference.csv":
            assert (output / "lock.json").is_file()
            with np.load(output / "predictions_before_labels.npz", allow_pickle=False) as predictions:
                np.testing.assert_array_equal(predictions["ensemble"], [.1, .9])
            observed.append(path.name)
        return original(path, **kwargs)

    monkeypatch.setattr(pd, "read_csv", guarded)
    assert assessment.assess(config, output)["predictions_saved_before_test_label_decode"]
    assert observed == ["test_reference.csv"]
