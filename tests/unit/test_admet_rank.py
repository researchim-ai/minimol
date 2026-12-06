import json

import numpy as np
import pandas as pd
import pytest
import torch

from minimol import admet_rank_inference as native
from minimol import research_admet_rank as rank
from minimol import research_admet_rank_assessment as assessment
from minimol.tracking import sha256_file


def test_midrank_targets_ties_and_monotonic_transform():
    values = np.array([3., 1., 1., 7.])
    np.testing.assert_array_equal(rank.rank_targets(values), [.625, .25, .25, .875])
    np.testing.assert_array_equal(rank.rank_targets(values), rank.rank_targets(np.exp(values)))
    with pytest.raises(ValueError):
        rank.rank_targets([1., float("nan")])


def test_pairwise_loss_prefers_correct_order_and_handles_ties():
    targets = torch.tensor([.1, .5, .9])
    correct = torch.tensor([-2., 0., 2.], requires_grad=True)
    loss = rank.rank_loss(correct, targets, .1)
    assert loss < rank.rank_loss(-correct, targets, .1)
    loss.backward()
    assert torch.isfinite(correct.grad).all()
    tied = rank.rank_loss(torch.zeros(3, requires_grad=True), torch.full((3,), .5), .1)
    assert tied.item() == 0


def test_primary_correlation_is_not_physical_mae_or_constant_zero():
    assert rank.metrics([3., 1., 2.], [30., 10., 20.]) == {"spearman": 1.}
    assert rank.metrics([3., 1., 2.], [.5, .5, .5]) == {"spearman": None}
    json.dumps(rank.metrics([3., 1., 2.], [.5, .5, .5]), allow_nan=False)


def test_cluster_bootstrap_never_turns_undefined_correlation_into_zero():
    y = np.arange(8, dtype=float)
    predictions = dict(ensemble=y, ridge=-y, extra_trees=y, tanimoto5=np.ones(8))
    result = assessment.paired_intervals(y, predictions, [str(i // 2) for i in range(8)], repeats=30)
    assert result["ridge"]["spearman_difference"] == pytest.approx(2.)
    np.testing.assert_allclose(result["extra_trees"]["ci95"], [0., 0.])
    assert result["tanimoto5"]["spearman_difference"] is None
    assert result["tanimoto5"]["ci95"] is None and result["tanimoto5"]["valid_replicates"] == 0


def test_development_never_reads_test_and_does_not_rank_validation_targets(tmp_path, monkeypatch):
    frames = [pd.DataFrame(dict(Drug=["CCO", "CCN"], Y=[1., 2.], canonical=["CCO", "CCN"], group=["a", "b"])),
              pd.DataFrame(dict(Drug=["CCCl", "CCBr"], Y=[200., 100.], canonical=["CCCl", "CCBr"], group=["c", "d"]))]
    for split, frame in zip(["train", "validation"], frames, strict=True):
        frame.to_csv(tmp_path / f"{split}.csv", index=False)
    source = dict(files={f"{s}.csv": sha256_file(tmp_path / f"{s}.csv") for s in ["train", "validation"]})
    monkeypatch.setattr(rank, "protocol", lambda _: ({}, tmp_path, source))
    original = pd.read_csv
    observed = []

    def guarded(path, **kwargs):
        assert path.name in {"train.csv", "validation.csv"}
        observed.append(path.name)
        return original(path, **kwargs)

    monkeypatch.setattr(pd, "read_csv", guarded)
    _, parts = rank.development("unused")
    assert observed == ["train.csv", "validation.csv"]
    np.testing.assert_array_equal(parts[1][1], [200., 100.])


@pytest.mark.parametrize("kind", ["neural", "ridge", "extra_trees"])
def test_all_bundle_kinds_have_explicit_score_and_invalid_fallback(tmp_path, kind):
    x, _ = rank.features(["CCO", "CCN"])
    state = rank.state_from_train(x, np.array([10., 100.]))
    if kind == "neural":
        filename = "seed11.pt"
        torch.save(rank.Network().state_dict(), tmp_path / filename)
    else:
        filename = "weights.npz"
        arrays = (dict(coefficient=np.zeros(2056), intercept=np.full(1, .5)) if kind == "ridge" else
                  dict(forest_left=np.array([-1]), forest_right=np.array([-1]),
                       forest_feature=np.array([-2]), forest_threshold=np.zeros(1),
                       forest_value=np.full(1, .5), forest_roots=np.array([0])))
        np.savez(tmp_path / filename, **arrays)
    report = dict(schema="minimol_admet_rank_bundle_v1", kind=kind, state=state,
                  endpoint="clearance_microsome_az", code_sha256=sha256_file(native.__file__),
                  network_code_sha256=sha256_file(rank.__file__), helper_code_sha256=sha256_file(rank.shared.__file__),
                  members=[dict(file=filename, sha256=sha256_file(tmp_path / filename), seed=11)])
    (tmp_path / "report.json").write_text(json.dumps(report))
    result = native.predict(tmp_path, [dict(smiles="invalid"), dict(smiles="CCO")])
    assert result[0]["rank_score"] == .5 and result[0]["fallback"] == "fixed_train_rank_median"
    assert not result[0]["score_is_physical_value_or_probability"] and "value" not in result[0]
    with pytest.raises(ValueError, match="only smiles"):
        native.predict(tmp_path, [dict(smiles="CCO", Y=2)])
    (tmp_path / filename).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="hash changed"):
        native.load(tmp_path)


def test_rank_predictions_saved_before_reference_decode_including_invalid(tmp_path, monkeypatch):
    from minimol.hub import core

    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    monkeypatch.setattr(rank.shared, "WORKSPACE", tmp_path)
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
    for seed in rank.SEEDS:
        root = tmp_path / f"artifacts/model{seed}"
        root.mkdir()
        report = dict(seed=seed, protocol=protocol)
        (root / "report.json").write_text(json.dumps(report))
        models.append(dict(run=str(root), report_sha256=sha256_file(root / "report.json")))
    controls = tmp_path / "artifacts/controls"
    controls.mkdir()
    control_report = dict(protocol=protocol, state=dict(train_rank_median=.5), endpoint="solubility_aqsoldb")
    (controls / "report.json").write_text(json.dumps(control_report))
    control_member = dict(run=str(controls), report_sha256=sha256_file(controls / "report.json"))
    config = tmp_path / "config.json"
    config.write_text(json.dumps(dict(schema="minimol_admet_rank_assessment_config_v1", models=models,
        controls=control_member, bundles={name: control_member for name in ["single", "ensemble", "ridge", "extra_trees"]})))
    monkeypatch.setattr(rank, "load", lambda path: (path, json.loads((path / "report.json").read_text()), None))
    monkeypatch.setattr(rank, "predict", lambda *a: [dict(rank_score=v) for v in [.2, .8, .5]])
    monkeypatch.setattr(native, "predict", lambda *a: [dict(rank_score=v) for v in [.2, .8, .5]])
    monkeypatch.setattr(rank, "control_predict", lambda *a: {name: np.array([.2, .8, 9999.]) for name in
                                                         ["ridge", "extra_trees", "tanimoto5", "constant"]})
    monkeypatch.setattr(assessment, "paired_intervals", lambda *a: {"ridge": dict(ci95=[0., 0.])})
    output = tmp_path / "artifacts/output"
    original = pd.read_csv
    observed = []

    def guarded(path, **kwargs):
        if path.name == "test_reference.csv":
            with np.load(output / "predictions_before_labels.npz", allow_pickle=False) as predictions:
                np.testing.assert_array_equal(predictions["source_row"], [0, 1, 2])
                for name in ["ensemble", "ridge", "extra_trees", "tanimoto5", "constant"]:
                    assert predictions[name][2] == .5
            observed.append(path.name)
        return original(path, **kwargs)

    monkeypatch.setattr(pd, "read_csv", guarded)
    result = assessment.assess(config, output)
    assert observed == ["test_reference.csv"]
    assert result["test_rows"] == 3 and result["fallback_source_rows"] == [2]
