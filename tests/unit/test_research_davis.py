from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from minimol import research_davis_data as data
from minimol import research_davis_models as model
from minimol.hub.core import write_json
from minimol.tracking import sha256_file


def recipe(root, task="bind"):
    return dict(
        schema="minimol_davis_protocol_v1",
        seeds=model.SEEDS,
        epochs=120,
        batch=2048,
        lr=0.001,
        weight_decay=0.001,
        patience=20,
        min_epochs=30,
        bound_weight=0.25,
        precision_shrink=0.01,
        selection="exact_MAE_plus_quarter_mean_bound_violation",
        protein_scale_floor=0.01,
        assessment_gate="mean_neural_validation_risk_below_constant_or_zero",
        ensemble_weights=[1 / 3] * 3,
        data=str(root),
        task=task,
        data_report_sha256=sha256_file(root / "report.json"),
    )


def test_censoring_direction_and_unknown_delta():
    assert data.bound(100) == ("=", 7.0)
    assert data.bound(10000) == ("<=", 5.0)
    assert data.delta(100, 10000) == ("<=", -2.0)
    assert data.delta(10000, 100) == (">=", 2.0)
    assert data.delta(10000, 10000) is None
    assert data.delta(100, 10) == ("=", 1.0)
    with pytest.raises(ValueError):
        data.bound(0)
    r = model.metrics([1, 2, 3], ["=", "<=", ">="], [2, 1, 1])
    assert r["mae_exact"] == 1 and r["mean_bound_violation"] == 1
    assert r["selection_risk"] == 1.25


def test_exact_coordinates_no_offset_guess_and_input_group_splits():
    wt = "A" * 31 + "C" + "A" * 31
    r = data.reconstruct("GENE(C32D)", wt, {"GENE": wt})
    assert r["mutant"][31] == "D" and r["provided_was_WT"]
    assert data.reconstruct("GENE(C31D)", wt, {"GENE": wt}) is None
    assert data.reconstruct("GENE(C32D)p", wt, {"GENE": wt}) is None
    assignments = data.roles([str(i) for i in range(20)] * 2, "unit")
    assert set(assignments.values()) == {"train", "validation", "test"}
    clusters = data.protein_clusters(
        [dict(id="a", sequence=wt), dict(id="b", sequence=wt), dict(id="c", sequence="V" * 63)]
    )
    assert clusters[0] == clusters[1] != clusters[2]


def test_complete_context_and_antisymmetric_potential():
    a = "A" * 310
    b = a[:-1] + "C"
    f = model.protein_features([a, b])
    assert f.shape == (2, 2468) and not np.array_equal(f[0], f[1])
    p = model.Precision().eval()
    torch.nn.init.normal_(p.head.weight)
    d = torch.randn(4, 1024)
    wt, mut = torch.randn(4, 3119), torch.randn(4, 3119)
    assert torch.equal(p(d, wt, wt), torch.zeros(4))
    assert torch.equal(p(d, wt, mut), -p(d, mut, wt))
    assert sum(x.numel() for x in p.parameters()) == 269728
    assert sum(x.numel() for x in model.Bind().parameters()) == 480769


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    import minimol.hub.core as core

    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    root = tmp_path / "artifacts/data"
    root.mkdir(parents=True)
    entities = dict(
        drugs=[dict(smiles="CCO"), dict(smiles="CCN")],
        proteins=[dict(sequence="A" * 31), dict(sequence="C" * 31)],
    )
    write_json(root / "entities.json", entities)
    for role in ["train", "validation", "test"]:
        frame = pd.DataFrame(
            dict(
                record_id=[f"{role}{i}" for i in range(12)],
                drug_index=[0, 1] * 6,
                target_index=[0, 1] * 6,
                compound_group=["a", "b"] * 6,
                relation=["="] * 10 + ["<="] * 2,
                value=[6.0, 8.0] * 5 + [5.0, 5.0],
            )
        )
        if role == "test":
            frame.drop(columns=["relation", "value"]).to_parquet(root / "test_inputs.parquet")
            frame[["record_id", "relation", "value"]].to_parquet(root / "test_labels.parquet")
        else:
            frame.to_parquet(root / f"{role}.parquet")
    write_json(
        root / "report.json",
        dict(
            schema="minimol_davis_data_v1",
            task="bind",
            scope="synthetic unit fixture only",
            counts={},
            files={p.name: sha256_file(p) for p in root.iterdir()},
        ),
    )
    protocol = tmp_path / "artifacts/protocol.json"
    write_json(protocol, recipe(root))
    return tmp_path, root, protocol


def test_training_controls_native_and_tamper_no_test_decode(dataset, monkeypatch):
    tmp, root, protocol = dataset
    original = pd.read_parquet

    def guarded(path, *args, **kwargs):
        assert not Path(path).name.startswith("test_")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", guarded)
    model.controls(protocol, tmp / "artifacts/control")
    run = tmp / "artifacts/model"
    r = model.train(protocol, run, seconds=2)
    assert not r["test_labels_read"] and r["parameters"] == 480769
    v = model.predict(
        run, [dict(smiles="CCO", protein_sequence="A" * 31, assay_id=data.BIND_ASSAY)]
    )
    assert np.isfinite(v[0]["prediction"])
    (run / "normalization.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        model.runtime(run)


def test_assessment_gate_and_predictions_precede_labels(dataset, monkeypatch):
    tmp, root, protocol = dataset
    control = tmp / "artifacts/control"
    cr = model.controls(protocol, control)
    runs = []
    for seed in model.SEEDS:
        run = tmp / f"artifacts/seed{seed}"
        model.train(protocol, run, seed=seed, seconds=2)
        runs.append(run)
    original_runtime = model.runtime

    def controlled_runtime(run):
        m, s, r = original_runtime(run)
        r["validation"]["selection_risk"] = cr["validation"]["constant"]["selection_risk"] + 1
        return m, s, r

    monkeypatch.setattr(model, "runtime", controlled_runtime)
    original_read = pd.read_parquet

    def closed(path, *a, **kw):
        assert Path(path).name != "test_labels.parquet"
        return original_read(path, *a, **kw)

    monkeypatch.setattr(pd, "read_parquet", closed)
    r = model.evaluate(protocol, runs, control, tmp / "artifacts/no_go")
    assert r["status"] == "NO_GO_TEST_LABELS_NOT_OPENED"

    def passing_runtime(run):
        m, s, r = original_runtime(run)
        r["validation"]["selection_risk"] = 0
        return m, s, r

    monkeypatch.setattr(model, "runtime", passing_runtime)
    out = tmp / "artifacts/assessment"

    def ordered(path, *a, **kw):
        if Path(path).name == "test_labels.parquet":
            assert (out / "lock.json").is_file() and (
                out / "predictions_before_labels.parquet"
            ).is_file()
        return original_read(path, *a, **kw)

    monkeypatch.setattr(pd, "read_parquet", ordered)
    r = model.evaluate(protocol, runs, control, out)
    assert r["no_test_selection"] and r["single_parameters"] == 480769


def test_fixed_ensemble_native_and_member_identity(dataset):
    from minimol import research_davis_ensemble as ensemble

    tmp, root, protocol = dataset
    runs = []
    for seed in model.SEEDS:
        run = tmp / f"artifacts/ens_seed{seed}"
        model.train(protocol, run, seed=seed, seconds=2)
        runs.append(dict(path=str(run), report_sha256=sha256_file(run / "report.json")))
    config = tmp / "artifacts/ensemble_config.json"
    write_json(
        config,
        dict(
            schema="minimol_davis_ensemble_plan_v1",
            weights=[1 / 3] * 3,
            members=runs,
            protocol=str(protocol),
        ),
    )
    # Builder intentionally accepts only repository configuration paths.
    configs = tmp / "configs"
    configs.mkdir()
    checked_protocol = configs / "protocol.json"
    checked_protocol.write_bytes(protocol.read_bytes())
    c = model.data.read_json(config)
    c["protocol"] = str(checked_protocol)
    write_json(config, c)
    out = tmp / "artifacts/ensemble"
    r = ensemble.build(config, out)
    assert r["parameters"] == 3 * 480769
    records = [dict(smiles="CCO", protein_sequence="A" * 31, assay_id=data.BIND_ASSAY)]
    single = [model.predict(x["path"], records)[0]["prediction"] for x in runs]
    result = ensemble.predict(out, records)[0]
    assert result["prediction"] == pytest.approx(np.mean(single))
    (Path(runs[0]["path"]) / "report.json").write_text("{}")
    with pytest.raises(ValueError, match="member report changed"):
        ensemble.runtime(out)
