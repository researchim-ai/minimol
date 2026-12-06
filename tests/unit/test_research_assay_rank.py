import numpy as np
import pandas as pd
import pytest
import torch

from minimol import research_assay_rank as rank


def test_queries_keep_measured_objectives_separate_from_constraints():
    assert len(rank.queries()) == 40
    assert all(
        len(q["weights"]) == 3 and np.count_nonzero(q["weights"]) >= 2 for q in rank.queries()
    )
    assert all(sum(abs(x) for x in q["weights"]) >= 2 for q in rank.queries())
    x, mass = rank.features(["CCO", "C" * 50])
    assert x.shape == (2, 1024) and mass[0] < 500 < mass[1]
    with pytest.raises(ValueError, match="single valid"):
        rank.features(["CCO.Na"])


def test_masked_ranking_loss_and_abstention_are_finite():
    model = rank.Ranker()
    x = torch.randn(3, 4, 1024)
    q = torch.tensor([[0.5, -0.5, 0.0]] * 3)
    valid = torch.tensor([[True, False, True, False], [True] * 4, [False] * 4])
    logits = model(x, q, valid)
    assert torch.isneginf(logits[~valid]).all()
    feasible = valid.any(1)
    target = torch.softmax(torch.randn(2, 4).masked_fill(~valid[feasible], -torch.inf), -1)
    loss = (
        -(target * logits[feasible].log_softmax(-1).masked_fill(~valid[feasible], 0.0))
        .sum(-1)
        .mean()
    )
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters())


def test_ties_masked_optima_and_pool_level_metrics():
    frame = pd.DataFrame(dict(pool_id=["a", "a", "b"]))
    utility = np.array([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
    valid = np.array([[True] * 3, [True, True, False], [False] * 3])
    scores = np.array([[0.0, 2.0, -1.0], [0.0, 2.0, 20.0], [0.0, 0.0, 0.0]])
    r = rank.summary(frame, utility, scores, valid)
    assert r["mean_regret"] == 0.5 and r["optimal_choice_rate"] == 0.5
    assert r["abstentions"] == 1 and r["constraint_violations"] == 0
    assert r["regret_by_pool"] == {"a": 0.5}


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    from minimol.hub import core
    from minimol.tracking import sha256_file

    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    root = tmp_path / "artifacts/data"
    root.mkdir(parents=True)
    fp, mass = rank.features(["CCO", "CCN", "c1ccccc1"])
    np.savez_compressed(root / "features.npz", fingerprints=fp, mass=mass)
    core.write_json(root / "entities.json", [dict(entity_id=str(i)) for i in range(3)])
    for role in ["train", "validation", "test"]:
        frame = pd.DataFrame(
            [
                dict(record_id=f"{role}{j}", pool_id=f"{role}:0", indices=[0, 1, 2], query_index=j)
                for j in range(40)
            ]
        )
        frame.to_parquet(root / f"{role}_inputs.parquet")
        values = np.array([[0, 0, 0], [1, 0, 1], [0, 1, 0]], float)
        labels = pd.DataFrame(
            [
                dict(
                    record_id=f"{role}{j}",
                    utility=(
                        values @ np.array(q["weights"]) / sum(abs(x) for x in q["weights"])
                    ).tolist(),
                )
                for j, q in enumerate(rank.queries())
            ]
        )
        labels.to_parquet(root / f"{role}_labels.parquet")
    core.write_json(
        root / "report.json",
        dict(
            schema="minimol_assay_rank_data_v1",
            assays=rank.ASSAYS,
            queries=rank.queries(),
            source="unit synthetic fixture only",
            scope="unit only",
            counts={},
            files={p.name: sha256_file(p) for p in root.iterdir()},
        ),
    )
    configs = tmp_path / "configs"
    configs.mkdir()
    protocol = configs / "protocol.json"
    core.write_json(
        protocol,
        dict(
            schema="minimol_assay_rank_protocol_v1",
            data=str(root),
            data_report_sha256=sha256_file(root / "report.json"),
            seeds=rank.SEEDS,
            epochs=60,
            batch=128,
            lr=0.001,
            temperature=0.15,
            weights=[1 / 3] * 3,
        ),
    )
    return tmp_path, root, protocol


def test_training_native_prediction_and_tamper_keep_test_closed(dataset, monkeypatch):
    from pathlib import Path

    tmp, root, protocol = dataset
    original = pd.read_parquet

    def guarded(path, *a, **kw):
        assert Path(path).name != "test_labels.parquet"
        return original(path, *a, **kw)

    monkeypatch.setattr(pd, "read_parquet", guarded)
    run = tmp / "artifacts/model"
    report = rank.train(protocol, run, seconds=2)
    assert report["parameters"] == 144129 and not report["test_labels_read"]
    records = [
        dict(
            candidates=["CCO", "C" * 50],
            weights={"SR-ARE": -1, "SR-MMP": -1, "SR-p53": 0},
            max_mw=500.0,
        )
    ]
    result = rank.predict(run, records)[0]
    assert result["option_index"] == 0 and result["eligible"] == [True, False]
    records[0]["candidates"] = ["C" * 50]
    result = rank.predict(run, records)[0]
    assert result["abstain"] and result["option_index"] == -1
    (run / "model.pt").write_bytes(b"tamper")
    with pytest.raises(ValueError, match="identity changed"):
        rank.runtime(run)


def test_fixed_seed_ensemble_and_report_pins(dataset):
    from minimol import research_assay_rank_eval as evaluate
    from minimol.hub.core import write_json
    from minimol.tracking import sha256_file

    tmp, root, protocol = dataset
    items = []
    for seed in rank.SEEDS:
        run = tmp / f"artifacts/seed{seed}"
        rank.train(protocol, run, seed=seed, seconds=2)
        items.append(dict(path=str(run), report_sha256=sha256_file(run / "report.json")))
    plan = tmp / "configs/ensemble.json"
    write_json(
        plan,
        dict(
            schema="minimol_assay_rank_ensemble_plan_v1",
            members=items,
            weights=[1 / 3] * 3,
            protocol=str(protocol),
        ),
    )
    out = tmp / "artifacts/ensemble"
    r = evaluate.build(plan, out)
    assert r["parameters"] == 432387
    records = [dict(candidates=["CCO", "CCN"], weights={"SR-ARE": 1, "SR-MMP": -1, "SR-p53": 0})]
    result = evaluate.predict(out, records)[0]
    single = [rank.predict(m["path"], records)[0]["scores"] for m in items]
    assert result["scores"] == pytest.approx(np.mean(single, 0))


def test_assessment_gate_and_prediction_before_label_decode(dataset, monkeypatch):
    from pathlib import Path

    from minimol import research_assay_rank_eval as evaluate
    from minimol.hub.core import write_json
    from minimol.tracking import sha256_file

    tmp, root, protocol = dataset
    items = []
    for seed in rank.SEEDS:
        run = tmp / f"artifacts/assessment_seed{seed}"
        rank.train(protocol, run, seed=seed, seconds=2)
        items.append(dict(path=str(run), report_sha256=sha256_file(run / "report.json")))
    control = tmp / "artifacts/control"
    control.mkdir()
    cr = dict(
        code_sha256=sha256_file(evaluate.__file__),
        protocol_sha256=sha256_file(protocol),
        files={},
        validation=dict(prior=dict(mean_regret=0.0)),
    )
    write_json(control / "report.json", cr)
    plan = tmp / "configs/assessment.json"
    p = dict(
        schema="minimol_assay_rank_assessment_plan_v1",
        protocol=str(protocol),
        members=items,
        controls=str(control),
        controls_report_sha256=sha256_file(control / "report.json"),
    )
    write_json(plan, p)
    original = pd.read_parquet

    def closed(path, *a, **kw):
        assert Path(path).name != "test_labels.parquet"
        return original(path, *a, **kw)

    monkeypatch.setattr(pd, "read_parquet", closed)
    r = evaluate.assess(plan, tmp / "artifacts/no_go")
    assert r["status"] == "NO_GO_TEST_LABELS_NOT_OPENED"
    cr["validation"]["prior"]["mean_regret"] = 2.0
    write_json(control / "report.json", cr)
    p["controls_report_sha256"] = sha256_file(control / "report.json")
    write_json(plan, p)
    write_json(control / "prior.json", dict(prior=[0, 0, 0]))
    monkeypatch.setattr(evaluate.joblib, "load", lambda path: [])
    monkeypatch.setattr(
        evaluate,
        "control_scores",
        lambda f, *a: dict(prior=np.zeros((len(f), 16)), linear=np.zeros((len(f), 16))),
    )
    out = tmp / "artifacts/assessment"

    def ordered(path, *a, **kw):
        if Path(path).name == "test_labels.parquet":
            assert (out / "lock.json").is_file() and (
                out / "predictions_before_labels.npz"
            ).is_file()
        return original(path, *a, **kw)

    monkeypatch.setattr(pd, "read_parquet", ordered)
    r = evaluate.assess(plan, out)
    assert r["no_test_selection"] and r["metrics"]["ensemble"]["constraint_violations"] == 0
