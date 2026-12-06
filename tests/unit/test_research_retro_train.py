from pathlib import Path

import numpy as np
import pytest

from minimol import research_retro_data as data
from minimol import research_retro_train as train
from minimol.hub.core import write_json
from minimol.tracking import sha256_file


def test_multi_positive_loss_is_demo_mass_not_single_action_truth():
    score = np.array([[0.0, 0.0, 0.0, -np.inf]])
    positive = np.array([[True, False, True, False]])
    valid = np.array([[True, True, True, False]])
    r = train.metrics(score, positive, valid)
    assert r["demonstration_nll"] == pytest.approx(-np.log(2 / 3))
    assert r["demonstrated_top1"] == 1
    assert sum(p.numel() for p in train.network("retro_rank").parameters()) == 1403521
    assert sum(p.numel() for p in train.network("linear").parameters()) == 2065


def test_family_components_join_patent_and_nonstock_molecule_keys():
    def row(name, product, patent):
        return dict(
            parent_id=name,
            reference_routes=[
                dict(
                    kind="patent",
                    source=[dict(patent=patent)],
                    steps=[dict(product=product, reactants=["O"])],
                )
            ],
        )

    rows = [
        row("a", "CCO", "p"),
        row("b", "CCN", "p"),
        row("c", "CCO", "q"),
        row("d", "c1nccnc1", "r"),
    ]
    groups = data.family_groups(rows, {"O"}, set())
    assert groups[0] == groups[1] == groups[2] != groups[3]
    roles = data.roles([str(i) for i in range(20)])
    assert set(roles.values()) == {"train", "validation", "holdout"}


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    from minimol.hub import core

    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    root = tmp_path / "artifacts/data"
    root.mkdir(parents=True)
    rng = np.random.default_rng(11)
    for role in ["train", "validation", "holdout"]:
        n = 16
        target = rng.integers(0, 2, (n, 2048), dtype=np.uint8)
        options = rng.integers(0, 2, (n, 16, 2048), dtype=np.uint8)
        context = np.zeros((n, 16), np.float32)
        features = np.zeros((n, 16, 16), np.float32)
        valid = np.zeros((n, 16), bool)
        valid[:, :3] = True
        positive = np.zeros_like(valid)
        positive[:, 0] = True
        ids = np.array([f"{role}{i}" for i in range(n)])
        np.savez_compressed(
            root / f"{role}_inputs.npz",
            target=target,
            options=options,
            context=context,
            features=features,
            valid=valid,
            record_ids=ids,
        )
        np.savez_compressed(root / f"{role}_labels.npz", positive=positive, record_ids=ids)
    write_json(
        root / "states.json",
        [
            dict(record_id=f"{role}{i}", family_id=f"{role}family{i // 2}", role=role)
            for role in ["train", "validation", "holdout"]
            for i in range(16)
        ],
    )
    write_json(
        root / "report.json",
        dict(
            schema="minimol_retro_demonstrations_v1",
            assets={},
            scope="synthetic unit fixture only",
            audit={},
            counts={},
            files={p.name: sha256_file(p) for p in root.iterdir()},
        ),
    )
    configs = tmp_path / "configs"
    configs.mkdir()
    protocol = configs / "p.json"
    write_json(
        protocol,
        dict(
            schema="minimol_retro_rank_protocol_v1",
            seeds=train.SEEDS,
            epochs=80,
            batch=32,
            lr=0.0003,
            weight_decay=0.001,
            patience=12,
            min_epochs=20,
            selection="validation_demonstration_nll",
            weights=[1 / 3] * 3,
            objective="multi_positive_demonstration_mass_not_chemical_negative_labels",
            data=str(root),
            data_report_sha256=sha256_file(root / "report.json"),
            templates="unit",
            source="unit",
        ),
    )
    return tmp_path, root, protocol


def test_fit_and_reload_keep_internal_holdout_labels_closed(dataset, monkeypatch):
    tmp, root, p = dataset
    original = np.load

    def guarded(path, *a, **kw):
        assert Path(path).name != "holdout_labels.npz"
        return original(path, *a, **kw)

    monkeypatch.setattr(np, "load", guarded)
    run = tmp / "artifacts/model"
    r = train.train(p, run, seconds=2)
    assert not r["internal_holdout_labels_read"] and r["parameters"] == 1403521
    model, report = train.runtime(run)
    arrays, _ = train.partition(root, "validation")
    assert np.isfinite(train.infer(model, arrays)[arrays[-1]]).all()
    (run / "model.pt").write_bytes(b"tamper")
    with pytest.raises(ValueError, match="runtime changed"):
        train.runtime(run)


def test_frozen_ensemble_and_internal_labels_only_after_all_predictions(dataset, monkeypatch):
    from minimol import research_retro_eval as e

    tmp, root, protocol = dataset
    plan = dict(schema="minimol_retro_demonstration_assessment_v1", protocol=str(protocol))
    for kind, key in [("retro_rank", "models"), ("linear", "linear_models")]:
        items = []
        for seed in train.SEEDS:
            run = tmp / f"artifacts/{kind}{seed}"
            train.train(protocol, run, seed=seed, kind=kind, seconds=1)
            items.append(dict(path=str(run), report_sha256=sha256_file(run / "report.json")))
        plan[key] = items
    ensemble_plan = tmp / "configs/ensemble.json"
    write_json(
        ensemble_plan,
        dict(
            schema="minimol_retro_ensemble_plan_v1",
            protocol=str(protocol),
            members=plan["models"],
            weights=[1 / 3] * 3,
        ),
    )
    out = tmp / "artifacts/ensemble"
    r = e.build(ensemble_plan, out)
    assert r["parameters"] == 4210563 and e.runtime(out)["weights"] == [1 / 3] * 3
    assessment_plan = tmp / "configs/assessment.json"
    write_json(assessment_plan, plan)
    evaluation = tmp / "artifacts/assessment"
    original = np.load

    def ordered(path, *a, **kw):
        if Path(path).name == "holdout_labels.npz":
            assert (evaluation / "lock.json").is_file() and (
                evaluation / "predictions_before_labels.npz"
            ).is_file()
        return original(path, *a, **kw)

    monkeypatch.setattr(np, "load", ordered)
    report = e.assess(assessment_plan, evaluation)
    assert report["no_test_selection"] and not report["private_evaluation_references_read"]
    (Path(plan["models"][0]["path"]) / "report.json").write_text("{}")
    with pytest.raises(ValueError, match="member report changed"):
        e.runtime(out)
