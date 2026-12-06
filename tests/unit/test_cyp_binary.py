import json

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from minimol import cyp_inference as native
from minimol import research_cyp_data as data
from minimol.research_cyp_train import metrics
from minimol.tracking import sha256_file


def test_average_precision_and_strict_binary_contract():
    y = np.array([1.0, 0.0, 1.0, 0.0])
    p = np.array([0.9, 0.8, 0.3, 0.2])
    assert metrics(y, p)["average_precision"] == average_precision_score(y, p)
    assert metrics(y, p)["average_precision"] == pytest.approx(5 / 6)
    for bad_y, bad_p in [(np.zeros(4), p), (y, p + 1), (y, np.array([np.nan, 0.5, 0.5, 0.5]))]:
        with pytest.raises(ValueError):
            metrics(bad_y, bad_p)


def test_numeric_controls_export_matches_classifiers_without_pickle():
    rng = np.random.default_rng(11)
    x = rng.normal(size=(64, 8)).astype(np.float32)
    y = (x[:, 0] > 0).astype(int)
    forest = ExtraTreesClassifier(
        n_estimators=8, min_samples_leaf=2, random_state=11, n_jobs=1
    ).fit(x, y)
    logistic = LogisticRegression(solver="liblinear", random_state=11).fit(x, y)
    arrays = native.forest_arrays(forest) | dict(
        coefficient=logistic.coef_[0], intercept=logistic.intercept_[0]
    )
    p = native.control_predictions(arrays, x)
    np.testing.assert_allclose(p["extra_trees"], forest.predict_proba(x)[:, 1], atol=1e-14, rtol=0)
    np.testing.assert_allclose(p["logistic"], logistic.predict_proba(x)[:, 1], atol=1e-14, rtol=0)


def test_features_train_normalization_and_fixed_prior_fallback():
    torch.set_num_threads(1)
    x, valid = native.features(["CCO", "c1ccccc1", "not_smiles"])
    assert valid.tolist() == [True, True, False]
    state = native.normalization(x[:2], np.array([0.0, 1.0]))
    before = json.dumps(state, sort_keys=True)
    nx = native.normalize(x, state)
    assert np.isfinite(nx).all()
    p = native.probabilities(native.Network(), nx, state, valid)
    assert p[2] == 0.5
    assert json.dumps(state, sort_keys=True) == before
    assert sum(p.numel() for p in native.Network().parameters()) < 300000


def test_prepare_and_loader_do_not_open_test_targets(tmp_path, monkeypatch):
    from minimol.hub import core

    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    monkeypatch.setattr(data, "WORKSPACE", tmp_path)
    monkeypatch.setattr(data, "check", lambda *a, **k: dict(status="ALLOWED_UNIT_FIXTURE"))
    source = tmp_path / "artifacts/source"
    for endpoint in native.ENDPOINTS:
        root = source / endpoint
        root.mkdir(parents=True)
        for split, seq in [("train", ["C", "CC"]), ("validation", ["CCC", "CCCC"])]:
            pairs = [data.group(s) for s in seq]
            pd.DataFrame(
                dict(
                    source_row=[0, 1],
                    Drug_ID=["a", "b"],
                    Drug=seq,
                    Y=[0, 1],
                    canonical=[a for a, b in pairs],
                    group=[b for a, b in pairs],
                )
            ).to_csv(root / f"{split}.csv", index=False)
        pd.DataFrame(dict(source_row=[0, 1], Drug_ID=["c", "d"], Drug=["CCCCC", "CCCCCC"])).to_csv(
            root / "test_inputs.csv", index=False
        )
        (root / "test_reference.csv").write_text("Y\nTEST_TARGET_MUST_NOT_BE_DECODED\n")
        report = dict(
            endpoint=endpoint,
            primary_metric="pr-auc",
            source_pins={"test.csv": "opaque_digest"},
            files={p.name: sha256_file(p) for p in root.iterdir()},
        )
        (root / "report.json").write_text(json.dumps(report))
    original = pd.read_csv
    opened = []

    def csv(path, *a, **k):
        assert "test_reference" not in str(path)
        opened.append(str(path))
        return original(path, *a, **k)

    monkeypatch.setattr(pd, "read_csv", csv)
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            dict(
                schema="minimol_cyp_data_protocol_v1",
                endpoints=native.ENDPOINTS,
                source="artifacts/source",
                pins={},
            )
        )
    )
    out = tmp_path / "artifacts/prepared"
    result = data.prepare(config, out)
    assert result["no_test_labels_copied"]
    for endpoint in native.ENDPOINTS:
        assert "Y" not in pd.read_parquet(out / endpoint / "test_rows.parquet")
        _, parts = data.load("artifacts/prepared", endpoint)
        assert set(parts) == {"train", "validation"}
        with pytest.raises(ValueError, match="cannot open test"):
            data.load("artifacts/prepared", endpoint, ("test",))
    assert len(opened) == 18


def test_cluster_bootstrap_preserves_paired_predictions_and_reports_usable_draws():
    from minimol.research_cyp_eval import bootstrap

    y = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    p = np.array([0.1, 0.9, 0.4, 0.8, 0.2, 0.7, 0.6, 0.5])
    result = bootstrap(y, p, p, np.repeat(["a", "b", "c", "d"], 2), "average_precision", draws=1000)
    assert result["delta"] == 0 and result["ci95"] == [0.0, 0.0]
    assert result["ci_bonferroni_six"] == [0.0, 0.0]
    assert result["valid_draws"] == 1000 and result["groups"] == 4
    sparse = bootstrap(
        y, p, p, np.array(["negative" if v == 0 else "positive" for v in y]), "auroc", draws=40
    )
    assert sparse["valid_draws"] < 40 and sparse["ci95"] is None
