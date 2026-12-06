import numpy as np
import pandas as pd
import pytest

from minimol import research_rna_transfer_evaluation as assessment
from minimol.hub import core
from minimol.hub.core import read_json, write_json


def test_assessment_predicts_all_models_and_mixtures_before_targets_and_rechecks(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    root = tmp_path / "artifacts/data"
    root.mkdir(parents=True)
    for prefix in ["test", "human_transfer"]:
        pd.DataFrame(
            dict(
                record_id=[prefix + "a", prefix + "b"],
                sequence=["A" * 25, "C" * 30],
                length=[25, 30],
                group_id=["a", "b"],
            )
        ).to_parquet(root / f"{prefix}_inputs.parquet", index=False)
        pd.DataFrame(dict(record_id=[prefix + "a", prefix + "b"], value=[2.0, 3.0])).to_parquet(
            root / f"{prefix}_labels.parquet", index=False
        )
    loaded = {f: [(None, {}, {}) for _ in range(3)] for f in assessment.FAMILIES}
    monkeypatch.setattr(assessment, "checked_lock", lambda run: (root, loaded))
    calls = {"n": 0}

    def outputs(model, x, m, stats):
        calls["n"] += 1
        return np.full(len(x), 4.0 + calls["n"] / 100)

    monkeypatch.setattr(assessment.serving.models, "outputs", outputs)
    original = pd.read_parquet

    def guarded(path, *args, **kwargs):
        if path.name.endswith("_labels.parquet"):
            assert calls["n"] >= 12
        return original(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", guarded)
    lock = tmp_path / "artifacts/lock"
    write_json(lock / "lock.json", {})
    out = tmp_path / "artifacts/evaluation"
    r = assessment.evaluate(lock, out)
    assert r["prior_test_already_viewed"] and not r["selection_on_reassessment"]
    item = r["cohorts"]["random_test"]
    assert item["ensemble_win_vs_default_reference"]
    assert item["own_ensemble_deployment_parameters"] == 188259
    calls["n"] = 0
    assert assessment.verify(out)["single_models"] == 6
    bad = read_json(out / "report.json")
    bad["cohorts"]["random_test"]["metrics"]["gated63k_ensemble"]["mae"] = -1
    write_json(out / "report.json", bad)
    calls["n"] = 0
    with pytest.raises(ValueError, match="metrics changed"):
        assessment.verify(out)
