import copy

import numpy as np
import pandas as pd
import pytest
from test_research_rna_masked import dataset as dataset

from minimol import research_rna_masked as models
from minimol import research_rna_masked_eval as evaluation
from minimol.hub.core import digest, write_json
from minimol.tracking import sha256_file


def test_undefined_length_metrics_and_nonensemble_seed_error():
    frame = pd.DataFrame(dict(value=[3.0, 4.0], group_id=["a", "b"]))
    for seed, offset in zip(evaluation.SEEDS, [-1.0, 0.0, 1.0], strict=True):
        frame[f"masked_gated_{seed}"] = frame.value + offset
        frame[f"masked_optimus_{seed}"] = frame.value + 2
    item = evaluation.summary(frame)
    assert item["families"]["masked_gated"]["mean_mae"] == pytest.approx(2 / 3)
    empty = evaluation.summary(frame.iloc[:0])
    assert empty["rows"] == 0 and empty["families"]["masked_gated"]["mean_mae"] is None
    assert empty["families"]["masked_gated"]["per_seed"]["11"]["spearman"] is None
    assert (
        evaluation.summary(frame.iloc[:1])["families"]["masked_gated"]["per_seed"]["11"][
            "pearson_r2"
        ]
        is None
    )
    ci = evaluation.cluster_delta(np.array([-0.1, -0.2, 0.1]), np.array(["a", "a", "b"]))
    assert ci["groups"] == 2 and ci["candidate_minus_reference"] == pytest.approx(-0.2 / 3)


def test_six_model_freeze_predict_before_targets_and_native_replay(dataset, monkeypatch):
    root, workspace, config = dataset
    jobs = []
    paths = {f: {} for f in models.FAMILIES}
    for family in models.FAMILIES:
        for seed in evaluation.SEEDS:
            cfg = config(family, seed)
            out = workspace / f"artifacts/{family}_{seed}"
            r = models.train(cfg, out, seconds=25)
            assert r["completed_epochs"] == 30
            paths[family][str(seed)] = str(out)
            jobs.append(
                dict(family=family, seed=seed, config=str(cfg), config_sha256=sha256_file(cfg))
            )
    protocol = dict(
        schema="minimol_rna_masked_protocol_v1",
        data=str(root),
        data_report_sha256=sha256_file(root / "report.json"),
        runtime_sha256=sha256_file(models.__file__),
        seeds=evaluation.SEEDS,
        jobs=jobs,
        batch=512,
        target_fit=False,
        target_calibration=False,
        ensemble=False,
        best_seed_selected=False,
    )
    protocol["identity"] = digest(protocol)
    p = workspace / "configs/protocol.json"
    write_json(p, protocol)
    collection = workspace / "configs/collection.json"
    write_json(
        collection, dict(schema="minimol_rna_masked_collection_v1", protocol=str(p), models=paths)
    )
    lock = workspace / "artifacts/lock"
    evaluation.freeze(collection, lock)
    original = pd.read_parquet
    calls = {"outputs": 0}
    native = models.outputs

    def outputs(*args, **kwargs):
        calls["outputs"] += 1
        return native(*args, **kwargs)

    def guarded(path, *args, **kwargs):
        if path.name.endswith("_labels.parquet"):
            assert calls["outputs"] >= 6
        return original(path, *args, **kwargs)

    monkeypatch.setattr(models, "outputs", outputs)
    monkeypatch.setattr(pd, "read_parquet", guarded)
    out = workspace / "artifacts/evaluation"
    r = evaluation.evaluate(lock, out)
    assert not r["target_fit"] and not r["ensemble"]
    assert r["cohorts"]["random_test"]["rows"] > 0
    assert len(r["cohorts"]["random_test"]["per_length"]) == 76
    assert evaluation.verify(out)["models"] == 6
    bad = copy.deepcopy(r)
    bad["cohorts"]["random_test"]["families"]["masked_gated"]["mean_mae"] = 0
    write_json(out / "report.json", bad)
    with pytest.raises(ValueError, match="aggregates changed"):
        evaluation.verify(out)
    write_json(out / "report.json", r)
    (workspace / "artifacts/masked_gated_47/model.pt").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="artifact changed"):
        evaluation.verify(out)
