import json

import numpy as np
import pandas as pd

from minimol import research_gb1_checks as checks
from minimol.tracking import sha256_file


def test_development_does_not_open_or_hash_test_parts(tmp_path, monkeypatch):
    monkeypatch.setattr(checks, "WORKSPACE", tmp_path)
    root = tmp_path / "artifacts/data"
    root.mkdir(parents=True)
    for role, variants in [("train", ["AAAA", "CCCC"]), ("validation", ["DDDD", "EEEE"])]:
        pd.DataFrame(dict(amino_acids=variants, group_id=[s[1:3] for s in variants], value=[0., 1.])).to_parquet(root / f"{role}.parquet")
    report = dict(assay_id=checks.gb1.ASSAY, imputed_supplement2_used=False,
                  files={p.name: sha256_file(p) for p in root.iterdir()} | {"test_labels.parquet": "0" * 64})
    (root / "report.json").write_text(json.dumps(report))
    evidence = tmp_path / "artifacts/evidence"
    evidence.mkdir()
    (evidence / "testonly.txt").write_text("mock source terms evidence")
    (evidence / "report.json").write_text(json.dumps([dict(name="testonly", status="FETCHED", sha256=sha256_file(evidence / "testonly.txt"))]))
    review = tmp_path / "review.md"
    review.write_text("mock review")
    config = tmp_path / "config.json"
    config.write_text(json.dumps(dict(schema="minimol_gb1_controls_config_v1", assay_id=checks.gb1.ASSAY,
        data="artifacts/data", data_report_sha256=sha256_file(root / "report.json"), code_pins={},
        rights_review="review.md", rights_review_sha256=sha256_file(review), rights_evidence="artifacts/evidence",
        rights_evidence_report_sha256=sha256_file(evidence / "report.json"))))
    original_hash, original_read = checks.sha256_file, checks.pd.read_parquet

    def guarded_hash(path):
        assert not str(path).endswith("test_labels.parquet")
        return original_hash(path)

    def guarded_read(path, *args, **kwargs):
        assert not str(path).endswith("test_labels.parquet")
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(checks, "sha256_file", guarded_hash)
    monkeypatch.setattr(checks.pd, "read_parquet", guarded_read)
    _, _, parts = checks.development(config)
    assert set(parts) == {"train", "validation"}


def test_pairing_preserves_identical_predictions_and_metric_direction():
    y = np.array([0., 1., 2., 3., 4., 5.])
    groups = np.array(["a", "a", "b", "b", "c", "c"])
    same = checks.intervals(y, y, y, groups, repeats=30)
    assert same["spearman_ci95"] == [0., 0.]
    assert same["mae_ci95"] == [0., 0.]
    better = checks.intervals(y, y, -y, groups, repeats=30)
    assert better["spearman_ci95"][0] > 0
    assert better["mae_ci95"][1] < 0
