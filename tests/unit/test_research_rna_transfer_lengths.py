import pandas as pd
import pytest

from minimol import research_rna_transfer_lengths as lengths
from minimol.hub import core
from minimol.hub.core import read_json, write_json
from minimol.tracking import sha256_file


def fixture_frame():
    p = pd.DataFrame(
        dict(
            cohort_name=["random_test", "human_transfer"],
            length=[25, 100],
            group_id=["a", "b"],
            value=[3.0, 4.0],
        )
    )
    for family in ["gated63k", "reference"]:
        for seed in [11, 29, 47]:
            p[f"{family}_{seed}"] = [3.1, 4.2]
        p[f"{family}_ensemble"] = [3.1, 4.2]
    return p


def test_missing_lengths_and_singleton_correlations_are_explicit_null():
    r = lengths.length_metrics(fixture_frame())
    a = r["random_test"]
    assert a["covered_lengths"] == 1 and a["per_length"]["26"]["rows"] == 0
    assert a["per_length"]["26"]["metrics"]["gated63k_ensemble"]["mae"] is None
    assert a["per_length"]["25"]["metrics"]["gated63k_ensemble"]["spearman"] is None
    assert a["per_length"]["25"]["metrics"]["gated63k_ensemble"]["mae"] == pytest.approx(0.1)


def test_supplement_frozen_prediction_and_report_hash_checks(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    root = tmp_path / "artifacts/evaluation"
    root.mkdir(parents=True)
    fixture_frame().to_parquet(root / "predictions.parquet", index=False)
    write_json(
        root / "report.json",
        dict(
            schema="minimol_rna_transfer_assessment_v1",
            files={"predictions.parquet": sha256_file(root / "predictions.parquet")},
        ),
    )
    out = tmp_path / "artifacts/lengths"
    lengths.report(root, out)
    assert lengths.verify(out)["rows"] == 2
    r = read_json(out / "report.json")
    r["cohorts"]["random_test"]["rows"] = 99
    write_json(out / "report.json", r)
    with pytest.raises(ValueError, match="supplement changed"):
        lengths.verify(out)
