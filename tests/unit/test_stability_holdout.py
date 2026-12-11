import json

import numpy as np
import pandas as pd
import pytest

from minimol import stability_holdout as holdout
from minimol.agent_rna import sha


@pytest.fixture
def frozen_predictions(tmp_path, monkeypatch):
    cv = tmp_path / "cv.json"
    cv.write_text(json.dumps(dict(gate=dict(passed=True))))
    verification = tmp_path / "verification.json"
    verification.write_text(json.dumps(dict(status="PASS")))
    source = tmp_path / "source.json"
    source.write_text(json.dumps(dict(sources=[dict(assets=[dict(path="mock.parquet")])])))
    root = tmp_path / "run"
    root.mkdir()
    config = tmp_path / "config.json"
    methods = ["router", "ridge", "extra_trees", "original_mlp_mean", "original_mlp_seed11"]
    config.write_text(
        json.dumps(
            dict(
                pins={},
                cv_report=str(cv),
                cv_verification=str(verification),
                out=str(root),
                source_manifest=str(source),
                methods=methods,
                rho_tolerance=0.01,
                bootstrap_seed=11,
                bootstrap_draws=100,
            )
        )
    )
    monkeypatch.setattr(holdout, "CONFIG", config)
    rows = [dict(assay="protein", mutant=f"A{i}V", mutation_count=1) for i in [1, 2, 3]]
    (root / "input_lock.json").write_text(json.dumps(dict(rows=rows, assays=["protein"])))
    np.savez(
        root / "predictions.npz",
        **{name: np.arange(3, dtype=float) + (0 if name == "router" else 0.1) for name in methods},
    )
    (root / "prediction_lock.json").write_text(
        json.dumps(
            dict(
                protocol_sha256=sha(config),
                input_lock_sha256=sha(root / "input_lock.json"),
                predictions_sha256=sha(root / "predictions.npz"),
            )
        )
    )
    labels = pd.DataFrame(
        dict(DMS_id=["protein"] * 3, mutant=["A1V", "A2V", "A3V"], DMS_score=[0.0, 1.0, 2.0])
    )
    calls = []

    def selected(paths, ids, columns):
        assert (root / "prediction_lock.json").exists()
        assert (root / "assessment_started.json").exists()
        calls.append((ids, columns))
        return labels[columns].copy()

    import minimol.fluoro_data

    monkeypatch.setattr(minimol.fluoro_data, "selected_table", selected)
    return root, cv, labels, calls


def test_changed_predictions_refused_before_test_labels(frozen_predictions):
    root, _, _, calls = frozen_predictions
    (root / "predictions.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="proof changed"):
        holdout.assess()
    assert not calls and not (root / "assessment_started.json").exists()


def test_failed_cv_refuses_test_access(frozen_predictions):
    root, cv, _, calls = frozen_predictions
    cv.write_text(json.dumps(dict(gate=dict(passed=False))))
    with pytest.raises(ValueError, match="CV"):
        holdout.assess()
    assert not calls and not (root / "assessment_started.json").exists()


def test_assessment_is_once_and_uses_frozen_predictions(frozen_predictions):
    root, _, _, calls = frozen_predictions
    holdout.assess()
    result = json.loads((root / "assessment.json").read_text())
    assert result["observed_primary_gate_passed"]
    assert result["test_now_consumed"] and result["training_fits"] == 0
    assert result["reports"]["router"]["macro_mae"] == 0
    assert len(calls) == 1
    with pytest.raises(FileExistsError):
        holdout.assess()
    assert len(calls) == 1


def test_incomplete_labels_consume_attempt_without_silent_retry(frozen_predictions):
    root, _, labels, calls = frozen_predictions
    labels.drop(index=2, inplace=True)
    with pytest.raises(ValueError, match="cohort mismatch"):
        holdout.assess()
    assert (root / "assessment_started.json").exists()
    assert not (root / "assessment.json").exists()
    with pytest.raises(FileExistsError):
        holdout.assess()
    assert len(calls) == 1
