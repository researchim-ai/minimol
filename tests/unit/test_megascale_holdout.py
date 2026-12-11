import json

import numpy as np
import pyarrow as pa
import pytest

from minimol import megascale_holdout as holdout
from minimol.agent_rna import sha


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    cv = tmp_path / "cv.json"
    cv.write_text(json.dumps(dict(validation_advance=True)))
    verified = tmp_path / "verified.json"
    verified.write_text(json.dumps(dict(status="PASS")))
    root = tmp_path / "run"
    root.mkdir()
    lock = tmp_path / "split.json"
    lock.write_text(
        json.dumps(
            dict(
                fresh_components=[[f"r{i}", f"r{i + 1}"] for i in range(0, 12, 2)]
                + [["r12"], ["r13"]]
            )
        )
    )
    config = tmp_path / "config.json"
    names = ["candidate", "ridge", "extra_trees", "additive_mean"]
    config.write_text(
        json.dumps(
            dict(
                pins={},
                cv_report=str(cv),
                cv_verification=str(verified),
                data_verification=str(verified),
                out=str(root),
                raw_source="opaque.parquet",
                split_lock=str(lock),
                methods=names,
                minimum_finite_coverage=0.99,
                minimum_rows_per_reference=3,
                rho_tolerance=0.01,
                reference_mae_guard=1.01,
                bootstrap_seed=11,
                bootstrap_draws=100,
            )
        )
    )
    monkeypatch.setattr(holdout, "CONFIG", config)
    rows = []
    labels = []
    for i in range(14):
        for j in range(3):
            rows.append(
                dict(
                    reference_id=f"r{i}",
                    variant=f"seq{i}_{j}",
                    mutant=f"A{j + 1}V",
                    mutation_count=1,
                )
            )
            labels.append(
                dict(
                    WT_name=f"r{i}",
                    aa_seq=f"seq{i}_{j}",
                    mut_type=f"A{j + 1}V",
                    ddG_ML=str(float(j)),
                )
            )
    # A later conflicting copy cannot replace the frozen first occurrence.
    labels.append(dict(labels[0], ddG_ML="999"))
    (root / "input_lock.json").write_text(
        json.dumps(dict(rows=rows, assays=[f"r{i}" for i in range(14)]))
    )
    y = np.tile(np.arange(3, dtype=float), 14)
    np.savez(
        root / "predictions.npz", **{name: y + (0.1 * index) for index, name in enumerate(names)}
    )
    (root / "prediction_lock.json").write_text(
        json.dumps(
            dict(
                protocol_sha256=sha(config),
                input_lock_sha256=sha(root / "input_lock.json"),
                predictions_sha256=sha(root / "predictions.npz"),
                methods=names,
                rows=len(rows),
            )
        )
    )
    calls = []

    def selected(path, columns, filters):
        assert (root / "assessment_started.json").exists()
        assert set(filters[0][2]) == {f"r{i}" for i in range(14)}
        calls.append(columns)
        return pa.Table.from_pylist(labels).select(columns)

    monkeypatch.setattr(holdout.pq, "read_table", selected)
    return root, cv, labels, calls


def test_corrupt_prediction_proof_refuses_before_label_access(frozen):
    root, _, _, calls = frozen
    (root / "predictions.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="proof changed"):
        holdout.assess()
    assert not calls and not (root / "assessment_started.json").exists()


def test_rejected_candidate_cannot_open_test(frozen):
    _, cv, _, calls = frozen
    cv.write_text(json.dumps(dict(validation_advance=False)))
    with pytest.raises(ValueError, match="advancing"):
        holdout.assess()
    assert not calls


def test_first_occurrence_once_and_consumed_receipt(frozen):
    root, _, _, calls = frozen
    holdout.assess()
    result = json.loads((root / "assessment.json").read_text())
    assert result["qc_passed"] and result["new_test_now_consumed"]
    assert result["observed_primary_gate_passed"]
    assert result["reports"]["candidate"]["component_macro_mae"] == 0
    assert np.load(root / "targets.npy")[0] == 0
    with pytest.raises(FileExistsError):
        holdout.assess()
    assert len(calls) == 1


def test_invalid_first_label_is_not_replaced_or_retried(frozen):
    root, _, labels, calls = frozen
    labels[0]["ddG_ML"] = "-"
    holdout.assess()
    result = json.loads((root / "assessment.json").read_text())
    assert not result["qc_passed"] and result["new_test_now_consumed"]
    assert np.isnan(np.load(root / "targets.npy")[0])
    assert not result["reports"]
    with pytest.raises(FileExistsError):
        holdout.assess()
    assert len(calls) == 1
