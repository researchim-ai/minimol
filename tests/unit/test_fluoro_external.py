"""External evaluation locks, label-free exclusions and conditional ranking metrics."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from minimol import fluoro_external as external
from minimol.agent_rna import sha


@pytest.fixture
def locked_inputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "raw.parquet"
    source.write_bytes(b"opaque pinned source")
    receipts = tmp_path / "receipts.json"
    receipts.write_text(json.dumps(dict(files=[dict(path=str(source), sha256=sha(source))])))
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            dict(
                schema="minimol_fluoro_external_v2",
                frozen_files={},
                source_receipts=str(receipts),
                assay=dict(DMS_id="test", target_seq="ACDEFG", DMS_total_number_mutants="3"),
                expected_excluded_rows=1,
                expected_scored_rows=2,
                methods=["neural"],
            )
        )
    )
    monkeypatch.setattr(external, "CONFIG", config)
    old = tmp_path / "artifacts/fluoro_transfer_v1/data"
    old.mkdir(parents=True)
    for role in ["train", "validation", "cold"]:
        value = (
            [dict(sequence_sha256=hashlib.sha256(b"VCDEFG").hexdigest())] if role == "cold" else []
        )
        (old / f"{role}_rows.json").write_text(json.dumps(value))
    frame = pd.DataFrame(
        dict(
            DMS_id=["test"] * 3,
            target_seq=["ACDEFG"] * 3,
            mutant=["A1V", "A1G", "A1L"],
            mutated_sequence=["VCDEFG", "GCDEFG", "LCDEFG"],
        )
    )
    calls = []

    def selected(paths, ids, columns):
        calls.append(columns)
        assert "DMS_score" not in columns, "freeze must never request numeric labels"
        return frame[columns].copy()

    monkeypatch.setattr(external, "selected_table", selected)
    return tmp_path, config, source, frame, calls


def test_freeze_excludes_exact_prior_sequence_before_labels(locked_inputs):
    root, _, _, _, calls = locked_inputs
    external.freeze(root / "run")
    lock = json.loads((root / "run/lock.json").read_text())
    rows = json.loads((root / "run/rows.json").read_text())
    assert lock["excluded_prior_mutants"] == ["A1V"]
    assert lock["rows"] == 2 and lock["original_publisher_rows"] == 3
    assert lock["numeric_labels_requested"] is False
    assert [r["mutant"] for r in rows] == ["A1G", "A1L"]
    assert np.load(root / "run/features.npy").shape == (2, 601)
    assert len(calls) == 1


def test_changed_protocol_or_raw_source_invalidates_lock(locked_inputs):
    root, config, source, _, _ = locked_inputs
    external.freeze(root / "run")
    before = config.read_bytes()
    config.write_text("{}")
    with pytest.raises(ValueError, match="protocol"):
        external.locked(root / "run")
    config.write_bytes(before)
    source.write_bytes(b"changed source")
    with pytest.raises(ValueError, match="source changed"):
        external.locked(root / "run")


def test_prediction_mutation_blocks_target_access(locked_inputs, monkeypatch):
    root, _, _, _, _ = locked_inputs
    external.freeze(root / "run")
    np.savez(root / "run/predictions.npz", neural=np.array([0.1, 0.2]))
    proof = dict(
        lock_sha256=sha(root / "run/lock.json"),
        predictions_sha256=sha(root / "run/predictions.npz"),
    )
    (root / "run/prediction.json").write_text(json.dumps(proof))
    (root / "run/predictions.npz").write_bytes(b"changed")

    def forbidden(*args):
        pytest.fail("must refuse before external label access")

    monkeypatch.setattr(external, "selected_table", forbidden)
    with pytest.raises(ValueError, match="prediction lock"):
        external.assess(root / "run")


def test_conditional_spearman_exposes_count_baseline_shortcut():
    counts = np.repeat([1, 2], 60)
    y = np.r_[np.arange(60), 100 + np.arange(60)]
    scores = dict(neural=y.astype(float), mutation_count=counts.astype(float))
    result = external.score(y, scores, counts)
    assert result["neural"]["spearman"] > 0.999999
    assert result["neural"]["within_count_macro_spearman"] > 0.999999
    assert result["mutation_count"]["spearman"] > 0.8
    assert result["mutation_count"]["within_count_macro_spearman"] is None
    assert external.correlation(np.ones(3), np.arange(3)) is None


def test_exclusion_count_cannot_silently_change(locked_inputs):
    root, config, _, _, _ = locked_inputs
    c = json.loads(config.read_text())
    c["expected_excluded_rows"] = 0
    config.write_text(json.dumps(c))
    with pytest.raises(ValueError, match="frozen audit"):
        external.freeze(root / "run")
    assert not (root / "run").exists()
