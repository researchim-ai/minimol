import importlib.util
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from minimol.fluoro_model import AA
from minimol.megascale_data import (
    distance_backend,
    grouped_roles,
    metadata,
    numeric_target,
    reference_from_variant,
)
from minimol.protein_stability import similarity


def test_reverse_substitutions_and_invalid_context():
    assert reference_from_variant("VCDEFGHIR", "A1V:K9R") == ("ACDEFGHIK", 2)
    assert reference_from_variant("ACDEFGHIK", "wt") == ("ACDEFGHIK", 0)
    for mutation in ["insA1", "A1G", "A1V:A1L", "A0V", "A1V:C2C"]:
        with pytest.raises(ValueError):
            reference_from_variant("VCDEFGHIK", mutation)


def test_input_only_dedup_and_inconsistent_reference_exclusion():
    rows = [
        dict(name="first", WT_name="one", WT_cluster="c", aa_seq="V" + "A" * 39, mut_type="A1V"),
        dict(name="copy", WT_name="one", WT_cluster="c", aa_seq="V" + "A" * 39, mut_type="A1V"),
        dict(name="wt", WT_name="one", WT_cluster="c", aa_seq="A" * 40, mut_type="wt"),
    ]
    refs, variants, audit = metadata(rows)
    assert len(refs) == len(variants) == 1
    assert variants[0]["source_name"] == "first" and variants[0]["input_copies"] == 2
    assert audit["duplicate_variant_rows_removed"] == 1
    rows.append(dict(name="bad", WT_name="one", WT_cluster="c", aa_seq="C" * 40, mut_type="wt"))
    assert not metadata(rows)[0]
    assert not metadata(rows)[1]


def test_prior_quarantine_propagates_through_cluster_and_similarity():
    refs = {f"fresh{i}": dict(reference=a * 40, cluster=f"c{i}") for i, a in enumerate(AA[3:17])}
    refs.update(
        link=dict(reference="A" * 39 + "C", cluster="linked"),
        peer=dict(reference="C" * 40, cluster="linked"),
        neighbour=dict(reference="C" * 39 + "D", cluster="other"),
    )
    result = grouped_roles(refs, {"old": "A" * 40})
    assert all(
        result["roles"][k] == "excluded_prior_context" for k in ["link", "peer", "neighbour"]
    )
    assert set(result["roles"].values()) == {
        "train",
        "validation",
        "test",
        "excluded_prior_context",
    }
    assert result == grouped_roles(dict(reversed(list(refs.items()))), {"old": "A" * 40})
    for group in result["fresh_components"]:
        assert len({result["roles"][k] for k in group}) == 1


def test_accelerated_similarity_matches_reference_and_numeric_masks():
    fast, _ = distance_backend()
    for a, b in [
        ("ACDEF", "ACDEF"),
        ("ACDEF", "ACXDEF"),
        ("A" * 40, "C" * 40),
        ("ACDEFG", "CDEFG"),
    ]:
        assert fast(a, b) == pytest.approx(similarity(a, b))
    assert numeric_target("-") is None
    assert numeric_target("nan") is None
    assert numeric_target(None) is None
    assert numeric_target("-1.25") == -1.25


def test_preparation_queries_only_new_train_validation_after_role_lock(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[2] / "scripts/prepare_megascale_v1.py"
    spec = importlib.util.spec_from_file_location("prepare_megascale_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows = []
    for i, a in enumerate(AA[:14]):
        rows.extend(
            [
                dict(
                    name=f"wt{i}",
                    WT_name=f"r{i}",
                    WT_cluster=f"c{i}",
                    aa_seq=a * 40,
                    mut_type="wt",
                    ddG_ML="0",
                ),
                dict(
                    name=f"v{i}",
                    WT_name=f"r{i}",
                    WT_cluster=f"c{i}",
                    aa_seq="Y" + a * 39,
                    mut_type=f"{a}1Y",
                    ddG_ML="-0.25",
                ),
            ]
        )
    source = pd.DataFrame(rows)
    raw = tmp_path / "mock.parquet"
    raw.write_bytes(b"opaque pinned source fixture")
    prior = tmp_path / "prior.json"
    prior.write_text(json.dumps(dict(assays={"old": dict(target_seq="A" * 40)})))
    output = tmp_path / "prepared"
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            dict(
                pins={},
                out=str(output),
                source=str(raw),
                expected_raw_rows=len(rows),
                prior_split=str(prior),
                expected_prior_references=1,
                minimum_input_variants=1,
                edit_similarity_threshold=0.5,
            )
        )
    )
    monkeypatch.setattr(module, "CONFIG", config)
    calls = []

    def read(path, columns, filters=None):
        calls.append(columns)
        if "ddG_ML" in columns:
            lock = json.loads((output / "split_lock.json").read_text())
            assert (output / "test_inputs.parquet").exists()
            names = filters[0][2]
            assert all(lock["roles"][name] in {"train", "validation"} for name in names)
            selected = source[source.WT_name.isin(names)]
        else:
            selected = source
        return pa.Table.from_pandas(selected[columns], preserve_index=False)

    monkeypatch.setattr(module.pq, "read_table", read)
    module.prepare()
    assert len(calls) == 2 and "ddG_ML" not in calls[0]
    assert "ddg_score" not in pq.ParquetFile(output / "test_inputs.parquet").schema_arrow.names
    assert not (output / "test.parquet").exists()
    assert json.loads((output / "prepared.json").read_text())["test_targets_requested"] is False
