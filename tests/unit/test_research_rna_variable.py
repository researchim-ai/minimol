import hashlib
import io

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from minimol import research_rna_variable as variable
from minimol.hub import core
from minimol.hub.core import digest, read_json, write_json
from minimol.tracking import sha256_file


def row(seq, cohort="random", value=3.0, reads=100):
    return dict(
        utr=seq,
        set=cohort,
        total_reads=reads,
        total=0.001,
        rl=value,
        len=len(seq),
        **{str(i): reads if i == 0 else 0 for i in range(13)},
    )


def test_encoder_keeps_full_sequence_cds_alignment_and_mask():
    x, mask = variable.encode(["A" * 25, "C" * 100])
    assert x.shape == (2, 4, 100) and mask.dtype == bool
    assert not x[0, :, :75].any() and not mask[0, :, :75].any()
    assert x[0, 0, 75:].sum() == 25 and x[1, 1].sum() == 100
    assert np.array_equal(x.sum(1), mask[:, 0])
    for sequences in [[], ["A" * 24], ["A" * 101], ["N" * 25], ["U" * 25]]:
        with pytest.raises(ValueError, match="25..100nt"):
            variable.encode(sequences)


def test_raw_schema_does_not_confuse_normalized_mass_and_reads():
    raw = pd.DataFrame([row("A" * 25), row("C" * 100)])
    assert variable.raw_frame(raw).length.tolist() == [25, 100]
    for field, value, message in [
        ("total_reads", 0.001, "fraction"),
        ("len", 50, "actual"),
        ("set", "guess_human", "annotation"),
        ("utr", "N" * 25, "ACGT"),
    ]:
        bad = raw.copy()
        bad[field] = bad[field].astype(object)
        bad.at[0, field] = value
        with pytest.raises(ValueError, match=message):
            variable.raw_frame(bad)


def test_cross_length_transitive_hamming_components_and_prior_exclusion():
    a = "A" * 25
    b = "C" + "A" * 24
    c = "CC" + "A" * 23
    unrelated = "G" * 25
    sequences = [a, "T" * 30 + b, "G" * 50 + c, unrelated]
    groups, excluded, audit = variable.suffix_groups(sequences, ["C" * 25 + a])
    assert groups[0] == groups[1] == groups[2] != groups[3]
    assert excluded.tolist() == [True, True, True, False]
    assert audit["target_components"] == 2 and not audit["biological_gene_ids_available"]
    reverse = variable.suffix_groups(list(reversed(sequences)), ["C" * 25 + a])
    assert reverse[0] == list(reversed(groups))


def test_suffix_neighbors_equal_bruteforce_and_reject_invalid_anchors():
    rng = np.random.default_rng(11)
    anchors = ["".join(rng.choice(list("ACGT"), 25)) for _ in range(20)]
    anchors += ["A" * 25, "C" + "A" * 24, "CC" + "A" * 23]
    index = variable.suffix_index(anchors)
    for a in anchors:
        expected = {b for b in anchors if sum(x != y for x, y in zip(a, b, strict=True)) <= 1}
        assert variable.neighbors(a, index) == expected
    with pytest.raises(ValueError, match="25nt"):
        variable.suffix_index(["A" * 24])


def test_nonrandom_even_low_read_rows_quarantine_random_family_and_splits_ignore_labels():
    a = "A" * 25
    raw = pd.DataFrame(
        [
            row("T" * 30 + a),
            row(a, cohort="human", reads=1),
            row("C" * 25),
            row("G" * 25, cohort="human"),
        ]
    )
    selected, audit = variable.assemble(raw, [])
    assert selected.split.iloc[0] == "quarantine_cross_cohort"
    assert selected.split.iloc[-1] == "human_transfer_inputs"
    assert audit["quality_rejected"] == 1 and audit["cross_cohort_random_quarantined"] == 1
    changed = raw.copy()
    changed.rl = -changed.rl
    other, _ = variable.assemble(changed, [])
    assert selected[["record_id", "split", "group_id"]].equals(
        other[["record_id", "split", "group_id"]]
    )
    conflicts = pd.concat([raw, pd.DataFrame([row("C" * 25, value=9)])], ignore_index=True)
    assert variable.assemble(conflicts, [])[1]["ambiguous_sequences"] == 1


def test_fetch_hash_size_bounds_cleanup_and_preserve_existing(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    payload = b"public-data-fixture"
    monkeypatch.setattr(variable, "PAYLOAD_BYTES", len(payload))
    monkeypatch.setattr(variable, "PAYLOAD_SHA", hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(variable.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(payload))
    out = tmp_path / "data/raw/source"
    assert variable.fetch(out)["bytes"] == len(payload)
    with pytest.raises(ValueError, match="preserve"):
        variable.fetch(out)
    monkeypatch.setattr(variable, "PAYLOAD_BYTES", 2)
    with pytest.raises(ValueError, match="limit"):
        variable.fetch(tmp_path / "data/raw/too_large")
    assert not (tmp_path / "data/raw/too_large/download.part").exists()
    monkeypatch.setattr(variable, "PAYLOAD_BYTES", len(payload))
    monkeypatch.setattr(variable, "PAYLOAD_SHA", "0" * 64)
    with pytest.raises(ValueError, match="revision"):
        variable.fetch(tmp_path / "data/raw/changed")
    assert not (tmp_path / "data/raw/changed/download.part").exists()


def test_protocol_forbids_human_fit_unknown_thresholds_and_scope_changes():
    config = dict(
        schema_version="minimol_rna_variable_protocol_v1",
        raw="a",
        payload_sha256=variable.PAYLOAD_SHA,
        annotation_notebook="b",
        annotation_sha256=variable.NOTEBOOK_SHA,
        metadata="c",
        metadata_sha256="0" * 64,
        review="LICENSES/Sample2019_Variable_Length_Review.md",
    )
    variable.Protocol.model_validate(config)
    for change in [
        dict(fit_on_human=True),
        dict(minimum_reads=10),
        dict(split_seed=29),
        dict(source_labels_read=True),
        dict(publication=True),
        dict(epochs=30),
    ]:
        with pytest.raises(ValidationError):
            variable.Protocol.model_validate(config | change)


def test_verifier_never_reads_heldout_targets_and_detects_tampering(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    root = tmp_path / "artifacts/data"
    root.mkdir(parents=True)
    rng = np.random.default_rng(11)
    raw = pd.DataFrame([row("".join(rng.choice(list("ACGT"), 25 + i % 76))) for i in range(200)])
    frame, _ = variable.assemble(raw, [])
    for split in ["train", "validation"]:
        frame[frame.split.eq(split)].to_parquet(root / f"{split}.parquet", index=False)
    for split, prefix in [("test", "test"), ("human_transfer_inputs", "human_transfer")]:
        part = frame[frame.split.eq(split)]
        part.drop(columns="value").to_parquet(root / f"{prefix}_inputs.parquet", index=False)
        part[["record_id", "value"]].to_parquet(root / f"{prefix}_labels.parquet", index=False)
    frame.iloc[:0].to_parquet(root / "quarantine.parquet", index=False)
    write_json(root / "task.json", dict(training=False, evaluation=False, publication=False))
    write_json(root / "length_coverage.json", {})
    report = dict(
        schema="minimol_rna_variable_data_v1",
        code_sha256=sha256_file(variable.__file__),
        dependencies=variable.dependencies(),
        files={p.name: sha256_file(p) for p in root.iterdir()},
    )
    report["identity"] = digest(report)
    write_json(root / "report.json", report)
    original = pd.read_parquet

    def guarded(path, *args, **kwargs):
        assert not path.name.endswith("_labels.parquet")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", guarded)
    result = variable.verify(root)
    assert result["random_train"] > 0 and result["random_test"] > 0
    assert not result["test_labels_parsed"] and not result["training"]
    (root / "test_labels.parquet").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="artifact changed"):
        variable.verify(root)
    assert read_json(root / "task.json")["evaluation"] is False


def test_source_union_only_reads_prior_sequence_columns(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    path = tmp_path / "data/raw/rna_designed_v1/GSM3130443_designed_library.csv.gz"
    path.parent.mkdir(parents=True)
    pd.DataFrame(dict(utr=["C" * 50], mother=["G" * 50], rl=[999.0])).to_csv(path, index=False)
    monkeypatch.setattr(variable.prior, "PAYLOAD_SHA", sha256_file(path))
    monkeypatch.setattr(variable.prior, "prior_inputs", lambda: {"A" * 50})
    original = pd.read_csv

    def guarded(path, *args, **kwargs):
        assert kwargs["usecols"] == ["utr", "mother"]
        return original(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", guarded)
    assert variable.source_inputs() == {"A" * 50, "C" * 50, "G" * 50}


def test_prepare_rejects_changed_payload_before_any_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    raw = tmp_path / "data/raw/source.csv.gz"
    raw.parent.mkdir(parents=True)
    raw.write_bytes(b"changed")
    notebook = tmp_path / "artifacts/notebook.json"
    write_json(notebook, {})
    metadata = tmp_path / "artifacts/metadata.json"
    write_json(metadata, {})
    config = tmp_path / "configs/variable.json"
    write_json(
        config,
        dict(
            schema_version="minimol_rna_variable_protocol_v1",
            raw=str(raw),
            payload_sha256=variable.PAYLOAD_SHA,
            annotation_notebook=str(notebook),
            annotation_sha256=variable.NOTEBOOK_SHA,
            metadata=str(metadata),
            metadata_sha256=sha256_file(metadata),
            review="LICENSES/Sample2019_Variable_Length_Review.md",
        ),
    )
    out = tmp_path / "artifacts/never"
    with pytest.raises(ValueError, match="source/annotation/metadata changed"):
        variable.prepare(config, out)
    assert not out.exists()


def test_variable_agent_tools_do_not_accept_gpu_or_unreviewed_knobs(tmp_path, monkeypatch):
    from minimol import research

    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    monkeypatch.setattr(research, "WORKSPACE", tmp_path)
    config = tmp_path / "configs/variable.json"
    write_json(config, {})
    request = dict(operation="rna.variable.prepare", parameters={"config": str(config)})
    _, _, argv = research.prepare(request, tmp_path / "artifacts/run")
    assert argv[2:4] == ["minimol.research_rna_variable", "prepare"] and "--device" not in argv
    with pytest.raises(ValueError, match="unknown"):
        research.prepare(
            request | dict(parameters=request["parameters"] | {"device": "cuda:0"}),
            tmp_path / "artifacts/never",
        )
