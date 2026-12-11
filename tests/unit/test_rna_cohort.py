import json
from pathlib import Path

import pandas as pd

from minimol import rna_cohort as cohort
from minimol.tracking import sha256_file


def row(utr, identifier="record"):
    sequence = utr + "ATGAAA" + "CCC"
    markers = [0] * len(sequence)
    markers[len(utr)] = 1
    markers[len(utr) + 3] = 1
    return dict(
        transcript_id=identifier,
        sequence=sequence,
        cds=markers,
        target_ribosome_load="DO_NOT_PARSE_THIS_TARGET",
    )


def source(path):
    return dict(
        id="external.fixture",
        kind="persist",
        file=path,
        sha256="",
        lineage=["independent_fixture"],
        context=dict(cohort.CONTEXT),
        endpoint="mean_ribosome_load",
        complete_utr_prefix_verified=True,
        public_label_preview_seen=False,
    )


def test_audit_projects_only_inputs_and_does_not_decode_poison_targets(tmp_path, monkeypatch):
    raw = tmp_path / "raw.parquet"
    pd.DataFrame([row("A" * 25, "a"), row("C" * 50, "b")]).to_parquet(raw, index=False)
    s = source(raw.name)
    s["sha256"] = sha256_file(raw)
    original = pd.read_parquet
    calls = []

    def read(path, **kwargs):
        calls.append(kwargs["columns"])
        assert kwargs["columns"] == ["transcript_id", "sequence", "cds"]
        return original(path, **kwargs)

    monkeypatch.setattr(cohort.pd, "read_parquet", read)
    out = tmp_path / "out"
    out.mkdir()
    r = cohort.audit_source(tmp_path, s, out, minimum_groups=2)
    assert calls and r["target_columns_read"] == []
    assert r["exact_length_rows"] == 2 and r["unique_exact_length_sequences"] == 2
    assert r["blocked_reasons"] == ["cross_source_overlap_firewall_not_yet_completed"]
    assert not r["prediction_allowed"] and r["model_calls"] == 0
    assert "target_ribosome_load" not in original(out / "persist_inputs.parquet").columns


def test_first_cds_annotation_is_used_without_cropping_or_upstream_atg_search():
    utr = "ATG" + "C" * 72
    frame = pd.DataFrame([row(utr)])
    extracted = cohort.inputs(frame, source("raw"))
    assert extracted.utr5_length.iloc[0] == 75
    assert extracted.utr5_sequence.iloc[0] == utr
    assert extracted.utr3_length.iloc[0] == 3


def test_empty_or_incomplete_coding_tracks_remain_explicit_invalid_rows():
    a = row("A" * 25)
    a["cds"] = [0] * len(a["sequence"])
    b = row("C" * 50)
    b["cds"][-1] = 1
    result = cohort.inputs(pd.DataFrame([a, b]), source("raw"))
    assert len(result) == 2
    assert not result.input_valid.any()
    assert result.utr5_sequence.isna().all()


def test_repeated_same_utr_is_not_counted_as_many_independent_sequences(tmp_path):
    raw = tmp_path / "raw.parquet"
    pd.DataFrame([row("A" * 50, str(i)) for i in range(10)]).to_parquet(raw, index=False)
    s = source(raw.name)
    s["sha256"] = sha256_file(raw)
    s["context"]["cell"] = "kidney_cancer"
    s["lineage"] = ["Sample2019_GSE114002"]
    s["public_label_preview_seen"] = True
    out = tmp_path / "out"
    out.mkdir()
    r = cohort.audit_source(tmp_path, s, out, minimum_groups=2)
    assert r["exact_length_rows"] == 10 and r["unique_exact_length_sequences"] == 1
    for reason in [
        "previously_used_original_study_or_redistribution",
        "context_not_exactly_supported_by_frozen_model",
        "not_strictly_blind_public_viewer_preview_seen",
        "insufficient_exact_25_50nt_input_groups",
    ]:
        assert reason in r["blocked_reasons"]
    assert not r["confirmation_ready"]


def test_active_external_sources_have_pinned_public_files_and_recorded_terms():
    root = Path(__file__).resolve().parents[2]
    catalog = json.loads((root / "configs/hub/sources_v26.json").read_text())
    rows = [s for s in catalog["sources"] if s["id"] in {"rna.persistseq2022", "rna.sugimoto2022"}]
    assert len(rows) == 2
    assert all(s["license"] == "CC-BY-4.0" for s in rows)
    protocol = json.loads((root / "configs/research/rna_external_admission_v1.json").read_text())
    assert protocol["minimum_groups"] == 200 and len(protocol["frozen_models"]) == 6
