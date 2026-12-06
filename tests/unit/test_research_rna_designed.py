import copy

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from minimol import research_rna_designed as designed
from minimol.hub import core
from minimol.hub.core import digest, read_json, write_json
from minimol.tracking import sha256_file


def row(sequence, gene="ENSG1", **updates):
    value = dict(
        utr=sequence,
        mother=sequence,
        total=100,
        rl=3.0,
        id="1",
        info1=gene,
        info2="ENST1",
        info3="-",
        info4="-",
        library="human_utrs",
        designed=True,
    )
    value.update({str(i): 100 if i == 0 else 0 for i in range(14)})
    return value | updates


def test_family_exclusion_covers_unscored_synthesis_error_and_mother():
    reference = "A" * 50
    sibling = "C" * 50
    error = "G" + "A" * 49
    other = "T" * 50
    raw = pd.DataFrame(
        [
            row(reference),
            row(sibling),
            row(error, mother=reference, designed=False, info1=None, info2=None),
            row(other, gene="ENSG2"),
        ]
    )
    selected, audit = designed.normalize(raw, [error])
    assert selected.sequence.tolist() == [other]
    assert audit["family_excluded_rows"] == 3
    assert audit["overlap"]["exact_source_overlap"] == 1
    assert not audit["target_fit"] and not audit["target_calibration"]


def test_authentic_cohorts_and_no_target_range_clipping():
    seq = ["A" * 50, "C" * 50, "G" * 50, "T" * 50, "AC" * 25]
    raw = pd.DataFrame(
        [
            row(seq[0], rl=13.0),
            row(seq[1], info1=None),
            row(seq[2], library="snv", info3="snv", info4="normal"),
            row(seq[3], mother="A" + "T" * 49, library="snv", info3="snv", info4="variant"),
            row(seq[4], library="target_no_uaug_no_stop"),
        ]
    )
    selected, _ = designed.normalize(raw, [])
    assert selected.cohort.tolist() == [
        designed.PRIMARY,
        "snv_reference",
        "snv_variant",
        "engineered:target_no_uaug_no_stop",
    ]
    assert selected.value.iloc[0] == 13
    assert selected.sequence.str.len().eq(50).all()
    changed = raw.copy()
    changed.rl = -changed.rl
    assert designed.normalize(changed, [])[0].record_id.tolist() == selected.record_id.tolist()


def test_schema_read_units_conflicts_and_no_sequence_repair():
    raw = pd.DataFrame([row("A" * 50), row("C" * 50, gene="ENSG2")])
    for key, value, message in [
        ("total", 0.01, "fraction"),
        ("utr", "A" * 59, "50nt"),
        ("mother", "N" * 50, "mother"),
        ("designed", "True", "boolean"),
    ]:
        bad = raw.copy()
        bad[key] = bad[key].astype(object)
        bad.at[0, key] = value
        with pytest.raises(ValueError, match=message):
            designed.normalize(bad, [])
    conflicting = pd.concat([raw, pd.DataFrame([row("A" * 50, rl=7)])], ignore_index=True)
    selected, audit = designed.normalize(conflicting, [])
    assert selected.sequence.tolist() == ["C" * 50] and audit["ambiguous_sequences"] == 1


def test_protocol_rejects_target_fitting_and_unknown_knobs():
    config = dict(
        schema_version="minimol_rna_designed_protocol_v2",
        raw="a",
        payload_sha256=designed.PAYLOAD_SHA,
        acquisition_lock="b",
        acquisition_lock_sha256="0" * 64,
        annotation_notebook="c",
        annotation_sha256=designed.NOTEBOOK_SHA,
        review="LICENSES/Sample2019_Designed_Evaluation_Review.md",
    )
    designed.Protocol.model_validate(config)
    for update in [
        dict(fit_on_target=True),
        dict(calibrate_on_target=True),
        dict(ensemble=True),
        dict(minimum_reads=200),
        dict(seed=29),
        dict(payload_sha256="0" * 64),
    ]:
        with pytest.raises(ValidationError):
            designed.Protocol.model_validate(config | update)


def test_bootstrap_resamples_genes_and_aggregate_is_not_prediction_ensemble():
    delta = np.array([-0.1, -0.3, 0.2, 0.4])
    result = designed.grouped_delta(delta, np.array(["g1", "g1", "g2", "g3"]))
    assert result["groups"] == 3 and result["candidate_minus_reference"] == pytest.approx(0.05)
    assert result == designed.grouped_delta(delta, np.array(["g1", "g1", "g2", "g3"]))
    frame = pd.DataFrame(
        dict(value=[3.0, 4.0], cohort=[designed.PRIMARY] * 2, group_id=["g1", "g2"])
    )
    for seed, offset in zip(designed.SEEDS, [-1.0, 0.0, 1.0], strict=True):
        frame[f"gated37k_{seed}"] = frame.value + offset
        frame[f"optimus_style_{seed}"] = frame.value + 2
    item = designed.summarize(frame)[designed.PRIMARY]
    assert item["families"]["gated37k"]["mean_mae"] == pytest.approx(2 / 3)
    assert item["families"]["optimus_style"]["mean_mae"] == 2


def test_model_pins_checked_before_runtime(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    model = tmp_path / "artifacts/model"
    model.mkdir(parents=True)
    write_json(model / "report.json", {"schema": "other"})
    with pytest.raises(ValueError, match="report changed"):
        designed.load_model(model, "0" * 64, "gated37k", 11)
    with pytest.raises(ValueError, match="unsupported frozen"):
        designed.load_model(model, sha256_file(model / "report.json"), "gated37k", 11)


def test_evaluate_predicts_before_label_read_and_verify_detects_tampering(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    root = tmp_path / "artifacts/data"
    root.mkdir(parents=True)
    frame, _ = designed.normalize(pd.DataFrame([row("A" * 50), row("C" * 50, gene="ENSG2")]), [])
    frame.drop(columns="value").to_parquet(root / "inputs.parquet", index=False)
    frame[["record_id", "value"]].to_parquet(root / "labels.parquet", index=False)
    data = dict(
        schema="minimol_rna_designed_data_v2",
        acquisition={},
        code_sha256=sha256_file(designed.__file__),
        dependencies=designed.dependencies(),
        files={p.name: sha256_file(p) for p in root.iterdir()},
    )
    data["identity"] = digest(data)
    write_json(root / "report.json", data)
    state = {"predicted": False}
    original = pd.read_parquet

    def read(path, *args, **kwargs):
        if path.name == "labels.parquet":
            assert state["predicted"]
        return original(path, *args, **kwargs)

    def predictions(inputs, lock):
        state["predicted"] = True
        result = inputs.copy()
        for family in designed.FAMILIES:
            for seed in designed.SEEDS:
                result[f"{family}_{seed}"] = np.array([2.0, 4.0])
        return result

    monkeypatch.setattr(pd, "read_parquet", read)
    monkeypatch.setattr(designed, "predict_inputs", predictions)
    out = tmp_path / "artifacts/evaluation"
    report = designed.evaluate(root, out)
    state["predicted"] = False
    assert designed.verify(out)["models"] == 6
    changed = copy.deepcopy(report)
    changed["cohorts"][designed.PRIMARY]["families"]["gated37k"]["mean_mae"] = 0
    write_json(out / "report.json", changed)
    with pytest.raises(ValueError, match="aggregates changed"):
        designed.verify(out)
    write_json(out / "report.json", report)
    (root / "labels.parquet").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="data changed"):
        designed.verify(out)
    assert read_json(out / "report.json")["target_fit"] is False


def test_snv_family_uses_reference_mother_not_suffixed_variant_id():
    mother = "A" * 50
    variant = "C" + "A" * 49
    sibling = "G" + "A" * 49
    source = "CC" + "A" * 48  # Hamming1 to variant, but distance2 to mother/sibling.
    raw = pd.DataFrame(
        [
            row(mother, library="snv", id="locus", info3="snv", info4="normal"),
            row(variant, mother=mother, library="snv", id="locus_v1", info3="snv", info4="variant"),
            row(sibling, mother=mother, library="snv", id="locus_v2", info3="snv", info4="variant"),
            row("T" * 50, gene="ENSG2"),
        ]
    )
    selected, audit = designed.normalize(raw, [source])
    assert selected.sequence.tolist() == ["T" * 50]
    assert audit["family_excluded_rows"] == 3


def test_designed_agent_operations_are_cpu_only_and_typed(tmp_path, monkeypatch):
    from minimol import research

    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    monkeypatch.setattr(research, "WORKSPACE", tmp_path)
    config = tmp_path / "configs/designed.json"
    write_json(config, {})
    request = dict(operation="rna.designed.prepare", parameters={"config": str(config)})
    _, _, argv = research.prepare(request, tmp_path / "artifacts/fresh")
    assert argv[2:4] == ["minimol.research_rna_designed", "prepare"]
    assert "--device" not in argv
    with pytest.raises(ValueError, match="unknown"):
        research.prepare(
            request | {"parameters": request["parameters"] | {"device": "cuda:0"}},
            tmp_path / "artifacts/never",
        )


def test_registry_transfer_evidence_hash_is_actually_checked(tmp_path, monkeypatch, capsys):
    import sys

    from minimol.hub import __main__ as cli

    monkeypatch.setattr(cli, "WORKSPACE", tmp_path)
    card = tmp_path / "artifacts/transfer.json"
    write_json(card, {"scope": "local zero-shot"})
    registry = tmp_path / "configs/models.json"
    write_json(
        registry,
        dict(
            schema="minimol_model_series_v1",
            models=[
                dict(
                    id="rna",
                    manifest=None,
                    manifest_sha256=None,
                    transfer=dict(path="artifacts/transfer.json", sha256=sha256_file(card)),
                )
            ],
        ),
    )
    monkeypatch.setattr(sys, "argv", ["hub", "models", "--registry", str(registry)])
    cli.main()
    assert '"local_transfer_verified": true' in capsys.readouterr().out
    card.write_text("{}")
    cli.main()
    assert '"local_transfer_verified": false' in capsys.readouterr().out
