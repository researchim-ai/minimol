"""Coordinate/strand, masking, task and integrity contracts without giant weights."""

import json

import numpy as np
import pytest

from minimol import carbon_lab as lab


def predictor(sequence):
    p = np.array(
        [{"A": 0.1, "C": 0.2, "G": 0.8, "T": 0.9, "N": 0.5}[x] for x in sequence], dtype=np.float32
    )
    return np.stack([p, 1 - p])


def records(sequence="ACGTACGTACGTACGTAC", split="train"):
    return [dict(id="sample", sequence=sequence, split=split)]


def test_fasta_and_unknown_tokens(tmp_path):
    path = tmp_path / "input.fa"
    path.write_text(">sample name\nacgtac\nGTNACG\nA\n")
    result = lab.read_records(path)
    assert result[0]["sequence"] == "ACGTACGTNACGA"
    p, mask = lab.predict_record(result[0]["sequence"], predictor)
    assert mask.tolist() == [True] * 6 + [False] * 7
    assert np.all(p[:, ~mask] == 0)
    with pytest.raises(ValueError, match="max_bases"):
        lab.read_records(path, max_bases=6)
    path.write_text(">sample\nACGU\n")
    with pytest.raises(ValueError, match="DNA"):
        lab.read_records(path)
    path.write_text(">sample\nACGT\n>sample\nACGT\n")
    with pytest.raises(ValueError, match="unique"):
        lab.read_records(path)


def test_tiling_preserves_all_coordinates_and_overlap_average():
    seq = "ACGT" * (lab.MAX_CONTEXT // 4 + 102)
    p, mask = lab.predict_record(seq, predictor)
    assert mask.all()
    np.testing.assert_allclose(p, predictor(seq), atol=1e-7)
    calls = []

    def varying(window):
        calls.append(window)
        return np.full((2, len(window)), len(calls) * 0.25)

    p, mask = lab.predict_record(seq, varying)
    overlap_start = lab.MAX_CONTEXT - lab.OVERLAP
    np.testing.assert_allclose(p[:, overlap_start : lab.MAX_CONTEXT], 0.375)
    assert all(len(s) <= lab.MAX_CONTEXT and len(s) % 6 == 0 for s in calls)
    assert list(lab.tiles(lab.MAX_CONTEXT)) == [(0, lab.MAX_CONTEXT)]


def test_rc_restores_strand_and_coordinates(tmp_path):
    result = lab.execute(records(), "rc_consistency", predictor, tmp_path)
    assert result["sample"]["max_absolute_rc_difference"] < 1e-7
    with np.load(tmp_path / "record_000.npz") as data:
        np.testing.assert_allclose(
            data["rc_average"], predictor(records()[0]["sequence"]), atol=1e-7
        )


def test_context_core_has_same_sixmer_phase(tmp_path):
    seq = "ACGT" * 1020
    result = lab.execute(records(seq), "context_sensitivity", predictor, tmp_path)["sample"]
    assert result["core_start0"] % 6 == result["core_end0"] % 6 == 0
    assert result["mean_absolute_context_difference"] == 0


def test_variants_validate_reference_and_report_delta(tmp_path):
    v = [dict(record_id="sample", position0=0, ref="A", alt="T")]
    result = lab.execute(records(), "substitution_scan", predictor, tmp_path, variants=v)
    assert result["sample"]["variants"][0]["max_absolute_score_change"] > 0.79
    bad = tmp_path / "bad"
    bad.mkdir()
    v[0]["ref"] = "C"
    with pytest.raises(ValueError, match="REF"):
        lab.execute(records(), "substitution_scan", predictor, bad, variants=v)
    assert not list(bad.iterdir())


def test_pseudo_labels_and_train_only_error_mining(tmp_path):
    called = []

    def confident(sequence):
        called.append(True)
        p = np.full((2, len(sequence)), 0.99)
        p[1] = 0.01
        return p

    result = lab.execute(records("ACGTACNNNNNN"), "pseudo_labels", confident, tmp_path)
    assert result["sample"]["selected_strand_bases"] == 12
    with np.load(tmp_path / "record_000.npz") as data:
        assert np.all(data["pseudo_labels"][0, :6] == 1)
        assert np.all(data["pseudo_labels"][1, :6] == 0)
        assert np.all(data["pseudo_labels"][:, 6:] == 255)
    for scenario in ["pseudo_labels", "hard_examples"]:
        with pytest.raises(ValueError, match="split=train"):
            lab.execute(records(split="validation"), scenario, confident, tmp_path)
    assert len(called) == 1


def test_benchmark_and_ranked_errors(tmp_path):
    seq = "ACGTAC" * 400
    y = (predictor(seq) >= 0.5).astype(np.uint8)
    label_path = tmp_path / "labels.npz"
    np.savez(label_path, sample=y)
    labels = lab.reference_labels(label_path, records(seq))
    out = tmp_path / "run"
    out.mkdir()
    result = lab.execute(records(seq), "hard_examples", predictor, out, labels=labels)
    assert result["sample"]["metrics"]["f1"] == 1
    assert result["sample"]["metrics"]["brier"] > 0
    assert len(json.loads((out / "hard_examples.json").read_text())) == 3
    np.savez(label_path, sample=np.full((2, len(seq)), 2))
    with pytest.raises(ValueError, match="binary"):
        lab.reference_labels(label_path, records(seq))


def test_lab_dispatch_and_scenario_status(capsys):
    from minimol.lab import main

    assert main(["carbon", "scenarios"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert sum(v["status"] == "implemented" for v in result.values()) == 7
    assert result["genome_gene_models"]["status"] == "upstream_pipeline"
    assert result["lora_adaptation"]["status"] == "planned"


def test_snapshot_validation_fails_before_loading(tmp_path):
    config = tmp_path / "snapshot.json"
    config.write_text(json.dumps(dict(schema="minimol_carbon_a_snapshot_v1", files={})))
    with pytest.raises(ValueError, match="complete pinned"):
        lab.inspect_model(tmp_path, config)


def test_prepare_gff_windows_strands_and_inclusive_coordinates(tmp_path):
    source = tmp_path / "input.json"
    source.write_text(
        json.dumps(
            {
                "records": [
                    dict(
                        id="window",
                        sequence="ACGTACGTACGT",
                        split="validation",
                        reference_id="contig",
                        reference_start0=10,
                    )
                ]
            }
        )
    )
    gff = tmp_path / "original.gff"
    gff.write_text(
        "##gff-version 3\ncontig\tRefSeq\tCDS\t9\t13\t.\t+\t0\tID=a\ncontig\tRefSeq\tCDS\t20\t24\t.\t-\t2\tID=b\n"
    )
    lab.prepare_reference(source, gff, tmp_path / "prepared")
    with np.load(tmp_path / "prepared/labels.npz") as data:
        y = data["window"]
        assert y[0].tolist() == [1] * 3 + [0] * 9
        assert y[1].tolist() == [0] * 9 + [1] * 3
    gff.write_text("other\tRefSeq\tgene\t1\t12\t.\t+\t.\tID=a\n")
    with pytest.raises(ValueError, match="reference_id"):
        lab.prepare_reference(source, gff, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_cli_run_manifest_and_failure_journal(tmp_path, monkeypatch, capsys):
    source = tmp_path / "input.json"
    source.write_text(json.dumps({"records": records()}))
    snapshot = tmp_path / "snapshot.json"
    snapshot.write_text("{}")

    class LocalPredictor:
        parameters = 42

        def __init__(self, *args):
            self.calls = 0

        def __call__(self, sequence):
            self.calls += 1
            return predictor(sequence)

    monkeypatch.setattr(lab, "CarbonPredictor", LocalPredictor)
    monkeypatch.setattr(lab, "inspect_model", lambda *args: dict(snapshot_sha256=lab.sha(snapshot)))
    out = tmp_path / "run"
    args = [
        "run",
        "--input",
        str(source),
        "--snapshot",
        str(snapshot),
        "--model",
        "unused",
        "--out",
        str(out),
    ]
    assert lab.main(args) == 0
    assert lab.verify_run(out)["status"] == "PASS"
    report = json.loads((out / "report.json").read_text())
    assert report["parameters"] == 42 and report["forward_calls"] == 1
    assert report["invocation"]["scenario"] == "cds_tracks"
    with pytest.raises(FileExistsError):
        lab.main(args)
    (out / "record_000.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="integrity"):
        lab.verify_run(out)

    def fail(*args):
        raise RuntimeError("test loader failure")

    monkeypatch.setattr(lab, "CarbonPredictor", fail)
    args[-1] = str(tmp_path / "failed")
    with pytest.raises(RuntimeError):
        lab.main(args)
    status = json.loads((tmp_path / "failed/status.json").read_text())
    assert status == dict(status="FAILED", error_type="RuntimeError")
    assert not (tmp_path / "failed/manifest.json").exists()


def test_bad_task_rejected_before_weights_or_output(tmp_path, monkeypatch):
    source = tmp_path / "input.json"
    source.write_text(json.dumps({"records": records(split="test")}))

    def fail(*args):
        pytest.fail("must not inspect or load model for invalid task")

    monkeypatch.setattr(lab, "inspect_model", fail)
    with pytest.raises(ValueError, match="split=train"):
        lab.main(
            [
                "run",
                "--input",
                str(source),
                "--model",
                "unused",
                "--snapshot",
                "unused",
                "--scenario",
                "pseudo_labels",
                "--out",
                str(tmp_path / "out"),
            ]
        )
    assert not (tmp_path / "out").exists()
