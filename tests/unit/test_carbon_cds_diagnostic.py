import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "carbon_cds_diagnostic",
    Path(__file__).resolve().parents[2] / "scripts/benchmark_carbon_cds_v1.py",
)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def source(tmp_path):
    path = tmp_path / "validation.npz"
    labels = np.zeros((16, 2, 1024), np.uint8)
    labels[:, 0, :] = np.arange(16)[:, None] % 2
    labels[:, 1, :] = 1 - labels[:, 0, :]
    np.savez_compressed(
        path,
        codes=np.zeros((16, 1024), np.uint8),
        labels=labels,
        mask=np.ones((16, 1024), bool),
        starts=np.arange(16) * 32768,
    )
    return path


def test_selection_does_not_decode_labels_and_has_distinct_blocks(tmp_path, monkeypatch):
    path = source(tmp_path)
    load = bench.np.load

    class NoTargets:
        def __init__(self, path, **kwargs):
            self.value = load(path, **kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.value.close()

        def __getitem__(self, key):
            assert key not in {"labels", "mask"}, "preparation must be input-only"
            return self.value[key]

    monkeypatch.setattr(bench.np, "load", NoTargets)
    out = tmp_path / "run"
    bench.prepare(path, out)
    with load(out / "inputs.npz", allow_pickle=False) as d:
        assert d["codes"].shape == (8, 1020)
        assert len(set(d["starts"] // 32768)) == 8
    with pytest.raises(FileExistsError):
        bench.prepare(path, out)


def test_native_heads_and_chat_share_exact_same_point_labels(tmp_path):
    path = source(tmp_path)
    out = tmp_path / "run"
    bench.prepare(path, out)
    rows = np.load(out / "inputs.npz", allow_pickle=False)["row_indices"]
    labels = np.load(path, allow_pickle=False)["labels"][rows, :, :1020]
    for kind in ["carbon_a", "carbon_x", "minimol"]:
        root = out / kind
        root.mkdir()
        p = labels * 0.8 + 0.1
        if kind == "carbon_x":
            p = p[:, :, 510]
        np.savez_compressed(root / "predictions.npz", predictions=p)
        bench.write(
            root / "report.json",
            dict(
                prediction_sha256=bench.sha(root / "predictions.npz"),
                inputs_sha256=bench.sha(out / "inputs.npz"),
                protocol_sha256=bench.sha(out / "protocol.json"),
            ),
        )
    bench.assess(out)
    r = json.loads((out / "assessment.json").read_text())
    assert r["point_questions"] == 16 and r["positive_point_labels"] == 8
    assert not r["significance_claim"]
    for score in r["scores"].values():
        assert score["point_accuracy"] == 1 and score["point_brier"] == pytest.approx(0.01)
    assert "native_base_brier" not in r["scores"]["carbon_x"]
    with pytest.raises(FileExistsError):
        bench.assess(out)


def test_no_assessment_without_persisted_predictions(tmp_path):
    out = tmp_path / "run"
    bench.prepare(source(tmp_path), out)
    with pytest.raises(ValueError, match="persist predictions"):
        bench.assess(out)
    assert not (out / "assessment-lock.json").exists()


def test_tampering_is_rejected(tmp_path):
    out = tmp_path / "run"
    bench.prepare(source(tmp_path), out)
    (out / "inputs.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        bench.load_protocol(out)


def test_prompts_record_coordinate_and_strand_without_outcomes():
    text = bench.prompt("ATG" * 340, "negative")
    assert "1-based position 511" in text and "negative strand" in text
    assert "Answer exactly Yes or No" in text and "<dna>" in text


def test_yeast_midpoints_softmask_and_strand_coordinates(tmp_path, monkeypatch):
    import sys

    scripts = Path(__file__).resolve().parents[2] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    import prepare_carbon_yeast_v1 as yeast

    source = tmp_path / "source"
    source.mkdir()
    fasta_name = "GCF_000146045.2_R64_genomic.fna"
    (source / fasta_name).write_text(
        "".join(f">chr{i} nuclear chromosome\n" + "acgt" * 512 + "\n" for i in range(16))
        + ">mt mitochondrion\n"
        + "a" * 2048
        + "\n"
    )
    (source / "genomic.gff").write_text(
        "".join(
            f"chr{i}\tRefSeq\tCDS\t513\t1536\t.\t{'+' if i % 2 == 0 else '-'}\t0\tID=cds{i}\n"
            for i in range(16)
        )
    )
    actual_sha = yeast.sha
    digests = {
        fasta_name: "fe42735d3e6242f8c40b457a232940e34ef15eb4502717e54a34ed118face4c1",
        "genomic.gff": "b96a0c177bad15c7d81147178aab28a4ba8535e5ebdca0d7ac04604321645abc",
    }
    monkeypatch.setattr(yeast, "sha", lambda p: digests.get(Path(p).name, actual_sha(p)))
    out = tmp_path / "prepared"
    yeast.build(source, out)
    with np.load(out / "evaluation.npz", allow_pickle=False) as d:
        assert d["codes"].shape == (16, 1024) and set(np.unique(d["codes"])) == {0, 1, 2, 3}
        assert d["labels"][0, 0].sum() == 1024 and d["labels"][1, 1].sum() == 1024
        assert d["labels"][0, 1].sum() == 0
        assert not d["mask"][:, :129].any() and not d["mask"][:, -129:].any()
    selection = json.loads((out / "candidate-input-selection.json").read_text())
    assert len(selection["rows"]) == 16
    assert all(r["start_zero_based"] == 512 for r in selection["rows"])
    assert not selection["label_selection"]
    assert "prepare_carbon_yeast_v1" in sys.modules


def test_yeast_rejects_unpinned_raw_bytes_before_creating_output(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import prepare_carbon_yeast_v1 as yeast

    (tmp_path / "GCF_000146045.2_R64_genomic.fna").write_text("changed")
    with pytest.raises(ValueError, match="exact documented"):
        yeast.build(tmp_path, tmp_path / "output")
    assert not (tmp_path / "output").exists()
