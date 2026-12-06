import numpy as np
import pandas as pd
import pytest
import torch

from minimol import research_rna_rank as rank
from minimol.hub import core
from minimol.hub.core import read_json, write_json
from minimol.tracking import sha256_file


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    rng = np.random.default_rng(42)
    rows = pd.DataFrame(
        dict(
            record_id=[f"r{i}" for i in range(24)],
            sequence=["".join(rng.choice(list("ACGT"), 50)) for _ in range(24)],
            value=np.linspace(1.0, 8.0, 24),
        )
    )
    root = tmp_path / "artifacts/data"
    root.mkdir(parents=True)
    rows.iloc[4:].to_parquet(root / "train.parquet", index=False)
    rows.iloc[:4].drop(columns="value").to_parquet(root / "test_inputs.parquet", index=False)
    rows.iloc[:4][["record_id", "value"]].to_parquet(root / "test_labels.parquet", index=False)
    write_json(
        root / "report.json",
        dict(
            schema="minimol_rna_rank_data_v1",
            train_rows=20,
            test_rows=4,
            code_sha256=sha256_file(rank.__file__),
            dependencies=rank.dependencies(),
            files={p.name: sha256_file(p) for p in root.iterdir()},
        ),
    )
    return root, tmp_path


def test_rank_split_uses_explicit_stable_tie_break_without_target_selection():
    raw = pd.DataFrame(
        dict(
            utr=["A" * 50, "C" * 50, "G" * 50, "T" * 50],
            total_reads=[10, 20, 20, 5],
            rl=[4.0, 3.0, 2.0, 1.0],
        )
    )
    train, test, ties = rank.rank_frames(raw, top=3, test_rows=1)
    assert test.sequence.tolist() == ["C" * 50] and train.sequence.tolist() == ["G" * 50, "A" * 50]
    assert ties["1"]["straddles_boundary"] is True
    raw.rl = [10.0, 9.0, 8.0, 7.0]
    assert (
        rank.rank_frames(raw, top=3, test_rows=1)[1].record_id.tolist() == test.record_id.tolist()
    )
    raw.utr = ["A" * 50] * 4
    with pytest.raises(ValueError, match="unique exact50nt"):
        rank.rank_frames(raw, top=3, test_rows=1)


def test_architecture_counts_shape_and_even_kernel_same_padding():
    torch.set_num_threads(2)
    small, big = rank.network("minimol40k"), rank.network("optimus_style")
    assert sum(p.numel() for p in small.parameters()) == 40065
    assert sum(p.numel() for p in big.parameters()) == 474681
    x = rank.encoder.encode(["A" * 50, "C" * 50])
    big.eval()
    assert big.convs(x).shape == (2, 120, 50)
    with torch.no_grad():
        assert big(x).shape == (2,)
        assert torch.allclose(big(x)[:1], big(x[:1]), atol=1e-6)


def test_training_never_parses_test_labels(dataset, monkeypatch):
    root, workspace = dataset
    original = pd.read_parquet

    def guarded(path, *args, **kwargs):
        assert path.name == "train.parquet"
        return original(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", guarded)
    out = workspace / "artifacts/model"
    report = rank.train(root, "minimol40k", out, seconds=20)
    assert report["completed_epochs"] == 3 and not report["test_labels_read"]
    assert read_json(out / "normalization.json")["fit_split"] == "train"
    rank.runtime(out)


def test_durable_resume_exactly_matches_uninterrupted_updates(dataset):
    root, workspace = dataset
    full = workspace / "artifacts/full"
    partial = workspace / "artifacts/partial"
    resumed = workspace / "artifacts/resumed"
    a = rank.train(root, "minimol40k", full, seconds=20)
    p = rank.train(root, "minimol40k", partial, epoch_budget=1, seconds=20)
    assert p["status"] == "INCOMPLETE_BUDGET" and p["completed_epochs"] == 1
    b = rank.train(root, "minimol40k", resumed, resume=partial / "checkpoint.pt", seconds=20)
    assert a["history"] == b["history"]
    x = torch.load(full / "model.pt", weights_only=True)
    y = torch.load(resumed / "model.pt", weights_only=True)
    assert all(torch.equal(x[k], y[k]) for k in x)


def test_complete_comparison_freeze_evaluate_verify_and_tamper(dataset):
    root, workspace = dataset
    paths = []
    for name in ["minimol40k", "optimus_style"]:
        out = workspace / f"artifacts/{name}"
        rank.train(root, name, out, seconds=20)
        paths.append(out)
    lock = workspace / "artifacts/lock"
    rank.freeze(paths, lock)
    out = workspace / "artifacts/evaluated"
    r = rank.evaluate(lock, out)
    assert r["test_rows"] == 4 and not r["certified_author_ids"]
    assert rank.verify(out)["rows"] == 4
    records = pd.read_parquet(root / "test_inputs.parquet").to_dict("records")
    for row in records:
        row.update(
            assay_id="GSM3130435|HEK293T|eGFP|unmodified_U",
            cell="HEK293T",
            chemistry="unmodified_U",
            reporter="eGFP",
        )
    assert len(rank.predict(paths[0], records)) == 4
    with pytest.raises(ValueError, match="matched replicate1"):
        rank.predict(paths[0], [dict(records[0], cell="HEK293")])
    (paths[0] / "model.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="model artifact changed"):
        rank.verify(out)


def test_correlation_squared_does_not_hide_affine_miscalibration():
    y = np.arange(1.0, 8.0)
    m = rank.metrics(y, 2 * y + 10)
    assert m["pearson_r2"] == pytest.approx(1.0)
    assert m["coefficient_of_determination"] < 0 and m["mae"] > 10


def test_only_rank_trainer_accepts_explicit_gpu0(tmp_path, monkeypatch):
    from minimol import research

    monkeypatch.setattr(research, "WORKSPACE", tmp_path)
    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    path = tmp_path / "artifacts/data"
    path.mkdir(parents=True)
    request = dict(
        operation="rna.rank.train",
        parameters=dict(run=str(path), architecture="minimol40k", device="cuda:1"),
    )
    with pytest.raises(ValueError, match="GPU0"):
        research.prepare(request, tmp_path / "artifacts/new")
    request["parameters"]["device"] = "cuda:0"
    _, _, argv = research.prepare(request, tmp_path / "artifacts/new")
    assert argv[-4:-2] == ["--device", "cuda:0"]
    with pytest.raises(ValueError, match="unknown tool parameters"):
        research.prepare(
            dict(operation="model.list", parameters=dict(device="cuda:0")),
            tmp_path / "artifacts/new",
        )
