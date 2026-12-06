import hashlib

import numpy as np
import pandas as pd
import pytest
import torch

from minimol import research_rna_development as dev
from minimol.hub import core
from minimol.hub.core import read_json, write_json
from minimol.tracking import sha256_file


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    root = tmp_path / "artifacts/data"
    root.mkdir(parents=True)
    rng = np.random.default_rng(42)
    frame = pd.DataFrame(
        dict(
            record_id=[f"r{i}" for i in range(24)],
            sequence=["".join(rng.choice(list("ACGT"), 50)) for _ in range(24)],
            value=np.linspace(1.0, 8.0, 24),
        )
    )
    frame.iloc[4:].to_parquet(root / "train.parquet", index=False)
    frame.iloc[:4].to_parquet(root / "validation.parquet", index=False)
    pd.DataFrame({"secret": [123.0]}).to_parquet(root / "outer_test_labels.parquet", index=False)
    write_json(
        root / "report.json",
        dict(
            schema="minimol_rna_development_data_v1",
            fit_rows=20,
            validation_rows=4,
            validation_identity=hashlib.sha256(
                "\n".join(frame.record_id.iloc[:4]).encode()
            ).hexdigest(),
            code_sha256=sha256_file(dev.__file__),
            dependencies=dev.dependencies(),
            files={p.name: sha256_file(p) for p in root.iterdir()},
        ),
    )

    def config(name, architecture="minimol40k", epochs=3):
        path = tmp_path / f"artifacts/{name}.json"
        write_json(
            path,
            dict(
                data=str(root),
                data_report_sha256=sha256_file(root / "report.json"),
                architecture=architecture,
                epochs=epochs,
            ),
        )
        return path

    return root, tmp_path, config


def test_split_excludes_fit_hamming_neighbors_of_validation_and_outer_inputs():
    train = pd.DataFrame(
        dict(
            record_id=["v", "nearv", "fit1", "fit2", "neartest"],
            sequence=["A" * 50, "C" + "A" * 49, "C" * 50, "T" * 50, "G" * 49 + "A"],
            value=np.arange(5.0),
        )
    )
    test = pd.DataFrame(dict(record_id=["test"], sequence=["G" * 50]))
    fit, validation, audit = dev.split_development(train, test, 1)
    assert validation.record_id.tolist() == ["v"]
    assert fit.record_id.tolist() == ["fit1", "fit2"] and audit["excluded_fit_rows"] == 2
    assert not audit["outer_test_labels_parsed"]
    train.value = -train.value
    assert dev.split_development(train, test, 1)[0].record_id.tolist() == fit.record_id.tolist()


def test_gated_architecture_count_shape_and_trainable_gates():
    torch.set_num_threads(2)
    torch.manual_seed(11)
    model = dev.network("gated37k")
    assert sum(p.numel() for p in model.parameters()) == 37153
    x = dev.frozen.encoder.encode(["A" * 50, "C" * 50])
    model(x).square().sum().backward()
    assert torch.isfinite(model.gates.grad).all() and model.gates.grad.abs().sum() > 0
    model.eval()
    with torch.no_grad():
        assert torch.allclose(model(x)[:1], model(x[:1]), atol=1e-6)


def test_schedule_is_identical_first_three_epochs_then_decays():
    assert [dev.learning_rate(i) for i in [1, 2, 3]] == [0.001] * 3
    assert dev.learning_rate(4) < 0.001 and dev.learning_rate(30) == 0.00005


def test_train_val_only_native_reload_and_context(dataset, monkeypatch):
    root, workspace, config = dataset
    original = pd.read_parquet

    def guarded(path, *args, **kwargs):
        assert path.name in {
            "train.parquet",
            "validation.parquet",
            "validation_predictions.parquet",
        }
        return original(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", guarded)
    out = workspace / "artifacts/model"
    report = dev.train(config("short"), out, seconds=20)
    assert report["completed_epochs"] == 3 and not report["outer_test_labels_parsed"]
    assert dev.verify(out)["rows"] == 4
    rows = pd.read_parquet(root / "validation.parquet").to_dict("records")
    for row in rows:
        row.update(
            assay_id="GSM3130435|HEK293T|eGFP|unmodified_U",
            cell="HEK293T",
            chemistry="unmodified_U",
            reporter="eGFP",
        )
    assert len(dev.predict(out, rows)) == 4
    with pytest.raises(ValueError, match="matched replicate1"):
        dev.predict(out, [dict(rows[0], reporter="mCherry")])


def test_long_recipe_resume_matches_full_and_short_prefix_exactly(dataset):
    _, workspace, config = dataset
    short = workspace / "artifacts/short"
    full = workspace / "artifacts/full"
    a = dev.train(config("short_cfg"), short, seconds=20)
    cfg = config("long_cfg", epochs=30)
    b = dev.train(cfg, full, seconds=20)
    assert b["history"][:3] == a["history"]
    partial = workspace / "artifacts/partial"
    assert dev.train(cfg, partial, epoch_budget=7, seconds=20)["completed_epochs"] == 7
    resumed = workspace / "artifacts/resumed"
    c = dev.train(cfg, resumed, resume=partial / "checkpoint.pt", seconds=20)
    assert c["history"] == b["history"] and c["best_epoch"] == b["best_epoch"]
    x = torch.load(full / "model.pt", weights_only=True)
    y = torch.load(resumed / "model.pt", weights_only=True)
    assert all(torch.equal(x[k], y[k]) for k in x)


def test_full_matrix_summary_and_tamper(dataset):
    _, workspace, config = dataset
    paths = []
    for name, arch, epochs in [
        ("short", "minimol40k", 3),
        ("long", "minimol40k", 30),
        ("gated", "gated37k", 30),
        ("ref", "optimus_style", 30),
    ]:
        path = workspace / f"artifacts/{name}"
        dev.train(config(name + "_cfg", arch, epochs), path, seconds=20)
        paths.append(str(path))
    comparison = workspace / "artifacts/comparison.json"
    write_json(comparison, dict(schema="minimol_rna_development_comparison_v1", models=paths))
    report = dev.summarize(comparison, workspace / "artifacts/summary")
    assert (
        report["short_long_prefix_identical"]
        and report["selection_used_validation"]
        and not report["independent_test"]
    )
    assert len(report["paired"]) == 4
    (workspace / "artifacts/gated/model.pt").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="artifact changed"):
        dev.verify(workspace / "artifacts/gated")


def test_experiment_identity_guard(dataset):
    _, workspace, config = dataset
    path = config("bad")
    write_json(path, read_json(path) | dict(data_report_sha256="0" * 64))
    with pytest.raises(ValueError, match="dataset identity changed"):
        dev.train(path, workspace / "artifacts/never", seconds=20)
    assert not (workspace / "artifacts/never").exists()
