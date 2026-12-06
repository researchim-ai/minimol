import numpy as np
import pandas as pd
import pytest
import torch
from test_research_rna_development import dataset as dataset

from minimol import research_rna_confirmation as confirmation
from minimol import research_rna_development as baseline
from minimol.hub.core import read_json, write_json
from minimol.tracking import sha256_file


def config_for(base, seed, out):
    report = read_json(base / "report.json")
    write_json(
        out,
        dict(
            data=report["data"],
            data_report_sha256=report["data_report_sha256"],
            architecture=report["architecture"],
            epochs=30,
            seed=seed,
            base=str(base),
            base_report_sha256=sha256_file(base / "report.json"),
        ),
    )
    return out


def test_seed11_full_recipe_reproduces_frozen_numerics(dataset):
    _, workspace, config = dataset
    base = workspace / "artifacts/base"
    original = baseline.train(config("base_cfg", "gated37k", 30), base, seconds=20)
    before = sha256_file(base / "model.pt")
    path = config_for(base, 11, workspace / "artifacts/reproduction.json")
    out = workspace / "artifacts/reproduction"
    result = confirmation.train(path, out, seconds=20)
    assert (
        result["history"] == original["history"] and result["best_epoch"] == original["best_epoch"]
    )
    a = torch.load(base / "model.pt", weights_only=True)
    b = torch.load(out / "model.pt", weights_only=True)
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert before == sha256_file(base / "model.pt")
    assert confirmation.verify(out)["rows"] == 4


def test_six_models_aggregate_and_reload_without_test_labels(dataset, monkeypatch):
    root, workspace, config = dataset
    bases = {}
    for family in ["gated37k", "optimus_style"]:
        base = workspace / f"artifacts/base_{family}"
        baseline.train(config(f"{family}_cfg", family, 30), base, seconds=20)
        bases[family] = base
    original = pd.read_parquet

    def guarded(path, *args, **kwargs):
        assert path.name in {
            "train.parquet",
            "validation.parquet",
            "validation_predictions.parquet",
        }
        return original(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", guarded)
    paths = {}
    for family, base in bases.items():
        paths[family] = [str(base)]
        for seed in [29, 47]:
            c = config_for(base, seed, workspace / f"artifacts/{family}_{seed}.json")
            out = workspace / f"artifacts/{family}_{seed}"
            report = confirmation.train(c, out, seconds=20)
            assert report["seed"] == seed and report["completed_epochs"] == 30
            assert not report["outer_test_labels_parsed"]
            paths[family].append(str(out))
    protocol = confirmation.Protocol(
        schema_version="minimol_rna_confirmation_protocol_v1",
        gated_base=str(bases["gated37k"]),
        gated_report_sha256=sha256_file(bases["gated37k"] / "report.json"),
        reference_base=str(bases["optimus_style"]),
        reference_report_sha256=sha256_file(bases["optimus_style"] / "report.json"),
    )
    protocol_path = workspace / "configs/protocol.json"
    write_json(protocol_path, protocol.model_dump(mode="json"))
    collection = workspace / "artifacts/collection.json"
    write_json(
        collection,
        dict(
            schema="minimol_rna_confirmation_collection_v1",
            protocol=str(protocol_path),
            models=paths,
        ),
    )
    out = workspace / "artifacts/summary"
    report = confirmation.summarize(collection, out)
    assert (
        report["new_fresh_fits"] == 4
        and not report["seed11_refit"]
        and not report["best_seed_selected"]
    )
    assert confirmation.verify_summary(out)["models"] == 6
    values = report["families"]["gated37k"]["statistics"]["mae"]["values"]
    assert report["families"]["gated37k"]["statistics"]["mae"]["sample_std"] == pytest.approx(
        np.std(values, ddof=1)
    )
    rows = pd.read_parquet(root / "validation.parquet").to_dict("records")
    for row in rows:
        row.update(
            assay_id="GSM3130435|HEK293T|eGFP|unmodified_U",
            cell="HEK293T",
            chemistry="unmodified_U",
            reporter="eGFP",
        )
    assert len(confirmation.predict(paths["gated37k"][1], rows)) == 4
    (workspace / "artifacts/gated37k_47/model.pt").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="artifact changed"):
        confirmation.verify_summary(out)


def test_cpu_resume_preserves_seed29_optimizer_and_best_state(dataset):
    _, workspace, config = dataset
    base = workspace / "artifacts/base"
    baseline.train(config("base_cfg", "gated37k", 30), base, seconds=20)
    path = config_for(base, 29, workspace / "artifacts/seed29.json")
    full = workspace / "artifacts/full"
    a = confirmation.train(path, full, seconds=20)
    partial = workspace / "artifacts/partial"
    assert confirmation.train(path, partial, seconds=20, epoch_budget=7)["completed_epochs"] == 7
    resumed = workspace / "artifacts/resumed"
    b = confirmation.train(path, resumed, seconds=20, resume=partial / "checkpoint.pt")
    assert a["history"] == b["history"] and a["best_epoch"] == b["best_epoch"]
    x = torch.load(full / "model.pt", weights_only=True)
    y = torch.load(resumed / "model.pt", weights_only=True)
    assert all(torch.equal(x[k], y[k]) for k in x)


def test_reference_hash_rejected_before_output(dataset):
    _, workspace, config = dataset
    base = workspace / "artifacts/base"
    baseline.train(config("base_cfg", "gated37k", 30), base, seconds=20)
    path = config_for(base, 29, workspace / "artifacts/seed29.json")
    write_json(path, read_json(path) | dict(base_report_sha256="0" * 64))
    with pytest.raises(ValueError, match="seed11 report changed"):
        confirmation.train(path, workspace / "artifacts/never", seconds=20)
    assert not (workspace / "artifacts/never").exists()


def test_undefined_correlations_are_not_reported_as_robust_statistics():
    reports = [
        dict(
            validation=dict(
                mae=1.0,
                rmse=2.0,
                spearman=value,
                pearson_r2=value,
                coefficient_of_determination=0.2,
            )
        )
        for value in [0.1, None, 0.3]
    ]
    r = confirmation.statistics(reports)
    assert r["spearman"]["mean"] is None and r["spearman"]["defined_seeds"] == 2


def test_protocol_cannot_enable_test_or_extra_search():
    values = dict(
        schema_version="minimol_rna_confirmation_protocol_v1",
        gated_base="g",
        gated_report_sha256="0" * 64,
        reference_base="r",
        reference_report_sha256="1" * 64,
    )
    with pytest.raises(ValueError):
        confirmation.Protocol(**values, test_labels_access=True)
    with pytest.raises(ValueError):
        confirmation.Protocol(**values, new_fresh_fits=8)
