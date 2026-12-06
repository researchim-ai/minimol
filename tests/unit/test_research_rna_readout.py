import numpy as np
import pandas as pd
import pytest
import torch
from test_research_rna_masked import dataset as dataset

from minimol import research_rna_masked as baseline
from minimol import research_rna_readout as readout
from minimol.hub.core import read_json, write_json
from minimol.tracking import sha256_file


def config_for(config, family, seed=11, batch=512):
    base = config("masked_gated", seed, batch)
    path = base.with_name(f"{family}_{seed}.json")
    write_json(
        path,
        read_json(base) | dict(schema_version="minimol_rna_readout_experiment_v1", family=family),
    )
    return path


def test_paired_initial_function_weights_rng_and_distal_gradients():
    baseline.setup("cpu")
    for seed in [11, 29, 47]:
        torch.manual_seed(seed)
        control = baseline.network("masked_gated").eval()
        rng = torch.get_rng_state()
        torch.manual_seed(seed)
        model = readout.network("projected16").eval()
        assert torch.equal(rng, torch.get_rng_state())
        assert sum(p.numel() for p in model.parameters()) == 31681
        assert all(torch.equal(v, model.state_dict()[k]) for k, v in control.state_dict().items())
        x, mask = baseline.tensors(["ACGT" * 25, "A" * 25, "G" * 60], "cpu")
        assert torch.equal(control(x, mask), model(x, mask))
        dirty = x.clone()
        dirty[~mask.expand_as(x)] = float("nan")
        assert torch.equal(model(x, mask), model(dirty, mask))
        model(x, mask).sum().backward()
        assert model.position.grad[:, :84].abs().sum() > 0


def test_fixed_control_exactly_reproduces_frozen_update_loop(dataset):
    _, workspace, config = dataset
    old = workspace / "artifacts/old"
    a = baseline.train(config("masked_gated"), old, seconds=25)
    new = workspace / "artifacts/fixed"
    b = readout.train(config_for(config, "fixed16"), new, seconds=25)
    assert a["history"] == b["history"] and a["best_epoch"] == b["best_epoch"]
    x = torch.load(old / "model.pt", weights_only=True)
    y = torch.load(new / "model.pt", weights_only=True)
    assert all(torch.equal(x[k], y[k]) for k in x)


def test_projected_resume_exact_and_no_heldout_targets(dataset, monkeypatch):
    _, workspace, config = dataset
    original = pd.read_parquet

    def guarded(path, *args, **kwargs):
        assert not path.name.endswith("_labels.parquet")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", guarded)
    cfg = config_for(config, "projected16", 29)
    full = workspace / "artifacts/full"
    a = readout.train(cfg, full, seconds=25)
    partial = workspace / "artifacts/partial"
    readout.train(cfg, partial, seconds=25, epoch_budget=7)
    resumed = workspace / "artifacts/resumed"
    b = readout.train(cfg, resumed, seconds=25, resume=partial / "checkpoint.pt")
    assert a["history"] == b["history"] and a["best_epoch"] == b["best_epoch"]
    x = torch.load(full / "model.pt", weights_only=True)
    y = torch.load(resumed / "model.pt", weights_only=True)
    assert all(torch.equal(x[k], y[k]) for k in x)
    assert readout.verify(resumed)["max_prediction_difference"] == 0
    assert np.isfinite(
        readout.predict(
            resumed,
            [
                dict(
                    sequence="A" * 25,
                    assay_id="GSM4084997|HEK293T|eGFP|chemistry_inferred_unmodified_U",
                )
            ],
        )[0]["prediction"]
    )
    (resumed / "model.pt").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="artifact changed"):
        readout.runtime(resumed)


def test_summary_three_pairs_uses_only_development_and_detects_tampering(dataset, monkeypatch):
    root, workspace, config = dataset
    controls = []
    references = []
    experiments = []
    models = {}
    for seed in [11, 29, 47]:
        for family, items in [("masked_gated", controls), ("masked_optimus", references)]:
            path = workspace / f"artifacts/{family}_{seed}"
            baseline.train(config(family, seed), path, seconds=25)
            items.append(dict(path=str(path), sha256=sha256_file(path / "report.json")))
        cfg = config_for(config, "projected16", seed)
        path = workspace / f"artifacts/projected_{seed}"
        readout.train(cfg, path, seconds=25)
        experiments.append(dict(path=str(cfg), sha256=sha256_file(cfg)))
        models[str(seed)] = str(path)
    protocol = workspace / "configs/protocol.json"
    write_json(
        protocol,
        dict(
            schema_version="minimol_rna_readout_protocol_v1",
            data=str(root),
            data_report_sha256=sha256_file(root / "report.json"),
            batch=512,
            controls=controls,
            references=references,
            experiments=experiments,
            seeds=[11, 29, 47],
        ),
    )
    collection = workspace / "configs/collection.json"
    write_json(
        collection,
        dict(
            schema="minimol_rna_readout_collection_v1",
            protocol=dict(path=str(protocol), sha256=sha256_file(protocol)),
            models=models,
        ),
    )
    original = pd.read_parquet

    def guarded(path, *args, **kwargs):
        assert not path.name.endswith("_labels.parquet")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", guarded)
    out = workspace / "artifacts/summary"
    r = readout.summarize(collection, out)
    assert r["prior_test_already_viewed"] and not r["heldout_labels_parsed_this_stage"]
    assert r["statistics"]["projected16"]["parameters"] == 31681
    assert readout.verify_summary(out)["models"] == 3
    changed = read_json(out / "report.json")
    changed["relative_mean_mae_gain"] = 123
    write_json(out / "report.json", changed)
    with pytest.raises(ValueError, match="summary changed"):
        readout.verify_summary(out)


def test_protocol_rejects_scoring_or_human_fit():
    with pytest.raises(ValueError):
        readout.Protocol.model_validate(
            dict(schema_version="minimol_rna_readout_protocol_v1", heldout_scoring=True)
        )
    with pytest.raises(ValueError):
        readout.network("another_architecture")


def test_readout_agent_gpu0_optin_and_gpu1_rejected(dataset, monkeypatch):
    from minimol import research

    _, workspace, config = dataset
    monkeypatch.setattr(research, "WORKSPACE", workspace)
    observed = []

    class Process:
        def wait(self, timeout):
            return 0

    def launch(*args, **kwargs):
        observed.append(kwargs["env"]["CUDA_VISIBLE_DEVICES"])
        return Process()

    monkeypatch.setattr(research.subprocess, "Popen", launch)
    cfg = config_for(config, "projected16")
    for device, expected in [("cpu", ""), ("cuda:0", "0")]:
        r = research.execute(
            dict(operation="rna.readout.train", parameters={"config": str(cfg), "device": device}),
            workspace / f"artifacts/agent_{device.replace(':', '_')}",
        )
        assert r["device"] == device and observed[-1] == expected
    with pytest.raises(ValueError, match="GPU0"):
        research.prepare(
            dict(
                operation="rna.readout.train", parameters={"config": str(cfg), "device": "cuda:1"}
            ),
            workspace / "artifacts/never",
        )
