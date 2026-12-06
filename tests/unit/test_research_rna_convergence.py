import numpy as np
import pytest
import torch
from test_research_rna_masked import dataset as dataset

from minimol import research_rna_convergence as convergence
from minimol import research_rna_masked as masked
from minimol.hub.core import read_json, write_json
from minimol.tracking import sha256_file


def cfg_for(config, workspace, family="fixed16", seed=11):
    p = workspace / f"artifacts/parent_{family}_{seed}"
    masked.train(
        config("masked_gated" if family == "fixed16" else "masked_optimus", seed), p, seconds=25
    )
    cfg = workspace / f"configs/continue_{family}_{seed}.json"
    write_json(
        cfg,
        dict(
            schema_version="minimol_rna_convergence_experiment_v1",
            parent=str(p),
            parent_report_sha256=sha256_file(p / "report.json"),
            parent_checkpoint_sha256=sha256_file(p / "checkpoint.pt"),
            family=family,
            seed=seed,
        ),
    )
    return cfg, p


def test_exact_resume_through90_preserves_all_parent_history_and_best(dataset, monkeypatch):
    import pandas as pd

    _, workspace, config = dataset
    cfg, parent = cfg_for(config, workspace)
    original = pd.read_parquet

    def guarded(path, *args, **kwargs):
        assert not path.name.endswith("_labels.parquet")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", guarded)
    a = workspace / "artifacts/full"
    r = convergence.train(cfg, a, seconds=25)
    b = workspace / "artifacts/partial"
    convergence.train(cfg, b, seconds=25, epoch_budget=11)
    c = workspace / "artifacts/resumed"
    s = convergence.train(cfg, c, seconds=25, resume=b / "checkpoint.pt")
    assert r["completed_epochs"] == s["completed_epochs"] == 90 and r["history"] == s["history"]
    assert r["history"][:30] == read_json(parent / "report.json")["history"]
    assert r["validation"]["mae"] <= r["parent_best_mae"]
    x = torch.load(a / "checkpoint.pt", weights_only=True)
    y = torch.load(c / "checkpoint.pt", weights_only=True)
    for key in ["model", "best"]:
        assert all(torch.equal(x[key][k], y[key][k]) for k in x[key])
    assert torch.equal(x["generator"], y["generator"]) and torch.equal(x["cpu_rng"], y["cpu_rng"])
    assert convergence.verify(c)["max_prediction_difference"] == 0


def test_first_epoch_is_manual_parent_current_adam_rng_update(dataset):
    import pandas as pd

    root, workspace, config = dataset
    cfg, parent = cfg_for(config, workspace, "reference")
    blob = torch.load(parent / "checkpoint.pt", weights_only=True)
    model = masked.network("masked_optimus")
    model.load_state_dict(blob["model"])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.00005)
    optimizer.load_state_dict(blob["optimizer"])
    for group in optimizer.param_groups:
        group["lr"] = 0.00005
    t = pd.read_parquet(root / "train.parquet")
    stats = read_json(parent / "normalization.json")
    x, m = masked.tensors(t.sequence, "cpu")
    target = torch.tensor(
        (t.value.to_numpy(float) - stats["mean"]) / stats["scale"], dtype=torch.float32
    )
    g = torch.Generator()
    g.set_state(blob["generator"])
    torch.set_rng_state(blob["cpu_rng"])
    model.train()
    for idx in torch.randperm(len(x), generator=g).split(512):
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(model(x[idx], m[idx]), target[idx])
        loss.backward()
        optimizer.step()
    expected = {k: v.clone() for k, v in model.state_dict().items()}
    out = workspace / "artifacts/one"
    r = convergence.train(cfg, out, seconds=25, epoch_budget=1)
    actual = torch.load(out / "checkpoint.pt", weights_only=True)
    assert all(torch.equal(actual["model"][k], v) for k, v in expected.items())
    assert r["completed_epochs"] == 31 and r["parent_best_retained"]
    assert np.isfinite(r["validation"]["mae"])


def test_parent_pins_and_device_scope_rejected_before_outputs(dataset):
    _, workspace, config = dataset
    cfg, parent = cfg_for(config, workspace)
    write_json(cfg, read_json(cfg) | dict(parent_checkpoint_sha256="0" * 64))
    with pytest.raises(ValueError, match="parent report/checkpoint changed"):
        convergence.train(cfg, workspace / "artifacts/never")
    assert not (workspace / "artifacts/never").exists()
    with pytest.raises(ValueError, match="GPU0"):
        convergence.train(cfg, workspace / "artifacts/never", device="cuda:1")


def test_fixed_continuation_protocol_cannot_sweep_or_overwrite():
    base = dict(
        schema_version="minimol_rna_convergence_experiment_v1",
        parent="a",
        parent_report_sha256="0" * 64,
        parent_checkpoint_sha256="0" * 64,
        family="projected16",
        seed=11,
    )
    convergence.Experiment.model_validate(base)
    for change in [
        dict(epochs=120),
        dict(learning_rate=0.001),
        dict(seed=42),
        dict(family="new_architecture"),
    ]:
        with pytest.raises(ValueError):
            convergence.Experiment.model_validate(base | change)
