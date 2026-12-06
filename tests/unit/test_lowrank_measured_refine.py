import copy
import importlib.util
import time

import numpy as np
import pytest
import torch
from torch import nn

from minimol.data.normalize import LabelScaler
from minimol.tracking import sha256_file
from minimol.training import lowrank_measured_refine as engine


def test_measured_mse_term_increases_tail_gradient_and_ignores_surrogate_fields():
    mu = torch.tensor([[0.2, 1.0, 4.0]], requires_grad=True)
    batch = {
        "y_raw": torch.zeros(1, 3),
        "y_mask": torch.ones(1, 3),
        "teacher_mu": torch.ones(1, 3) * 1000,
    }
    a = engine.measured_loss(mu, batch, 0.0)
    b = engine.measured_loss(mu, batch, 0.25)
    (ga,) = torch.autograd.grad(a, mu, retain_graph=True)
    (gb,) = torch.autograd.grad(b, mu)
    torch.testing.assert_close(gb, ga + mu.detach() / 6)
    assert gb[0, 2] > gb[0, 1] > gb[0, 0]
    assert engine.measured_loss(mu, dict(batch, teacher_mu=-batch["teacher_mu"]), 0.25) == b
    with pytest.raises(ValueError, match="complete"):
        engine.measured_loss(mu, dict(batch, y_mask=torch.zeros(1, 3)), 0.25)


def test_quality_selection_does_not_trade_away_anchor_mae_or_invent_an_improvement():
    reference = {
        "mae": 1.0,
        "rmse": 2.0,
        "per_cell_mae": [1.0] * 3,
        "strata_mae": {"weak": 0.5, "moderate": 1.0, "strong": 2.0},
    }
    assert not engine.quality_pass(reference, reference)
    improved = dict(reference, rmse=1.98, strata_mae=dict(reference["strata_mae"], moderate=0.99))
    assert engine.quality_pass(improved, reference)
    assert not engine.quality_pass(dict(improved, mae=1.000001), reference)
    assert not engine.quality_pass(
        dict(improved, strata_mae=dict(improved["strata_mae"], strong=2.1)), reference
    )


def fixture(tmp_path, monkeypatch):
    class Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.BatchNorm1d(5)
            self.mean = nn.Linear(5, 3)
            self.expanded = nn.Module()
            self.expanded.primary = nn.Module()
            self.expanded.primary.scale_head = nn.Linear(5, 3)
            self.parameter_count = sum(p.numel() for p in self.parameters())

        def forward(self, x, pad_mask=None):
            return self.mean(self.norm(x).mean(-1))

    torch.manual_seed(5)
    model = Toy().eval()
    rng = np.random.default_rng(4)
    arrays = {
        "codes": rng.integers(0, 5, (4, 200), dtype=np.uint8),
        "lengths": np.full(4, 200),
        "y": np.array(
            [[-0.1, 0.0, 0.2], [0.6, 0.7, 0.8], [2.5, 2.6, 3.0], [0.1, 0.2, 0.3]], np.float32
        ),
        "mask": np.ones((4, 3), bool),
        "sequence_hash": np.array(list("abcd")),
        "locus_group": np.array(list("abcd")),
    }
    scaler = LabelScaler().fit(arrays["y"], arrays["mask"])
    metadata = {"scaler": scaler.state_dict()}
    source = tmp_path / "source.pt"
    torch.save({"specs": [], "metadata": metadata}, source)
    monkeypatch.setattr(
        engine,
        "initialize",
        lambda config, device: (
            copy.deepcopy(model).to(device).requires_grad_(True).eval(),
            metadata,
        ),
    )
    mu, _, y, _ = engine.predict(model, arrays, scaler, torch.device("cpu"), 128)
    config = {
        "source": str(source),
        "source_sha256": sha256_file(source),
        "device": "cpu",
        "seed": 11,
        "batch_size": 2,
        "lr": 1e-4,
        "epochs": 2,
        "precision": "fp32",
        "save_steps": 1,
        "reference": engine.measure(mu, y),
    }
    return config, {"train": arrays, "validation": arrays}


def test_mid_epoch_resume_matches_optimizer_ema_selection_and_frozen_bn(tmp_path, monkeypatch):
    config, arrays = fixture(tmp_path, monkeypatch)
    arm = {"name": "balanced", "mse_weight": 0.25}
    direct = engine.fit(config, arm, arrays, tmp_path / "direct", float("inf"))
    save = engine.save_resume

    class Interrupted(Exception):
        pass

    def interrupt(*args):
        save(*args)
        raise Interrupted()

    monkeypatch.setattr(engine, "save_resume", interrupt)
    with pytest.raises(Interrupted):
        engine.fit(config, arm, arrays, tmp_path / "resumed", float("inf"))
    monkeypatch.setattr(engine, "save_resume", save)
    resumed = engine.fit(config, arm, arrays, tmp_path / "resumed", float("inf"))
    assert direct["status"] == resumed["status"] == "COMPLETED"
    assert resumed["epochs"] == 2 and resumed["steps"] == 4 and resumed["presentations"] == 8
    assert direct["exports"]["raw"]["metric"] == resumed["exports"]["raw"]["metric"]
    a = torch.load(tmp_path / "direct/resume.pt", weights_only=False)
    b = torch.load(tmp_path / "resumed/resume.pt", weights_only=False)
    assert all(torch.equal(v, b["model_state"][k]) for k, v in a["model_state"].items())
    for key, value in a["optimizer_state"]["state"].items():
        assert all(torch.equal(v, b["optimizer_state"]["state"][key][k]) for k, v in value.items())
    assert a["model_state"]["ema.student.norm.num_batches_tracked"] == 0
    assert engine.fit(config, arm, arrays, tmp_path / "resumed", float("inf")) == resumed


def test_wallcut_preserves_initial_raw_without_a_fake_quality_candidate(tmp_path, monkeypatch):
    config, arrays = fixture(tmp_path, monkeypatch)
    result = engine.fit(
        config, {"name": "control", "mse_weight": 0.0}, arrays, tmp_path / "cut", time.monotonic()
    )
    assert result["status"] == "INCOMPLETE" and result["steps"] == 0
    assert result["exports"]["raw"]["epoch"] == 0 and "quality" not in result["exports"]


def test_pinned_source_hash_checked_before_deserialization(tmp_path, monkeypatch):
    path = tmp_path / "unsafe.pt"
    path.write_bytes(b"wrong")
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("deserialized changed source"))
    with pytest.raises(ValueError, match="SHA256"):
        engine.initialize({"source": str(path), "source_sha256": "0" * 64}, torch.device("cpu"))


def runner_module():
    spec = importlib.util.spec_from_file_location(
        "measured_runner", "scripts/run_reg_lowrank_measured.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_admission_covers_both_full_horizons_and_chooses_only_speed_memory():
    runner = runner_module()
    cases = [
        {
            "status": "PASS",
            "batch_size": 256,
            "updates_per_epoch": 2453,
            "mean_update_seconds": 0.1,
            "examples_per_second": 2560.0,
            "peak_bytes": 8 * 1024**3,
        },
        {
            "status": "PASS",
            "batch_size": 512,
            "updates_per_epoch": 1228,
            "mean_update_seconds": 0.12,
            "examples_per_second": 4266.0,
            "peak_bytes": 16 * 1024**3,
        },
    ]
    config = {"epochs": 2, "arms": [{}, {}]}
    admitted = runner.admit(cases, config, 1200.0)
    assert admitted["status"] == "PASS" and admitted["selected_batch_size"] == 512
    assert admitted["updates_all_arms"] == 4912 and not admitted["horizon_cut"]
    assert runner.admit(cases, config, 500.0)["status"] == "NOT_ADMITTED"


def test_reference_report_packing_checks_order_and_preserves_source(tmp_path, monkeypatch):
    runner = runner_module()
    y = np.array([[-0.1, 0.1, 0.2], [0.7, 0.8, 0.9], [2.0, 2.1, 2.3], [-0.2, 0.1, 0.2]])
    hashes = np.array(list("abcd"))
    ref = tmp_path / "validation_predictions.npz"
    np.savez(ref, y=y, mu=y + 0.2, malinois=y + 0.2, sequence_hash=hashes, locus_group=np.arange(4))
    pred = tmp_path / "raw.npz"
    np.savez(pred, y=y, mu=y + 0.1, sequence_hash=hashes)
    source = tmp_path / "source.pt"
    source.write_bytes(b"immutable source")
    config = {
        "source": str(source),
        "malinois_validation": str(ref),
        "compact_validation": str(ref),
    }
    result = {
        "exports": {
            "raw": {
                "predictions": str(pred),
                "metric": engine.measure(torch.tensor(y + 0.1), torch.tensor(y)),
            }
        }
    }
    arrays = {"validation": {"y": y, "sequence_hash": hashes}}
    monkeypatch.setattr(runner, "ci_delta", lambda *a: [-0.11, -0.09])
    report = runner.evaluate_exports(result, config, arrays, {"sha256": sha256_file(source)})
    assert set(report["raw"]) == {"source", "malinois", "legacy_compact"}
    assert report["raw"]["source"]["nonregression_guards"]
    np.savez(pred, y=y, mu=y + 0.1, sequence_hash=hashes[::-1])
    with pytest.raises(ValueError, match="identity"):
        runner.evaluate_exports(result, config, arrays, {"sha256": sha256_file(source)})
