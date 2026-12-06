import importlib.util
import math
import time

import numpy as np
import pytest
import torch

from minimol.data.normalize import LabelScaler
from minimol.models.construct_peak_pool import ConstructPeakReg, PeakResidualPool
from minimol.models.construct_reg_v2 import ConstructRegV2
from minimol.tracking import sha256_file
from minimol.training import construct_peak_train as engine
from minimol.training.checkpoint import save_checkpoint


def test_peak_statistic_separates_equal_means_and_has_trainable_gradient():
    pool = PeakResidualPool(1, 1)
    x = torch.tensor([[[1.0, 1.0, 1.0, 1.0]], [[0.0, 0.0, 0.0, 4.0]]])
    assert torch.equal(pool(x), torch.ones(2, 1, 1))
    with torch.no_grad():
        pool.mix.fill_(math.atanh(0.5))
    result = pool(x)
    assert torch.allclose(result.flatten(), torch.tensor([1.0, 2.5]))
    result.sum().backward()
    assert pool.mix.grad.abs().sum() > 0


def test_zero_initialization_preserves_full_variable_length_base_and_parameter_cap():
    torch.manual_seed(11)
    flanks = ["ACGT" * 75, "TGCA" * 75]
    base = ConstructRegV2(flanks=flanks).eval()
    peak = ConstructPeakReg(flanks=flanks).eval()
    peak.load_base(base.state_dict())
    assert peak.parameter_count == 1884483 and peak.pool.mix.numel() == 256
    x = torch.nn.functional.one_hot(torch.randint(0, 5, (3, 200)), 5).permute(0, 2, 1).float()
    mask = torch.arange(200)[None] < torch.tensor([200, 103, 1])[:, None]
    assert torch.equal(base(x, mask), peak(x, mask))
    state = dict(base.state_dict())
    state.pop("heads.0.0.weight")
    with pytest.raises(ValueError, match="only the new"):
        ConstructPeakReg(flanks=flanks).load_base(state)


def fixture(tmp_path):
    rng = np.random.default_rng(9)
    ar = {
        "codes": rng.integers(0, 5, (4, 200), dtype=np.uint8),
        "lengths": np.full(4, 200, np.int32),
        "y": np.array(
            [[-0.1, 0.0, 0.2], [0.6, 0.7, 0.8], [2.5, 2.6, 3.0], [0.1, 0.2, 0.3]], np.float32
        ),
        "mask": np.ones((4, 3), bool),
        "sequence_hash": np.array(["a", "b", "c", "d"]),
        "locus_group": np.array(["a", "b", "c", "d"]),
    }
    scaler = LabelScaler().fit(ar["y"], ar["mask"])
    source = tmp_path / "base.pt"
    save_checkpoint(
        source,
        ConstructRegV2(flanks=["ACGT" * 75, "TGCA" * 75]),
        None,
        {"test_labels_used": False, "scaler": scaler.state_dict()},
    )
    config = {
        "source": str(source),
        "source_sha256": sha256_file(source),
        "device": "cpu",
        "seed": 11,
        "epochs": 2,
        "batch_size": 2,
        "base_lr": 3e-5,
        "peak_lr": 3e-4,
        "precision": "fp32",
        "save_steps": 1,
        "reference": {
            "mae": 100.0,
            "rmse": 100.0,
            "per_cell_mae": [100.0] * 3,
            "strata_mae": dict.fromkeys(["weak", "moderate", "strong"], 100.0),
        },
    }
    return config, {"train": ar, "validation": ar}


def test_mid_epoch_replay_restores_parameters_optimizer_rng_and_selection(tmp_path, monkeypatch):
    config, arrays = fixture(tmp_path)
    a = engine.refine(config, arrays, tmp_path / "direct", time.monotonic() + 180)
    original = engine.save_resume

    class Interrupted(Exception):
        pass

    def stop(*args):
        original(*args)
        raise Interrupted()

    monkeypatch.setattr(engine, "save_resume", stop)
    with pytest.raises(Interrupted):
        engine.refine(config, arrays, tmp_path / "resumed", time.monotonic() + 180)
    monkeypatch.setattr(engine, "save_resume", original)
    b = engine.refine(config, arrays, tmp_path / "resumed", time.monotonic() + 180)
    assert a["status"] == b["status"] == "COMPLETED" and b["steps"] == 4
    assert a["exports"]["raw"]["metric"] == b["exports"]["raw"]["metric"]
    assert a["exports"]["guarded"]["metric"] == b["exports"]["guarded"]["metric"]
    x = torch.load(tmp_path / "direct/resume.pt", weights_only=False)["model_state"]
    y = torch.load(tmp_path / "resumed/resume.pt", weights_only=False)["model_state"]
    assert all(torch.equal(x[k], y[k]) for k in x)
    assert not b["test_labels_opened"]


def test_short_deadline_does_not_claim_complete_model(tmp_path):
    config, arrays = fixture(tmp_path)
    report = engine.refine(config, arrays, tmp_path / "cut", time.monotonic())
    assert report["status"] == "INCOMPLETE" and report["steps"] == 0
    assert report["exports"]["guarded"]["epoch"] == 0


def test_source_hash_checked_before_checkpoint_deserialization(tmp_path, monkeypatch):
    config, _ = fixture(tmp_path)
    config["source_sha256"] = "0" * 64
    monkeypatch.setattr(
        torch,
        "load",
        lambda *args, **kwargs: pytest.fail("must not deserialize changed checkpoint"),
    )
    with pytest.raises(ValueError, match="pinned"):
        engine.initialize(config, torch.device("cpu"))


def test_batch_admission_uses_only_speed_memory_and_full_horizon():
    spec = importlib.util.spec_from_file_location(
        "peak_runner", "scripts/run_construct_peak_pool.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cases = [
        {
            "status": "PASS",
            "batch_size": 512,
            "examples_per_second": 5000.0,
            "peak_bytes": 8 * 1024**3,
            "mix_gradient_norm": 0.01,
        },
        {
            "status": "PASS",
            "batch_size": 1024,
            "examples_per_second": 6000.0,
            "peak_bytes": 15 * 1024**3,
            "mix_gradient_norm": 0.01,
        },
    ]
    result = module.choose_profile(cases, 627661, 6, 1200.0)
    assert (
        result["status"] == "PASS"
        and result["selected_batch_size"] == 1024
        and not result["horizon_cut"]
    )
    assert module.choose_profile(cases, 627661, 6, 100.0)["status"] == "NOT_ADMITTED"
