import time

import numpy as np
import pytest
import torch

from minimol.data.normalize import LabelScaler
from minimol.models.construct_reg_v2 import ConstructRegV2
from minimol.training import construct_loss_finish as engine
from minimol.training.checkpoint import save_checkpoint


def test_ema_time_constant_is_independent_of_batch_and_short_final_batch():
    assert engine.ema_decay(512) == pytest.approx(0.999**4)
    assert engine.ema_decay(128) ** 4 == pytest.approx(engine.ema_decay(512))
    assert engine.ema_decay(32) > engine.ema_decay(512)


@pytest.mark.parametrize("kind", ["measured_mse", "author_l1kl"])
def test_fast_finish_interruption_restores_all_states_and_best_export(tmp_path, monkeypatch, kind):
    rng = np.random.default_rng(9)
    ar = {
        "codes": rng.integers(0, 5, (4, 200), dtype=np.uint8),
        "lengths": np.full(4, 200, np.int32),
        "y": rng.normal(size=(4, 3)).astype(np.float32),
        "mask": np.ones((4, 3), bool),
        "sequence_hash": np.array(["a", "b", "c", "d"]),
        "locus_group": np.array(["a", "b", "c", "d"]),
    }
    scaler = LabelScaler().fit(ar["y"], ar["mask"])
    flanks = ["ACGT" * 75, "TGCA" * 75]
    source = tmp_path / "source.pt"
    save_checkpoint(
        source,
        ConstructRegV2(flanks=flanks),
        None,
        {"scaler": scaler.state_dict(), "test_labels_used": False},
    )
    config = {
        "objective": kind,
        "source": str(source),
        "flanks": flanks,
        "device": "cpu",
        "seed": 11,
        "epochs": 2,
        "batch_size": 2,
        "lr": 3e-5,
        "precision": "fp32",
        "save_steps": 1,
        "patience": 3,
        "reference": {
            "mae": 1.0,
            "per_cell_mae": [1.0] * 3,
            "strata_mae": dict.fromkeys(["weak", "moderate", "strong"], 1.0),
        },
        "validation_target": 0.0,
    }
    arrays = {"train": ar, "validation": ar}
    direct = tmp_path / "direct"
    a = engine.refine(config, arrays, direct, time.monotonic() + 180)
    original = engine.save_resume

    class Interrupted(Exception):
        pass

    def stop(*args):
        original(*args)
        raise Interrupted()

    resumed = tmp_path / "resumed"
    monkeypatch.setattr(engine, "save_resume", stop)
    with pytest.raises(Interrupted):
        engine.refine(config, arrays, resumed, time.monotonic() + 180)
    monkeypatch.setattr(engine, "save_resume", original)
    b = engine.refine(config, arrays, resumed, time.monotonic() + 180)
    assert a["best"] == b["best"] and b["steps"] == 4
    x = torch.load(direct / "resume.pt", weights_only=False)["model_state"]
    y = torch.load(resumed / "resume.pt", weights_only=False)["model_state"]
    assert all(torch.equal(x[k], y[k]) for k in x)
    assert b["best"]["mae"] <= b["initial"]["mae"]
    assert not b["test_opened"] and not b["three_seed_confirmation"]


def test_mse_and_author_loss_have_correct_units_reduction_and_gradients():
    from torch.nn import functional as F

    from minimol.training.construct_loss_objectives import objective

    mu = torch.tensor([[0.0, 1.0, 2.0], [2.0, -1.0, 0.5]], requires_grad=True)
    y = torch.tensor([[2.0, 0.0, 1.0], [1.0, -2.0, 3.0]])
    batch = {"y_raw": y, "y_mask": torch.ones_like(y, dtype=torch.bool)}
    assert torch.allclose(objective(mu, batch, "measured_mse"), F.mse_loss(mu, y))
    expected = (
        F.l1_loss(mu, y)
        + 5
        * F.kl_div(
            F.log_softmax(mu, -1), F.log_softmax(y, -1), log_target=True, reduction="batchmean"
        )
        / 3
    ) / 6
    actual = objective(mu, batch, "author_l1kl")
    assert torch.allclose(actual, expected)
    assert torch.allclose(
        torch.autograd.grad(actual, mu, retain_graph=True)[0], torch.autograd.grad(expected, mu)[0]
    )
    with pytest.raises(ValueError, match="unknown"):
        objective(mu, batch, "wrong")


@pytest.mark.parametrize("kind", ["measured_mse", "author_l1kl"])
def test_masked_nan_targets_do_not_contaminate_gradients(kind):
    from minimol.training.construct_loss_objectives import objective

    mu = torch.zeros(2, 3, requires_grad=True)
    batch = {
        "y_raw": torch.tensor([[1.0, float("nan"), 3.0], [1.0, 2.0, 3.0]]),
        "y_mask": torch.tensor([[True, False, True], [True, True, True]]),
    }
    loss = objective(mu, batch, kind)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(mu.grad).all()
    assert mu.grad[0, 1] == 0
