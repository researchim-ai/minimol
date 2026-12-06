import numpy as np
import pytest
import torch

from minimol.tracking import sha256_file
from minimol.training.construct_reg_train import ActiveExposureDataset, learning_rate
from minimol.training.reg_array_train import forward_batch, make_loader
from minimol.training.reg_independent_encoder import admit, fresh_model, measured_loss


def arrays():
    rng = np.random.default_rng(3)
    return dict(
        codes=rng.integers(0, 5, (4, 200), dtype=np.uint8),
        lengths=np.array([200, 73, 150, 200]),
        y=np.array([[0.0, 0.2, 0.1], [0.7, 0.2, 0.1], [0.3, 0.1, 0.1], [0.1, 0.2, 0.9]]),
        mask=np.ones((4, 3), bool),
    )


def context(path, value):
    left, right = torch.zeros(5, 300), torch.zeros(5, 300)
    left[0] = 1
    right[3] = 1
    torch.save(
        dict(
            model_state={
                "construct.left": left,
                "construct.right": right,
                "construct.stem.0.weight": torch.full((128, 6, 19), value),
            }
        ),
        path,
    )


def test_fresh_weights_ignore_all_learned_tensors_in_context_file(tmp_path):
    ar = arrays()
    p = tmp_path / "context.pt"
    context(p, 42.0)
    config = dict(assay_context_checkpoint=str(p), assay_context_sha256=sha256_file(p), seed=29)
    a, scaler = fresh_model(config, ar, torch.device("cpu"))
    context(p, -17.0)
    config["assay_context_sha256"] = sha256_file(p)
    b, _ = fresh_model(config, ar, torch.device("cpu"))
    assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())
    assert not torch.equal(a.stem[0].weight, torch.full_like(a.stem[0].weight, 42.0))
    batch = next(iter(make_loader(ar, scaler, batch_size=4)))
    a.train()
    loss = measured_loss(forward_batch(a, batch), batch)
    loss.backward()
    assert a.stem[0].weight.grad.norm() > 0
    for head, mean in zip(a.heads, ar["y"].mean(0), strict=True):
        assert float(head[-1].bias.detach()) == pytest.approx(mean)


def test_unique_rows_and_declared_active_repetitions_are_preserved(tmp_path):
    ar = arrays()
    p = tmp_path / "context.pt"
    context(p, 0.0)
    _, scaler = fresh_model(
        dict(assay_context_checkpoint=str(p), assay_context_sha256=sha256_file(p), seed=29),
        ar,
        torch.device("cpu"),
    )
    ds = ActiveExposureDataset(ar, scaler)
    assert len(ds) == 6
    np.testing.assert_array_equal(np.bincount(ds.ids), [1, 2, 1, 2])
    assert learning_rate(0, 10, 60, 0.0006) == pytest.approx(0.00006)
    assert learning_rate(9, 10, 60, 0.0006) == pytest.approx(0.0006)
    assert learning_rate(599, 10, 60, 0.0006) == pytest.approx(0.0)


def test_admission_never_shortens_the_declared_full_horizon():
    config = dict(epochs=60, minimum_epochs=16, patience=12, memory_cap_gib=22)
    cases = [
        dict(
            status="PASS",
            batch_size=512,
            mean_update_seconds=0.05,
            examples_per_second=10240,
            peak_bytes=12 * 1024**3,
        )
    ]
    yes = admit(cases, 932106, 6.0, config, 10800)
    assert yes["status"] == "PASS" and yes["maximum_epochs"] == 60 and not yes["horizon_cut"]
    assert admit(cases, 932106, 6.0, config, 1800)["status"] == "NOT_ADMITTED"
