import numpy as np
import pytest
import torch

from minimol.megascale_cv import combine, folds, residual_network, select


def test_fold_components_are_kept_and_non_train_rejected():
    lock = dict(
        roles={**{f"r{i}": "train" for i in range(12)}, "v": "validation", "t": "test"},
        fresh_components=[["r0", "r1"]] + [[f"r{i}"] for i in range(2, 12)] + [["v"], ["t"]],
    )
    admitted = {f"r{i}" for i in range(12)}
    split = folds(lock, admitted)
    assert split["r0"] == split["r1"]
    assert set(split) == admitted and set(split.values()) == set(range(5))
    assert split == folds(lock, list(reversed(sorted(admitted))))
    with pytest.raises(ValueError, match="TRAIN"):
        folds(lock, admitted | {"v"})
    lock["fresh_components"].append(["r0"])
    with pytest.raises(ValueError, match="duplicate"):
        folds(lock, admitted)


def test_zero_initial_residual_and_additive_mask_invariance():
    model = residual_network().eval()
    assert sum(p.numel() for p in model.parameters()) == 13825
    x = torch.rand(3, 2, 182)
    mask = torch.tensor([[0.0, 0.0], [1, 0], [1, 1]])
    with torch.inference_mode():
        assert torch.count_nonzero(model(x, mask)) == 0
    model.site[-1].bias.data.fill_(1)
    with torch.inference_mode():
        torch.testing.assert_close(model(x, mask), torch.tensor([0.0, 1.0, 2.0]))
        torch.testing.assert_close(model(x.flip(1), mask.flip(1)), model(x, mask))


def test_fixed_shrink_combination():
    np.testing.assert_array_equal(combine([1, 2], [4, -4], 0.25), [2, 1])
    with pytest.raises(ValueError):
        combine([1], [1], 0.75)
    with pytest.raises(ValueError):
        combine([1], [np.nan], 0.1)


def score(mae, rho=0.6, reference=None):
    return dict(
        component_macro_mae=mae,
        component_macro_spearman=rho,
        reference=dict(macro_mae=mae if reference is None else reference),
    )


def test_selection_majority_and_metric_guards_not_lucky_fold():
    reports = dict(ridge10=score(0.7), ridge100=score(0.69), residual01=score(0.68))
    good = dict(reports)
    bad = dict(reports)
    bad["residual01"] = score(0.8)
    assert select(reports, [good] * 3 + [bad] * 2) == "residual01"
    assert select(reports, [good] * 2 + [bad] * 3) == "ridge100"
    reports["ridge100"] = score(0.69, rho=0.5)
    reports["residual01"] = score(0.68, reference=0.9)
    assert select(reports, [good] * 5) == "ridge10"


def test_final_fit_can_persist_weights_without_validation_inputs(tmp_path, monkeypatch):
    import time
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    from train_megascale_cv_v1 import neural_fit

    monkeypatch.setattr(torch.Tensor, "cuda", lambda self: self)
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda self: self)
    original_randint = torch.randint

    def randint(*args, **kwargs):
        kwargs["device"] = "cpu"
        return original_randint(*args, **kwargs)

    monkeypatch.setattr(torch, "randint", randint)
    train = dict(
        site=np.ones((4, 2, 182), np.float32),
        mask=np.ones((4, 2), np.float32),
        y=np.array([0.0, 1.0, 2.0, 3.0]),
    )
    empty = dict(site=train["site"][:0], mask=train["mask"][:0])
    result, scale = neural_fit(
        train,
        empty,
        np.zeros(4),
        np.ones(4, np.float32),
        dict(seeds=[11], updates=1, batch=2, learning_rate=0.0003, wall_seconds=30),
        tmp_path,
        time.monotonic(),
    )
    assert result.shape == (0,) and scale > 0
    assert (tmp_path / "residual_seed11.pt").exists()
