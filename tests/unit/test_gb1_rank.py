import numpy as np
import pytest
import torch

from minimol.research_gb1_rank import RECIPES, RankNet, infer, objective


@pytest.mark.parametrize("recipe", RECIPES)
def test_rank_models_are_small_positive_and_permutation_equivariant(recipe):
    torch.manual_seed(11)
    model = RankNet(recipe).eval()
    codes = torch.tensor([[0, 1, 2, 3], [3, 2, 1, 0]])
    with torch.no_grad():
        a = model(codes)
        b = model(codes.flip(0))
    torch.testing.assert_close(a, b.flip(0), atol=1e-6, rtol=1e-6)
    assert 19000 <= sum(p.numel() for p in model.parameters()) <= 100000
    assert np.isfinite(infer(model, codes)).all()
    assert (infer(model, codes) >= 0).all()


def test_rank_loss_rewards_order_and_handles_ties_without_nan():
    target = torch.tensor([0., 2.])
    good = objective(torch.tensor([-2., 2.]), target, "mlp_log_rank", 1.)
    bad = objective(torch.tensor([2., -2.]), target, "mlp_log_rank", 1.)
    assert good < bad
    raw = torch.zeros(4, requires_grad=True)
    value = objective(raw, torch.zeros(4), "factor_log_rank", 1.)
    value.backward()
    assert torch.isfinite(value)
    assert torch.isfinite(raw.grad).all()
