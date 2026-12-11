import numpy as np
import pytest
import torch

from minimol.gene_context_model import GeneContext, sixmer_ids
from minimol.gene_warmup_model import GeneWarmup


def test_sixmer_mapping_unknowns_and_incomplete_tokens():
    codes = torch.tensor([[0, 0, 0, 0, 0, 0, 3, 3, 3, 3, 3, 3, 1, 2, 4, 0, 1, 2, 0, 0]])
    assert sixmer_ids(codes).tolist() == [[0, 4095, 4096, 4096]]
    assert sixmer_ids(torch.tensor([[0, 1, 2, 3, 0, 1]])).item() == 433
    with pytest.raises(ValueError):
        sixmer_ids(torch.zeros((1, 0), dtype=torch.long))


def test_zero_branch_preserves_parent_exactly_and_learns_after_first_update():
    torch.set_num_threads(2)
    torch.manual_seed(8)
    parent, model = GeneWarmup().eval(), GeneContext().eval()
    model.load_parent(parent.state_dict())
    codes = torch.randint(0, 5, (2, 256))
    with torch.no_grad():
        torch.testing.assert_close(model(codes), parent(codes), atol=0, rtol=0)
    assert sum(p.numel() for p in model.parameters()) < 5000000
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    target = torch.tensor(np.random.default_rng(42).normal(size=(2, 2, 256)), dtype=torch.float32)
    for _ in range(2):
        optimizer.zero_grad()
        (model(codes) - target).square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        optimizer.step()
    assert model.token_embedding.weight.grad.abs().sum() > 0
    assert model.recurrent.weight_ih_l0.grad.abs().sum() > 0
    assert model.recurrent.weight_ih_l0_reverse.grad.abs().sum() > 0
    groups = model.parameter_groups(1e-4, 1e-3)
    assert sum(len(g["params"]) for g in groups) == len(list(model.parameters()))
    with pytest.raises(ValueError, match="parent"):
        model.load_parent({})


def test_correction_restores_each_strand_and_each_base_slot():
    torch.set_num_threads(2)
    model = GeneContext().eval()
    with torch.no_grad():
        model.token_head.bias.copy_(torch.arange(12))
        out = model.correction(torch.zeros((1, 16), dtype=torch.long))
    assert out.shape == (1, 2, 16)
    assert out[0, 0].tolist() == [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3]
    assert out[0, 1].tolist() == [6, 7, 8, 9, 10, 11, 6, 7, 8, 9, 10, 11, 6, 7, 8, 9]
