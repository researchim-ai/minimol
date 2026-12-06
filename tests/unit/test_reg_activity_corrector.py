import inspect

import pytest
import torch
from torch.nn import functional as F

from minimol.models.reg_expanded import ExpandedReg
from minimol.training.reg_activity_corrector import (
    ActivityCorrector,
    choose,
    objective,
    source_guard,
    train_statistics,
)
from minimol.training.reg_readout_probe import ResidualReadout


def source():
    base = ResidualReadout(ExpandedReg(), 'summary').eval()
    torch.nn.init.normal_(base.residual[-1].weight, std=.1)
    return base


@pytest.mark.parametrize('kind', ['plain', 'gated'])
def test_initial_identity_frozen_source_and_label_free_inference(kind):
    model = ActivityCorrector(kind, source()).train()
    assert not model.source.training
    assert list(inspect.signature(model.forward).parameters) == ['x', 'pad_mask']
    x = F.one_hot(torch.randint(0, 5, (2, 25)), 5).permute(0, 2, 1).float()
    with torch.no_grad():
        actual, scale = model(x)
        baseline, source_scale = model.source(x)
        assert torch.equal(actual, baseline) and torch.equal(scale, source_scale)
    raw = torch.randn(4, 147)
    y = torch.randn(4, 3)
    if kind == 'gated':
        y[0] = 4.
    objective(model, raw, y).backward()
    assert all(p.grad is None for p in model.source.parameters())
    assert any(p.grad is not None for p in model.expert.parameters())
    if model.gate is not None:
        assert any(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in model.gate.parameters())
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == (19331 if kind == 'plain' else 19334)
    # Nonzero learned correction must also respect padding.
    torch.nn.init.normal_(model.expert[-1].weight, std=.01)
    padded = F.pad(x, (0, 7), value=5.)
    mask = torch.arange(32)[None, :].expand(2, -1) < 25
    with torch.no_grad():
        assert torch.allclose(model.eval()(x)[0], model(padded, mask)[0], atol=2e-6)


def test_statistics_use_only_supplied_train_matrix_and_no_hidden_data():
    f = torch.arange(8*147).reshape(8, 147).float()
    y = torch.tensor([[0., 3., 4.]]*4+[[3., 0., 4.]]*4)
    mean, std, prior = train_statistics(f, y)
    assert torch.equal(mean, f.mean(0))
    assert torch.equal(prior[:2], torch.tensor([.5, .5]))
    assert bool((std >= 1e-3).all()) and prior[2] < 1


def scores(mae=.4, weak=.25, moderate=.38, strong=.84):
    return {'mae': mae, 'per_cell_mae': [mae]*3,
            'strata_mae': {'weak': weak, 'moderate': moderate, 'strong': strong}}


def test_quality_guard_rejects_trading_weak_quality_for_strong_or_mean_only_gain():
    baseline = scores()
    assert not source_guard(scores(.39, weak=.26, strong=.80), baseline)
    assert not source_guard(scores(.39, strong=.84), baseline)
    assert source_guard(scores(.39, strong=.80), baseline)
    cis = {'plain_source': [-.02, -.01], 'gated_source': [-.02, -.01], 'gated_plain': [-.02, -.01]}
    assert choose(scores(.39, strong=.80), scores(.38, strong=.79), baseline, cis) == 'gated'
    assert choose(scores(.39, strong=.80), scores(.38, weak=.26, strong=.79), baseline, cis) == 'plain'
    assert choose(scores(), scores(), baseline, cis) is None
