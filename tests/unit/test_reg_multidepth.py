import inspect

import pytest
import torch
from torch.nn import functional as F

from minimol.models.reg_expanded import ExpandedReg
from minimol.training.reg_multidepth import (
    LAYERS,
    MultiDepthReadout,
    capture,
    choose,
    mean_bins,
    statistics,
)
from minimol.training.reg_readout_probe import ResidualReadout


def test_relative_mean_bins_masking_and_empty_bin_behavior():
    x = torch.arange(5).float()[None, None]
    expected = torch.tensor([[[.5, 2., 3., 4.]]]).reshape(1, 4)
    assert torch.equal(mean_bins(x), expected)
    padded = F.pad(x, (0, 4), value=float('nan'))
    mask = torch.arange(9)[None] < 5
    assert torch.equal(mean_bins(padded, mask), expected)
    assert torch.equal(mean_bins(torch.tensor([[[3.]]])), torch.tensor([[3., 0., 0., 0.]]))
    with pytest.raises(ValueError):
        mean_bins(padded, torch.tensor([[True, False, True, False, False, False, False, False, False]]))


@pytest.mark.parametrize('kind', ['final', 'multi'])
def test_depth_capture_initial_parity_gradient_freeze_export_and_padding(kind):
    torch.manual_seed(91)
    source = ResidualReadout(ExpandedReg(), 'summary').eval()
    torch.nn.init.normal_(source.residual[-1].weight, std=.1)
    model = MultiDepthReadout(kind, source).train()
    assert model.source.training is False
    assert list(inspect.signature(model.forward).parameters) == ['x', 'pad_mask']
    x = F.one_hot(torch.randint(0, 5, (2, 25)), 5).permute(0, 2, 1).float()
    bank, base, _ = capture(source, x, None, LAYERS)
    assert bank.shape == (2, 1728)
    assert not torch.equal(bank[:, :576], bank[:, -576:])
    with torch.no_grad():
        assert torch.equal(model(x)[0], base)
    view = bank if kind == 'multi' else bank[:, -576:]
    model.correct(view, base).abs().mean().backward()
    assert all(p.grad is None for p in source.parameters())
    assert any(p.grad is not None for p in model.head.parameters())
    torch.nn.init.normal_(model.head[-1].weight, std=.01)
    with torch.no_grad():
        assert torch.allclose(model(x)[0], model.correct(view, base), atol=2e-6)
        padded = F.pad(x, (0, 7), value=100.)
        mask = torch.arange(32)[None].expand(2, -1) < 25
        assert torch.allclose(model(x)[0], model(padded, mask)[0], atol=3e-6)
    assert sum(p.numel() for p in model.parameters()) == (1930869 if kind == 'final' else 1930357)
    assert all(not source.primary.encoder.blocks[i]._forward_hooks for i in LAYERS)
    with pytest.raises(ValueError):
        model(x, torch.zeros(2, 25, dtype=torch.bool))
    assert all(not source.primary.encoder.blocks[i]._forward_hooks for i in LAYERS)


def metrics(mae=.4, strong=.84):
    return {'mae': mae, 'per_cell_mae': [mae]*3,
            'strata_mae': {'weak': .24, 'moderate': .38, 'strong': strong}}


def test_statistics_and_selection_do_not_force_multidepth_promotion():
    train = {'bank': torch.randn(30, 1728)}
    mean, std = statistics(train)
    assert torch.equal(mean, train['bank'].mean(0))
    assert bool((std >= 1e-3).all())
    cis = {'final_source': [-.02, -.01], 'multi_source': [-.03, -.02], 'multi_final': [-.02, -.01]}
    assert choose(metrics(), metrics(), metrics(), cis) is None
    assert choose(metrics(.39, .80), metrics(.389, .80), metrics(), cis) == 'final'
    assert choose(metrics(.39, .80), metrics(.38, .79), metrics(), cis) == 'multi'
    assert choose(metrics(.39, .80), metrics(.38, .84), metrics(), cis) == 'final'
