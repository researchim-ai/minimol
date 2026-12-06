import copy

import pytest
import torch
from torch import nn

from minimol.models.activation_lowrank import LowRankAffine
from minimol.training.lowrank_dual_tail import configure


def model():
    m = nn.Module()
    m.construct = nn.Linear(4, 3)
    m.expanded = nn.Module()
    m.expanded.primary = nn.Module()
    m.expanded.primary.encoder = nn.Module()
    enc = m.expanded.primary.encoder
    enc.stem = nn.Linear(4, 4)
    cached = nn.Module()
    cached.mix = LowRankAffine(4, 6, 2, True)
    cached.output = LowRankAffine(3, 4, 2, True)
    cached.norm = nn.GroupNorm(1, 4)
    cached.narrow = nn.Conv1d(4, 4, 3, padding=1)
    enc.blocks = nn.ModuleList([cached, nn.Linear(4, 4)])
    enc.pool = nn.Linear(4, 4)
    enc.combine = nn.Linear(4, 4)
    m.expanded.primary.head = nn.Linear(4, 3)
    m.expanded.residual = nn.Linear(4, 3)
    return m


def test_full_uncached_tail_updates_but_cached_inputs_and_construct_do_not():
    m = model()
    before = copy.deepcopy(m.state_dict())
    names, params = configure(m, 0)
    expected = set(names)
    assert all(
        not name.startswith(("construct.", "expanded.primary.encoder.stem.")) for name in names
    )
    assert not m.expanded.primary.encoder.blocks[0].norm.weight.requires_grad
    assert not m.expanded.primary.encoder.blocks[0].narrow.weight.requires_grad
    assert m.expanded.primary.encoder.blocks[1].weight.requires_grad
    assert m.expanded.primary.encoder.pool.weight.requires_grad
    assert m.expanded.primary.head.weight.requires_grad
    assert m.expanded.residual.weight.requires_grad
    optimizer = torch.optim.SGD(params, lr=0.01)
    sum((p.square() + p).sum() for p in params).backward()
    optimizer.step()
    for name, value in m.state_dict().items():
        assert torch.equal(value, before[name]) == (name not in expected)
    assert not m.training
    with pytest.raises(ValueError, match="suffix"):
        configure(m, 1)
