import copy

import pytest
import torch
from torch.nn import functional as F

from minimol.models.reg_expanded import ExpandedReg
from minimol.training.reg_readout_probe import ResidualReadout


@pytest.mark.parametrize('basis', ['summary', 'bins'])
def test_probe_identity_frozen_encoder_and_real_forward_after_update(basis):
    torch.manual_seed(9)
    primary = ExpandedReg().eval()
    torch.nn.init.normal_(primary.head.out.weight, std=.1)
    probe = ResidualReadout(primary, basis).train()
    assert probe.primary.training is False
    x = F.one_hot(torch.randint(0, 5, (3, 25)), 5).permute(0, 2, 1).float()
    with torch.no_grad():
        expected = primary(x)[0]
    assert torch.equal(probe(x)[0], expected)
    old = copy.deepcopy(primary.state_dict())
    optimizer = torch.optim.AdamW(probe.residual.parameters(), lr=.001)
    target = torch.randn(3, 3)
    (probe(x)[0]-target).abs().mean().backward()
    assert all(p.grad is None for p in primary.parameters())
    optimizer.step()
    assert all(torch.equal(v, primary.state_dict()[k]) for k, v in old.items())
    padded = F.pad(x, (0, 7), value=3.)
    mask = torch.arange(32)[None, :].expand(3, -1) < 25
    with torch.no_grad():
        assert torch.allclose(probe.eval()(x)[0], probe(padded, mask)[0], atol=2e-6)
    assert len(primary.encoder.combine._forward_pre_hooks) == 0
    assert sum(p.numel() for p in probe.parameters()) < 2_000_000
