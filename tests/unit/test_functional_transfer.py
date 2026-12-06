import copy

import torch
from torch.nn import functional as F

from minimol.models.reg_expanded import ExpandedReg
from minimol.training.reg_functional_transfer import AuxiliaryEncoder, guard, select
from minimol.training.reg_readout_probe import ResidualReadout


def test_auxiliary_representation_learns_without_mutating_primary_heads():
    source = ResidualReadout(ExpandedReg(), 'summary').requires_grad_(False).eval()
    old_head = copy.deepcopy(source.residual.state_dict())
    old_encoder = copy.deepcopy(source.primary.encoder.state_dict())
    module = AuxiliaryEncoder(source.primary.encoder, 4).train()
    optimizer = torch.optim.AdamW(module.parameters(), lr=1e-4)
    x = F.one_hot(torch.randint(0, 5, (2, 30)), 5).permute(0, 2, 1).float()
    loss = F.huber_loss(module(x), torch.randn(2, 4))
    loss.backward()
    assert any(p.grad is not None for p in source.primary.encoder.parameters())
    assert all(p.grad is None for p in source.residual.parameters())
    optimizer.step()
    assert any(not torch.equal(v, source.primary.encoder.state_dict()[k]) for k, v in old_encoder.items())
    assert all(torch.equal(v, source.residual.state_dict()[k]) for k, v in old_head.items())


def metrics(mae=.4, strong=.84):
    return {'mae': mae, 'per_cell_mae': [mae]*3,
            'strata_mae': {'weak': .24, 'moderate': .38, 'strong': strong}}


def test_transfer_only_promoted_if_better_than_extra_update_control():
    baseline = metrics()
    reports = {k: {'best': metrics()} for k in ['none', 'gosai', 'sharpr']}
    assert select(reports, baseline) is None
    reports['gosai']['best'] = metrics(.39, .80)
    reports['sharpr']['best'] = metrics(.389, .80)
    assert select(reports, baseline) == 'gosai'
    reports['sharpr']['best'] = metrics(.38, .79)
    assert select(reports, baseline) == 'sharpr'
    assert not guard(metrics(.38, .84), baseline)
