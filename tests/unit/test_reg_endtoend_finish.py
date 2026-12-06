import copy

import torch
from torch.nn import functional as F

from minimol.models.reg_expanded import ExpandedReg
from minimol.training.reg_endtoend_finish import FullPointReg, choose
from minimol.training.reg_readout_probe import ResidualReadout


def test_full_mean_path_updates_encoder_and_both_heads_but_not_scale_weights():
    torch.manual_seed(16)
    reference = ResidualReadout(ExpandedReg(), 'summary').eval()
    torch.nn.init.normal_(reference.primary.head.out.weight, std=.1)
    torch.nn.init.normal_(reference.residual[-1].weight, std=.1)
    model = FullPointReg().train()
    model.load_state_dict(reference.state_dict())
    assert not model.primary.training  # dropout-off does not disable parameter gradients
    assert sum(p.numel() for p in model.parameters()) == 1819506
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 1798049
    x = F.one_hot(torch.randint(0, 5, (2, 25)), 5).permute(0, 2, 1).float()
    with torch.no_grad():
        for actual, old in zip(model(x), reference(x), strict=True):
            torch.testing.assert_close(actual, old, atol=3e-6, rtol=3e-6)
    old_stem = model.primary.encoder.stem.conv.weight.detach().clone()
    old_scale = copy.deepcopy(model.primary.scale_head.state_dict())
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    (model(x)[0]-torch.randn(2, 3)).abs().mean().backward()
    for module in [model.primary.encoder.stem, model.primary.encoder.blocks[-1], model.primary.head, model.residual]:
        assert any(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in module.parameters())
    assert all(p.grad is None for p in model.primary.scale_head.parameters())
    optimizer.step()
    assert not torch.equal(old_stem, model.primary.encoder.stem.conv.weight)
    assert all(torch.equal(value, model.primary.scale_head.state_dict()[key]) for key, value in old_scale.items())


def metric(mae=.4, strong=.84):
    return {'mae': mae, 'per_cell_mae': [mae]*3,
            'strata_mae': {'weak': .24, 'moderate': .38, 'strong': strong}}


def test_transfer_gain_requires_beating_matched_finetuned_control():
    cis = {'none_source': [-.02, -.01], 'sharpr_source': [-.03, -.02], 'sharpr_none': [-.01, -.005]}
    assert choose(metric(), metric(), metric(), cis) is None
    assert choose(metric(.39, .80), metric(.389, .80), metric(), cis) == 'none'
    assert choose(metric(.39, .80), metric(.38, .79), metric(), cis) == 'sharpr'
    assert choose(metric(.39, .80), metric(.38, .84), metric(), cis) == 'none'
