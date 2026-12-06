import copy

import pytest
import torch
from torch.nn import functional as F

from minimol.models.reg_expanded import ExpandedReg
from minimol.training.reg_readout_probe import ResidualReadout
from minimol.training.reg_selective_finish import SelectiveReadout, choose


@pytest.mark.parametrize('mode', ['control', 'tail'])
def test_forward_compatibility_padding_and_declared_gradients(mode):
    torch.manual_seed(18)
    old = ResidualReadout(ExpandedReg(), 'summary').eval()
    torch.nn.init.normal_(old.primary.head.out.weight, std=.1)
    torch.nn.init.normal_(old.residual[-1].weight, std=.1)
    model = SelectiveReadout(mode=mode).train()
    model.load_state_dict(old.state_dict())
    assert model.primary.training is False
    x = F.one_hot(torch.randint(0, 5, (2, 25)), 5).permute(0, 2, 1).float()
    with torch.no_grad():
        for a, b in zip(model(x), old(x), strict=True):
            torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-6)
    padded = F.pad(x, (0, 7), value=10.)
    mask = torch.arange(32)[None, :].expand(2, -1) < 25
    with torch.no_grad():
        assert torch.allclose(model(x)[0], model(padded, mask)[0], atol=2e-6)
    prefix = copy.deepcopy(model.primary.encoder.stem.state_dict())
    (model(x)[0]-torch.randn(2, 3)).abs().mean().backward()
    assert all(p.grad is None for p in model.primary.encoder.stem.parameters())
    assert all(p.grad is None for p in model.primary.head.parameters())
    assert all(p.grad is None for p in model.primary.scale_head.parameters())
    assert any(p.grad is not None for p in model.residual.parameters())
    assert any(p.grad is not None for p in model.primary.encoder.blocks[-1].parameters()) == (mode == 'tail')
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    optimizer.step()
    assert all(torch.equal(v, model.primary.encoder.stem.state_dict()[k]) for k, v in prefix.items())
    assert sum(p.numel() for p in model.parameters()) == 1819506


def test_selection_preserves_source_or_promotes_control_instead_of_forcing_tail():
    baseline = {'mae': .4, 'per_cell_mae': [.4]*3}
    control = {'source': baseline, 'best': {'mae': .399, 'per_cell_mae': [.399]*3}}
    tail = {'source': baseline, 'best': {'mae': .399, 'per_cell_mae': [.399]*3}}
    assert choose(control, tail, [-.002, -.001], [-.002, -.001], [-.001, .001]) is None
    control['best'] = {'mae': .39, 'per_cell_mae': [.39]*3}
    assert choose(control, tail, [-.02, -.01], [-.002, -.001], [0., .01]) == 'control'
    tail['best'] = {'mae': .38, 'per_cell_mae': [.38]*3}
    assert choose(control, tail, [-.02, -.01], [-.03, -.02], [-.02, -.01]) == 'tail'
    tail['best']['per_cell_mae'][0] = .42
    assert choose(control, tail, [-.02, -.01], [-.03, -.02], [-.02, -.01]) == 'control'
