import copy

import pytest
import torch
from torch import nn

from minimol.models.activation_lowrank import LowRankAffine
from minimol.training.lowrank_dual_teacher import configure, fixed_target


def test_fixed_target_has_no_label_input_or_teacher_gradient():
    a = torch.tensor([[1.0, 2.0, 3.0]], requires_grad=True)
    b = torch.tensor([[3.0, 4.0, 5.0]], requires_grad=True)
    out = fixed_target(a, b)
    torch.testing.assert_close(out, torch.tensor([[2.0, 3.0, 4.0]]))
    assert not out.requires_grad
    with pytest.raises(ValueError, match="matching"):
        fixed_target(a, b[:, :2])
    with pytest.raises(ValueError, match="finite"):
        fixed_target(a, b * float("nan"))


def test_both_affines_update_and_all_other_weights_remain_frozen():
    torch.manual_seed(4)
    block = nn.ModuleDict(
        {"mix": LowRankAffine(4, 6, 2, True), "output": LowRankAffine(3, 4, 2, True)}
    )
    model = nn.Module()
    model.expanded = nn.Module()
    model.expanded.primary = nn.Module()
    model.expanded.primary.encoder = nn.Module()
    model.expanded.primary.encoder.blocks = nn.ModuleList([block])
    model.frozen = nn.Linear(4, 3)
    before = copy.deepcopy(model.state_dict())
    names, params = configure(model, 0)
    assert len(names) == 6 and not model.training
    optimizer = torch.optim.SGD(params, lr=0.1)
    loss = sum((p.square() + p).sum() for p in model.parameters())
    loss.backward()
    optimizer.step()
    for name, p in model.state_dict().items():
        assert torch.equal(p, before[name]) == name.startswith("frozen.")
    assert model.frozen.weight.grad is None
