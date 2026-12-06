import copy

import pytest
import torch
from torch import nn

from minimol.models.construct_reg_v2 import ConstructRegV2
from minimol.models.own_reg_ensemble import OwnRegEnsemble
from minimol.reg_joint_rc_runtime import JointRCEnsemble


class Other(nn.Module):
    def __init__(self):
        super().__init__()
        self.mean = nn.Linear(5, 3)

    def forward(self, x, pad_mask=None):
        if pad_mask is not None:
            x = x.masked_fill(~pad_mask[:, None], 0)
        return self.mean(x.mean(-1))


def source():
    torch.manual_seed(3)
    return OwnRegEnsemble(ConstructRegV2(flanks=["ACGT" * 75, "TGCA" * 75]), Other()).eval()


def test_joint_rc_preserves_actual_lengths_parameters_outputs_and_gradients():
    base = source()
    other = copy.deepcopy(base)
    joint = JointRCEnsemble(other).eval()
    x = torch.nn.functional.one_hot(torch.randint(0, 5, (2, 200)), 5).transpose(1, 2).float()
    mask = torch.arange(200)[None] < torch.tensor([200, 103])[:, None]
    expected = base(x, mask)
    actual = joint(x, mask)
    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-7)
    expected.square().mean().backward()
    actual.square().mean().backward()
    assert joint.parameter_count == base.parameter_count
    for a, b in zip(base.parameters(), other.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        if a.grad is not None:
            torch.testing.assert_close(a.grad, b.grad, rtol=1e-4, atol=1e-7)


def test_joint_execution_rejects_training_or_mixed_bn_modes():
    model = JointRCEnsemble(source())
    x = torch.zeros(1, 5, 20)
    with pytest.raises(ValueError, match="eval"):
        model(x)
    model.eval()
    model.base.construct.stem[1].train()
    with pytest.raises(ValueError, match="eval"):
        model(x)
