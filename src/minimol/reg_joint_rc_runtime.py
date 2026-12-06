"""Opt-in joint construct/RC execution with unchanged regulatory-model weights."""

import torch
from torch import nn

from minimol.reg_lowrank_runtime import load_lowrank


class JointRCEnsemble(nn.Module):
    """Same three-view mean, using one concatenated construct encoder call.

    Do not serialize this wrapper as a new trained checkpoint. Keep the original
    lowrank checkpoint and apply this execution strategy after loading it.
    """

    def __init__(self, base):
        super().__init__()
        self.base = base
        self.parameter_count = sum(p.numel() for p in base.parameters())

    def forward(self, x, pad_mask=None):
        construct = self.base.construct
        if self.training or self.base.training or any(m.training for m in construct.modules()):
            raise ValueError(
                "joint RC requires eval normalization/dropout on all construct modules"
            )
        full = construct.construct(x, pad_mask)
        n = len(full)
        prediction = construct.forward_construct(
            torch.cat([full, construct.reverse_construct(full)], dim=0)
        )
        a = (prediction[:n] + prediction[n:]) * 0.5
        b = self.base.expanded(x, pad_mask)
        if isinstance(b, tuple):
            b = b[0]
        return (a + b) * 0.5


def load_joint_rc(path, expected_sha256, device="cpu"):
    base, metadata = load_lowrank(path, expected_sha256, device)
    return JointRCEnsemble(base).eval(), metadata
