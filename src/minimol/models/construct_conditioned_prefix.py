"""Prepared next hypothesis: condition donor correction on the base prediction."""

import copy

import torch
from torch import nn


class ConditionedConstructPrefixReg(nn.Module):
    def __init__(self, prefix):
        super().__init__()
        self.prefix = copy.deepcopy(prefix)
        self.context = nn.Linear(3, 32, bias=False)
        nn.init.zeros_(self.context.weight)
        self.parameter_count = sum(p.numel() for p in self.parameters())
        if self.parameter_count > 2_053_591:
            raise ValueError("half-Malinois deployment cap exceeded")

    def forward(self, x, pad_mask=None):
        with torch.no_grad():
            base = self.prefix.base(x, pad_mask)
            features = self.prefix.prefix_features(x, pad_mask)
        hidden = self.prefix.correction[0](features) + self.context(base)
        residual = self.prefix.correction[2](self.prefix.correction[1](hidden))
        return base + residual
