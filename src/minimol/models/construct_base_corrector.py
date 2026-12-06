"""Cheap source-output-only reference for evaluating donor feature utility."""

import copy

import torch
from torch import nn


class ConstructBaseCorrector(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = copy.deepcopy(base).requires_grad_(False).eval()
        self.correction = nn.Sequential(nn.Linear(3, 32), nn.GELU(), nn.Linear(32, 3))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)
        self.parameter_count = sum(p.numel() for p in self.parameters())

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def forward(self, x, pad_mask=None):
        with torch.no_grad():
            base = self.base(x, pad_mask)
        return base + self.correction(base)
