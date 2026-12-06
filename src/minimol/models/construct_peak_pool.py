"""Warm-startable peak-residual pooling without an external correction network."""

import torch
from torch import nn

from minimol.models.construct_reg_v2 import ConstructRegV2


class PeakResidualPool(nn.Module):
    def __init__(self, channels=256, bins=8):
        super().__init__()
        self.average = nn.AdaptiveAvgPool1d(bins)
        self.peak = nn.AdaptiveMaxPool1d(bins)
        self.mix = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        mean = self.average(x)
        spread = self.peak(x) - mean
        # Signed residual gain, not a probability or a convex pooling mixture.
        return mean + torch.tanh(self.mix)[None, :, None] * spread


class ConstructPeakReg(ConstructRegV2):
    def __init__(self, flanks=None):
        super().__init__(recipe="construct_2m", flanks=flanks)
        self.pool = PeakResidualPool(256, 8)
        self.parameter_count = sum(p.numel() for p in self.parameters())
        if self.parameter_count > 2_053_591:
            raise ValueError("half-Malinois parameter cap exceeded")

    def load_base(self, state):
        result = self.load_state_dict(state, strict=False)
        if set(result.missing_keys) != {"pool.mix"} or result.unexpected_keys:
            raise ValueError("only the new zero peak weights may be absent")
        with torch.no_grad():
            self.pool.mix.zero_()
