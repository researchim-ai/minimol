"""Compact two-path predictor preserving a fitted base and trained donor motifs."""

import copy

import torch
from torch import nn


class ConstructPrefixReg(nn.Module):
    def __init__(self, base, donor_encoder):
        super().__init__()
        self.base = base.requires_grad_(False).eval()
        self.stem = copy.deepcopy(donor_encoder.stem).requires_grad_(False).eval()
        self.block = copy.deepcopy(donor_encoder.blocks[0]).requires_grad_(False).eval()
        self.pool = copy.deepcopy(donor_encoder.pool).requires_grad_(False).eval()
        self.correction = nn.Sequential(nn.Linear(576, 32), nn.GELU(), nn.Linear(32, 3))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)
        self.parameter_count = sum(p.numel() for p in self.parameters())
        if self.parameter_count > 2_053_591:
            raise ValueError("all inference parameters must fit half-Malinois cap")

    def train(self, mode=True):
        super().train(mode)
        for part in [self.base, self.stem, self.block, self.pool]:
            part.eval()
        return self

    @torch.no_grad()
    def prefix_features(self, x, pad_mask=None):
        if x.ndim != 3 or x.shape[1] != 5 or not 1 <= x.shape[2] <= 200:
            raise ValueError("five-channel inserts of length1..200 required")
        valid = (
            torch.ones(len(x), x.shape[-1], device=x.device, dtype=torch.bool)
            if pad_mask is None
            else pad_mask.bool()
        )
        if valid.shape != (len(x), x.shape[-1]):
            raise ValueError("matching mask shape required")
        lengths = valid.sum(-1)
        if bool((lengths < 1).any()) or not torch.equal(
            valid, torch.arange(x.shape[-1], device=x.device)[None] < lengths[:, None]
        ):
            raise ValueError("nonempty right-contiguous mask required")
        hidden = self.block(self.stem(x.masked_fill(~valid[:, None], 0.0), pad_mask), pad_mask)
        bins = torch.div(
            torch.arange(x.shape[-1], device=x.device)[None] * 4,
            lengths[:, None],
            rounding_mode="floor",
        ).clamp(max=3)
        features = []
        for i in range(4):
            mask = valid & (bins == i)
            pooled = torch.nan_to_num(self.pool(hidden, mask), nan=0.0)
            features.append(pooled.masked_fill(~mask.any(-1)[:, None], 0.0))
        return torch.cat(features, -1)

    def forward(self, x, pad_mask=None):
        with torch.no_grad():
            baseline = self.base(x, pad_mask)
            features = self.prefix_features(x, pad_mask)
        return baseline + self.correction(features)
