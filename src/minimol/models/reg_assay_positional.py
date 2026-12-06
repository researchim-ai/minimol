"""Assay-specific positional readout retaining eight bins until the assay head."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from minimol.models.reg_supervised_r2 import reverse_valid_sequence
from minimol.models.tiny_screen import _GlobalEncoder


class AssayPositionalReg(nn.Module):
    def __init__(self, recipe='assay_positional_rc', n_assays=3, channels=160, bins=8, projection=96):
        super().__init__()
        if recipe not in {'assay_positional', 'assay_positional_rc'}:
            raise ValueError('unknown assay positional recipe')
        if channels % 8 or channels < 8 or bins < 1 or projection < 1 or n_assays < 1:
            raise ValueError('invalid readout dimensions')
        self.recipe, self.bins, self.channels = recipe, bins, channels
        self.encoder = _GlobalEncoder(channels, 6, .1)
        del self.encoder.pool  # The new readout owns pooling; no unused trainable parameters.
        self.query = nn.Parameter(torch.zeros(n_assays, channels))
        self.project = nn.Linear(bins*channels, projection)
        self.assay_embedding = nn.Embedding(n_assays, projection)
        self.head = nn.Sequential(nn.GELU(), nn.LayerNorm(projection), nn.Linear(projection, 2))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def pool(self, hidden, pad_mask=None):
        batch, channels, length = hidden.shape
        valid = (torch.ones(batch, length, dtype=torch.bool, device=hidden.device)
                 if pad_mask is None else pad_mask.bool())
        lengths = valid.sum(-1)
        if bool((lengths == 0).any()):
            raise ValueError('empty DNA input')
        positions = torch.arange(length, device=hidden.device)[None]
        expected = positions < lengths[:, None]
        if not torch.equal(valid, expected):
            raise ValueError('right-contiguous padding required')
        bin_id = torch.div(positions*self.bins, lengths[:, None], rounding_mode='floor').clamp(max=self.bins-1)
        membership = valid[:, None, :] & (bin_id[:, None, :] == torch.arange(self.bins, device=hidden.device)[None, :, None])
        logits = torch.einsum('bcl,ac->bal', hidden, self.query)/math.sqrt(channels)
        logits = logits[:, :, None, :].float().expand(-1, -1, self.bins, -1)
        selected = membership[:, None]
        weights = torch.softmax(logits.masked_fill(~selected, -1e9), -1)*selected
        weights = weights/weights.sum(-1, keepdim=True).clamp(min=1e-9)
        return torch.einsum('bakl,bcl->bakc', weights.to(hidden.dtype), hidden)

    def forward(self, x, pad_mask=None):
        if self.training and self.recipe.endswith('_rc'):
            reverse = torch.rand(len(x), 1, 1, device=x.device) < .5
            x = torch.where(reverse, reverse_valid_sequence(x, pad_mask), x)
        hidden = self.encoder.stem(x, pad_mask)
        for block in self.encoder.blocks:
            hidden = block(hidden, pad_mask)
        pooled = self.pool(hidden, pad_mask).flatten(-2)
        conditioned = self.project(pooled)+self.assay_embedding.weight[None]
        output = self.head(conditioned)
        return output[..., 0], .05+F.softplus(output[..., 1])
