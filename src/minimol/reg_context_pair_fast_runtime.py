"""Inference-only RC batching for the fixed own context pair; same checkpoint."""

import torch
from torch import nn

from minimol.reg_context_pair_runtime import load_context_pair


def batched_construct_mean(model, x, pad_mask):
    if model.training:
        raise ValueError("RC batching requires eval mode and fixed normalization")
    full = model.construct(x, pad_mask)
    views = torch.cat([full, model.reverse_construct(full)], dim=0)
    values = model.forward_construct(views)
    first, reverse = values.split(len(x), dim=0)
    return (first + reverse) * 0.5


class BatchedRCPair(nn.Module):
    """Three branch calls instead of five, preserving all five logical views."""

    def __init__(self, source):
        super().__init__()
        self.base = source
        self.parameter_count = sum(p.numel() for p in self.parameters())
        self.eval()

    def forward(self, x, pad_mask=None):
        if self.training:
            raise ValueError("inference-only own pair")
        a = batched_construct_mean(self.base.compact.construct, x, pad_mask)
        b = self.base.compact.expanded(x, pad_mask)
        compact = (a + b) * 0.5
        expert = batched_construct_mean(self.base.expert, x, pad_mask)
        return (compact + expert) * 0.5


def load_fast_context_pair(path, expected_sha256, device="cpu"):
    model, metadata = load_context_pair(path, expected_sha256, device)
    return BatchedRCPair(model).to(device).eval(), dict(
        metadata, inference_execution="batch_both_RC_views", checkpoint_weights_unchanged=True,
    )
