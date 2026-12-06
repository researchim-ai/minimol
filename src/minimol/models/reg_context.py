"""Compact shared DNA encoder with explicit study/assay/cell regression contexts."""
import torch
from torch import nn

from minimol.models.reg_gated import GatedReg


def reverse_complement_input(x):
    if x.shape[1] != 5:
        raise ValueError('ACGTN five-channel input required')
    return x[:, [3, 2, 1, 0, 4]].flip(-1)


class ContextRegressor(nn.Module):
    def __init__(self, contexts):
        super().__init__()
        if not contexts or len(set(contexts)) != len(contexts):
            raise ValueError('unique explicit contexts required')
        base = GatedReg(n_assays=len(contexts))
        self.encoder, self.head = base.encoder, base.head
        self.contexts = list(contexts)
        self.parameter_count = sum(p.numel() for p in self.parameters())
        if self.parameter_count > 1000000:
            raise ValueError('compact parameter cap exceeded')

    def forward(self, x, context, pad_mask=None):
        if context.dtype != torch.long or context.shape != (len(x),):
            raise ValueError('one integer context per sequence required')
        all_outputs = self.head(self.encoder(x, pad_mask)).squeeze(-1)
        return all_outputs.gather(1, context[:, None]).squeeze(1)
