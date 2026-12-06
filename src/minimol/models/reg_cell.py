"""Gated positional CNN with cell-specific residual adapters before pooling."""
import torch
from torch import nn
from torch.nn import functional as F

from minimol.models.reg_gated import GatedReg


class CellAdapter(nn.Module):
    def __init__(self, channels=144, rank=16):
        super().__init__()
        self.down = nn.Conv1d(channels, rank, 1)
        self.up = nn.Conv1d(rank, channels, 1)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x, mask):
        y = x+self.up(F.gelu(self.down(x)))
        return y.masked_fill(~mask[:, None], 0)


class CellReg(GatedReg):
    def __init__(self, recipe='cell_positional', n_assays=3):
        if recipe != 'cell_positional':
            raise ValueError('unknown cell recipe')
        super().__init__('gated_positional', n_assays)
        self.recipe = recipe
        self.adapters = nn.ModuleList(nn.ModuleList(CellAdapter() for _ in range(n_assays)) for _ in range(2))
        if sum(p.numel() for p in self.parameters()) > self.parameter_cap:
            raise ValueError('parameter budget exceeded')

    def forward(self, x, pad_mask=None):
        if x.ndim != 3 or x.shape[1] != 5 or x.shape[-1] == 0:
            raise ValueError('expected nonempty [batch,5,length] DNA')
        valid = (torch.ones(x.shape[0], x.shape[-1], dtype=torch.bool, device=x.device)
                 if pad_mask is None else pad_mask.bool())
        if valid.shape != (x.shape[0], x.shape[-1]):
            raise ValueError('mask shape mismatch')
        lengths = valid.sum(-1)
        if bool((lengths == 0).any()) or not torch.equal(valid, torch.arange(x.shape[-1], device=x.device)[None] < lengths[:, None]):
            raise ValueError('nonempty right-contiguous padding required')
        hidden = self.encoder.stem(x.masked_fill(~valid[:, None], 0), valid)
        for block in self.encoder.blocks[:4]:
            hidden = block(hidden, valid)
        batch, channels, length = hidden.shape
        # Shared late convolutions operate on cell-conditioned representations.
        hidden = hidden[:, None].expand(-1, self.n_assays, -1, -1).reshape(-1, channels, length)
        masks = valid[:, None].expand(-1, self.n_assays, -1).reshape(-1, length)
        for i, block in enumerate(self.encoder.blocks[4:]):
            hidden = block(hidden, masks).reshape(batch, self.n_assays, channels, length)
            hidden = torch.stack([adapter(hidden[:, a], valid) for a, adapter in enumerate(self.adapters[i])], 1)
            hidden = hidden.reshape(-1, channels, length)
        lens = masks.sum(-1)
        bin_ids = (torch.arange(length, device=x.device)[None]*self.encoder.n_bins)//lens[:, None]
        pieces = []
        for i in range(self.encoder.n_bins):
            selected = masks & (bin_ids == i)
            pooled = self.encoder.pool(hidden, selected)
            pieces.append(pooled.masked_fill(~selected.any(-1)[:, None], 0))
        pooled = self.encoder.combine(torch.cat(pieces, -1)).reshape(batch, self.n_assays, channels)
        def head(module):
            return module.out(module.hidden(pooled+module.assay.weight[None])).squeeze(-1)
        return head(self.head), .05+F.softplus(head(self.scale_head))
