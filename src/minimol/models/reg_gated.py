"""Full-resolution positional CNN with identity-initialized channel gates."""
import torch
from torch import nn

from minimol.models.tiny_screen import TinyScreen, _AssayHead, _BinnedEncoder


class ChannelGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.reduce = nn.Linear(channels, channels//8)
        self.expand = nn.Linear(channels//8, channels)
        nn.init.zeros_(self.expand.weight)
        nn.init.zeros_(self.expand.bias)

    def forward(self, x, mask=None):
        if mask is None:
            pooled = x.mean(-1)
        else:
            pooled = x.masked_fill(~mask[:, None], 0).sum(-1)/mask.sum(-1, keepdim=True).clamp(min=1)
        gain = 2*torch.sigmoid(self.expand(torch.nn.functional.silu(self.reduce(pooled))))
        return x*gain[..., None]


class GatedBlock(nn.Module):
    def __init__(self, block, channels):
        super().__init__()
        self.block = block
        self.gate = ChannelGate(channels)

    def forward(self, x, pad_mask=None):
        return self.gate(self.block(x, pad_mask), pad_mask)


class GatedReg(TinyScreen):
    def __init__(self, recipe='gated_positional', n_assays=3):
        nn.Module.__init__(self)
        if recipe != 'gated_positional':
            raise ValueError('unknown gated recipe')
        self.recipe = recipe
        channels = 144
        self.encoder = _BinnedEncoder(channels, 6, .1)
        self.head = _AssayHead(channels, n_assays, 1)
        self.scale_head = _AssayHead(channels, n_assays, 1)
        self.n_assays = n_assays
        self.encoder.blocks = nn.ModuleList(GatedBlock(b, channels) for b in self.encoder.blocks)
        self.parameter_cap = 1000000
        if sum(p.numel() for p in self.parameters()) > self.parameter_cap:
            raise ValueError('parameter budget exceeded')

    def forward(self, x, pad_mask=None):
        if pad_mask is not None:
            pad_mask = pad_mask.bool()
            lengths = pad_mask.sum(-1)
            expected = torch.arange(x.shape[-1], device=x.device)[None] < lengths[:, None]
            if bool((lengths == 0).any()) or not torch.equal(pad_mask, expected):
                raise ValueError('nonempty right-contiguous padding required')
            x = x.masked_fill(~pad_mask[:, None], 0)
        return super().forward(x, pad_mask)
