"""Function-preserving multiscale gated expansion of a fitted GatedReg encoder."""
import torch
from torch import nn
from torch.nn import functional as F

from minimol.models.blocks import group_norm, masked_group_norm
from minimol.models.reg_gated import GatedReg


class MultiscaleExpansion(nn.Module):
    def __init__(self, channels=144, dilation=1):
        super().__init__()
        self.norm = group_norm(channels)
        self.narrow = nn.Conv1d(channels, channels, 7, padding=3*dilation,
                                dilation=dilation, groups=channels)
        self.wide = nn.Conv1d(channels, channels, 15, padding=7*dilation,
                              dilation=dilation, groups=channels)
        self.mix = nn.Conv1d(2*channels, 4*channels, 1)
        self.output = nn.Conv1d(2*channels, channels, 1)
        self.drop = nn.Dropout(.1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x, pad_mask=None):
        valid = None if pad_mask is None else pad_mask[:, None].bool()
        z = x if valid is None else x.masked_fill(~valid, 0.)
        z = masked_group_norm(self.norm, z, pad_mask)
        if valid is not None:
            z = z.masked_fill(~valid, 0.)
        z = torch.cat([self.narrow(z), self.wide(z)], dim=1)
        a, b = self.mix(z).chunk(2, dim=1)
        z = self.output(self.drop(F.silu(a)*torch.sigmoid(b)))
        y = x+z
        return y if valid is None else y.masked_fill(~valid, 0.)


class ExpandedReg(GatedReg):
    """One encoder, four inserted residual blocks; inherited readout and scale head."""
    def __init__(self):
        super().__init__()
        blocks = []
        for i, block in enumerate(self.encoder.blocks):
            blocks.append(block)
            if i in {1, 2, 4, 5}:
                blocks.append(MultiscaleExpansion(144, {1: 1, 2: 2, 4: 4, 5: 8}[i]))
        self.encoder.blocks = nn.ModuleList(blocks)
        self.parameter_cap = 2_000_000
        self.parameter_count = sum(p.numel() for p in self.parameters())
        if not 1_000_000 < self.parameter_count <= self.parameter_cap:
            raise ValueError('expansion must stay within the 1–2M deployment range')

    def initialize_from(self, base):
        """Copy an existing compact model, keeping all extra residuals exactly zero."""
        self.encoder.stem.load_state_dict(base.encoder.stem.state_dict(), strict=True)
        self.encoder.pool.load_state_dict(base.encoder.pool.state_dict(), strict=True)
        self.encoder.combine.load_state_dict(base.encoder.combine.state_dict(), strict=True)
        originals = [b for b in self.encoder.blocks if not isinstance(b, MultiscaleExpansion)]
        for target, source in zip(originals, base.encoder.blocks, strict=True):
            target.load_state_dict(source.state_dict(), strict=True)
        self.head.load_state_dict(base.head.state_dict(), strict=True)
        self.scale_head.load_state_dict(base.scale_head.state_dict(), strict=True)
        for block in self.encoder.blocks:
            if isinstance(block, MultiscaleExpansion):
                nn.init.zeros_(block.output.weight)
                nn.init.zeros_(block.output.bias)

    def expansion_parameters(self):
        return [p for block in self.encoder.blocks if isinstance(block, MultiscaleExpansion)
                for p in block.parameters()]
