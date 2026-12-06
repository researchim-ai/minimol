"""Full-resolution CNN plus relative-position self-attention, no external weights."""
import torch
from torch import nn
from torch.nn import functional as F

from minimol.models.reg_gated import GatedReg


class RelativeAttentionBlock(nn.Module):
    def __init__(self, channels=144, heads=4, max_length=200):
        super().__init__()
        self.heads, self.max_length = heads, max_length
        self.norm1 = nn.LayerNorm(channels)
        self.qkv = nn.Linear(channels, channels*3)
        self.project = nn.Linear(channels, channels)
        self.relative_bias = nn.Parameter(torch.zeros(heads, 2*max_length-1))
        self.norm2 = nn.LayerNorm(channels)
        self.ff = nn.Sequential(nn.Linear(channels, channels*2), nn.GELU(),
                                nn.Dropout(.1), nn.Linear(channels*2, channels))
        self.drop = nn.Dropout(.1)

    def forward(self, x, pad_mask=None):
        batch, channels, length = x.shape
        if length < 1 or length > self.max_length:
            raise ValueError('attention supports sequence lengths 1..200')
        valid = (torch.ones(batch, length, dtype=torch.bool, device=x.device)
                 if pad_mask is None else pad_mask.bool())
        if bool((~valid.any(-1)).any()):
            raise ValueError('empty sequence')
        tokens = x.transpose(1, 2).masked_fill(~valid[..., None], 0)
        qkv = self.qkv(self.norm1(tokens)).reshape(batch, length, 3, self.heads, channels//self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        pos = torch.arange(length, device=x.device)
        relative = pos[None, :]-pos[:, None]+self.max_length-1
        bias = self.relative_bias[:, relative].to(q.dtype)[None].expand(batch, -1, -1, -1)
        bias = bias.masked_fill(~valid[:, None, None, :], float('-inf'))
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=bias,
                                                  dropout_p=.1 if self.training else 0.)
        attended = attended.transpose(1, 2).reshape(batch, length, channels)
        tokens = tokens+self.drop(self.project(attended))
        tokens = tokens+self.drop(self.ff(self.norm2(tokens)))
        return tokens.masked_fill(~valid[..., None], 0).transpose(1, 2)


class AttentionReg(GatedReg):
    def __init__(self, recipe='attention_positional', n_assays=3):
        if recipe != 'attention_positional':
            raise ValueError('unknown attention recipe')
        super().__init__('gated_positional', n_assays)
        self.recipe = recipe
        self.encoder.blocks = nn.ModuleList(list(self.encoder.blocks[:4])+[RelativeAttentionBlock()])
        if sum(p.numel() for p in self.parameters()) > self.parameter_cap:
            raise ValueError('parameter cap exceeded')
