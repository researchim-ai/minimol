"""Compact local/coarse-attention two-strand CDS encoder; no gene decoder."""

import torch
from torch import nn
from torch.nn import functional as F


class ChannelsNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)

    def forward(self, x):
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class Local(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.norm = ChannelsNorm(width)
        self.depth = nn.Conv1d(
            width, width, 5, padding=2 * dilation, dilation=dilation, groups=width
        )
        self.up = nn.Conv1d(width, 2 * width, 1)
        self.down = nn.Conv1d(width, width, 1)

    def forward(self, x):
        return x + self.down(F.glu(self.up(F.silu(self.depth(self.norm(x)))), dim=1))


def rope(x):
    length, width = x.shape[-2:]
    angles = torch.outer(
        torch.arange(length, device=x.device, dtype=torch.float32),
        10000 ** (-torch.arange(0, width, 2, device=x.device, dtype=torch.float32) / width),
    )
    sin, cos = angles.sin().to(x.dtype), angles.cos().to(x.dtype)
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack([a * cos - b * sin, a * sin + b * cos], dim=-1).flatten(-2)


class Global(nn.Module):
    def __init__(self, width=256, heads=8):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = (
            self.qkv(self.n1(x))
            .reshape(b, n, 3, self.heads, d // self.heads)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        y = F.scaled_dot_product_attention(
            rope(q), rope(k), v, dropout_p=0.05 if self.training else 0.0
        )
        x = x + self.proj(y.transpose(1, 2).reshape(b, n, d))
        return x + self.ff(self.n2(x))


class GeneWarmup(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(5, 16)
        self.stem = nn.Conv1d(16, 96, 15, padding=7)
        self.local = nn.Sequential(*(Local(96, d) for d in [1, 4, 16, 64, 256]))
        self.coarse = nn.Conv1d(96, 256, 1)
        self.global_blocks = nn.Sequential(*(Global() for _ in range(4)))
        self.fuse = nn.Conv1d(352, 128, 1)
        self.refine = nn.Sequential(Local(128, 1), Local(128, 4))
        self.head = nn.Conv1d(128, 2, 1)

    def forward(self, codes):
        if codes.ndim != 2 or codes.shape[1] % 16 or codes.shape[1] > 98304:
            raise ValueError("aligned BxL base codes, L multiple16 and at most98304 required")
        x = self.local(self.stem(self.embedding(codes).transpose(1, 2)))
        coarse = self.coarse(F.avg_pool1d(x, 16)).transpose(1, 2)
        global_features = self.global_blocks(coarse).transpose(1, 2)
        up = F.interpolate(global_features, size=x.shape[-1], mode="nearest")
        return self.head(self.refine(F.silu(self.fuse(torch.cat([x, up], dim=1)))))
