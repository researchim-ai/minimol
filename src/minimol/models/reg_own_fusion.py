"""Own two-encoder cross-feature residual fusion; no published model dependency."""

import torch
from torch import nn


class CrossFeatureHead(nn.Module):
    def __init__(self, construct_width=384, expanded_width=144, width=32, hidden=64):
        super().__init__()
        self.construct_norm = nn.LayerNorm(construct_width)
        self.expanded_norm = nn.LayerNorm(expanded_width)
        self.construct_projection = nn.Linear(construct_width, width, bias=False)
        self.expanded_projection = nn.Linear(expanded_width, width, bias=False)
        self.readout = nn.Sequential(
            nn.Linear(4 * width + 9, hidden), nn.SiLU(), nn.Dropout(0.1), nn.Linear(hidden, 3)
        )
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)
        self.width, self.hidden = width, hidden

    def forward(self, construct_features, expanded_features, a, b):
        u = self.construct_projection(self.construct_norm(construct_features))
        v = self.expanded_projection(self.expanded_norm(expanded_features))
        features = torch.cat([u, v, u * v, (u - v).abs(), a, b, a - b], dim=1)
        return 0.5 * (a + b) + 0.25 * torch.tanh(self.readout(features))


class OwnFusionReg(nn.Module):
    def __init__(self, base, width=32, hidden=64):
        super().__init__()
        self.base = base.requires_grad_(False).eval()
        self.fusion = CrossFeatureHead(width=width, hidden=hidden)
        self.parameter_count = sum(p.numel() for p in self.parameters())

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    @torch.no_grad()
    def features(self, x, pad_mask=None):
        c, e = [], []
        hooks = [
            self.base.construct.project.register_forward_hook(
                lambda module, args, out: c.append(out)
            ),
            self.base.expanded.residual.register_forward_pre_hook(
                lambda module, args: e.append(args[0])
            ),
        ]
        try:
            a = self.base.construct(x, pad_mask)
            b = self.base.expanded(x, pad_mask)
            if isinstance(b, tuple):
                b = b[0]
        finally:
            for hook in hooks:
                hook.remove()
        if len(c) != 2 or len(e) != 1 or c[0].shape[1] != 384 or e[0].shape[1] != 144:
            raise ValueError("two construct projection views and one expanded summary required")
        return dict(construct=(c[0] + c[1]) * 0.5, expanded=e[0], a=a, b=b)

    def forward_features(self, features):
        return self.fusion(
            features["construct"], features["expanded"], features["a"], features["b"]
        )

    def forward(self, x, pad_mask=None):
        return self.forward_features(self.features(x, pad_mask))
