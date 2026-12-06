"""Intact Basset shared features with a compact common/contrast activity decoder."""
import torch
from torch import nn

from minimol.models.reg_author_transfer import AuthorTransferReg


class CommonContrastReg(AuthorTransferReg):
    def __init__(self):
        super().__init__()
        del self.network.branched
        del self.network.output
        self.common = nn.Sequential(nn.Linear(1000, 128), nn.BatchNorm1d(128),
            nn.SiLU(), nn.Dropout(.2), nn.Linear(128, 1))
        self.cell = nn.ModuleList(nn.Sequential(nn.Linear(1000, 64), nn.SiLU(), nn.Dropout(.2),
            nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1)) for _ in range(3))
        for head in [self.common, *self.cell]:
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
        self.register_buffer('optimizer_steps', torch.zeros((), dtype=torch.long))
        self.parameter_count = sum(p.numel() for p in self.parameters())
        self.recipe = 'basset_common_contrast'
        if not self.parameter_count < 4107183:
            raise ValueError('candidate must remain smaller than published Malinois')

    def shared_features(self, full):
        return self.network.nonlin(self.network.linear1(self.network.encode(full)))

    def decode_features(self, features):
        features = self.network.dropout(features)
        common = self.common(features)
        contrast = torch.cat([head(features) for head in self.cell], dim=1)
        return common + contrast-contrast.mean(1, keepdim=True)

    def forward(self, x, pad_mask=None):
        full = self.construct(x, pad_mask)
        if self.training:
            flip = torch.rand(len(x), 1, 1, device=x.device) < .5
            return self.decode_features(self.shared_features(torch.where(flip, full.flip([1, 2]), full)))
        return (self.decode_features(self.shared_features(full))
                + self.decode_features(self.shared_features(full.flip([1, 2]))))/2

    @torch.no_grad()
    def initialize_target_means(self, means):
        means = torch.as_tensor(means, dtype=self.common[-1].bias.dtype)
        if means.shape != (3,) or not torch.isfinite(means).all():
            raise ValueError('three finite train target means required')
        self.common[-1].bias.copy_(means.mean().reshape(1))
        for i, head in enumerate(self.cell):
            head[-1].bias.copy_((means[i]-means.mean()).reshape(1))
