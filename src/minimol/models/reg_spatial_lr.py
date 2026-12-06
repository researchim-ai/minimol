"""Direct Basset feature transfer with a rank-constrained spatial readout."""
import torch
from torch import nn

from minimol.models.reg_author_transfer import AuthorTransferReg


class FactorizedLinear(nn.Module):
    def __init__(self, weight, bias, rank):
        super().__init__()
        if weight.ndim != 2 or not 1 <= rank <= min(weight.shape):
            raise ValueError('valid matrix rank required')
        if bias.shape != (weight.shape[0],) or not torch.isfinite(weight).all() or not torch.isfinite(bias).all():
            raise ValueError('finite source tensors required')
        u, s, vh = torch.linalg.svd(weight.float(), full_matrices=False)
        self.down = nn.Linear(weight.shape[1], rank, bias=False)
        self.up = nn.Linear(rank, weight.shape[0], bias=True)
        with torch.no_grad():
            root = s[:rank].sqrt()
            self.down.weight.copy_(root[:, None]*vh[:rank])
            self.up.weight.copy_(u[:, :rank]*root[None])
            self.up.bias.copy_(bias)
        self.energy_retained = float(s[:rank].square().sum()/s.square().sum())

    def forward(self, x):
        return self.up(self.down(x))


class SpatialLRReg(AuthorTransferReg):
    def __init__(self):
        # This initializes a fresh author-family network, then transfers Basset
        # conv/shared tensors only. Published Malinois task weights are not copied.
        super().__init__()
        dense = self.network.linear1.linear
        compressed = FactorizedLinear(dense.weight.detach(), dense.bias.detach(), 128)
        self.network.linear1.linear = compressed
        self.recipe = 'basset_spatial_lr128'
        self.parameter_count = sum(p.numel() for p in self.parameters())
        if self.parameter_count != 1967983:
            raise ValueError('unexpected spatial-LR deployment size')
        self.transfer = dict(self.transfer) | {'rank': 128, 'energy_retained': compressed.energy_retained,
            'effective_transfer': 'Basset conv1..3/shared BN/bias and SVD linear1; fresh MPRA branches',
            'parameter_count': self.parameter_count,
            'source_precompression_transferred_parameters': self.transfer['transferred_parameters'],
            'transferred_parameters': sum(p.numel() for name, p in self.network.named_parameters()
                if name.startswith(('conv1.', 'conv2.', 'conv3.', 'linear1.')))}
