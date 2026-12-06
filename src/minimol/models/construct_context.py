"""Function-preserving, insert-aware global channel interactions for ConstructRegV2."""
import torch
from torch import nn
from torch.nn import functional as F

from minimol.models.construct_reg_v2 import ConstructRegV2, StagedBlock


class InsertContextGate(nn.Module):
    """Use both whole-reporter and insert summaries; exact identity at initialization."""
    def __init__(self, channels, hidden=24):
        super().__init__()
        self.reduce = nn.Linear(channels*2,hidden)
        self.expand = nn.Linear(hidden,channels)
        nn.init.zeros_(self.expand.weight)
        nn.init.zeros_(self.expand.bias)

    def forward(self, features, insert_mask):
        global_mean = features.mean(-1)
        insert_mean = (features*insert_mask).sum(-1)/insert_mask.sum(-1).clamp(min=1)
        context = torch.cat([global_mean,insert_mean],dim=-1)
        scale = 1+torch.tanh(self.expand(F.silu(self.reduce(context))))
        return features*scale.unsqueeze(-1)


class ConstructContextReg(ConstructRegV2):
    """Same encoder/readout widths and weight names; six new context gates only."""
    def __init__(self, flanks=None):
        super().__init__('construct_2m',flanks)
        self.context_gates = nn.ModuleList([InsertContextGate(channels)
                                           for channels in [128,128,192,192,256,256]])
        self.parameter_count = sum(p.numel() for p in self.parameters())
        if self.parameter_count>2_053_591:
            raise ValueError('must remain at most half the Malinois parameter count')

    def load_base(self, state):
        result = self.load_state_dict(state,strict=False)
        expected = {'context_gates.'+name for name in self.context_gates.state_dict()}
        if set(result.missing_keys)!=expected or result.unexpected_keys:
            raise ValueError('base checkpoint missing or mismatched shared weights')

    def forward_construct(self, full):
        features = self.stem(full)
        mask = full[:,5:6,:]
        gate = 0
        for module in self.stages:
            features = module(features)
            if isinstance(module,StagedBlock):
                features = self.context_gates[gate](features,mask)
                gate += 1
            elif isinstance(module,nn.MaxPool1d):
                # Fractional insert occupancy survives the same factor2 downsampling.
                mask = F.avg_pool1d(mask,2)
        projected = self.project(self.pool(features))
        return torch.cat([head(projected) for head in self.heads],dim=1)
