"""Fixed50/50 mean of the two preselected own regulatory models."""
from torch import nn


class OwnRegEnsemble(nn.Module):
    def __init__(self,construct,expanded):
        super().__init__()
        self.construct = construct
        self.expanded = expanded
        self.parameter_count = sum(p.numel() for p in self.parameters())

    def forward(self,x,pad_mask=None):
        a = self.construct(x,pad_mask)
        b = self.expanded(x,pad_mask)
        if isinstance(b,tuple):
            b = b[0]
        return (a+b)*.5
