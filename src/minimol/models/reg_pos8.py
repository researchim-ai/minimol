"""Eight-bin readout ablation of the full-resolution gated CNN."""
from torch import nn

from minimol.models.reg_gated import GatedReg


class Pos8Reg(GatedReg):
    def __init__(self, recipe='pos8', n_assays=3):
        if recipe != 'pos8':
            raise ValueError('unknown position recipe')
        super().__init__('gated_positional', n_assays)
        self.recipe = recipe
        self.encoder.n_bins = 8
        self.encoder.combine = nn.Linear(8*144, 144)
        if sum(p.numel() for p in self.parameters()) > self.parameter_cap:
            raise ValueError('strict parameter cap exceeded')
