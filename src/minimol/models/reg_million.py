"""Strict sub-million parameter variant of the assay-specific positional student."""
from minimol.models.reg_assay_positional import AssayPositionalReg


class MillionReg(AssayPositionalReg):
    def __init__(self, recipe='assay_positional_rc', n_assays=3):
        super().__init__(recipe=recipe, n_assays=n_assays, channels=152, bins=8, projection=96)
        self.parameter_cap = 1000000
        if sum(p.numel() for p in self.parameters()) > self.parameter_cap:
            raise ValueError('strict one-million parameter budget exceeded')
