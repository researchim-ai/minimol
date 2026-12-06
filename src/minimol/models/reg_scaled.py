"""Explicit positional capacity variants for train/development experiments."""
from torch import nn

from minimol.models.tiny_screen import TinyScreen, _AssayHead, _BinnedEncoder

SCALED_WIDTHS = {'positional_700k': 128, 'positional_1m': 160, 'positional_2m': 216}


class ScaledPositionalReg(TinyScreen):
    """Preserve the positional recipe, changing only encoder/head width."""

    def __init__(self, recipe: str, n_assays: int = 3, dropout: float = .1):
        nn.Module.__init__(self)
        if recipe not in SCALED_WIDTHS:
            raise ValueError(f'unknown scaling recipe: {recipe}')
        channels = SCALED_WIDTHS[recipe]
        self.recipe = recipe
        self.encoder = _BinnedEncoder(channels, 6, dropout)
        self.head = _AssayHead(channels, n_assays, 1)
        self.scale_head = _AssayHead(channels, n_assays, 1)
        self.n_assays = n_assays
