"""Capacity-preserving supervised Reg recipes; no teacher or pseudo labels."""
import torch

from minimol.models.reg_scaled import ScaledPositionalReg


def reverse_valid_sequence(x, pad_mask=None):
    length = x.shape[-1]
    if pad_mask is None:
        valid = torch.ones(len(x), length, device=x.device, dtype=torch.bool)
    else:
        valid = pad_mask.bool()
        expected = torch.arange(length, device=x.device)[None] < valid.sum(-1)[:, None]
        if not torch.equal(valid, expected):
            raise ValueError('right-contiguous padding required')
    ids = (valid.sum(-1)[:, None]-1-torch.arange(length, device=x.device)[None]).clamp(min=0)
    reversed_x = x[:, [3, 2, 1, 0, 4]].gather(2, ids[:, None].expand(-1, 5, -1))
    return torch.where(valid[:, None], reversed_x, x)


class SupervisedRegR2(ScaledPositionalReg):
    def __init__(self, recipe, n_assays=3):
        if recipe not in {'positional_1m', 'positional_1m_rc'}:
            raise ValueError('unknown supervised R2 recipe')
        super().__init__('positional_1m', n_assays=n_assays)
        self.recipe = recipe

    def forward(self, x, pad_mask=None):
        if self.training and self.recipe == 'positional_1m_rc':
            reverse = torch.rand(len(x), 1, 1, device=x.device) < .5
            x = torch.where(reverse, reverse_valid_sequence(x, pad_mask), x)
        return super().forward(x, pad_mask)
