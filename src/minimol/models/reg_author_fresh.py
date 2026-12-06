"""Fresh author architecture with explicit600bp construct and no pretrained state."""
import torch
from torch import nn

from minimol.models.specialist_adapters import encode_flank, malinois_model


class AuthorFreshReg(nn.Module):
    def __init__(self, recipe='author_fresh', n_assays=3):
        super().__init__()
        if recipe != 'author_fresh' or n_assays != 3:
            raise ValueError('author architecture requires three assays')
        published, constants, blob = malinois_model()
        self.network = type(published)(**vars(blob['model_hparams']))
        if torch.equal(next(self.network.parameters()), next(published.parameters())):
            raise ValueError('fresh initialization unexpectedly equals pretrained model')
        self.register_buffer('left', encode_flank(constants.MPRA_UPSTREAM))
        self.register_buffer('right', encode_flank(constants.MPRA_DOWNSTREAM))
        self.recipe = recipe

    def construct(self, x, mask=None):
        batch, _, length = x.shape
        valid = (torch.ones(batch, length, dtype=torch.bool, device=x.device) if mask is None else mask.bool())
        lengths = valid.sum(-1)
        if bool(((lengths < 1) | (lengths > 200)).any()) or not torch.equal(
                valid, torch.arange(length, device=x.device)[None] < lengths[:, None]):
            raise ValueError('nonempty right padded inserts <=200bp required')
        positions = torch.arange(600, device=x.device)[None].expand(batch, -1)
        left_len = (600-lengths)//2
        insert_pos = positions-left_len[:, None]
        source = x[:, :4].masked_fill(~valid[:, None], 0)
        insert = source.gather(2, insert_pos.clamp(0, length-1)[:, None].expand(-1, 4, -1))
        left_idx = (300-left_len[:, None]+positions).clamp(0, 299)
        left = self.left[None].expand(batch, -1, -1).gather(2, left_idx[:, None].expand(-1, 4, -1))
        right_idx = (insert_pos-lengths[:, None]).clamp(0, 299)
        right = self.right[None].expand(batch, -1, -1).gather(2, right_idx[:, None].expand(-1, 4, -1))
        return torch.where((insert_pos < 0)[:, None], left,
                           torch.where((insert_pos < lengths[:, None])[:, None], insert, right))

    def forward(self, x, pad_mask=None):
        x = self.construct(x, pad_mask)
        if self.training:
            flip = torch.rand(len(x), 1, 1, device=x.device) < .5
            return self.network(torch.where(flip, x.flip([1, 2]), x))
        return (self.network(x)+self.network(x.flip([1, 2])))/2
