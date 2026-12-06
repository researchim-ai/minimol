"""Compact motif/order model; experimental, with no superiority claim."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from minimol.models.reg_assay_positional import AssayPositionalReg
from minimol.models.reg_supervised_r2 import reverse_valid_sequence


class GrammarReg(AssayPositionalReg):
    """Local motif CNN + masked pair pooling + BiGRU + assay positional head."""

    def __init__(self, recipe='assay_positional_rc', n_assays=3):
        super().__init__(recipe, n_assays, channels=152, bins=8, projection=96)
        self.encoder.blocks = nn.ModuleList(list(self.encoder.blocks)[:3])
        self.order = nn.GRU(152, 128, batch_first=True, bidirectional=True)
        self.order_project = nn.Linear(256, 152)
        self.order_norm = nn.LayerNorm(152)
        self.parameter_cap = 1000000
        if sum(p.numel() for p in self.parameters()) > self.parameter_cap:
            raise ValueError('strict one-million parameter budget exceeded')

    def forward(self, x, pad_mask=None):
        if x.ndim != 3 or x.shape[1] != 5 or x.shape[2] < 1:
            raise ValueError('expected nonempty [batch,5,length] DNA')
        valid = (torch.ones(x.shape[0], x.shape[2], dtype=torch.bool, device=x.device)
                 if pad_mask is None else pad_mask.to(device=x.device, dtype=torch.bool))
        if valid.shape != (x.shape[0], x.shape[2]):
            raise ValueError('mask shape mismatch')
        lengths = valid.sum(-1)
        if bool((lengths == 0).any()) or not torch.equal(
                valid, torch.arange(x.shape[2], device=x.device)[None] < lengths[:, None]):
            raise ValueError('nonempty right-contiguous padding required')
        # Replace padding, including NaNs, before convolutions.
        x = x.masked_fill(~valid[:, None], 0)
        if self.training and self.recipe.endswith('_rc'):
            reverse = torch.rand(len(x), 1, 1, device=x.device) < .5
            x = torch.where(reverse, reverse_valid_sequence(x, valid), x)
        hidden = self.encoder.stem(x, valid)
        for block in self.encoder.blocks:
            hidden = block(hidden, valid)
        # Average adjacent valid bases. The last odd base is not halved.
        extra = hidden.shape[-1] % 2
        paired = F.pad(hidden, (0, extra)).reshape(len(x), self.channels, -1, 2).sum(-1)
        counts = F.pad(valid, (0, extra)).reshape(len(x), -1, 2).sum(-1)
        tokens = (paired / counts[:, None].clamp(min=1)).transpose(1, 2)
        short_lengths = (lengths+1)//2
        short_valid = torch.arange(tokens.shape[1], device=x.device)[None] < short_lengths[:, None]
        # Packed recurrence prevents reverse-direction state from seeing padding.
        # FP32 recurrence is explicit: cuDNN GRU bf16 support varies by runtime.
        with torch.autocast(device_type=x.device.type, enabled=False):
            packed = pack_padded_sequence(tokens.float(), short_lengths.cpu(), batch_first=True,
                                          enforce_sorted=False)
            packed_output, _ = self.order(packed)
            context, _ = pad_packed_sequence(packed_output, batch_first=True,
                                            total_length=tokens.shape[1])
            mixed = self.order_norm(tokens.float()+self.order_project(context))
        mixed = mixed.masked_fill(~short_valid[..., None], 0).transpose(1, 2)
        pooled = self.pool(mixed, short_valid).flatten(-2)
        output = self.head(self.project(pooled)+self.assay_embedding.weight[None])
        return output[..., 0], .05+F.softplus(output[..., 1])
