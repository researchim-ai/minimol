"""Own residual 6-mer/BiGRU branch for the compact binary-CDS encoder."""

import torch
from torch import nn
from torch.nn import functional as F

from minimol.gene_warmup_model import GeneWarmup


def sixmer_ids(codes):
    """Base-four ACGT IDs; any N or padded base maps the whole token to 4096."""
    if codes.ndim != 2 or codes.shape[1] == 0:
        raise ValueError("nonempty BxL codes required")
    length = codes.shape[1]
    padded = F.pad(codes, (0, (-length) % 6), value=4).reshape(codes.shape[0], -1, 6)
    powers = torch.tensor([1024, 256, 64, 16, 4, 1], device=codes.device)
    ids = (padded.clamp_max(3) * powers).sum(-1)
    return ids.masked_fill((padded == 4).any(-1), 4096)


class GeneContext(GeneWarmup):
    """Parent logits plus a zero-initialized, strand/base-aligned recurrent correction."""

    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(4097, 64, padding_idx=4096)
        self.recurrent = nn.GRU(64, 96, batch_first=True, bidirectional=True)
        self.token_head = nn.Linear(192, 12)
        nn.init.zeros_(self.token_head.weight)
        nn.init.zeros_(self.token_head.bias)

    def correction(self, codes):
        ids = sixmer_ids(codes)
        # Keep cuDNN recurrent state in FP32, independently of the parent's AMP.
        with torch.autocast(codes.device.type, enabled=False):
            features, _ = self.recurrent(self.token_embedding(ids).float())
        value = self.token_head(features).reshape(codes.shape[0], -1, 2, 6)
        return value.permute(0, 2, 1, 3).flatten(-2)[:, :, : codes.shape[1]]

    def forward(self, codes):
        return super().forward(codes) + self.correction(codes)

    def load_parent(self, state):
        result = self.load_state_dict(state, strict=False)
        expected = {
            name
            for name in self.state_dict()
            if name.startswith(("token_embedding.", "recurrent.", "token_head."))
        }
        if result.unexpected_keys or set(result.missing_keys) != expected:
            raise ValueError("parent checkpoint does not match the complete unchanged base")

    def parameter_groups(self, base_lr, branch_lr):
        branch = (
            list(self.token_embedding.parameters())
            + list(self.recurrent.parameters())
            + list(self.token_head.parameters())
        )
        identities = {id(p) for p in branch}
        base = [p for p in self.parameters() if id(p) not in identities]
        return [
            dict(params=base, lr=base_lr, initial_lr=base_lr),
            dict(params=branch, lr=branch_lr, initial_lr=branch_lr),
        ]
