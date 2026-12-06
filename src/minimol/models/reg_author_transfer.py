"""Verified name/shape Basset transfer; task-specific branches stay random."""
from pathlib import Path

import torch

from minimol.models.reg_author_fresh import AuthorFreshReg
from minimol.tracking import sha256_file

PARENT = Path('artifacts/basset_transfer_audit_v1/parent.pkl')


class AuthorTransferReg(AuthorFreshReg):
    def __init__(self, recipe='author_transfer', n_assays=3):
        if recipe != 'author_transfer':
            raise ValueError('unknown transfer recipe')
        super().__init__('author_fresh', n_assays)
        parent = torch.load(PARENT, map_location='cpu', weights_only=True)
        current = self.network.state_dict()
        selected = {k: v for k, v in parent.items() if k in current and v.shape == current[k].shape}
        expected = {k for k in current if k.startswith(('conv1.', 'conv2.', 'conv3.', 'linear1.'))}
        if set(selected) != expected or len(selected) != 28:
            raise ValueError('unexpected transfer mapping')
        if not all(torch.isfinite(v).all() for v in selected.values()):
            raise ValueError('nonfinite parent weights')
        self.network.load_state_dict(selected, strict=False)
        self.recipe = recipe
        self.transfer = {'parent_sha256': sha256_file(PARENT), 'matched_keys': sorted(selected),
            'excluded_parent_keys': sorted(set(parent)-set(selected)),
            'transferred_parameters': sum(p.numel() for k, p in self.network.named_parameters() if k in selected),
            'data_provenance': 'published Basset-family parent; exact pretraining splits not verified'}
        if self.transfer['transferred_parameters'] != 3567900:
            raise ValueError('unexpected transferred parameter count')
