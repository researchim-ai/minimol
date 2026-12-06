"""Deterministic full-length/variable-length batches, retaining every object."""
from __future__ import annotations

import math

import numpy as np
import torch
from torch.utils.data import Sampler


class RegLengthBatchSampler(Sampler):
    """Two pools keep the common full-length path fast without dropping rare lengths.

    Batch order and order within each pool are shuffled independently each epoch.
    Keep this generator on the DataLoader too so the existing checkpoint loop
    saves/restores its state. This changes training order: use fresh matched seeds.
    """

    def __init__(self, lengths, batch_size, *, generator, shuffle=True):
        lengths = np.asarray(lengths)
        if lengths.ndim != 1 or not len(lengths) or not np.issubdtype(lengths.dtype, np.integer) or (lengths <= 0).any():
            raise ValueError('positive integer sequence lengths required')
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError('positive integer batch size required')
        if not isinstance(generator, torch.Generator) or generator.device.type != 'cpu':
            raise ValueError('checkpointable CPU generator required')
        longest = lengths.max()
        self.pools = [np.flatnonzero(lengths == longest), np.flatnonzero(lengths != longest)]
        self.batch_size, self.generator, self.shuffle = batch_size, generator, shuffle

    def __len__(self):
        return sum(math.ceil(len(pool)/self.batch_size) for pool in self.pools)

    def __iter__(self):
        batches = []
        for pool in self.pools:
            ids = pool[torch.randperm(len(pool), generator=self.generator).numpy()] if self.shuffle else pool
            batches.extend(ids[i:i+self.batch_size].tolist() for i in range(0, len(ids), self.batch_size))
        order = torch.randperm(len(batches), generator=self.generator).tolist() if self.shuffle else range(len(batches))
        yield from (batches[i] for i in order)
