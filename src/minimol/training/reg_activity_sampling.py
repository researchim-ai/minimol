"""Train-only activity duplication with checkpointable batching; no labels copied."""
import numpy as np
import torch
from torch.utils.data import DataLoader

from minimol.training.reg_array_data import ArrayRegDataset
from minimol.training.reg_length_batches import RegLengthBatchSampler
from minimol.training.reg_length_train import grouped_loader


def activity_indices(y, mask):
    y, mask = np.asarray(y), np.asarray(mask, dtype=bool)
    if y.shape != mask.shape or y.ndim != 2 or not np.isfinite(y[mask]).all():
        raise ValueError('finite observed targets with matching masks required')
    active = np.any(mask & (y >= .5), axis=1)
    return np.concatenate([np.arange(len(y)), np.flatnonzero(active)])


def activity_loader(arrays, scaler, *, batch_size, shuffle=False, seed=None):
    if not shuffle:
        return grouped_loader(arrays, scaler, batch_size=batch_size, shuffle=False, seed=seed)
    indices = activity_indices(arrays['y'], arrays['mask'])
    generator = torch.Generator().manual_seed(seed)
    base = RegLengthBatchSampler(np.asarray(arrays['lengths'])[indices], batch_size, generator=generator)

    class MappedBatches:
        def __len__(self):
            return len(base)

        def __iter__(self):
            for batch in base:
                yield indices[batch].tolist()

    dataset = ArrayRegDataset(arrays, scaler)

    def collate(ids):
        batch = dataset.collate(ids)
        batch['full_length_batch'] = bool(batch['pad_mask'].all())
        return batch

    return DataLoader(dataset, batch_sampler=MappedBatches(), generator=generator, collate_fn=collate)
