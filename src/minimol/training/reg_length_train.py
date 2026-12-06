"""Length-grouped fresh Reg recipes; legacy array trainer remains source-frozen."""
from torch.utils.data import DataLoader

from minimol.training.reg_array_data import ArrayRegDataset
from minimol.training.reg_array_train import make_loader
from minimol.training.reg_length_batches import RegLengthBatchSampler
from minimol.training.reg_recipe_engine import train_reg_recipe


def grouped_loader(arrays, scaler, *, batch_size, shuffle=False, seed=None):
    if not shuffle:
        return make_loader(arrays, scaler, batch_size=batch_size, seed=seed)
    import torch

    generator = torch.Generator().manual_seed(seed)
    dataset = ArrayRegDataset(arrays, scaler)
    sampler = RegLengthBatchSampler(arrays['lengths'], batch_size, generator=generator)

    def collate(indices):
        batch = dataset.collate(indices)
        batch['full_length_batch'] = bool(batch['pad_mask'].all())
        return batch

    return DataLoader(dataset, batch_sampler=sampler, generator=generator, collate_fn=collate)


def train_length_recipe(*args, **kwargs):
    return train_reg_recipe(*args, **kwargs, loader_factory=grouped_loader, pipeline='reg_length_grouped_v1')
