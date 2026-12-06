"""Compact, immutable Reg arrays and batch encoding; no per-epoch DNA parsing."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from minimol.data.sequences import normalize_sequence
from minimol.tracking import sha256_file

ARRAYS = ('codes', 'lengths', 'y', 'mask', 'sequence_hash', 'group_id', 'locus_group')


def save_partition(rows, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    if not rows:
        raise ValueError('empty Reg partition')
    sequences = [normalize_sequence(row['sequence']) for row in rows]
    lengths = np.asarray([len(s) for s in sequences], dtype=np.int32)
    codes = np.lib.format.open_memmap(directory/'codes.npy', mode='w+', dtype=np.uint8,
                                     shape=(len(rows), int(lengths.max())))
    codes[:] = 4
    table = np.full(256, 255, dtype=np.uint8)
    table[np.frombuffer(b'ACGTN', dtype=np.uint8)] = np.arange(5, dtype=np.uint8)
    for index, text in enumerate(sequences):
        codes[index, :lengths[index]] = table[np.frombuffer(text.encode('ascii'), dtype=np.uint8)]
    codes.flush()
    arrays = {'lengths': lengths, 'y': np.stack([r['y'] for r in rows]).astype(np.float64),
              'mask': np.stack([r['mask'] for r in rows]).astype(bool)}
    arrays.update({key: np.asarray([r.get(key, '') for r in rows], dtype=str)
                   for key in ['sequence_hash', 'group_id', 'locus_group']})
    if not all(arrays['locus_group']) or len(np.unique(arrays['sequence_hash'])) != len(rows):
        raise ValueError('unique sequence IDs and complete interval groups required')
    for key, values in arrays.items():
        np.save(directory/f'{key}.npy', values, allow_pickle=False)
    return {str(Path(directory.name)/f'{key}.npy'): sha256_file(directory/f'{key}.npy') for key in ARRAYS}


def load_cache(directory, *, verify=True):
    directory = Path(directory)
    manifest = json.loads((directory/'manifest.json').read_text())
    if manifest.get('version') != 'reg_array_cache_v1' or manifest.get('official_test_used') is not False:
        raise ValueError('unsupported cache or split scope')
    if verify:
        for name, expected in manifest['array_hashes'].items():
            path = (directory/name).resolve()
            if not path.is_relative_to(directory.resolve()) or sha256_file(path) != expected:
                raise ValueError('cache array changed: '+name)
    partitions = {}
    for split in ['train', 'validation', 'calibration']:
        arrays = {key: np.load(directory/split/f'{key}.npy', mmap_mode='r', allow_pickle=False) for key in ARRAYS}
        n, width = arrays['codes'].shape
        if arrays['codes'].dtype != np.uint8 or arrays['y'].shape != arrays['mask'].shape or len(arrays['y']) != n:
            raise ValueError('cache shapes/dtypes differ')
        if any(len(value) != n for value in arrays.values()) or (arrays['lengths'] <= 0).any() or (arrays['lengths'] > width).any():
            raise ValueError('invalid cache lengths')
        partitions[split] = arrays
    expected = {f'{split}/{key}.npy' for split in partitions for key in ARRAYS}
    if set(manifest['array_hashes']) != expected:
        raise ValueError('cache hash coverage incomplete')
    return manifest, partitions


class ArrayRegDataset(Dataset):
    def __init__(self, arrays, scaler):
        self.arrays = arrays
        self.scaler = scaler

    def __len__(self):
        return len(self.arrays['y'])

    def __getitem__(self, index):
        return index

    def collate(self, indices):
        ids = np.asarray(indices, dtype=np.int64)
        lengths = np.asarray(self.arrays['lengths'][ids])
        width = int(lengths.max())
        codes = np.array(self.arrays['codes'][ids, :width], dtype=np.int64)
        x = torch.zeros(len(ids), 5, width, dtype=torch.float32)
        x.scatter_(1, torch.from_numpy(codes).unsqueeze(1), 1.)
        raw = np.asarray(self.arrays['y'][ids], dtype=np.float32)
        return {'x': x, 'pad_mask': torch.from_numpy(np.arange(width)[None, :] < lengths[:, None]),
                'y': torch.tensor(self.scaler.transform(raw), dtype=torch.float32),
                'y_raw': torch.from_numpy(raw),
                'y_mask': torch.tensor(np.asarray(self.arrays['mask'][ids]), dtype=torch.float32),
                'weight': torch.ones(raw.shape, dtype=torch.float32)}
