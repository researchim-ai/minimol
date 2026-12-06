#!/usr/bin/env python3
"""Train compact GatedReg on the entire eligible public author training split."""
import argparse
from pathlib import Path

from minimol.tracking import sha256_file
from minimol.training.reg_author_split_data import load_author_cache
from minimol.training.reg_full_author_engine import train_full_author

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--cache', required=True)
p.add_argument('--initialization', required=True)
p.add_argument('--out', required=True)
p.add_argument('--epochs', type=int, default=60)
p.add_argument('--patience', type=int, default=12)
p.add_argument('--stop-after-epochs', type=int)
p.add_argument('--resume', action='store_true')
a = p.parse_args()
manifest, arrays = load_author_cache(a.cache)
for name, digest in manifest['source_hashes'].items():
    if sha256_file(name) != digest:
        raise ValueError('public source changed: ' + name)
paths = ['scripts/train_reg_full_author.py', 'src/minimol/training/reg_full_author_engine.py',
         'src/minimol/training/reg_author_split_data.py', 'src/minimol/models/reg_gated.py',
         'src/minimol/models/tiny_screen.py', 'src/minimol/models/blocks.py',
         'src/minimol/training/loop.py', 'src/minimol/training/checkpoint.py',
         'src/minimol/training/reg_feature_transfer.py', 'src/minimol/training/reg_assay_objectives.py',
         'src/minimol/training/reg_array_train.py', 'src/minimol/training/reg_array_data.py',
         'src/minimol/training/reg_length_train.py', 'src/minimol/training/reg_length_batches.py',
         a.initialization, str(Path(a.cache) / 'manifest.json')]
provenance = manifest['source_hashes'] | {path: sha256_file(path) for path in paths}
train_full_author(arrays, manifest, a.out, initialization=a.initialization,
                  provenance=provenance, epochs=a.epochs, patience=a.patience,
                  stop_after_epochs=a.stop_after_epochs, resume=a.resume)
