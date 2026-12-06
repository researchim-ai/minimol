#!/usr/bin/env python3
"""Fresh development-only positional scaling; never reads the official test."""
import argparse
from pathlib import Path

from minimol.tracking import sha256_file
from minimol.training.reg_array_data import load_cache
from minimol.training.reg_gated_loss_engine import train_gated_loss_recipe
from minimol.training.reg_length_train import grouped_loader
from minimol.training.train_tiny_screen import screen_provenance

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--cache', required=True)
p.add_argument('--data', required=True)
p.add_argument('--split', required=True)
p.add_argument('--out', required=True)
p.add_argument('--recipe', choices=['gated_positional'], required=True)
p.add_argument('--seed', type=int, required=True)
p.add_argument('--epochs', type=int, default=20)
p.add_argument('--patience', type=int, default=5)
p.add_argument('--resume', action='store_true')
a = p.parse_args()
manifest, partitions = load_cache(a.cache)
provenance = screen_provenance(Path(a.data), Path(a.split))
if provenance['data_sha256'] != manifest['data_sha256'] or provenance['source_hashes'] != manifest['source_hashes']:
    raise ValueError('cache no longer matches original data/code/split')
paths = ['src/minimol/training/reg_assay_objectives.py', 'src/minimol/models/reg_gated.py', 'src/minimol/models/reg_assay_positional.py', 'src/minimol/models/reg_supervised_r2.py', 'src/minimol/models/reg_scaled.py', 'scripts/train_reg_gated_loss.py', 'src/minimol/training/reg_gated_loss_engine.py',
    'src/minimol/training/reg_array_data.py', 'src/minimol/training/reg_array_train.py',
    'src/minimol/training/reg_length_batches.py', 'src/minimol/training/reg_length_train.py']
provenance['source_hashes'].update({name: sha256_file(Path(name)) for name in paths})
provenance['source_hashes']['array_manifest'] = sha256_file(Path(a.cache)/'manifest.json')
out = Path(a.out)
train_gated_loss_recipe(a.recipe, partitions, manifest['assays'], out, provenance=provenance,
    split_version=manifest['split_version'], seed=a.seed, epochs=a.epochs, patience=a.patience,
    resume_from=out/'checkpoint_last.pt' if a.resume and (out/'checkpoint_last.pt').exists() else None,
    loader_factory=grouped_loader, pipeline='reg_length_grouped_v1')
