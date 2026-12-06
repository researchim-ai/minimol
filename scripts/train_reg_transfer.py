#!/usr/bin/env python3
"""Fresh development-only regression controls; never reads the official test."""
import argparse
from pathlib import Path

from minimol.tracking import sha256_file
from minimol.training.reg_activity_sampling import activity_loader
from minimol.training.reg_array_data import load_cache
from minimol.training.reg_length_train import grouped_loader
from minimol.training.reg_transfer_engine import train_transfer_recipe
from minimol.training.train_tiny_screen import screen_provenance

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--cache', required=True)
p.add_argument('--data', required=True)
p.add_argument('--split', required=True)
p.add_argument('--out', required=True)
p.add_argument('--recipe', choices=['author_transfer'], required=True)
p.add_argument('--seed', type=int, required=True)
p.add_argument('--epochs', type=int, default=20)
p.add_argument('--patience', type=int, default=5)
p.add_argument('--stop-after-epochs', type=int)
p.add_argument('--activity-duplicate', action='store_true')
p.add_argument('--resume', action='store_true')
a = p.parse_args()
manifest, partitions = load_cache(a.cache)
provenance = screen_provenance(Path(a.data), Path(a.split))
if provenance['data_sha256'] != manifest['data_sha256'] or provenance['source_hashes'] != manifest['source_hashes']:
    raise ValueError('cache no longer matches original data/code/split')
paths = ['src/minimol/models/reg_author_fresh.py', 'artifacts/basset_transfer_audit_v1/parent.pkl', 'src/minimol/training/reg_activity_sampling.py', 'artifacts/specialist_sources_v1/malinois_checkpoint.pt', 'artifacts/specialist_sources_v1/boda2/boda/model/basset.py', 'artifacts/specialist_sources_v1/boda2/boda/model/custom_layers.py', 'artifacts/specialist_sources_v1/boda2/boda/model/loss_functions.py', 'artifacts/specialist_sources_v1/boda2/boda/common/constants.py', 'src/minimol/models/specialist_adapters.py', 'src/minimol/models/reg_author_transfer.py', 'src/minimol/training/reg_assay_objectives.py', 'scripts/train_reg_transfer.py', 'src/minimol/training/reg_transfer_engine.py',
    'src/minimol/training/reg_array_data.py', 'src/minimol/training/reg_array_train.py',
    'src/minimol/training/reg_length_batches.py', 'src/minimol/training/reg_length_train.py']
provenance['source_hashes'].update({name: sha256_file(Path(name)) for name in paths})
provenance['source_hashes']['array_manifest'] = sha256_file(Path(a.cache)/'manifest.json')
out = Path(a.out)
train_transfer_recipe(a.recipe, partitions, manifest['assays'], out, provenance=provenance,
    split_version=manifest['split_version'], seed=a.seed, epochs=a.epochs, patience=a.patience,
    resume_from=out/'checkpoint_last.pt' if a.resume and (out/'checkpoint_last.pt').exists() else None,
    stop_after_epochs=a.stop_after_epochs, loader_factory=activity_loader if a.activity_duplicate else grouped_loader, pipeline='activity_duplicate_v1' if a.activity_duplicate else 'reg_length_grouped_v1')
