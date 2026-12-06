#!/usr/bin/env python3
"""Train a fresh provenance-bound Reg recipe using immutable array cache."""
import argparse
from pathlib import Path

from minimol.tracking import sha256_file
from minimol.training.reg_array_data import load_cache
from minimol.training.reg_array_train import train_array_recipe
from minimol.training.train_tiny_screen import screen_provenance

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--cache', required=True)
p.add_argument('--data', required=True)
p.add_argument('--split', required=True)
p.add_argument('--out', required=True)
p.add_argument('--recipe', choices=['huber', 'distribution', 'positional'], required=True)
p.add_argument('--seed', type=int, required=True)
p.add_argument('--epochs', type=int, default=20)
p.add_argument('--patience', type=int, default=5)
p.add_argument('--resume', action='store_true')
args = p.parse_args()
manifest, partitions = load_cache(args.cache)
provenance = screen_provenance(Path(args.data), Path(args.split))
if (provenance['data_sha256'] != manifest['data_sha256'] or provenance['source_hashes'] != manifest['source_hashes']):
    raise ValueError('cache producer provenance differs from actual data/code/split')
provenance['source_hashes'].update({name: sha256_file(Path(name)) for name in [
    'scripts/train_reg_array.py', 'src/minimol/training/reg_array_data.py',
    'src/minimol/training/reg_array_train.py']})
provenance['source_hashes']['array_manifest'] = sha256_file(Path(args.cache)/'manifest.json')
out = Path(args.out)
train_array_recipe(args.recipe, partitions, manifest['assays'], out, provenance=provenance,
    split_version=manifest['split_version'], seed=args.seed, epochs=args.epochs, patience=args.patience,
    resume_from=out/'checkpoint_last.pt' if args.resume and (out/'checkpoint_last.pt').exists() else None)
