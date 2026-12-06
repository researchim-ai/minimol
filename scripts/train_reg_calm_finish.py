#!/usr/bin/env python3
"""Fixed two-epoch cooldown with intact author weights/Adam moments."""
import argparse
import json

from minimol.tracking import sha256_file
from minimol.training.reg_author_split_data import load_author_cache
from minimol.training.reg_calm_finish import calm_finish

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--out', required=True)
a = p.parse_args()
manifest, arrays = load_author_cache('data/processed/malinois_full_author_v1')
source = 'artifacts/reg_cycle_finish_v1/run/checkpoint_cycle.pt'
reference = json.load(open('artifacts/reg_expanded_v1/run/training_result.json'))['best_validation_mae']
files = ['src/minimol/training/reg_calm_finish.py', 'scripts/train_reg_calm_finish.py', source]
print(json.dumps(calm_finish(arrays, manifest, a.out, source=source, reference_mae=reference,
    provenance={f: sha256_file(f) for f in files}), indent=2))
