#!/usr/bin/env python3
"""Finish the selected checkpoint's original LR cycle without a restart or new hyperparameters."""
import argparse
import json

from minimol.tracking import sha256_file
from minimol.training.reg_author_split_data import load_author_cache
from minimol.training.reg_cycle_finish import finish_cycle

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--out', required=True)
a = p.parse_args()
manifest, arrays = load_author_cache('data/processed/malinois_full_author_v1')
source = 'artifacts/reg_recipe_reproduction_rung6_v1/run/checkpoint_best.pt'
reference = json.load(open('artifacts/reg_expanded_v1/run/training_result.json'))['best_validation_mae']
files = ['src/minimol/training/reg_cycle_finish.py', 'scripts/finish_reg_author_cycle.py', source]
print(json.dumps(finish_cycle(arrays, a.out, checkpoint=source, reference_mae=reference, data_sha256=manifest['data_sha256'],
    provenance={p: sha256_file(p) for p in files}), indent=2))
