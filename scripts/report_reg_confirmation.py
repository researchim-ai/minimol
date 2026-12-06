#!/usr/bin/env python3
"""Confirm two Reg recipes against huber with matched frozen data and training seeds."""
import argparse
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.evaluation.reg_confirmation import paired_seed_confirmation, read_reg_result
from minimol.training.decision_workflow import atomic_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--stage', required=True)
p.add_argument('--out', required=True)
args = p.parse_args()
stage = Path(args.stage)
_, status = verify_receipts(stage)
required = {f'seed{seed}_{recipe}' for seed in [11, 23, 47] for recipe in ['huber', 'distribution', 'positional']}
if not required <= set(status['completed']):
    raise ValueError('all prospective recipe jobs must have verified receipts')
results = {seed: {recipe: read_reg_result(stage/'runs'/f'seed{seed}'/recipe)
                  for recipe in ['huber', 'distribution', 'positional']} for seed in [11, 23, 47]}
atomic_json(args.out, paired_seed_confirmation(results))
