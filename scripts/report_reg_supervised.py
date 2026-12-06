#!/usr/bin/env python3
"""Paired inner-development diagnostics for the supervised60epoch experiments."""
import argparse
from pathlib import Path

import numpy as np

from minimol.evaluation.decision_repair import verify_receipts
from minimol.evaluation.reg_confirmation import read_reg_result
from minimol.training.decision_workflow import atomic_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--stage', required=True)
p.add_argument('--out', required=True)
a = p.parse_args()
root = Path(a.stage)
_, state = verify_receipts(root)
recipes = ['positional_1m', 'positional_1m_rc']
if not {'seed11_'+r for r in recipes} <= set(state['completed']):
    raise ValueError('completed training receipts required')
_, original = verify_receipts(Path('artifacts/reg_scaling_v1'))
if original['status'] != 'completed':
    raise ValueError('verified20epoch reference required')
ref = read_reg_result('artifacts/reg_scaling_v1/runs/seed11/positional_1m')
names, ids = np.unique(ref['groups'], return_inverse=True)
counts = np.bincount(ids)
results = {}
for recipe in recipes:
    candidate = read_reg_result(root/'runs/seed11'/recipe)
    for key in ['sequence_hash', 'groups', 'y', 'mask']:
        if not np.array_equal(candidate[key], ref[key], equal_nan=key == 'y'):
            raise ValueError('paired objects differ')
    r = candidate['report']
    if r['epochs_budget'] != 60 or r['patience'] != 12 or r['teacher_used'] is not False:
        raise ValueError('training protocol differs')
    delta = candidate['errors']-ref['errors']
    sums = np.bincount(ids, weights=delta)
    draws, rng = [], np.random.default_rng(11)
    for _ in range(2000):
        sample = rng.integers(0, len(names), len(names))
        draws.append(float(sums[sample].sum()/counts[sample].sum()))
    results[recipe] = {'brier': float(candidate['errors'].mean()),
        'relative_gain_vs20epoch': float(-delta.mean()/ref['errors'].mean()),
        'descriptive_adjusted_ci975': np.quantile(draws, [.0125, .9875]).tolist(),
        'epochs_ran': r['epochs_ran'], 'parameters': r['param_count'], 'per_assay': r['per_assay']}
atomic_json(a.out, {'scope': 'Single-seed post-holdout inner-development diagnostic; extended cosine schedule and RC arms, no independent quality claim',
    'reference_brier': float(ref['errors'].mean()), 'results': results,
    'old_test_reused': False, 'teacher_used': False, 'license_status': 'LOCAL_USE', 'release_decision': 'NOT_READY'})
