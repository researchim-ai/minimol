#!/usr/bin/env python3
"""Compare the new readout with both completed60epoch supervised controls."""
import argparse
from pathlib import Path

import numpy as np

from minimol.evaluation.decision_repair import verify_receipts
from minimol.evaluation.reg_confirmation import read_reg_result
from minimol.training.decision_workflow import atomic_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--stage', required=True)
p.add_argument('--parent', required=True)
p.add_argument('--out', required=True)
a = p.parse_args()
root, parent = Path(a.stage), Path(a.parent)
_, state = verify_receipts(root)
_, before = verify_receipts(parent)
if 'seed11_assay_positional_rc' not in state['completed'] or before['status'] != 'completed':
    raise ValueError('verified completed producers required')
candidate = read_reg_result(root/'run')
results = {}
for recipe in ['positional_1m', 'positional_1m_rc']:
    ref = read_reg_result(parent/'runs/seed11'/recipe)
    for key in ['sequence_hash', 'groups', 'y', 'mask']:
        if not np.array_equal(candidate[key], ref[key], equal_nan=key == 'y'):
            raise ValueError('paired objects differ')
    names, ids = np.unique(ref['groups'], return_inverse=True)
    delta = candidate['errors']-ref['errors']
    counts, sums = np.bincount(ids), np.bincount(ids, weights=delta)
    rng, draws = np.random.default_rng(11), []
    for _ in range(2000):
        sample = rng.integers(0, len(names), len(names))
        draws.append(float(sums[sample].sum()/counts[sample].sum()))
    results[recipe] = {'reference_brier': float(ref['errors'].mean()),
        'relative_brier_gain': float(-delta.mean()/ref['errors'].mean()),
        'descriptive_adjusted_ci975': np.quantile(draws, [.0125, .9875]).tolist(),
        'reference_per_assay': ref['report']['per_assay']}
r = candidate['report']
if r['param_count'] > 1000000:
    raise ValueError('strict one-million parameter cap exceeded')
atomic_json(a.out, {'scope': 'Single-seed development architecture ablation; not independent superiority',
    'candidate_brier': float(candidate['errors'].mean()), 'parameters': r['param_count'],
    'per_assay': r['per_assay'], 'comparisons': results, 'epochs_ran': r['epochs_ran'],
    'budget_reset': False, 'teacher_used': False, 'old_test_reused': False,
    'license_status': 'LOCAL_USE', 'release_decision': 'NOT_READY'})
