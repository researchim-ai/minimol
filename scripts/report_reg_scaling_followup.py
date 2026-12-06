#!/usr/bin/env python3
"""Three-seed development comparison for a development-selected size."""
import argparse
from pathlib import Path

import numpy as np

from minimol.evaluation.decision_repair import verify_receipts
from minimol.evaluation.reg_confirmation import read_reg_result
from minimol.training.decision_workflow import atomic_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--stage', required=True)
p.add_argument('--screen-stage', required=True)
p.add_argument('--out', required=True)
a = p.parse_args()
root, screen = Path(a.stage), Path(a.screen_stage)
plan, state = verify_receipts(root)
_, parent = verify_receipts(screen)
if parent['status'] != 'completed':
    raise ValueError('completed parent required')
recipes = {j.name.split('_', 1)[1] for j in plan.jobs if j.name.startswith('seed')}
if len(recipes) != 1:
    raise ValueError('exactly one selected size required')
recipe = recipes.pop()
if not {f'seed{s}_{recipe}' for s in [23, 47]} <= set(state['completed']):
    raise ValueError('completed fresh seeds required')
_, original = verify_receipts(Path('artifacts/reg_biological_confirmation_v3'))
if original['status'] != 'completed':
    raise ValueError('completed reference required')
deltas, base_scores, scores, seed_results = [], [], [], {}
first = None
for seed in [11, 23, 47]:
    candidate = read_reg_result((screen if seed == 11 else root)/'runs'/f'seed{seed}'/recipe)
    reference = read_reg_result(Path('artifacts/reg_biological_confirmation_v3/runs')/f'seed{seed}'/'positional')
    first = reference if first is None else first
    for result in [candidate, reference]:
        for key in ['sequence_hash', 'groups', 'y', 'mask']:
            if not np.array_equal(first[key], result[key], equal_nan=key == 'y'):
                raise ValueError('paired objects differ')
    delta = candidate['errors']-reference['errors']
    deltas.append(delta)
    scores.append(float(candidate['errors'].mean()))
    base_scores.append(float(reference['errors'].mean()))
    seed_results[str(seed)] = {'candidate_brier': scores[-1], 'reference_brier': base_scores[-1],
        'mean_delta': float(delta.mean()), 'per_assay': candidate['report']['per_assay']}
delta = np.mean(deltas, axis=0)
names, indices = np.unique(first['groups'], return_inverse=True)
counts, sums = np.bincount(indices), np.bincount(indices, weights=delta)
rng, draws = np.random.default_rng(11), []
for _ in range(2000):
    ids = rng.integers(0, len(names), len(names))
    draws.append(float(sums[ids].sum()/counts[ids].sum()))
atomic_json(a.out, {'scope': 'Development-selected size; seed11 used for selection, all seeds use same development split; no independent superiority claim',
    'recipe': recipe, 'seeds': seed_results, 'mean_brier': float(np.mean(scores)),
    'reference_mean_brier': float(np.mean(base_scores)), 'relative_gain': float(1-np.mean(scores)/np.mean(base_scores)),
    'descriptive_group_bootstrap_ci95': np.quantile(draws, [.025, .975]).tolist(),
    'old_test_reused': False, 'release_decision': 'NOT_READY', 'license_status': 'LOCAL_USE'})
