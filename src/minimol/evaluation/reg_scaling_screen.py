"""Budget admission and paired development-only capacity screen."""
import math

import numpy as np

RECIPES = ('positional_1m', 'positional_2m')


def admit_profiles(profiles, walls, remaining):
    projection = 0.
    for recipe in RECIPES:
        r = profiles[recipe]
        fit, elapsed = r['phase_seconds']['fit'], r['elapsed_seconds']
        peak = r['cuda_peak_allocated_bytes']
        if not (r['recipe'] == recipe and r['epochs_budget'] == 2 and r['epochs_ran'] == 2
                and all(math.isfinite(v) and v > 0 for v in [fit, elapsed, walls[recipe], peak])
                and fit <= elapsed <= 600 and elapsed <= walls[recipe]+5 and peak < 20*1024**3):
            raise ValueError('scaling profile time/memory/identity gate failed')
        projection += (fit*10+max(0, walls[recipe]-fit))*1.2
    return {'status': 'PASS' if projection+180 <= remaining else 'NO_GO',
            'projected_training_seconds_with_margin': projection, 'report_reserve_seconds': 180,
            'remaining_stage_seconds': remaining, 'margin': 1.2, 'old_test_reused': False}


def compare_screen(reference, candidates):
    if set(candidates) != set(RECIPES):
        raise ValueError('both predeclared sizes required')
    groups, indices = np.unique(reference['groups'], return_inverse=True)
    if len(groups) < 2:
        raise ValueError('multiple groups required')
    counts = np.bincount(indices)
    comparisons = {}
    source = None
    for recipe in RECIPES:
        candidate = candidates[recipe]
        r, base = candidate['report'], reference['report']
        if (r['recipe'] != recipe or r['seed'] != 11 or base['seed'] != 11
                or r['epochs_budget'] != 20 or r['patience'] != 5
                or r['data_sha256'] != base['data_sha256']
                or r['held_out_thresholds'] != base['held_out_thresholds']):
            raise ValueError('screen configuration differs')
        if not r['source_hashes'] or (source is not None and r['source_hashes'] != source):
            raise ValueError('scaling source differs')
        source = r['source_hashes']
        for key in ['sequence_hash', 'groups', 'y', 'mask']:
            if not np.array_equal(reference[key], candidate[key], equal_nan=key == 'y'):
                raise ValueError('paired development objects differ')
        errors = candidate['errors']
        if not np.isfinite(errors).all() or (errors < 0).any() or (errors > 1).any():
            raise ValueError('invalid object Brier')
        delta = errors-reference['errors']
        sums = np.bincount(indices, weights=delta)
        rng = np.random.default_rng(11)
        draws = []
        for _ in range(2000):
            ids = rng.integers(0, len(groups), len(groups))
            draws.append(sums[ids].sum()/counts[ids].sum())
        ci = np.quantile(draws, [.0125, .9875]).tolist()
        gain = float(-delta.mean()/reference['errors'].mean())
        comparisons[recipe] = {'brier': float(errors.mean()), 'relative_gain_vs_699k': gain,
            'candidate_minus_reference_ci975': ci, 'parameters': r['param_count'],
            'elapsed_seconds': r['elapsed_seconds'], 'per_assay': r['per_assay'],
            'promising_for_more_seeds': gain >= .01 and ci[1] < 0}
    return {'scope': 'Post-holdout development screen, seed11 only; no independent superiority claim',
        'seed': 11, 'reference_brier': float(reference['errors'].mean()), 'comparisons': comparisons,
        'old_test_reused': False, 'release_decision': 'NOT_READY', 'license_status': 'LOCAL_USE'}
