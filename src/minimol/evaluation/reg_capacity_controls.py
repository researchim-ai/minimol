"""Post-holdout development diagnostics, never a new independent test claim."""
from __future__ import annotations

import math

import numpy as np

CONTROLS = ('huber_matched', 'positional_huber')
SEEDS = (11, 23, 47)


def compare_controls(reference, controls, *, replicates=2000):
    if set(reference) != set(SEEDS) or set(controls) != set(SEEDS) or replicates < 2000:
        raise ValueError('all three prospective seeds and2000bootstrap draws required')
    first = reference[11]
    provenance = None
    for seed in SEEDS:
        if set(controls[seed]) != set(CONTROLS):
            raise ValueError('both predeclared controls required for every seed')
        entries = [('positional', reference[seed])]+list(controls[seed].items())
        for recipe, result in entries:
            report = result['report']
            if (report['recipe'] != recipe or report['seed'] != seed or report['epochs_budget'] != 20
                    or report['patience'] != 5 or report['data_sha256'] != first['report']['data_sha256']
                    or report['held_out_thresholds'] != first['report']['held_out_thresholds']):
                raise ValueError('reference/control recipe, seed or data budget differs')
            for key in ['sequence_hash', 'groups', 'y', 'mask']:
                if not np.array_equal(result[key], first[key], equal_nan=key == 'y'):
                    raise ValueError('paired development objects differ')
            errors = result['errors']
            if len(errors) != len(first['errors']) or not np.isfinite(errors).all() or (errors < 0).any() or (errors > 1).any():
                raise ValueError('finite bounded object Brier required')
            if recipe in CONTROLS:
                if provenance is None:
                    provenance = report['source_hashes']
                if not provenance or report['source_hashes'] != provenance:
                    raise ValueError('control series must share the same frozen source')
    names, indices = np.unique(first['groups'], return_inverse=True)
    if len(names) < 2:
        raise ValueError('multiple locus groups required')
    counts = np.bincount(indices)
    comparisons = {}
    for recipe in CONTROLS:
        delta = np.mean([reference[s]['errors']-controls[s][recipe]['errors'] for s in SEEDS], axis=0)
        sums = np.bincount(indices, weights=delta)
        rng = np.random.default_rng(11)
        draws = []
        for _ in range(replicates):
            ids = rng.integers(0, len(names), len(names))
            draws.append(float(sums[ids].sum()/counts[ids].sum()))
        low, high = np.quantile(draws, [.0125, .9875])
        baseline = float(np.mean([controls[s][recipe]['errors'].mean() for s in SEEDS]))
        seed_deltas = [float((reference[s]['errors']-controls[s][recipe]['errors']).mean()) for s in SEEDS]
        relative = float(-delta.mean()/baseline) if baseline > 0 else None
        comparisons[recipe] = {'reference_mean_brier': float(np.mean([reference[s]['errors'].mean() for s in SEEDS])),
            'control_mean_brier': baseline, 'mean_brier_delta': float(delta.mean()),
            'relative_gain_vs_control': relative, 'adjusted_ci975': [float(low), float(high)],
            'seed_deltas': seed_deltas,
            'reference_parameters': first['report']['param_count'],
            'control_parameters': controls[11][recipe]['report']['param_count'],
            'supports_improvement_over_control': relative is not None and relative >= .02
            and high < 0 and all(v < 0 for v in seed_deltas)}
    if not all(math.isfinite(c['mean_brier_delta']) for c in comparisons.values()):
        raise ValueError('invalid comparison')
    return {'scope': 'Post-holdout development diagnostic. Existing positional reference is reused; source versions differ and legacy numerical equivalence is unit-tested. No new independent superiority claim.',
        'seeds': list(SEEDS), 'objects': len(first['errors']), 'groups': len(names),
        'comparisons': comparisons, 'bootstrap_replicates': replicates, 'old_test_reused': False,
        'release_decision': 'NOT_READY', 'license_status': 'LOCAL_USE'}
