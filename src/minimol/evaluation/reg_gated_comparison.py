"""Paired development comparison, without claiming independent superiority."""
import numpy as np


def compare_gated(candidate, reference, *, replicates=2000):
    for key in ['sequence_hash', 'groups', 'y', 'mask']:
        if not np.array_equal(candidate[key], reference[key], equal_nan=key == 'y'):
            raise ValueError('paired development objects differ: '+key)
    for key in ['data_sha256', 'split_version', 'held_out_thresholds']:
        if candidate['report'][key] != reference['report'][key]:
            raise ValueError('evaluation protocol differs: '+key)
    if set(candidate['report']['per_assay']) != set(reference['report']['per_assay']):
        raise ValueError('assays differ')
    delta = candidate['errors']-reference['errors']
    if not len(delta) or not np.isfinite(delta).all() or replicates < 2000:
        raise ValueError('finite nonempty errors and >=2000 replicates required')
    _, ids = np.unique(reference['groups'], return_inverse=True)
    counts, sums = np.bincount(ids), np.bincount(ids, weights=delta)
    rng = np.random.default_rng(11)
    draws = []
    for _ in range(replicates):
        sample = rng.integers(0, len(counts), len(counts))
        draws.append(float(sums[sample].sum()/counts[sample].sum()))
    assays = {}
    for name, cr in candidate['report']['per_assay'].items():
        rr = reference['report']['per_assay'][name]
        if cr['n'] != rr['n'] or cr['mae'] is None or rr['mae'] is None:
            raise ValueError('missing/noncomparable assay MAE')
        assays[name] = {'candidate_mae': cr['mae'], 'reference_mae': rr['mae'],
                        'mae_delta': cr['mae']-rr['mae']}
    cm = float(np.mean([v['candidate_mae'] for v in assays.values()]))
    rm = float(np.mean([v['reference_mae'] for v in assays.values()]))
    rb = float(reference['errors'].mean())
    return {'candidate_brier': float(candidate['errors'].mean()), 'reference_brier': rb,
            'relative_brier_gain': -float(delta.mean())/rb if rb else None,
            'descriptive_brier_delta_ci975': np.quantile(draws, [.0125, .9875]).tolist(),
            'candidate_macro_mae': cm, 'reference_macro_mae': rm,
            'relative_macro_mae_gain': (rm-cm)/rm if rm else None,
            'per_assay': assays, 'groups': len(counts), 'objects': len(delta),
            'candidate_epochs': candidate['report']['epochs_ran'],
            'reference_epochs': reference['report']['epochs_ran'],
            'scope': 'single-seed development; unequal training budgets; not architecture-only causal evidence',
            'uncertainty': 'paired locus-group bootstrap; descriptive 97.5% interval for two comparisons; excludes seed variability',
            'release_decision': 'NOT_READY'}
