"""Reg Brier confirmation with the prospective assay-choice guardrail."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from minimol.evaluation.reg_confirmation import paired_seed_confirmation, read_reg_result


def read_biological_result(directory):
    result = read_reg_result(directory)
    with np.load(Path(directory)/'development_predictions.npz', allow_pickle=False) as data:
        keep = data['mask'].any(-1)
        mu = data['mu'][keep]
    y, mask = result['y'], result['mask']
    complete = mask.all(-1) & ((y == y.max(-1, keepdims=True)).sum(-1) == 1)
    result['assay_choice_correct'] = (mu[complete].argmax(-1) == y[complete].argmax(-1))
    result['assay_choice_groups'] = result['groups'][complete]
    result['per_assay_mae'] = [float(np.abs(mu[mask[:, i], i]-y[mask[:, i], i]).mean())
                             if mask[:, i].any() else None for i in range(y.shape[1])]
    return result


def biological_confirmation(results):
    report = paired_seed_confirmation(results)
    reference = results[11]['huber']
    count = len(reference['assay_choice_correct'])
    unique_best = (reference['y'] == reference['y'].max(-1, keepdims=True)).sum(-1) == 1
    if count == 0 or count != int((reference['mask'].all(-1) & unique_best).sum()):
        raise ValueError('complete-assay objects required for choice guardrail')
    for recipes in results.values():
        for result in recipes.values():
            correct = result['assay_choice_correct']
            if (correct.dtype != np.bool_ or correct.shape != (count,)
                    or not np.array_equal(result['assay_choice_groups'], reference['assay_choice_groups'])):
                raise ValueError('assay-choice objects/groups differ')
    baseline = float(np.mean([r['huber']['assay_choice_correct'].mean() for r in results.values()]))
    for name, comparison in report['comparisons'].items():
        accuracy = float(np.mean([r[name]['assay_choice_correct'].mean() for r in results.values()]))
        passed = accuracy >= baseline-.01-1e-12
        comparison['assay_choice'] = {'objects_per_seed': count, 'baseline_accuracy': baseline,
            'candidate_accuracy': accuracy, 'accuracy_delta': accuracy-baseline,
            'maximum_drop': .01, 'pass': passed,
            'scope': 'Complete-assay objects with unique measured best assay. Mean of matched seed accuracies; no independent training-seed CI claimed.'}
        comparison['pass'] = comparison['pass'] and passed
    passing = [name for name, c in report['comparisons'].items() if c['pass']]
    report['development_decision'] = 'PASS_FOR_INDEPENDENT_EVALUATION' if passing else 'NO_GO'
    report['selected_recipe'] = min(passing, key=lambda name: (
        report['comparisons'][name]['mean_brier_delta'],
        results[11][name]['report'].get('param_count', float('inf')), name)) if passing else None
    report['selection_rule'] = 'Among recipes passing Brier/CI/all-seeds and assay-choice guards, choose smallest mean development Brier; ties prefer fewer parameters, then name.'
    report['per_assay_mae'] = {name: np.mean([r[name]['per_assay_mae'] for r in results.values()], axis=0).tolist()
                              for name in ['huber', 'distribution', 'positional']}
    report['scope'] += ' Assay-choice drop<=1pp required. Per-assay MAE shown separately. This comparison does not establish superiority to5M/external models.'
    return report
