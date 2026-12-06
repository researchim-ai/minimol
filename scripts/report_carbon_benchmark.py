#!/usr/bin/env python3
"""Collect verified paired pilot results; no training or official-test access."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from minimol.evaluation.carbon_benchmark import THRESHOLDS, object_errors
from minimol.evaluation.decision_repair import verify_receipts
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import atomic_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--a-stage', default='artifacts/carbon_benchmark_v2')
p.add_argument('--x-stage', default='artifacts/carbon_benchmark_v3')
p.add_argument('--out', required=True)
a = p.parse_args()
if Path(a.out).exists():
    raise ValueError('refusing to overwrite benchmark summary')
roots = [Path(a.a_stage), Path(a.x_stage)]
results, protocols = {}, []
for kind, root in zip(['a', 'x'], roots, strict=True):
    _, state = verify_receipts(root)
    if 'carbon_'+kind not in state['completed']:
        raise ValueError('completed verified Carbon producer required')
    protocol = json.loads((root/'protocol.json').read_text())
    protocols.append(protocol)
    result = json.loads((root/('carbon_'+kind)/'result.json').read_text())
    if result['protocol_sha256'] != sha256_file(root/'protocol.json'):
        raise ValueError('protocol identity differs')
    with np.load(root/'validation.npz') as d, np.load(root/('carbon_'+kind)/'predictions.npz') as pred:
        if not np.array_equal(d['sequence_hash'], pred['sequence_hash']):
            raise ValueError('prediction objects differ')
        errors = object_errors(pred['probabilities'], d['y'], d['mask'])
        if not np.isclose(errors.mean(), result['brier'], atol=1e-10):
            raise ValueError('score differs from predictions')
    results['carbon_'+kind] = result
if protocols[0]['selection'] != protocols[1]['selection']:
    raise ValueError('Carbon objects differ')
root = roots[0]
with np.load(root/'validation.npz') as d, np.load(root/'minimol_reference.npz') as ref:
    results['minimol_699k_seed11'] = {'brier': float(object_errors(ref['probabilities'], d['y'], d['mask']).mean()),
        'status': 'predeclared comparator; trained on full inner train'}
    for recipe in ['positional_1m', 'positional_2m']:
        path = Path('artifacts/reg_scaling_v1/runs/seed11')/recipe/'development_predictions.npz'
        if not path.exists():
            continue
        # Secondary descriptive results; never use these to redefine the primary comparator.
        with np.load(path) as pred:
            lookup = {str(v): i for i, v in enumerate(pred['sequence_hash'])}
            ids = [lookup[str(v)] for v in d['sequence_hash']]
            if not np.array_equal(d['y'], pred['y'][ids], equal_nan=True):
                raise ValueError('secondary comparator labels differ')
            probabilities = expit((pred['mu'][ids, :, None]-THRESHOLDS)/
                (pred['scale'][ids, :, None]*pred['temperature'][0]))
            results[recipe+'_seed11'] = {'brier': float(object_errors(probabilities, d['y'], d['mask']).mean()),
                'status': 'secondary post-hoc descriptive comparator; full inner train'}
prior = root/'train_prior.json'
if prior.exists():
    results['unconditional_train_prior'] = json.loads(prior.read_text())
atomic_json(a.out, {'scope': protocols[0]['scope'], 'results': results,
    'n_development_objects': 128, 'old_test_reused': False,
    'limitations': ['small development pilot', 'unequal supervised training exposure',
        'CarbonA frozen ridge adaptation, not full fine-tuning or native CDS task',
        'CarbonX NF4 conditional Yes/No, not BF16 free generation', 'unknown pretraining overlap'],
    'release_decision': 'NOT_READY'})
print(json.dumps({k: v['brier'] for k, v in results.items()}, indent=2))
