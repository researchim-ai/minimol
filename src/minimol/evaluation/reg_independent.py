"""Freeze selected Reg models before opening the official chromosome holdout."""
from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path

import numpy as np

from minimol.evaluation.decision_repair import verify_receipts
from minimol.evaluation.reg_biological_confirmation import (
    biological_confirmation,
    read_biological_result,
)
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import atomic_json


def freeze_evaluation(stage, data, out):
    stage, data = Path(stage), Path(data)
    out = Path(out) if out is not None else None
    if out is not None and out.exists():
        raise ValueError('frozen protocol already exists')
    plan, status = verify_receipts(stage)
    if status['status'] != 'completed' or 'report' not in status['completed']:
        raise ValueError('completed confirmation receipts required before test access')
    results = {s: {r: read_biological_result(stage/'runs'/f'seed{s}'/r)
                   for r in ['huber', 'distribution', 'positional']} for s in [11, 23, 47]}
    confirmation = biological_confirmation(results)
    saved = json.loads((stage/'confirmation.json').read_text())
    if json.loads(json.dumps(confirmation)) != saved or confirmation['development_decision'] != 'PASS_FOR_INDEPENDENT_EVALUATION':
        raise ValueError('verified passing confirmation required; no holdout opened')
    selected = confirmation['selected_recipe']
    digest = sha256_file(data)
    if any(v['report']['data_sha256'] != digest for recipes in results.values() for v in recipes.values()):
        raise ValueError('evaluation source differs from frozen training source')
    inputs = {str(stage/'confirmation.json'): sha256_file(stage/'confirmation.json'), str(data): digest}
    models = []
    for seed in [11, 23, 47]:
        for recipe in ['huber', selected]:
            run = stage/'runs'/f'seed{seed}'/recipe
            report = results[seed][recipe]['report']
            scale = None
            if recipe == 'huber':
                with np.load(run/'development_predictions.npz', allow_pickle=False) as arrays:
                    values = arrays['scale']
                    if not np.array_equal(values, np.broadcast_to(values[:1], values.shape)):
                        raise ValueError('regression calibration scale is not constant per assay')
                    scale = values[0].tolist()
            for name in ['metrics.json', 'checkpoint_best.pt', 'development_predictions.npz']:
                inputs[str(run/name)] = sha256_file(run/name)
            models.append({'seed': seed, 'recipe': recipe, 'run': str(run),
                           'temperature': report['temperature'], 'constant_scale': scale})
    # Code inputs are frozen before any test labels are read.
    paths = ['scripts/evaluate_reg_independent.py', __file__,
             'src/minimol/evaluation/reg_holdout_data.py', 'src/minimol/training/reg_array_train.py',
             'src/minimol/training/reg_array_data.py', 'src/minimol/training/checkpoint.py',
             'src/minimol/models/tiny_screen.py', 'src/minimol/models/blocks.py',
             'src/minimol/data/normalize.py', 'src/minimol/data/sequences.py']
    for name in paths:
        inputs[str(Path(name))] = sha256_file(Path(name))
    value = {'version': 'reg_independent_v1', 'source_stage': str(stage), 'data': str(data),
        'evaluation_split': 'test', 'selected_recipe': selected, 'seeds': [11, 23, 47], 'models': models,
        'assays': list(results[11]['huber']['report']['per_assay']),
        'held_out_thresholds': results[11]['huber']['report']['held_out_thresholds'],
        'input_hashes': inputs, 'runtime_versions': {name: importlib.metadata.version(name) for name in ['torch', 'numpy', 'pandas']}, 'inference': {'device_type': 'cuda', 'dtype': 'float32', 'batch_size': 128},
        'relative_brier_gain': .02, 'assay_choice_max_drop': .01, 'minimum_groups': 30,
        'bootstrap_replicates': 2000, 'test_labels_opened': False,
        'scope': 'One preselected compact recipe vs matched huber, mean paired seed deltas on official chromosome test. No calibration refit or model selection on test; LOCAL_USE. Not superiority to external/5M models.'}
    if out is not None:
        atomic_json(out, value)
    return value


def compare_independent(candidate_errors, baseline_errors, groups, candidate_choice, baseline_choice,
                        *, replicates=2000):
    candidate, baseline = np.asarray(candidate_errors), np.asarray(baseline_errors)
    groups = np.asarray(groups)
    if (candidate.shape != baseline.shape or candidate.ndim != 2 or candidate.shape[0] != 3
            or candidate.shape[1] != len(groups) or not np.isfinite(candidate).all()
            or not np.isfinite(baseline).all() or (candidate < 0).any() or (baseline < 0).any()
            or not (candidate <= 1).all() or not (baseline <= 1).all() or replicates < 2000):
        raise ValueError('three matched seeds with finite bounded Brier errors required')
    names, indices = np.unique(groups, return_inverse=True)
    if len(names) < 30 or not all(isinstance(g, str) and g for g in names):
        raise ValueError('at least30 complete independent interval groups required')
    cc, bc = np.asarray(candidate_choice), np.asarray(baseline_choice)
    if cc.shape != bc.shape or cc.ndim != 2 or cc.shape[0] != 3 or cc.shape[1] == 0 or cc.dtype != np.bool_ or bc.dtype != np.bool_:
        raise ValueError('matched complete-assay choice outcomes required')
    delta = candidate-baseline
    averaged = delta.mean(0)
    sums = np.bincount(indices, weights=averaged)
    counts = np.bincount(indices)
    rng = np.random.default_rng(11)
    draws = []
    for _ in range(replicates):
        ids = rng.integers(0, len(names), len(names))
        draws.append(float(sums[ids].sum()/counts[ids].sum()))
    low, high = np.quantile(draws, [.025, .975])
    relative = float(-averaged.mean()/baseline.mean()) if baseline.mean() > 0 else None
    accuracy_delta = float(cc.mean()-bc.mean())
    passed = (relative is not None and relative >= .02 and high < 0
              and bool((delta.mean(1) < 0).all()) and accuracy_delta >= -.01-1e-12)
    return {'evaluation_decision': 'PASS_ON_THIS_HOLDOUT' if passed else 'NO_GO',
        'candidate_brier': float(candidate.mean()), 'baseline_brier': float(baseline.mean()),
        'relative_brier_gain': relative, 'mean_brier_delta': float(averaged.mean()),
        'paired_group_ci95': [float(low), float(high)], 'seed_deltas': delta.mean(1).tolist(),
        'assay_choice_accuracy_delta': accuracy_delta, 'objects': len(groups), 'groups': len(names),
        'bootstrap_replicates': replicates, 'release_decision': 'NOT_READY',
        'scope': 'One fixed comparison, grouped interval bootstrap after averaging seed deltas. Seed uncertainty not estimated; no test-based retuning permitted.'}
