"""Paired development confirmation across training seeds and interval groups."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from minimol.models.tiny_screen import event_probability
from minimol.tracking import sha256_file


def read_reg_result(directory):
    directory = Path(directory)
    report = json.loads((directory/'metrics.json').read_text())
    if report.get('official_test_used') is not False or report.get('official_validation_used') is not False:
        raise ValueError('only inner development may be used here')
    if not report.get('data_sha256') or not report.get('source_hashes'):
        raise ValueError('legacy/unverified recipe provenance')
    if report['checkpoint_sha256'] != sha256_file(directory/'checkpoint_best.pt'):
        raise ValueError('recipe checkpoint changed')
    with np.load(directory/'development_predictions.npz', allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in ['mu', 'scale', 'y', 'mask', 'sequence_hash', 'locus_group',
                                         'held_out_thresholds', 'temperature']}
    mu, scale, y, mask = [arrays[k] for k in ['mu', 'scale', 'y', 'mask']]
    if mu.shape != y.shape or scale.shape != y.shape or mask.shape != y.shape:
        raise ValueError('prediction shapes differ')
    if (not np.isfinite(mu).all() or not np.isfinite(scale).all() or (scale <= 0).any()
            or not np.isfinite(y[mask]).all()):
        raise ValueError('invalid prediction values')
    temperature = float(arrays['temperature'][0])
    if not math.isfinite(temperature) or temperature <= 0 or not math.isclose(temperature, report['temperature'], rel_tol=1e-6):
        raise ValueError('temperature mismatch')
    if arrays['held_out_thresholds'].tolist() != report['held_out_thresholds']:
        raise ValueError('threshold mismatch')
    probability = event_probability(torch.from_numpy(mu), torch.from_numpy(arrays['held_out_thresholds']),
                                    torch.from_numpy(scale), temperature).numpy()
    target = y[..., None] > arrays['held_out_thresholds']
    selected = np.broadcast_to(mask[..., None], probability.shape)
    errors = (((probability-target)**2)*selected).sum((1, 2))/np.maximum(1, selected.sum((1, 2)))
    keep = mask.any(-1)
    groups = arrays['locus_group'][keep]
    if len(np.unique(arrays['sequence_hash'])) != len(mu) or not all(isinstance(v, str) and v for v in groups):
        raise ValueError('unique sequence IDs and complete interval groups required')
    errors = errors[keep]
    if not math.isclose(float(errors.mean()), report['development_object_macro_brier'], abs_tol=1e-6):
        raise ValueError('stored Brier differs from predictions')
    return {'report': report, 'errors': errors, 'groups': groups,
            'sequence_hash': arrays['sequence_hash'][keep], 'y': y[keep], 'mask': mask[keep]}


def paired_seed_confirmation(results, *, replicates=2000):
    if replicates < 2000:
        raise ValueError('at least2000 bootstrap replicates required')
    if set(results) != {11, 23, 47} or any(set(r) != {'huber', 'distribution', 'positional'} for r in results.values()):
        raise ValueError('all three prospective seeds and recipes are required')
    reference = results[11]['huber']
    for seed, recipes in results.items():
        for name, result in recipes.items():
            report = result['report']
            if (report['seed'] != seed or report['recipe'] != name
                    or report['data_sha256'] != reference['report']['data_sha256']
                    or report['source_hashes'] != reference['report']['source_hashes']
                    or report['held_out_thresholds'] != reference['report']['held_out_thresholds']
                    or report['epochs_budget'] != 20 or report['patience'] != 5):
                raise ValueError('seed/recipe/data/source identity mismatch')
            for key in ['sequence_hash', 'groups', 'y', 'mask']:
                if not np.array_equal(result[key], reference[key], equal_nan=key == 'y'):
                    raise ValueError('paired development objects differ')
    _, indices = np.unique(reference['groups'], return_inverse=True)
    counts = np.bincount(indices)
    comparisons = {}
    for name in ['distribution', 'positional']:
        seed_deltas = {seed: float((r[name]['errors']-r['huber']['errors']).mean()) for seed, r in results.items()}
        delta = np.mean([r[name]['errors']-r['huber']['errors'] for r in results.values()], axis=0)
        sums = np.bincount(indices, weights=delta)
        rng = np.random.default_rng(11)
        sampled = []
        for _ in range(replicates):
            drawn = rng.integers(0, len(counts), size=len(counts))
            sampled.append(float(sums[drawn].sum()/counts[drawn].sum()))
        low, high = np.quantile(sampled, [.0125, .9875])
        baseline = float(np.mean([r['huber']['errors'].mean() for r in results.values()]))
        relative = -float(delta.mean())/baseline if baseline > 0 else None
        comparisons[name] = {'mean_brier_delta': float(delta.mean()), 'relative_improvement': relative,
            'adjusted_ci975': [float(low), float(high)], 'seed_deltas': seed_deltas,
            'seed_delta_std': float(np.std(list(seed_deltas.values()), ddof=1)),
            'pass': relative is not None and relative >= .02 and high < 0 and all(d < 0 for d in seed_deltas.values())}
    return {'seeds': [11, 23, 47], 'comparisons': comparisons, 'groups': len(counts),
            'objects': len(reference['errors']), 'bootstrap_replicates': replicates,
            'uncertainty': 'Interval-group bootstrap of per-object deltas averaged across seeds. Seed dispersion separate. Bonferroni2 comparisons; not a training-seed uncertainty interval.',
            'development_decision': 'PASS_FOR_INDEPENDENT_EVALUATION' if any(c['pass'] for c in comparisons.values()) else 'NO_GO',
            'release_decision': 'NOT_READY',
            'scope': 'Epoch-selected inner development, not an independent test. Different parameter counts; LOCAL_USE data/model restrictions remain.'}
