#!/usr/bin/env python3
"""Freeze a small paired development pilot; never open the official test."""
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from minimol.evaluation.carbon_benchmark import THRESHOLDS
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import atomic_json
from minimol.training.reg_array_data import load_cache

out = Path('artifacts/carbon_benchmark_v1')
if (out/'protocol.json').exists():
    raise ValueError('pilot already frozen')
manifest, partitions = load_cache('data/processed/malinois_array_v1')
selection = {}
for split, n in [('train', 2048), ('calibration', 64), ('validation', 128)]:
    a = partitions[split]
    order = np.argsort(a['sequence_hash'], kind='stable')
    chosen, seen = [], set()
    for i in order:
        group = str(a['locus_group'][i])
        if group not in seen and a['mask'][i].any():
            seen.add(group)
            chosen.append(i)
        if len(chosen) == n:
            break
    ids = np.array(chosen)
    np.savez_compressed(out/f'{split}.npz', **{k: np.asarray(v[ids]) for k, v in a.items()})
    selection[split] = {'n': len(ids), 'indices': ids.tolist(), 'sha256': sha256_file(out/f'{split}.npz')}
sets = [set(np.load(out/f'{s}.npz')['locus_group']) for s in selection]
if any(sets[i]&sets[j] for i in range(3) for j in range(i)):
    raise ValueError('selected groups overlap across splits')
reference = Path('artifacts/reg_biological_confirmation_v3/runs/seed11/positional')
with np.load(reference/'development_predictions.npz') as p, np.load(out/'validation.npz') as d:
    lookup = {str(h): i for i, h in enumerate(p['sequence_hash'])}
    ids = [lookup[str(h)] for h in d['sequence_hash']]
    if not np.array_equal(p['y'][ids], d['y'], equal_nan=True) or not np.array_equal(p['mask'][ids], d['mask']):
        raise ValueError('reference objects differ')
    probs = expit((p['mu'][ids, :, None]-THRESHOLDS)/(p['scale'][ids, :, None]*p['temperature'][0]))
    np.savez_compressed(out/'minimol_reference.npz', probabilities=probs, sequence_hash=d['sequence_hash'])
paths = ['scripts/prepare_carbon_benchmark.py', 'scripts/run_carbon_benchmark.py',
         'src/minimol/evaluation/carbon_benchmark.py']
protocol = {'scope': 'Small development pilot; model/task/training exposure not matched; no independent superiority claim',
    'assays': manifest['assays'], 'thresholds': THRESHOLDS.tolist(), 'selection': selection,
    'selection_rule': 'lexicographic sequence hash, first eligible object per locus group, before Carbon inference',
    'carbon_a': 'frozen BF16 SDPA backbone + fixed ridge alpha10 head fit on2048train objects',
    'carbon_x': 'NF4 double-quantized zero-shot, thinking disabled, Yes/No first-token conditional probabilities',
    'calibration': 'fixed121point temperature grid fitted only on64calibration objects',
    'minimol': '699k positional seed11; original full inner train and original calibration (not data-matched)',
    'reference_predictions_sha256': sha256_file(reference/'development_predictions.npz'),
    'reference_subset_sha256': sha256_file(out/'minimol_reference.npz'),
    'cache_manifest_sha256': sha256_file(Path('data/processed/malinois_array_v1/manifest.json')),
    'source_hashes': {p: sha256_file(Path(p)) for p in paths}, 'old_test_reused': False,
    'license_status': 'LOCAL_USE outputs; Carbon cards declare Apache2.0, no redistribution performed',
    'carbon_pretraining_overlap': 'unknown; not audited', 'cap_seconds_each': 3600}
atomic_json(out/'protocol.json', protocol)
print(json.dumps({k:v['n'] for k,v in selection.items()}))
