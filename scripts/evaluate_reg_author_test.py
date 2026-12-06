#!/usr/bin/env python3
"""Compare the single validation-selected candidate and Malinois on full public test."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from minimol.data.normalize import LabelScaler
from minimol.evaluation.carbon_benchmark import (
    THRESHOLDS,
    fit_temperature,
    object_errors,
    paired_summary,
)
from minimol.evaluation.decision_repair import verify_receipts
from minimol.evaluation.metrics import mae, pearson, spearman
from minimol.evaluation.reg_holdout_data import audit_holdout_metadata
from minimol.models.reg_gated import GatedReg
from minimol.models.reg_published_malinois import PublishedMalinois
from minimol.tracking import sha256_file
from minimol.training.checkpoint import load_checkpoint
from minimol.training.decision_workflow import atomic_json
from minimol.training.loop import resolve_device
from minimol.training.reg_array_train import predict
from minimol.training.reg_author_split_data import (
    frame_arrays,
    load_author_cache,
    load_public_frame,
)

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--stage', required=True)
p.add_argument('--raw', required=True)
p.add_argument('--cache', required=True)
a = p.parse_args()
root = Path(a.stage)
out = root / 'test_comparison'
if out.exists():
    raise ValueError('refusing to overwrite test evaluation')
_, state = verify_receipts(root)
if 'full_fit' not in state['completed']:
    raise ValueError('test cannot be evaluated before validation-selected training completes')
manifest, arrays = load_author_cache(a.cache)
for name, digest in manifest['source_hashes'].items():
    if sha256_file(name) != digest:
        raise ValueError('source changed before final test: ' + name)
run = root / 'run'
training = json.loads((run / 'training_result.json').read_text())
if training['status'] != 'completed' or training['checkpoint_sha256'] != sha256_file(run / 'checkpoint_best.pt'):
    raise ValueError('unverified final checkpoint')
train_frame, _ = load_public_frame(a.raw, 'train')
test_frame, counts = load_public_frame(a.raw, 'test')
groups, audit = audit_holdout_metadata(train_frame, test_frame)
test = frame_arrays(test_frame, groups)
assert not set(test['sequence_hash']) & set(arrays['validation']['sequence_hash'])
device = resolve_device()
candidate = GatedReg().to(device)
blob = load_checkpoint(run / 'checkpoint_best.pt', candidate, map_location=device)
if blob['metadata']['data_sha256'] != manifest['data_sha256']:
    raise ValueError('checkpoint uses a different dataset')
scaler = LabelScaler().load_state_dict(blob['metadata']['scaler'])
out.mkdir()
results, errors, predictions = {}, {}, {}
for name in ['minimol', 'malinois']:
    model = candidate if name == 'minimol' else PublishedMalinois().to(device)
    model.eval()
    cmu, cs, cy, cmask = predict(model, arrays['validation'], scaler, device, 128)
    mu, scale, y, mask = predict(model, test, scaler, device, 128)
    cmu, cs, cy, cmask, mu, scale, y, mask = [v.numpy() for v in [cmu, cs, cy, cmask, mu, scale, y, mask]]
    if name == 'malinois':
        residual = cmu - cy
        sigma = np.array([max(.05, residual[cmask[:, i], i].std()) for i in range(3)])
        cs = np.broadcast_to(sigma, cmu.shape)
        scale = np.broadcast_to(sigma, mu.shape)
    temperature = fit_temperature((cmu[..., None] - THRESHOLDS) / cs[..., None], cy, cmask)
    probability = expit((mu[..., None] - THRESHOLDS) / (scale[..., None] * temperature))
    error = object_errors(probability, y, mask)
    per_assay = {assay: {'mae': mae(y[:, i], mu[:, i], mask[:, i]),
                         'pearson': pearson(y[:, i], mu[:, i], mask[:, i]),
                         'spearman': spearman(y[:, i], mu[:, i], mask[:, i])}
                 for i, assay in enumerate(manifest['assays'])}
    results[name] = {'macro_mae': float(np.mean([v['mae'] for v in per_assay.values()])),
                     'brier': float(error.mean()), 'per_assay': per_assay,
                     'parameters': sum(p.numel() for p in model.parameters()), 'temperature': temperature,
                     'checkpoint_sha256': (training['checkpoint_sha256'] if name == 'minimol' else
                         sha256_file('artifacts/specialist_sources_v1/malinois_checkpoint.pt'))}
    errors[name], predictions[name] = error, mu
    np.savez_compressed(out / (name + '.npz'), mu=mu, probability=probability, y=y, mask=mask,
                        sequence_hash=test['sequence_hash'], locus_group=test['locus_group'])
    if name == 'malinois':
        del model
paired = paired_summary(errors['minimol'], errors['malinois'], test['locus_group'])
object_mae = {name: np.where(mask, abs(mu - y), 0).sum(1) / mask.sum(1)
              for name, mu in predictions.items()}
paired_mae = paired_summary(object_mae['minimol'], object_mae['malinois'], test['locus_group'])
atomic_json(out / 'result.json', {'scope': 'Full eligible public author test chromosomes7/13; '
    'this test was inspected earlier in the project, not a fresh independent release holdout',
    'results': results, 'test_counts': counts, 'training_counts': manifest['counts'],
    'quality_filter': manifest['quality_filter'], 'historical_parity': manifest['historical_parity'],
    'primary_metric': 'macroMAE rawlog2FC', 'secondary_metric': 'Brier calibrated on full author validation only',
    'validation_used_for_checkpoint_selection': True, 'test_used_for_checkpoint_selection': False,
    'leakage_audit': audit, 'paired_brier': paired, 'paired_object_mae': paired_mae,
    'selected_epoch': blob['metadata']['epoch'] + 1, 'license_status': 'LOCAL_USE',
    'release_decision': 'NOT_READY'})
