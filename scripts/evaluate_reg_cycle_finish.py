#!/usr/bin/env python3
"""Evaluate author cycle endpoint only after its predeclared validation promotion gate."""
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
from minimol.models.reg_author_transfer import AuthorTransferReg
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


def evaluate(root):
    root = Path(root)
    _, state = verify_receipts(root)
    if 'cycle_finish' not in state['completed']:
        raise ValueError('completed fit required before evaluating test')
    report = json.loads((root/'run/training_result.json').read_text())
    if report['promotion'] != 'PASS':
        result = {'status': 'NO_GO', 'reason': 'validation gain below predeclared 0.5% gate',
                  'test_opened': False, 'release_decision': 'NOT_READY'}
        atomic_json(root/'comparison.json', result)
        return result
    checkpoint = root/'run/candidate.pt'
    if sha256_file(checkpoint) != report['candidate_sha256']:
        raise ValueError('promoted checkpoint changed')
    # Reuse the frozen published comparison, not a newly tuned baseline.
    original = Path('artifacts/reg_full_author_v1')
    verify_receipts(original)
    published_report = json.loads((original/'test_comparison/result.json').read_text())
    reference = np.load(original/'test_comparison/malinois.npz', allow_pickle=False)
    manifest, arrays = load_author_cache('data/processed/malinois_full_author_v1')
    for p, digest in manifest['source_hashes'].items():
        if sha256_file(p) != digest:
            raise ValueError('source changed before final comparison')
    frame, _ = load_public_frame('data/raw/malinois', 'test')
    test = frame_arrays(frame)
    if (not np.array_equal(reference['sequence_hash'], test['sequence_hash'])
            or not np.array_equal(reference['y'], test['y'].astype(np.float32))
            or not np.array_equal(reference['mask'], test['mask'])):
        raise ValueError('public comparison test identities/labels changed')
    device = resolve_device()
    model = AuthorTransferReg().to(device)
    blob = load_checkpoint(checkpoint, model, map_location=device)
    scaler = LabelScaler().load_state_dict(blob['metadata']['scaler'])
    vm, vs, vy, vmask = [x.numpy() for x in predict(model, arrays['validation'], scaler, device, 128)]
    mu, sigma, y, mask = [x.numpy() for x in predict(model, test, scaler, device, 128)]
    # Match the published-model protocol: held-validation residual scales.
    residual_scale = np.maximum(.05, (vm-vy).std(axis=0))
    vs = np.broadcast_to(residual_scale, vm.shape)
    sigma = np.broadcast_to(residual_scale, mu.shape)
    temperature = fit_temperature((vm[..., None]-THRESHOLDS)/vs[..., None], vy, vmask)
    probability = expit((mu[..., None]-THRESHOLDS)/(sigma[..., None]*temperature))
    errors = object_errors(probability, y, mask)
    mae = np.mean(abs(mu.astype(float)-y.astype(float)), axis=0)
    candidate_errors = abs(mu-y).mean(1)
    reference_errors = abs(reference['mu']-y).mean(1)
    paired = paired_summary(candidate_errors, reference_errors, reference['locus_group'])
    baseline_mae = published_report['results']['malinois']['macro_mae']
    result = {'status': 'completed', 'candidate_macro_mae': float(mae.mean()),
        'candidate_per_assay_mae': dict(zip(manifest['assays'], mae.tolist(), strict=True)),
        'candidate_brier': float(errors.mean()), 'temperature': temperature,
        'malinois_macro_mae': baseline_mae,
        'previous_minimol_macro_mae': json.loads(Path('artifacts/reg_expanded_v1/comparison.json').read_text())['candidate_macro_mae'],
        'delta_mae_vs_malinois': float(mae.mean()-baseline_mae),
        'lower_point_MAE_than_malinois': bool(mae.mean() < baseline_mae),
        'paired_group_mae_delta': paired['candidate_minus_minimol_delta'],
        'descriptive_group_ci95': paired['descriptive_group_ci95'],
        'candidate_parameters': sum(p.numel() for p in model.parameters()), 'malinois_parameters': 4107183,
        'test_rows': len(y), 'test_used_for_selection': False, 'test_opened': True,
        'candidate_sha256': sha256_file(checkpoint), 'release_decision': 'NOT_READY',
        'scope': 'same full public test, previously inspected; one seed, no fresh independent release confirmation'}
    np.savez_compressed(root/'predictions.npz', mu=mu, y=y, probability=probability,
        sequence_hash=test['sequence_hash'], locus_group=reference['locus_group'])
    atomic_json(root/'comparison.json', result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', required=True)
    print(json.dumps(evaluate(p.parse_args().stage), indent=2))
