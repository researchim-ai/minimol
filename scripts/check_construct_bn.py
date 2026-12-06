#!/usr/bin/env python3
"""One train-only BN refresh of the completed 1.88M checkpoint; no test use."""
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from minimol.data.normalize import LabelScaler
from minimol.evaluation.decision_repair import verify_receipts
from minimol.models.construct_reg_v2 import ConstructRegV2
from minimol.seeding import set_seed
from minimol.tracking import sha256_file
from minimol.training.checkpoint import load_checkpoint, save_checkpoint
from minimol.training.construct_bn_refresh import refresh_batchnorm
from minimol.training.construct_reg_train import reference_guard
from minimol.training.decision_workflow import atomic_json
from minimol.training.reg_activity_corrector import score
from minimol.training.reg_array_train import make_loader, predict
from minimol.training.reg_author_split_data import load_author_cache

ROOT = Path('artifacts/reg_construct_bn_v1')
PARENT = Path('artifacts/reg_construct_campaign_v1')
SOURCE = PARENT / 'trials/construct_2m/seed_11/candidate.pt'


def main():
    if ROOT.exists():
        raise ValueError('preserve previous diagnostic')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
        raise ValueError('GPU0 only')
    _, status = verify_receipts(PARENT)
    if status['status'] != 'completed':
        raise ValueError('complete verified source required')
    ROOT.mkdir()
    tick = time.monotonic()
    set_seed(11)
    _, arrays = load_author_cache('data/processed/malinois_full_author_v1')
    device = torch.device('cuda:0')
    model = ConstructRegV2().to(device).eval()
    blob = load_checkpoint(SOURCE, model)
    scaler = LabelScaler().load_state_dict(blob['metadata']['scaler'])
    original_params = {k: p.detach().cpu().clone() for k, p in model.named_parameters()}
    with np.load('artifacts/reg_validation_gap_v1/predictions.npz') as ref:
        if (not np.array_equal(ref['sequence_hash'], arrays['validation']['sequence_hash'])
                or not np.array_equal(ref['y'], arrays['validation']['y'])):
            raise ValueError('validation identity mismatch')
        reference = score(torch.tensor(ref['malinois']), torch.tensor(ref['y']))
    mu, _, y, _ = predict(model, arrays['validation'], scaler, device, 128)
    baseline = score(mu, y)
    if abs(baseline['mae'] - .3876301356299276) > 1e-6:
        raise ValueError('source export parity failed')
    # Prespecified 16384 train-only inputs, SHA order; no label or val-based subset choice.
    ids = np.argsort(arrays['train']['sequence_hash'], kind='stable')[:16384]
    subset = {k: v[ids] for k, v in arrays['train'].items()}
    count = refresh_batchnorm(model, make_loader(subset, scaler, batch_size=256), device)
    unchanged = all(torch.equal(p.cpu(), original_params[k]) for k, p in model.named_parameters())
    if not unchanged:
        raise ValueError('BN refresh changed model parameters')
    mu, _, y, _ = predict(model, arrays['validation'], scaler, device, 128)
    candidate = score(mu, y)
    metadata = dict(blob['metadata'], model_family='construct_reg_v2_bn_refresh',
                    bn_refresh_train_inputs=count, parent_sha256=sha256_file(SOURCE))
    save_checkpoint(ROOT / 'candidate.pt', model, None, metadata)
    np.savez_compressed(ROOT / 'validation_predictions.npz', mu=mu.numpy(), y=y.numpy(),
                        sequence_hash=arrays['validation']['sequence_hash'])
    atomic_json(ROOT / 'report.json', {'status':'COMPLETED_DIAGNOSTIC', 'baseline':baseline,
        'candidate':candidate, 'reference':reference, 'parameters':model.parameter_count,
        'parameters_unchanged':unchanged, 'train_inputs':count,
        'validation_gate_pass':reference_guard(candidate, reference, .37800597217469284),
        'test_opened':False, 'three_seed_confirmation':False, 'release':'NOT_READY',
        'elapsed_seconds':time.monotonic()-tick, 'source_sha256':sha256_file(SOURCE),
        'script_sha256':sha256_file(__file__),
        'helper_sha256':sha256_file('src/minimol/training/construct_bn_refresh.py')})
    print(json.dumps({'baseline':baseline, 'candidate':candidate}), flush=True)


if __name__ == '__main__':
    main()
