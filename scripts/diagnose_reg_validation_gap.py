#!/usr/bin/env python3
"""Bounded GPU0 inference diagnosis against frozen published Malinois."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from minimol.evaluation.decision_repair import verify_receipts
from minimol.evaluation.reg_validation_gap import diagnose
from minimol.models.reg_published_malinois import PublishedMalinois
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage
from minimol.training.reg_array_train import predict
from minimol.training.reg_author_split_data import load_author_cache
from minimol.training.reg_joint_functional import initialize

OUT = Path('artifacts/reg_validation_gap_v1')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--infer', action='store_true')
    args = parser.parse_args()
    if args.infer:
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
            raise ValueError('GPU0 only')
        config = json.loads(Path('configs/evaluation/reg_functional_v1.json').read_text())
        manifest, arrays = load_author_cache(config['primary_cache'])
        device = torch.device('cuda:0')
        model, optimizer, scaler, _ = initialize(config, manifest, device)
        del optimizer
        own, _, y, mask = predict(model.average.primary, arrays['validation'], scaler, device, 128)
        if not bool(mask.all()):
            raise ValueError('this diagnostic requires full observed targets')
        if abs(float((own.double()-y.double()).abs().mean())-config['initial_validation_mae']) > 1e-6:
            raise ValueError('own validation parity failed')
        del model
        torch.cuda.empty_cache()
        published = PublishedMalinois().to(device).eval()
        reference, _, ry, rmask = predict(published, arrays['validation'], scaler, device, 128)
        if not torch.equal(y, ry) or not torch.equal(mask, rmask):
            raise ValueError('misaligned reference targets')
        group = np.asarray(arrays['validation']['locus_group'])
        report = diagnose(own.numpy(), reference.numpy(), y.numpy(), group)
        report['own_checkpoint_sha256'] = config['initialization_sha256']
        np.savez_compressed(OUT/'predictions.npz', own=own.numpy(), malinois=reference.numpy(),
            y=y.numpy(), mask=mask.numpy(), sequence_hash=np.asarray(arrays['validation']['sequence_hash']),
            locus_group=group)
        atomic_json(OUT/'report.json', report)
        print(json.dumps(report), flush=True)
        return
    if OUT.exists():
        raise ValueError('diagnostic already exists; no implicit budget reset')
    parent, state = verify_receipts('artifacts/reg_functional_v1')
    if state['status'] != 'completed':
        raise ValueError('functional study incomplete')
    from minimol.tracking import sha256_file
    inputs = dict(parent.input_hashes)
    files = ['scripts/diagnose_reg_validation_gap.py', 'src/minimol/evaluation/reg_validation_gap.py',
        'tests/unit/test_reg_validation_gap.py', 'artifacts/reg_functional_v1/execution_plan.json',
        'artifacts/reg_functional_v1/execution/status.json',
        'src/minimol/models/reg_published_malinois.py', 'src/minimol/models/reg_author_fresh.py',
        'src/minimol/models/specialist_adapters.py', 'artifacts/specialist_sources_v1/malinois_checkpoint.pt',
        'artifacts/specialist_sources_v1/boda2/boda/model/custom_layers.py',
        'artifacts/specialist_sources_v1/boda2/boda/model/loss_functions.py',
        'artifacts/specialist_sources_v1/boda2/boda/model/basset.py',
        'artifacts/specialist_sources_v1/boda2/boda/common/constants.py']
    inputs.update({p: sha256_file(p) for p in files})
    remaining = parent.max_wall_seconds-state['elapsed_seconds']
    OUT.mkdir()
    atomic_json(OUT/'budget_ledger.json', {'parent': 'artifacts/reg_functional_v1',
        'inherited_remaining_seconds': remaining, 'new_allocation_seconds': 0, 'gpu': '0'})
    plan = StagePlan(gpu='0', journal_dir=str(OUT/'execution'), input_hashes=inputs,
        max_wall_seconds=remaining, jobs=[{'name': 'diagnose', 'argv': ['.venv/bin/python',
        'scripts/diagnose_reg_validation_gap.py', '--infer'], 'timeout_seconds': min(300, remaining),
        'expected_outputs': [str(OUT/'report.json'), str(OUT/'predictions.npz')]}])
    atomic_json(OUT/'execution_plan.json', plan.model_dump())
    run_stage(OUT/'execution_plan.json')


if __name__ == '__main__':
    main()
