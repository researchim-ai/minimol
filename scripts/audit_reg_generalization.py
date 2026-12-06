#!/usr/bin/env python3
"""Bounded train/validation diagnostics; no test reads or candidate promotion."""
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from minimol.data.normalize import LabelScaler
from minimol.models.reg_expanded import ExpandedReg
from minimol.models.reg_spatial_lr import SpatialLRReg
from minimol.training.checkpoint import load_checkpoint
from minimol.training.decision_workflow import atomic_json
from minimol.training.loop import resolve_device
from minimol.training.reg_array_train import make_loader, predict
from minimol.training.reg_author_split_data import load_author_cache


def subset(arrays, n):
    ids = np.argsort(arrays['sequence_hash'], kind='stable')[:n]
    return {k: v[ids] for k, v in arrays.items()}


def score(model, arrays, scaler, device):
    mu, _, y, _ = predict(model, arrays, scaler, device, 128)
    return {'macro_mae': float(abs(mu.double()-y.double()).mean()),
            'per_assay_mae': abs(mu.double()-y.double()).mean(0).tolist(),
            'prediction_std': mu.std(0).tolist(), 'target_std': y.std(0).tolist(), 'n': len(y)}


def main():
    torch.set_num_threads(2)
    device = resolve_device()
    _, arrays = load_author_cache('data/processed/malinois_full_author_v1')
    train, val = subset(arrays['train'], 2048), subset(arrays['validation'], 2048)
    model = SpatialLRReg().to(device)
    blob = load_checkpoint('artifacts/reg_spatial_lr_v1/run/checkpoint_best.pt', model, map_location=device)
    scaler = LabelScaler().load_state_dict(blob['metadata']['scaler'])
    report = {'scope': 'fixed SHA-ordered train/validation subsets; no test or new architecture-quality claim',
              'spatial': {'train': score(model, train, scaler, device), 'validation': score(model, val, scaler, device)}}
    repaired = copy.deepcopy(model).eval()
    for module in repaired.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.reset_running_stats()
            module.momentum = None
            module.train()
    with torch.no_grad():
        for batch in make_loader(train, scaler, batch_size=128, seed=11):
            x, mask = batch['x'].to(device), batch['pad_mask'].to(device)
            full = repaired.construct(x, mask)
            repaired.network(torch.cat([full, full.flip([1, 2])], 0))
    repaired.eval()
    report['spatial_train_only_BN_recalibration'] = {
        'train': score(repaired, train, scaler, device), 'validation': score(repaired, val, scaler, device),
        'diagnostic_only': True, 'calibration_label_access': False}
    del repaired, model
    model = ExpandedReg().to(device)
    blob = load_checkpoint('artifacts/reg_expanded_v1/run/candidate.pt', model, map_location=device)
    scaler = LabelScaler().load_state_dict(blob['metadata']['scaler'])
    report['expanded'] = {'train': score(model, train, scaler, device), 'validation': score(model, val, scaler, device)}
    report['test_read'] = False
    report['status'] = 'completed'
    atomic_json('artifacts/reg_failure_audit_v1/report.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
