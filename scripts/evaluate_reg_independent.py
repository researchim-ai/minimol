#!/usr/bin/env python3
"""One frozen, unrecalibrated Reg comparison on the official chromosome holdout."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from minimol.data.normalize import LabelScaler, pivot_reg
from minimol.evaluation.reg_holdout_data import audit_holdout_metadata
from minimol.evaluation.reg_independent import compare_independent, freeze_evaluation
from minimol.models.tiny_screen import TinyScreen, event_probability
from minimol.tracking import sha256_file
from minimol.training.checkpoint import load_checkpoint
from minimol.training.decision_workflow import atomic_json
from minimol.training.reg_array_data import save_partition
from minimol.training.reg_array_train import predict


def evaluate(protocol_path, out, device):
    protocol_path, out = Path(protocol_path), Path(out)
    protocol = json.loads(protocol_path.read_text())
    if freeze_evaluation(protocol['source_stage'], protocol['data'], None) != protocol:
        raise ValueError('protocol differs from verified frozen selection/code/calibration')
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise ValueError('frozen GPU float32 inference required; no CPU calibration substitution')
    if out.exists():
        raise ValueError('new independent evaluation directory required')
    # One-shot marker survives errors: never silently reopen the same protocol.
    marker = protocol_path.with_suffix('.opened.json')
    with marker.open('x') as f:
        json.dump({'protocol_sha256': sha256_file(protocol_path), 'status': 'started', 'test_labels_opened': False}, f)
    out.mkdir(parents=True)
    metadata_columns = ['sequence_hash', 'sequence', 'chromosome', 'group_id']
    data = protocol['data']
    training = pd.read_parquet(data, columns=metadata_columns, filters=[('split', '==', 'train')])
    held = pd.read_parquet(data, columns=metadata_columns, filters=[('split', '==', 'test')])
    groups, audit = audit_holdout_metadata(training, held)
    atomic_json(out/'leakage_audit.json', audit)
    if audit['holdout_groups'] < protocol['minimum_groups']:
        raise ValueError('insufficient independent locus groups; test labels remain closed')
    del training, held
    atomic_json(marker, {'protocol_sha256': sha256_file(protocol_path), 'status': 'reading_test_labels',
                         'test_labels_opened': True})
    frame = pd.read_parquet(data, filters=[('split', '==', 'test')])
    frame['locus_group'] = frame['sequence_hash'].map(groups)
    rows = pivot_reg(frame, protocol['assays'])
    del frame
    save_partition(rows, out/'arrays')
    arrays = {p.stem: np.load(p, mmap_mode='r', allow_pickle=False) for p in (out/'arrays').glob('*.npy')}
    errors, choices, per_assay = {}, {}, {}
    observed_groups = np.asarray(arrays['locus_group'])[arrays['mask'].any(-1)]
    for item in protocol['models']:
        seed, recipe = item['seed'], item['recipe']
        model = TinyScreen(recipe, n_assays=len(protocol['assays'])).to(device)
        blob = load_checkpoint(Path(item['run'])/'checkpoint_best.pt', model, map_location=device)
        if blob['metadata']['assay_names'] != protocol['assays']:
            raise ValueError('checkpoint assay ordering differs from protocol')
        scaler = LabelScaler().load_state_dict(blob['metadata']['scaler'])
        mu, scale, y, mask = predict(model, arrays, scaler, device, 128)
        if item['constant_scale'] is not None:
            scale = torch.tensor(item['constant_scale']).reshape(1, -1).expand_as(mu)
        thresholds = mu.new_tensor(protocol['held_out_thresholds'])
        probability = event_probability(mu, thresholds, scale, item['temperature'])
        target = (y.unsqueeze(-1) > thresholds).to(probability.dtype)
        selected = mask.unsqueeze(-1).expand_as(probability)
        object_errors = ((probability-target).square()*selected).sum((1, 2))/selected.sum((1, 2)).clamp(min=1)
        errors[(seed, recipe)] = object_errors[mask.any(-1)].numpy()
        complete = mask.all(-1) & ((y == y.max(-1, keepdim=True).values).sum(-1) == 1)
        choices[(seed, recipe)] = (mu[complete].argmax(-1) == y[complete].argmax(-1)).numpy()
        per_assay[f'{seed}/{recipe}'] = {name: {'n': int(mask[:, i].sum()),
            'mae': float((mu[mask[:, i], i]-y[mask[:, i], i]).abs().mean())}
            for i, name in enumerate(protocol['assays'])}
        np.savez_compressed(out/f'seed{seed}_{recipe}.npz', mu=mu.numpy(), scale=scale.numpy(),
            y=y.numpy(), mask=mask.numpy(), sequence_hash=arrays['sequence_hash'],
            locus_group=arrays['locus_group'], temperature=item['temperature'])
        del blob, model
    selected_recipe = protocol['selected_recipe']
    seeds = protocol['seeds']
    report = compare_independent([errors[(s, selected_recipe)] for s in seeds],
        [errors[(s, 'huber')] for s in seeds], observed_groups,
        [choices[(s, selected_recipe)] for s in seeds], [choices[(s, 'huber')] for s in seeds])
    if freeze_evaluation(protocol['source_stage'], data, None) != protocol:
        raise ValueError('frozen inputs changed during independent evaluation')
    report.update(protocol_sha256=sha256_file(protocol_path), evaluation_split='test',
        selected_recipe=selected_recipe, per_assay=per_assay, test_labels_opened=True,
        probability_map_refit=False, model_selection_on_test=False, license_status='LOCAL_USE')
    atomic_json(out/'result.json', report)
    atomic_json(marker, {'protocol_sha256': sha256_file(protocol_path), 'status': 'completed',
                         'test_labels_opened': True, 'result_sha256': sha256_file(out/'result.json')})
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--device', default='cuda:0', choices=['cuda:0', 'cuda:1'])
    a = p.parse_args()
    report = evaluate(a.protocol, a.out, torch.device(a.device))
    print(json.dumps({'evaluation_decision': report['evaluation_decision'], 'release_decision': report['release_decision']}))
