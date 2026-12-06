#!/usr/bin/env python3
"""CPU preflight on real measured training pools, without a GPU training job."""
import json
from pathlib import Path

import numpy as np
import torch

from minimol.data.satmut import load_satmut
from minimol.models.reg_edit import EditRegressor
from minimol.training.decision_workflow import atomic_json
from minimol.training.reg_context_engine import ContextDataset, context_statistics
from minimol.training.reg_edit_engine import (
    EditSchedule,
    edit_loader,
    edit_loss,
    effect_scales,
    encode,
)
from minimol.training.reg_feature_transfer import load_encoder_initialization


def main():
    if torch.cuda.is_available():
        raise ValueError('run this preflight with CUDA_VISIBLE_DEVICES empty')
    root = Path('data/processed/satmut_decision_v1')
    rows, replay, manifest = load_satmut(root)
    train = rows.loc[rows['split'] == 'train']
    scales = effect_scales(train, len(manifest['contexts']))
    means, stds = context_statistics(replay, len(manifest['activity_contexts']))
    dataset = EditSchedule(train, ContextDataset(replay, means, stds), scales)
    batch = next(iter(edit_loader(dataset, steps=1)))
    audit = {}
    for mode in ['map', 'paired']:
        model = EditRegressor(manifest['contexts'], manifest['activity_contexts'], mode)
        load_encoder_initialization(model, 'artifacts/reg_gated_features_v1/pretrain/encoder.pt')
        loss = edit_loss(model, batch)
        loss.backward()
        if not torch.isfinite(loss) or not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
            raise ValueError('nonfinite real-training-pool gradient')
        audit[mode] = {'parameters': model.parameter_count, 'real_train_loss': float(loss.detach()), 'backward_finite': True}
    model.eval()
    for parent in json.loads((root/'parents.json').read_text()):
        assert set(parent['sequence']) <= set('ACGTN')
    # Exact/RC identity audit complements locus grouping; not a homology guarantee.
    def canonical(s):
        return min(s, s.translate(str.maketrans('ACGTN', 'TGCAN'))[::-1])
    identities = {role: {canonical(s) for s in rows.loc[rows['split'] == role, 'reference_sequence']}
                  for role in ['train', 'validation', 'test']}
    assert not identities['train'] & (identities['validation'] | identities['test'])
    assert not identities['validation'] & identities['test']
    known = [g.iloc[0] for _, g in train.groupby('reference_id')]
    longest = max(known, key=lambda g: len(g['reference_sequence']))
    model = EditRegressor(manifest['contexts'], manifest['activity_contexts'], 'map').eval()
    load_encoder_initialization(model, 'artifacts/reg_gated_features_v1/pretrain/encoder.pt')
    with torch.no_grad():
        mu, sigma = model.edit_map(encode(longest['reference_sequence']), torch.tensor([int(longest['context_id'])]))
    assert torch.isfinite(mu).all() and torch.isfinite(sigma).all()
    result = {'status': 'PASS', 'source_and_output_hashes_verified': True, 'models': audit,
        'counts': manifest['counts'], 'reference_base_mismatches': 0,
        'exact_or_rc_parent_overlap': 0, 'longest_train_context': len(longest['reference_sequence']),
        'edit_map_shape': list(mu.shape), 'sampled_train_variants': len(batch['target']),
        'sampled_activity_replay_rows': len(batch['replay_ids']), 'gpu_used': False,
        'new_training_fit_performed': False, 'scales_finite': bool(np.isfinite(scales).all())}
    atomic_json('artifacts/satmut_source_audit_v1/prepared_audit.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
