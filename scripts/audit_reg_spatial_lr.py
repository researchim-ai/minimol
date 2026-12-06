#!/usr/bin/env python3
"""Train-only CPU feature audit of the actual compressed Basset initialization."""
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from minimol.data.normalize import LabelScaler
from minimol.models.reg_author_transfer import PARENT
from minimol.models.reg_spatial_lr import SpatialLRReg
from minimol.seeding import set_seed
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import atomic_json
from minimol.training.reg_array_train import make_loader
from minimol.training.reg_author_split_data import load_author_cache


def main():
    if torch.cuda.is_available():
        raise ValueError('CPU audit requires CUDA_VISIBLE_DEVICES empty')
    set_seed(11)
    torch.set_num_threads(2)
    model = SpatialLRReg().eval()
    parent = torch.load(PARENT, weights_only=True, map_location='cpu')
    manifest, arrays = load_author_cache('data/processed/malinois_full_author_v1')
    scaler = LabelScaler().fit(arrays['train']['y'], arrays['train']['mask'])
    ids = arrays['train']['sequence_hash'].argsort(kind='stable')[:32]
    probe = {k: v[ids] for k, v in arrays['train'].items()}
    raw_errors, raw_norms, feature_errors, feature_norms = [], [], [], []
    for batch in make_loader(probe, scaler, batch_size=8, seed=11):
        with torch.no_grad():
            full = model.construct(batch['x'], batch['pad_mask'])
            encoded = model.network.encode(full)
            before = F.linear(encoded, parent['linear1.linear.weight'], parent['linear1.linear.bias'])
            after = model.network.linear1.linear(encoded)
            raw_errors.append((before-after).square().sum())
            raw_norms.append(before.square().sum())
            feature_before = model.network.nonlin(model.network.linear1.bn_layer(before))
            feature_after = model.network.nonlin(model.network.linear1.bn_layer(after))
            feature_errors.append((feature_before-feature_after).square().sum())
            feature_norms.append(feature_before.square().sum())
            if not torch.isfinite(feature_after).all():
                raise ValueError('nonfinite real compressed features')
    model.train()
    model.zero_grad(set_to_none=True)
    batch = next(iter(make_loader(probe, scaler, batch_size=4, seed=11)))
    prediction = model(batch['x'], batch['pad_mask'])
    loss = (prediction-batch['y_raw']).abs().mean()
    loss.backward()
    if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
        raise ValueError('nonfinite training gradients')
    result = {'status': 'PASS', 'parameters': model.parameter_count, 'real_train_sequences': 32,
        'parent_sha256': sha256_file(PARENT), 'data_sha256': manifest['data_sha256'],
        'linear_output_relative_RMSE': float((sum(raw_errors)/sum(raw_norms)).sqrt()),
        'normalized_ReLU_feature_relative_RMSE': float((sum(feature_errors)/sum(feature_norms)).sqrt()),
        'weight_energy_retained': model.transfer['energy_retained'], 'finite_backward': True,
        'scope': 'initialization distortion on train-only DNA; PASS means finite, not a quality improvement',
        'mpra_labels_used_for_feature_error': False, 'test_read': False, 'gpu_used': False}
    out = Path('artifacts/reg_spatial_lr_preflight_v1')
    out.mkdir(exist_ok=True)
    atomic_json(out/'cpu.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
