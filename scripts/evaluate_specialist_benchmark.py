#!/usr/bin/env python3
"""Compare pretrained Malinois or an adapted HumanLegNet with fixed Minimol seeds."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

from minimol.data.normalize import LabelScaler
from minimol.evaluation.carbon_benchmark import (
    THRESHOLDS,
    fit_temperature,
    object_errors,
    paired_summary,
)
from minimol.evaluation.metrics import mae, pearson, spearman
from minimol.models.reg_scaled import ScaledPositionalReg
from minimol.models.specialist_adapters import HumanLegNet, encode_flank, malinois_model
from minimol.models.tiny_screen import TinyScreen
from minimol.tracking import sha256_file
from minimol.training.checkpoint import load_checkpoint
from minimol.training.decision_workflow import atomic_json
from minimol.training.reg_array_train import predict

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--root', default='artifacts/specialist_benchmark_v1')
p.add_argument('--model', choices=['malinois', 'human_legnet'], required=True)
p.add_argument('--run', help='HumanLegNet completed run')
p.add_argument('--out', required=True)
a = p.parse_args()
root, out = Path(a.root), Path(a.out)
if out.exists():
    raise ValueError('completed benchmark cannot be overwritten')
out.mkdir()
protocol = json.loads((root/'protocol.json').read_text())
for name, digest in protocol['input_hashes'].items():
    if sha256_file(Path(name)) != digest:
        raise ValueError('benchmark input changed: '+name)
arrays = {s: {p.stem: np.load(p, allow_pickle=False) for p in (root/s).glob('*.npy')}
          for s in ['calibration', 'evaluation']}
cal, dev = arrays['calibration'], arrays['evaluation']
results, errors, mu_values = {}, {}, {}
items = [('minimol_699k', Path('artifacts/reg_biological_confirmation_v3/runs/seed11/positional'), 'positional'),
         ('minimol_1m', Path('artifacts/reg_scaling_v1/runs/seed11/positional_1m'), 'positional_1m'),
         ('minimol_2m', Path('artifacts/reg_scaling_v1/runs/seed11/positional_2m'), 'positional_2m')]
items.append((a.model, Path(a.run) if a.run else None, a.model))
for name, run, recipe in items:
    started = time.monotonic()
    if name == 'malinois':
        model, constants, blob = malinois_model()
        model = model.to('cuda').eval()
        left = encode_flank(constants.MPRA_UPSTREAM[-200:])[None].cuda()
        right = encode_flank(constants.MPRA_DOWNSTREAM[:200])[None].cuda()
        predictions = {}
        torch.cuda.reset_peak_memory_stats()
        for split, ar in arrays.items():
            rows = []
            for i in range(0, len(ar['y']), 128):
                codes = torch.tensor(ar['codes'][i:i+128], device='cuda', dtype=torch.long)
                insert = torch.nn.functional.one_hot(codes, 5).permute(0, 2, 1)[:, :4].float()
                x = torch.cat([left.expand(len(insert), -1, -1), insert, right.expand(len(insert), -1, -1)], -1)
                with torch.inference_mode():
                    mu = (model(x)+model(x.flip([1, 2])))/2
                rows.append(mu.cpu().numpy())
            predictions[split] = (np.concatenate(rows), None)
        identity = protocol['input_hashes']['artifacts/specialist_sources_v1/malinois_checkpoint.pt']
    else:
        report = json.loads((run/'metrics.json').read_text())
        if report['checkpoint_sha256'] != sha256_file(run/'checkpoint_best.pt') or report['official_test_used']:
            raise ValueError('unverified checkpoint')
        if recipe == 'positional':
            model = TinyScreen(recipe)
        elif recipe == 'human_legnet':
            model = HumanLegNet()
        else:
            model = ScaledPositionalReg(recipe)
        blob = load_checkpoint(run/'checkpoint_best.pt', model, map_location='cpu')
        if blob['metadata']['assay_names'] != protocol['assays']:
            raise ValueError('assay order differs')
        scaler = LabelScaler().load_state_dict(blob['metadata']['scaler'])
        model = model.to('cuda').eval()
        torch.cuda.reset_peak_memory_stats()
        predictions = {}
        for split, ar in arrays.items():
            mu, scale, _, _ = predict(model, ar, scaler, torch.device('cuda'), 128)
            predictions[split] = (mu.numpy(), None if recipe == 'human_legnet' else scale.numpy())
        identity = report['checkpoint_sha256']
    torch.cuda.synchronize()
    cmu, cs = predictions['calibration']
    mu, scale = predictions['evaluation']
    if cs is None:
        residual = cmu-cal['y']
        sigma = np.array([max(.05, residual[cal['mask'][:, i], i].std()) for i in range(3)])
        cs = np.broadcast_to(sigma, cmu.shape)
        scale = np.broadcast_to(sigma, mu.shape)
    temperature = fit_temperature((cmu[..., None]-THRESHOLDS)/cs[..., None], cal['y'], cal['mask'])
    probabilities = expit((mu[..., None]-THRESHOLDS)/(scale[..., None]*temperature))
    errors[name] = object_errors(probabilities, dev['y'], dev['mask'])
    mu_values[name] = mu
    results[name] = {'brier_common_calibration': float(errors[name].mean()), 'temperature': temperature,
        'parameters': sum(p.numel() for p in model.parameters()), 'checkpoint_sha256': identity,
        'elapsed_seconds': time.monotonic()-started, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
        'per_assay': {assay: {'mae': mae(dev['y'][:, i], mu[:, i], dev['mask'][:, i]),
            'pearson': pearson(dev['y'][:, i], mu[:, i], dev['mask'][:, i]),
            'spearman': spearman(dev['y'][:, i], mu[:, i], dev['mask'][:, i])}
            for i, assay in enumerate(protocol['assays'])}}
    results[name]['macro_mae'] = float(np.mean([v['mae'] for v in results[name]['per_assay'].values()]))
    np.savez_compressed(out/(name+'.npz'), mu=mu, probabilities=probabilities, errors=errors[name],
                        sequence_hash=dev['sequence_hash'])
    del model, blob
for name in results:
    results[name]['paired_brier_vs_699k'] = paired_summary(errors[name], errors['minimol_699k'], dev['locus_group'])
    valid = dev['mask']
    candidate = np.where(valid, np.abs(mu_values[name]-dev['y']), 0).sum(1)/valid.sum(1)
    reference = np.where(valid, np.abs(mu_values['minimol_699k']-dev['y']), 0).sum(1)/valid.sum(1)
    paired = paired_summary(candidate, reference, dev['locus_group'])
    results[name]['paired_object_mae_delta_vs_699k'] = paired['candidate_minus_minimol_delta']
    results[name]['paired_object_mae_delta_ci95'] = paired['descriptive_group_ci95']
atomic_json(out/'result.json', {'scope': protocol['scope'], 'results': results,
    'calibration_n': len(cal['y']), 'evaluation_n': len(dev['y']), 'old_test_reused': False,
    'probability_map_refit': 'common512calibration objects for each model; never evaluation labels',
    'protocol_sha256': sha256_file(root/'protocol.json'), 'release_decision': 'NOT_READY', 'license_status': 'LOCAL_USE'})
print(json.dumps({name: {'mae': r['macro_mae'], 'brier': r['brier_common_calibration']} for name,r in results.items()}))
