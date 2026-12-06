"""Frozen-encoder residual probes isolate the final positional compression."""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from minimol.tracking import sha256_file
from minimol.training.checkpoint import load_checkpoint, save_checkpoint
from minimol.training.decision_workflow import atomic_json
from minimol.training.loop import move_batch
from minimol.training.reg_array_train import forward_batch, make_loader
from minimol.training.reg_author_split_data import load_author_cache
from minimol.training.reg_joint_functional import initialize


class ResidualReadout(nn.Module):
    def __init__(self, primary, basis):
        super().__init__()
        if basis not in {'summary', 'bins'}:
            raise ValueError('unknown readout basis')
        self.primary = primary.requires_grad_(False).eval()
        self.basis = basis
        width, hidden = (144, 384) if basis == 'summary' else (576, 96)
        self.residual = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, 3))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def train(self, mode=True):
        super().train(mode)
        self.primary.eval()
        return self

    def forward(self, x, pad_mask=None):
        captured = []
        hook = self.primary.encoder.combine.register_forward_pre_hook(lambda module, args: captured.append(args[0]))
        try:
            with torch.no_grad():
                mu, scale = self.primary(x, pad_mask)
        finally:
            hook.remove()
        features = captured[0]
        if self.basis == 'summary':
            with torch.no_grad():
                features = self.primary.encoder.combine(features)
        return mu+self.residual(features), scale


def extract(model, arrays, scaler, device):
    bins = torch.empty((len(arrays['y']), 576), device=device)
    mus = torch.empty((len(arrays['y']), 3), device=device)
    captured = []
    hook = model.encoder.combine.register_forward_pre_hook(lambda module, args: captured.append(args[0]))
    position = 0
    try:
        with torch.no_grad():
            for batch in make_loader(arrays, scaler, batch_size=128):
                batch = move_batch(batch, device)
                mu, _ = forward_batch(model, batch)
                n = len(mu)
                bins[position:position+n] = captured.pop()
                mus[position:position+n] = mu
                position += n
    finally:
        hook.remove()
    if position != len(arrays['y']):
        raise ValueError('incomplete feature extraction')
    with torch.no_grad():
        summary = model.encoder.combine(bins)
    return {'bins': bins, 'summary': summary, 'mu': mus,
            'y': torch.tensor(np.asarray(arrays['y']), device=device, dtype=torch.float32)}


def validation(residual, features, basis):
    with torch.no_grad():
        predictions = torch.cat([features['mu'][i:i+4096]+residual(features[basis][i:i+4096])
                                  for i in range(0, len(features['mu']), 4096)])
        per_cell = (predictions.double()-features['y'].double()).abs().mean(0)
    return {'mae': float(per_cell.mean()), 'per_cell_mae': per_cell.tolist()}, predictions


def run(out):
    out = Path(out)
    start = time.monotonic()
    config = json.loads(Path('configs/evaluation/reg_functional_v1.json').read_text())
    manifest, arrays = load_author_cache(config['primary_cache'])
    device = torch.device('cuda:0')
    model, optimizer, scaler, metadata = initialize(config, manifest, device)
    primary = model.average.primary.eval()
    del optimizer
    atomic_json(out/'progress.json', {'phase': 'extract_frozen_features', 'test_labels_read': False})
    features = {split: extract(primary, arrays[split], scaler, device) for split in ['train', 'validation']}
    extraction_seconds = time.monotonic()-start
    results, predictions = {}, {}
    for basis in ['summary', 'bins']:
        torch.manual_seed(11)
        probe = ResidualReadout(primary, basis).to(device).train()
        optimizer = torch.optim.AdamW(probe.residual.parameters(), lr=3e-4, weight_decay=.01)
        val, baseline_mu = validation(probe.residual, features['validation'], basis)
        if abs(val['mae']-config['initial_validation_mae']) > 1e-6:
            raise ValueError('probe initialization validation parity failed')
        best, best_epoch, history = dict(val), 0, []
        predictions[basis] = baseline_mu.cpu().numpy()
        folder = out/basis
        folder.mkdir()
        meta = dict(metadata) | {'model_family': 'frozen_residual_readout_probe_v1',
            'basis': basis, 'encoder_frozen': True, 'seed': 11,
            'initial_checkpoint_sha256': config['initialization_sha256'], 'test_labels_used': False,
            'generic_fit_resume_supported': False, 'epochs_budget': 16,
            'scope': 'information diagnostic, not full encoder training',
            'param_count': sum(p.numel() for p in probe.parameters()),
            'source_hashes': dict(metadata.get('source_hashes', {})) |
                {'readout_probe': sha256_file(__file__), 'probe_protocol': sha256_file('docs/Reg_Readout_Probe.md')}}
        save_checkpoint(folder/'candidate.pt', probe, None, meta | {'validation': best, 'epoch': 0})
        n, step = len(features['train']['y']), 0
        steps_per_epoch = math.ceil(n/128)
        generator = torch.Generator().manual_seed(11)
        tick = time.monotonic()
        for epoch in range(16):
            indices = torch.randperm(n, generator=generator, device='cpu').to(device)
            for ids in indices.split(128):
                optimizer.param_groups[0]['lr'] = 3e-4*.5*(1+math.cos(math.pi*step/(16*steps_per_epoch-1)))
                optimizer.zero_grad(set_to_none=True)
                predicted = features['train']['mu'][ids]+probe.residual(features['train'][basis][ids])
                loss = (predicted-features['train']['y'][ids]).abs().mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(probe.residual.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                step += 1
            metric, mu = validation(probe.residual, features['validation'], basis)
            history.append({'epoch': epoch+1, 'step': step, **metric})
            if metric['mae'] < best['mae']:
                best, best_epoch = metric, epoch+1
                predictions[basis] = mu.cpu().numpy()
                save_checkpoint(folder/'candidate.pt', probe, None, meta | {'validation': best, 'epoch': best_epoch})
            print(json.dumps({'basis': basis, **history[-1]}), flush=True)
            atomic_json(out/'progress.json', {'phase': basis, 'epoch': epoch+1, 'best': best,
                                             'elapsed_seconds': time.monotonic()-start})
        load_checkpoint(folder/'candidate.pt', probe, map_location=device)
        real_batch = next(iter(make_loader(arrays['validation'], scaler, batch_size=128)))
        with torch.no_grad():
            actual = forward_batch(probe.eval(), move_batch(real_batch, device))[0].cpu().numpy()
        difference = float(np.max(np.abs(actual-predictions[basis][:128])))
        if difference > 2e-6:
            raise ValueError('cached feature and deployed forward differ')
        results[basis] = {'baseline': val, 'best': best, 'best_epoch': best_epoch, 'steps': step,
            'head_parameters': sum(p.numel() for p in probe.residual.parameters()),
            'total_parameters': sum(p.numel() for p in probe.parameters()),
            'elapsed_seconds': time.monotonic()-tick, 'export_max_difference': difference, 'history': history}
    baseline = config['initial_validation_mae']
    control, candidate = results['summary']['best'], results['bins']['best']
    # Same prespecified practical margins as F1; validation is repeatedly used.
    passed = (candidate['mae'] <= baseline*.995 and candidate['mae'] <= control['mae']*.99
              and all(c <= a*1.01 for c, a in zip(candidate['per_cell_mae'], control['per_cell_mae'], strict=True)))
    report = {'status': 'PROMISING_NEEDS_CONFIRMATION' if passed else 'NO_GO',
        'results': results, 'relative_bins_gain_vs_summary': 1-candidate['mae']/control['mae'],
        'relative_bins_gain_vs_initial': 1-candidate['mae']/baseline,
        'extraction_seconds': extraction_seconds, 'elapsed_seconds': time.monotonic()-start,
        'primary_training_rows': len(arrays['train']['y']), 'validation_rows': len(arrays['validation']['y']),
        'frozen_encoder': True, 'epochs_per_probe': 16, 'seed': 11, 'test_labels_read': False,
        'feature_cache_policy': 'ephemeral GPU RAM only; no train-feature files saved',
        'scope': 'matched frozen encoder; near matched head sizes; not all attention architectures tested'}
    np.savez_compressed(out/'validation_predictions.npz', **predictions,
        y=np.asarray(arrays['validation']['y']), locus_group=np.asarray(arrays['validation']['locus_group']))
    atomic_json(out/'report.json', report)
    return report
