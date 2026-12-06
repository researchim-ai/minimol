"""Fixed two-seed EMA-head stability check. No test access in this stage."""
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from minimol.tracking import sha256_file
from minimol.training.checkpoint import save_checkpoint
from minimol.training.decision_workflow import atomic_json
from minimol.training.reg_activity_corrector import extract, score
from minimol.training.reg_author_split_data import load_author_cache
from minimol.training.reg_functional_transfer import guard
from minimol.training.reg_head_alignment import initialize, measure, update
from minimol.training.reg_median_finish import apply
from minimol.training.reg_multisource_resume import restore, save_resume
from minimol.training.reg_selective_finish import ci_delta


class EMAHeads(nn.Module):
    def __init__(self, model, decay=.999):
        super().__init__()
        if not 0 <= decay < 1:
            raise ValueError('EMA decay must be in [0,1)')
        self.head = copy.deepcopy(model.primary.head).requires_grad_(False)
        self.residual = copy.deepcopy(model.residual).requires_grad_(False)
        self.decay = decay
        self.register_buffer('updates', torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def update(self, model):
        for average, current in [(self.head, model.primary.head), (self.residual, model.residual)]:
            for a, b in zip(average.parameters(), current.parameters(), strict=True):
                a.lerp_(b.detach(), 1-self.decay)
            for a, b in zip(average.buffers(), current.buffers(), strict=True):
                a.copy_(b)
        self.updates.add_(1)

    def from_features(self, x):
        return self.head(x).squeeze(-1)+self.residual(x)

    @torch.no_grad()
    def export_to(self, model):
        model.primary.head.load_state_dict(self.head.state_dict())
        model.residual.load_state_dict(self.residual.state_dict())


def fit(config, data, seed, out, deadline):
    out = Path(out)
    out.mkdir(exist_ok=True)
    model, scaler = initialize(config, 'both', seed, data['train']['x'].device)
    ema = EMAHeads(model, config['ema_decay']).to(data['train']['x'].device).eval()
    best = copy.deepcopy(model).requires_grad_(False).eval()
    frozen = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
              if k.startswith(('primary.encoder.', 'primary.scale_head.'))}
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-4, weight_decay=.01)
    bundle = nn.ModuleDict({'current': model, 'average_heads': ema, 'best': best})
    initial, mu = measure(ema, data['validation'])
    if abs(initial['mae']-config['initial_validation_mae']) > 1e-6:
        raise ValueError('EMA source parity failed')
    key = ':'.join([config['initialization_sha256'],str(seed),str(config['epochs']),str(config['ema_decay']),sha256_file(__file__)])
    state = {'epoch': 0, 'best': initial, 'best_mu': mu, 'best_epoch': 0, 'history': []}
    generator = torch.Generator().manual_seed(seed)
    latest = out/'resume.pt'
    if latest.exists():
        state = restore(latest, bundle, optimizer, key, 'ema_heads', {})
        generator.set_state(state['generator'].cpu())
    n = len(data['train']['y'])
    batches = math.ceil(n/128)
    for epoch in range(state['epoch'], config['epochs']):
        order = torch.randperm(n, generator=generator).to(data['train']['x'].device)
        for index, ids in enumerate(order.split(128)):
            if time.monotonic() >= deadline:
                raise TimeoutError('EMA stage exhausted cumulative budget')
            fraction = (epoch*batches+index)/max(1, config['epochs']*batches-1)
            update(model, optimizer, data['train']['x'][ids], data['train']['y'][ids], fraction)
            ema.update(model)
        metric, mu = measure(ema, data['validation'])
        raw_metric, _ = measure(model, data['validation'])
        if metric['mae'] < state['best']['mae']:
            state.update(best=metric, best_mu=mu, best_epoch=epoch+1)
            ema.export_to(best)
        state['history'].append({'epoch': epoch+1, 'ema': metric, 'raw': raw_metric})
        state.update(epoch=epoch+1, generator=generator.get_state())
        save_resume(latest, bundle, optimizer, key, 'ema_heads', state)
        atomic_json(out/'progress.json', {'epoch': epoch+1, 'best': state['best'], 'history': state['history']})
        print(json.dumps({'seed': seed, **state['history'][-1]}), flush=True)
    if int(ema.updates) != config['epochs']*batches:
        raise ValueError('EMA update horizon mismatch')
    if any(not torch.equal(v, best.state_dict()[k].cpu()) for k, v in frozen.items()):
        raise ValueError('EMA export changed frozen encoder or scale head')
    save_checkpoint(out/'candidate.pt', best, None, {'model_family': 'ema_existing_heads_v1',
        'scaler': scaler.state_dict(), 'seed': seed, 'mode': 'ema', 'test_labels_used': False,
        'ema_decay': config['ema_decay'], 'source_checkpoint_sha256': config['initialization_sha256']})
    np.savez_compressed(out/'validation_predictions.npz', mu=state['best_mu'])
    report = {'status': 'completed', 'seed': seed, 'best': state['best'], 'best_epoch': state['best_epoch'],
        'updates': int(ema.updates), 'epochs': config['epochs'], 'encoder_scale_unchanged': True,
        'parameters': sum(p.numel() for p in best.parameters()), 'candidate_sha256': sha256_file(out/'candidate.pt'),
        'history': state['history'], 'test_opened': False}
    atomic_json(out/'report.json', report)
    return report, best, scaler


def profile(config, data, remaining):
    model, _ = initialize(config, 'both', 11, data['train']['x'].device)
    ema = EMAHeads(model, config['ema_decay']).to(data['train']['x'].device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-4, weight_decay=.01)
    timings = []
    for i in range(25):
        torch.cuda.synchronize()
        tick = time.monotonic()
        update(model, optimizer, data['train']['x'][:128], data['train']['y'][:128], 0.)
        ema.update(model)
        torch.cuda.synchronize()
        if i >= 5:
            timings.append(time.monotonic()-tick)
    required = 2*(np.mean(timings)*math.ceil(len(data['train']['y'])/128)*config['epochs']*1.3
                  +config['epochs']*3+30)+90
    return {'status': 'PASS' if required < remaining else 'INSUFFICIENT_BUDGET',
        'required_seconds': float(required), 'epochs': config['epochs'], 'seeds': [11,23], 'horizon_cut': False}


def run(config, root, deadline):
    root = Path(root)
    _, arrays = load_author_cache(config['cache'])
    model, scaler = initialize(config, 'both', 11, torch.device('cuda:0'))
    data = {}
    for split in ['train','validation']:
        raw = extract(model.eval(), arrays[split], scaler, torch.device('cuda:0'), deadline)
        data[split] = {'x': raw['features'][:, :144], 'y': raw['y']}
    admission = profile(config, data, deadline-time.monotonic()-30)
    atomic_json(root/'admission.json', admission)
    if admission['status'] != 'PASS':
        return {'status': 'NOT_RUN_BUDGET', 'admission': admission, 'test_opened': False}
    old = np.load('artifacts/reg_readout_probe_v1/validation_predictions.npz')
    y = np.asarray(arrays['validation']['y'], dtype=np.float32)
    groups = arrays['validation']['locus_group']
    if not np.array_equal(y, old['y']) or not np.array_equal(groups, old['locus_group']):
        raise ValueError('original baseline identity changed')
    original = score(torch.tensor(old['summary']), torch.tensor(y))
    control = np.load(config['corrected_control_predictions'])['mu']
    control_metric = score(torch.tensor(control), torch.tensor(y))
    results = {}
    for seed in [11,23]:
        raw_report, model, scaler = fit(config, data, seed, root/f'seed_{seed}'/'raw', deadline)
        mus = {}
        with torch.no_grad():
            for split in data:
                mus[split] = torch.cat([model.from_features(x) for x in data[split]['x'].split(4096)]).cpu().numpy()
        report, mu = apply(model, scaler, mus['train'], mus['validation'], arrays,
            root/f'seed_{seed}'/'calibrated', 'ema', seed)
        cis = {'source': ci_delta(mu-y, old['summary']-y, groups), 'control': ci_delta(mu-y, control-y, groups)}
        passed = (guard(report['best'], original) and report['best']['mae'] <= control_metric['mae']
                  and cis['source'][1] < 0 and cis['control'][1] < 0)
        results[str(seed)] = {'raw': raw_report, 'calibrated': report, 'own_gate_pass': passed,
            'descriptive_delta_MAE_CI95': cis}
    both_pass = all(r['own_gate_pass'] for r in results.values())
    main_pass = both_pass and all(r['calibrated']['best']['mae'] <= config['main_validation_target'] for r in results.values())
    return {'status': 'MAIN_GATE_READY' if main_pass else 'OWN_GATES_PASS' if both_pass else 'NO_GO',
        'results': results, 'original': original, 'corrected_control': control_metric,
        'test_opened': False, 'main_validation_gate_pass': main_pass,
        'close_frozen_head_branch': not both_pass,
        'scope': 'two head-shuffle seeds on one frozen encoder, not independent full-model seeds'}
