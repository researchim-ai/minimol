"""Adapt existing mean heads to the newly trained multisource representation."""
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from minimol.data.normalize import LabelScaler
from minimol.seeding import set_seed
from minimol.tracking import sha256_file
from minimol.training.checkpoint import load_checkpoint, save_checkpoint
from minimol.training.decision_workflow import atomic_json
from minimol.training.reg_activity_corrector import extract, score
from minimol.training.reg_author_split_data import load_author_cache
from minimol.training.reg_functional_transfer import guard
from minimol.training.reg_multisource_resume import restore, save_resume
from minimol.training.reg_selective_finish import SelectiveReadout, ci_delta


class AlignedReadout(SelectiveReadout):
    def __init__(self, mode):
        super().__init__()
        if mode not in {'residual', 'both'}:
            raise ValueError('unknown alignment scope')
        self.requires_grad_(False)
        self.residual.requires_grad_(True)
        if mode == 'both':
            self.primary.head.requires_grad_(True)

    def from_features(self, features):
        return self.primary.head(features).squeeze(-1)+self.residual(features)


def initialize(config, mode, seed, device):
    set_seed(seed)
    if sha256_file(config['initialization']) != config['initialization_sha256']:
        raise ValueError('fixed multisource checkpoint changed')
    model = AlignedReadout(mode).to(device)
    blob = load_checkpoint(config['initialization'], model)
    if blob['metadata']['test_labels_used'] is not False:
        raise ValueError('train-only source required')
    return model, LabelScaler().load_state_dict(blob['metadata']['scaler'])


def measure(model, data):
    with torch.no_grad():
        mu = torch.cat([model.from_features(x) for x in data['x'].split(4096)])
    return score(mu, data['y']), mu.cpu().numpy()


def update(model, optimizer, x, y, fraction):
    model.train()
    optimizer.param_groups[0]['lr'] = 3e-4*.5*(1+math.cos(math.pi*fraction))
    optimizer.zero_grad(set_to_none=True)
    loss = (model.from_features(x)-y).abs().mean()
    if not bool(torch.isfinite(loss)):
        raise ValueError('nonfinite head-alignment loss')
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return float(loss.detach())


def fit(config, data, mode, seed, out, deadline):
    out = Path(out)
    out.mkdir(exist_ok=True)
    device = data['train']['x'].device
    model, scaler = initialize(config, mode, seed, device)
    best_model = copy.deepcopy(model).requires_grad_(False).eval()
    frozen = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
              if k.startswith(('primary.encoder.', 'primary.scale_head.'))}
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-4, weight_decay=.01)
    bundle = nn.ModuleDict({'current': model, 'best': best_model})
    n = len(data['train']['y'])
    per_epoch = math.ceil(n/128)
    initial, mu = measure(model, data['validation'])
    if abs(initial['mae']-config['initial_validation_mae']) > 1e-6:
        raise ValueError('source parity failed')
    key = config['initialization_sha256']+':'+mode+':'+str(seed)+':'+str(config['epochs'])+':'+sha256_file(__file__)
    state = {'epochs_done': 0, 'best': initial, 'best_mu': mu, 'best_epoch': 0, 'history': []}
    generator = torch.Generator().manual_seed(seed)
    latest = out/'resume.pt'
    if latest.exists():
        state = restore(latest, bundle, optimizer, key, 'head_alignment', {})
        generator.set_state(state['generator'].cpu())
    for epoch in range(state['epochs_done'], config['epochs']):
        order = torch.randperm(n, generator=generator).to(device)
        for batch_index, ids in enumerate(order.split(128)):
            if time.monotonic() >= deadline:
                raise TimeoutError('alignment stage budget exhausted')
            step = epoch*per_epoch+batch_index
            update(model, optimizer, data['train']['x'][ids], data['train']['y'][ids],
                   step/max(1, config['epochs']*per_epoch-1))
        metric, mu = measure(model, data['validation'])
        if metric['mae'] < state['best']['mae']:
            state.update(best=metric, best_mu=mu, best_epoch=epoch+1)
            best_model.load_state_dict(model.state_dict())
        state['history'].append({'epoch': epoch+1, **metric})
        state.update(epochs_done=epoch+1, generator=generator.get_state())
        save_resume(latest, bundle, optimizer, key, 'head_alignment', state)
        atomic_json(out/'progress.json', {'epochs_done': epoch+1, 'best': state['best'], 'history': state['history']})
        print(json.dumps({'mode': mode, 'seed': seed, **state['history'][-1]}), flush=True)
    if any(not torch.equal(v, best_model.state_dict()[k].cpu()) for k, v in frozen.items()):
        raise ValueError('frozen encoder or scale head changed')
    save_checkpoint(out/'candidate.pt', best_model, None, {'model_family': 'existing_head_alignment_v1',
        'mode': mode, 'seed': seed, 'scaler': scaler.state_dict(), 'test_labels_used': False,
        'source_checkpoint_sha256': config['initialization_sha256'], 'validation': state['best']})
    np.savez_compressed(out/'validation_predictions.npz', mu=state['best_mu'])
    report = {'status': 'completed', 'mode': mode, 'seed': seed, 'best': state['best'],
        'best_epoch': state['best_epoch'], 'epochs': config['epochs'],
        'updates': per_epoch*config['epochs'], 'parameters': sum(p.numel() for p in model.parameters()),
        'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'encoder_and_scale_weights_unchanged': True, 'candidate_sha256': sha256_file(out/'candidate.pt'),
        'history': state['history'], 'test_opened': False}
    atomic_json(out/'report.json', report)
    return report, state['best_mu']


def profile(config, data, remaining):
    costs = {}
    for mode in ['residual', 'both']:
        model, _ = initialize(config, mode, 11, data['train']['x'].device)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-4, weight_decay=.01)
        times = []
        for i in range(25):
            torch.cuda.synchronize()
            tick = time.monotonic()
            update(model, opt, data['train']['x'][:128], data['train']['y'][:128], 0.)
            torch.cuda.synchronize()
            if i >= 5:
                times.append(time.monotonic()-tick)
        # Account for validation and atomic full-state checkpoints every epoch.
        costs[mode] = np.mean(times)*math.ceil(len(data['train']['y'])/128)*config['epochs']*1.3+config['epochs']*2+20
    required = sum(costs.values())+max(costs.values())+120
    return {'status': 'PASS' if required < remaining else 'INSUFFICIENT_BUDGET',
        'costs_seconds': costs, 'required_with_confirmation': required, 'epochs': config['epochs'],
        'horizon_reduced_to_fit': False}


def run(config, root, deadline):
    root = Path(root)
    tick = time.monotonic()
    _, arrays = load_author_cache(config['cache'])
    source, scaler = initialize(config, 'residual', 11, torch.device('cuda:0'))
    data = {}
    for split in ['train', 'validation']:
        raw = extract(source.eval(), arrays[split], scaler, torch.device('cuda:0'), deadline)
        data[split] = {'x': raw['features'][:, :144], 'y': raw['y']}
    admitted_path = root/'admission.json'
    if admitted_path.exists():
        admission = json.loads(admitted_path.read_text())
    else:
        admission = profile(config, data, deadline-time.monotonic()-30)
        atomic_json(admitted_path, admission)
    if admission['status'] != 'PASS':
        return {'status': 'NOT_RUN_BUDGET', 'test_opened': False, 'admission': admission}
    reports, predictions = {}, {}
    for mode in ['residual', 'both']:
        reports[mode], predictions[mode] = fit(config, data, mode, 11, root/mode, deadline)
        # Verify exported DNA path against cached-feature predictions on actual inserts.
        model, _ = initialize(config, mode, 11, torch.device('cuda:0'))
        load_checkpoint(root/mode/'candidate.pt', model)
        from minimol.training.reg_array_train import predict
        sample = {k: v[:128] for k, v in arrays['validation'].items()}
        mu, _, _, _ = predict(model.eval(), sample, scaler, torch.device('cuda:0'), 128)
        diff = float(np.max(np.abs(mu.numpy()-predictions[mode][:128])))
        if diff > 3e-6:
            raise ValueError('actual DNA export parity failed')
    old = np.load('artifacts/reg_readout_probe_v1/validation_predictions.npz')
    y = np.asarray(arrays['validation']['y'], dtype=np.float32)
    groups = arrays['validation']['locus_group']
    if not np.array_equal(y, old['y']) or not np.array_equal(groups, old['locus_group']):
        raise ValueError('original baseline alignment changed')
    original = score(torch.tensor(old['summary']), torch.tensor(y))
    cis = {m: ci_delta(mu-y, old['summary']-y, groups) for m, mu in predictions.items()}
    eligible = [m for m in reports if guard(reports[m]['best'], original) and cis[m][1] < 0]
    winner = min(eligible, key=lambda m: reports[m]['best']['mae']) if eligible else None
    selection = {'status': 'PASS' if winner else 'NO_GO', 'winner': winner, 'original': original,
        'results': {k: v['best'] for k, v in reports.items()}, 'descriptive_CI95': cis}
    atomic_json(root/'selection.json', selection)
    if winner:
        confirmation, _ = fit(config, data, winner, 23, root/'confirmation', deadline)
        passed = guard(confirmation['best'], original)
        confirmation['promotion'] = 'PASS' if passed else 'NO_GO'
        atomic_json(root/'confirmation/report.json', confirmation)
        if passed:
            from minimol.training.reg_selective_finish import evaluate
            result = evaluate(config, root)
        else:
            result = {'status': 'NO_GO', 'reason': 'confirmation failed', 'test_opened': False}
    else:
        atomic_json(root/'confirmation/report.json', {'status': 'NOT_RUN', 'promotion': 'NO_GO'})
        result = {'status': 'NO_GO', 'reason': 'practical mean/activity gate failed', 'test_opened': False}
    result.update(selection=selection, elapsed_seconds=time.monotonic()-tick,
        scope='existing heads on newly learned frozen encoder; second shuffle seed, no independent encoder seed')
    atomic_json(root/'comparison.json', result)
    return result
