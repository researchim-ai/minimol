"""Versioned multisource loops with atomic, mid-phase exact replay checkpoints."""
import copy
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from minimol.seeding import set_seed
from minimol.tracking import sha256_file
from minimol.training import reg_multisource as engine
from minimol.training.checkpoint import load_checkpoint, restore_rng_state, save_checkpoint
from minimol.training.decision_workflow import atomic_json
from minimol.training.loop import move_batch
from minimol.training.reg_activity_corrector import score
from minimol.training.reg_array_train import predict
from minimol.training.reg_endtoend_finish import FullPointReg
from minimol.training.reg_length_train import grouped_loader
from minimol.training.reg_mae_refine import EMAReg
from minimol.training.reg_selective_finish import step


class ReplayStream:
    """Replay deterministic collate from the start of a loader traversal, then continue.

    All production loaders use num_workers=0 and a dedicated shared sampler/loader
    generator. Saving only its CURRENT state would lose materialized sampler order.
    """
    def __init__(self, loader):
        if loader.num_workers != 0 or loader.generator is None:
            raise ValueError('single-worker loader with explicit generator required')
        self.loader = loader
        self._start()

    def _start(self):
        self.epoch_start = self.loader.generator.get_state().clone()
        self.consumed = 0
        self.iterator = iter(self.loader)

    def __next__(self):
        try:
            batch = next(self.iterator)
        except StopIteration:
            self._start()
            batch = next(self.iterator)
        self.consumed += 1
        return batch

    def state_dict(self):
        return {'epoch_start': self.epoch_start, 'consumed': self.consumed, 'batches': len(self.loader)}

    def load_state_dict(self, state):
        if state['batches'] != len(self.loader) or not 0 <= state['consumed'] <= len(self.loader):
            raise ValueError('loader identity/position changed')
        self.loader.generator.set_state(state['epoch_start'].cpu())
        self._start()
        for _ in range(state['consumed']):
            next(self)


def identity(config, admitted, arm, seed):
    data = {'config': config, 'arm': arm, 'seed': seed,
        'horizon': {k: admitted[k] for k in ['pretrain_cycles', 'pretrain_updates_per_arm', 'target_updates_per_arm']},
        'learner_sha256': sha256_file(__file__)}
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def save_resume(path, bundle, optimizer, key, phase, state):
    save_checkpoint(path, bundle, optimizer,
        {'identity': key, 'phase': phase, 'test_labels_used': False}, state)
    directory = os.open(str(Path(path).parent), os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def restore(path, bundle, optimizer, key, phase, streams):
    blob = load_checkpoint(path, bundle, optimizer)
    if blob['metadata']['identity'] != key or blob['metadata']['phase'] != phase:
        raise ValueError('resume recipe, data, source, seed or phase changed')
    state = blob['training_state']
    for name, stream in streams.items():
        stream.load_state_dict(state['streams'][name])
    # Restore after replay: loader rebuilding must not consume model/global RNG.
    restore_rng_state(blob['rng_state'])
    return state


def measure(model, arrays, scaler, device):
    mu, _, y, _ = predict(model, arrays, scaler, device, 128)
    return score(mu, y), mu.numpy()


def target(config, admitted, model, scaler, arrays, arm, seed, root, deadline, key):
    root.mkdir(exist_ok=True)
    device = next(model.parameters()).device
    set_seed(seed)
    model = EMAReg(model, decay=.999).to(device)
    optimizer = torch.optim.AdamW([
        {'params': model.student.primary.encoder.parameters(), 'lr': 3e-6, 'initial_lr': 3e-6},
        {'params': [*model.student.primary.head.parameters(), *model.student.residual.parameters()],
         'lr': 3e-5, 'initial_lr': 3e-5}], weight_decay=.01)
    best_model = copy.deepcopy(model.average).eval()
    bundle = nn.ModuleDict({'ema': model, 'best': best_model})
    initial, mu = measure(model.average, arrays['validation'], scaler, device)
    loader = grouped_loader(arrays['train'], scaler, batch_size=128, shuffle=True, seed=seed)
    stream = ReplayStream(loader)
    state = {'step': 0, 'presentations': 0, 'initial': initial, 'best': initial,
        'best_step': 0, 'best_mu': mu, 'history': [],
        'stem_before': model.student.primary.encoder.stem.conv.weight.detach().cpu().clone()}
    latest = root/'resume.pt'
    if latest.exists():
        state = restore(latest, bundle, optimizer, key, 'target', {'target': stream})
    interval = math.ceil(len(loader)/2)
    total = admitted['target_updates_per_arm']
    while state['step'] < total:
        if time.monotonic() >= deadline:
            raise TimeoutError('remaining experiment budget exhausted')
        batch = move_batch(next(stream), device)
        loss = step(model, optimizer, batch, state['step']/max(1, total-1))
        state['step'] += 1
        state['presentations'] += len(batch['x'])
        current = state['step']
        if current % interval == 0 or current == total:
            metric, mu = measure(model.average, arrays['validation'], scaler, device)
            state['history'].append({'step': current, 'loss_last_batch': loss, **metric})
            if metric['mae'] < state['best']['mae']:
                state.update(best=metric, best_step=current, best_mu=mu)
                best_model.load_state_dict(model.average.state_dict())
            print(json.dumps({'phase': 'target', 'arm': arm, 'seed': seed, **state['history'][-1]}), flush=True)
        if current % config['target_save_steps'] == 0 or current % interval == 0 or current == total:
            state['streams'] = {'target': stream.state_dict()}
            save_resume(latest, bundle, optimizer, key, 'target', state)
            atomic_json(root/'progress.json', {'step': current, 'updates': total,
                'best': state['best'], 'history': state['history'], 'checkpoint': str(latest)})
    stem = model.student.primary.encoder.stem.conv.weight.detach().cpu()
    if torch.equal(stem, state['stem_before']):
        raise ValueError('encoder did not update')
    for a, b in zip(model.student.primary.scale_head.parameters(), best_model.primary.scale_head.parameters(), strict=True):
        if not torch.equal(a, b):
            raise ValueError('scale-head weights changed')
    path = root/'candidate.pt'
    save_checkpoint(path, best_model, None, {'model_family': 'multisource_resumable_v1',
        'mode': arm, 'seed': seed, 'scaler': scaler.state_dict(), 'identity': key,
        'test_labels_used': False, 'param_count': 1819506})
    exported = FullPointReg().to(device).eval()
    load_checkpoint(path, exported)
    sample = {k: v[:128] for k, v in arrays['validation'].items()}
    _, actual = measure(exported, sample, scaler, device)
    difference = float(np.max(np.abs(actual-state['best_mu'][:128])))
    if difference > 3e-6:
        raise ValueError('checkpoint export parity failed')
    np.savez_compressed(root/'validation_predictions.npz', mu=state['best_mu'])
    report = {'status': 'completed', 'identity': key, 'arm': arm, 'seed': seed,
        'initial': state['initial'], 'best': state['best'], 'best_step': state['best_step'],
        'updates': state['step'], 'presentations': state['presentations'], 'epochs': config['target_epochs'],
        'encoder_stem_updated': True, 'scale_head_weights_unchanged': True,
        'export_max_difference': difference, 'candidate_sha256': sha256_file(path),
        'validation_predictions_sha256': sha256_file(root/'validation_predictions.npz'), 'test_opened': False}
    atomic_json(root/'report.json', report)
    return report, state['best_mu']


def train_arm(config, admitted, arm, seed, root, deadline):
    if admitted['status'] != 'PASS' or arm not in {'control', 'multisource'}:
        raise ValueError('admitted matched protocol required')
    root = Path(root)
    root.mkdir(exist_ok=True)
    key = identity(config, admitted, arm, seed)
    report_path = root/'target/report.json'
    if report_path.exists():
        report = json.loads(report_path.read_text())
        if (report['identity'] != key or sha256_file(root/'target/candidate.pt') != report['candidate_sha256']
                or sha256_file(root/'target/validation_predictions.npz') != report['validation_predictions_sha256']):
            raise ValueError('completed arm receipt changed')
        return report, np.load(root/'target/validation_predictions.npz')['mu']
    arrays, loaders, audit = engine.load_training(config, seed)
    device = torch.device(config.get('device', 'cuda:0'))
    model, scaler = engine.initialize(config, seed, device)
    bank = engine.AssayBank(model.primary.encoder).to(device).eval()
    optimizer = engine.make_optimizer(bank, config)
    bundle = nn.ModuleDict({'target': model, 'heads': bank.heads})
    streams = {name: ReplayStream(loader) for name, loader in loaders.items()}
    head_before = {k: v.detach().clone() for k, v in model.state_dict().items() if not k.startswith('primary.encoder.')}
    state = {'cycles': 0, 'updates': 0, 'counts': {k: 0 for k in loaders},
        'stem_before': model.primary.encoder.stem.conv.weight.detach().cpu().clone()}
    latest = root/'pretrain_resume.pt'
    if latest.exists():
        state = restore(latest, bundle, optimizer, key, 'pretrain', streams)
    while state['cycles'] < admitted['pretrain_cycles']:
        if time.monotonic() >= deadline:
            raise TimeoutError('remaining experiment budget exhausted')
        schedule = ['gosai']*3 if arm == 'control' else ['gosai', 'sharpr', 'lenti']
        for task in schedule:
            fraction = state['updates']/max(1, admitted['pretrain_updates_per_arm']-1)
            for group, lr in zip(optimizer.param_groups, [config['encoder_lr'], config['auxiliary_head_lr']], strict=True):
                group['lr'] = lr*.5*(1+math.cos(math.pi*fraction))
            batch = move_batch(next(streams[task]), device)
            loss = engine.update(bank, optimizer, batch, task)
            state['updates'] += 1
            state['counts'][task] += len(batch['x'])
        state['cycles'] += 1
        if state['cycles'] % config['pretrain_save_cycles'] == 0 or state['cycles'] == admitted['pretrain_cycles']:
            state['streams'] = {k: v.state_dict() for k, v in streams.items()}
            save_resume(latest, bundle, optimizer, key, 'pretrain', state)
            atomic_json(root/'pretrain_progress.json', {'cycles': state['cycles'], 'updates': state['updates'],
                'presentations_by_source': state['counts'], 'last_source_loss': loss, 'checkpoint': str(latest)})
    if state['updates'] != admitted['pretrain_updates_per_arm']:
        raise ValueError('pretraining horizon mismatch')
    if any(not torch.equal(value, model.state_dict()[k]) for k, value in head_before.items()):
        raise ValueError('target heads changed during pretraining')
    if torch.equal(state['stem_before'], model.primary.encoder.stem.conv.weight.detach().cpu()):
        raise ValueError('pretraining encoder unchanged')
    atomic_json(root/'pretrain_report.json', {'updates': state['updates'], 'counts': state['counts'],
        'identity': key, 'audit': audit, 'test_opened': False})
    del bank, optimizer, bundle, streams, loaders
    return target(config, admitted, model, scaler, arrays, arm, seed, root/'target', deadline, key)
