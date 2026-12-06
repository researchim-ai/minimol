"""Versioned context-gate extension and matched base-model refinement."""
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from minimol.data.normalize import LabelScaler
from minimol.models.construct_context import ConstructContextReg
from minimol.models.construct_reg_v2 import ConstructRegV2
from minimol.seeding import set_seed
from minimol.tracking import sha256_file
from minimol.training.checkpoint import save_checkpoint
from minimol.training.construct_reg_train import reference_guard
from minimol.training.decision_workflow import atomic_json
from minimol.training.loop import move_batch
from minimol.training.reg_activity_corrector import score
from minimol.training.reg_array_train import forward_batch, predict
from minimol.training.reg_length_train import grouped_loader
from minimol.training.reg_mae_refine import EMAReg
from minimol.training.reg_multisource_resume import ReplayStream, restore, save_resume


def ema_decay(batch_size):
    """Preserve the previous .999 per128-example EMA time constant."""
    return .999 ** (batch_size / 128)


def refine(config, arrays, out, deadline):
    if set(arrays) != {'train', 'validation'}:
        raise ValueError('train and validation only')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(json.dumps({'config':config, 'source':sha256_file(config['source']),
        'trainer':sha256_file(__file__)}, sort_keys=True).encode()).hexdigest()
    device = torch.device(config['device'])
    set_seed(config['seed'])
    architecture = config['architecture']
    if architecture not in {'base','context'}:
        raise ValueError('unknown architecture')
    student = (ConstructContextReg(config.get('flanks')) if architecture=='context'
               else ConstructRegV2(flanks=config.get('flanks'))).to(device)
    blob = torch.load(config['source'],map_location='cpu',weights_only=False)
    if architecture=='context':
        student.load_base(blob['model_state'])
    else:
        student.load_state_dict(blob['model_state'])
    # Align stochastic RC/dropout streams after differing constructor RNG consumption.
    set_seed(config['seed'])
    if blob['metadata'].get('test_labels_used') is not False:
        raise ValueError('train-only initialization required')
    scaler = LabelScaler().load_state_dict(blob['metadata']['scaler'])
    model = EMAReg(student, decay=ema_decay(config['batch_size'])).to(device)
    best = copy.deepcopy(student).eval()
    shared = [p for name,p in model.student.named_parameters() if not name.startswith('context_gates.')]
    groups = [{'params':shared,'lr':config['lr'],'lr_mult':1.}]
    if architecture=='context':
        groups.append({'params':list(model.student.context_gates.parameters()),
                       'lr':config['lr']*10,'lr_mult':10.})
    optimizer = torch.optim.AdamW(groups, weight_decay=.01)
    bundle = nn.ModuleDict({'model':model, 'best':best})
    loader = grouped_loader(arrays['train'], scaler, batch_size=config['batch_size'], shuffle=True, seed=config['seed'])
    stream = ReplayStream(loader)
    total = len(loader) * config['epochs']
    latest = out / 'resume.pt'
    if latest.exists():
        state = restore(latest, bundle, optimizer, key, 'fast_finish', {'train':stream})
    else:
        mu, _, y, _ = predict(best, arrays['validation'], scaler, device, 128)
        initial = score(mu, y)
        state = {'step':0, 'epoch':0, 'presentations':0, 'initial':initial,
                 'best':initial, 'best_step':0, 'best_mu':mu.numpy(), 'history':[], 'bad_epochs':0}
    reason = 'max_epochs'
    while state['step'] < total:
        # Reserve time for exporting/re-evaluating a previously verified best model.
        if time.monotonic() >= deadline - config.get('export_reserve_seconds',90):
            reason = 'short_wall_cap'
            break
        batch = move_batch(next(stream), device)
        model.train()
        lr = config['lr'] * .5 * (1 + math.cos(math.pi * state['step'] / max(1,total-1)))
        for group in optimizer.param_groups:
            group['lr'] = lr*group['lr_mult']
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16,
                            enabled=device.type == 'cuda' and config['precision'] == 'bf16'):
            mu = forward_batch(model.student, batch)
            loss = ((mu.float()-batch['y_raw']).abs()*batch['y_mask']).sum()/batch['y_mask'].sum().clamp(min=1)
        if not bool(torch.isfinite(loss)):
            raise ValueError('nonfinite refinement loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.student.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        # Short final batches should not age EMA as if they contained512examples.
        model.decay = ema_decay(len(batch['x']))
        model.update()
        state['step'] += 1
        state['presentations'] += len(batch['x'])
        end_epoch = state['step'] % len(loader) == 0
        if end_epoch:
            state['epoch'] += 1
            # Fixed FP32/128 validation, independent of optimization batch/AMP.
            mu, _, y, _ = predict(model.average, arrays['validation'], scaler, device, 128)
            metric = score(mu,y)
            if metric['mae'] < state['best']['mae']:
                state.update(best=metric, best_step=state['step'], best_mu=mu.numpy(), bad_epochs=0)
                best.load_state_dict(model.average.state_dict())
            else:
                state['bad_epochs'] += 1
            state['history'].append({'epoch':state['epoch'], 'step':state['step'],
                'validation':metric, 'lr':optimizer.param_groups[0]['lr']})
            print(json.dumps(state['history'][-1]), flush=True)
        if state['step'] % config['save_steps'] == 0 or end_epoch:
            state['streams'] = {'train':stream.state_dict()}
            save_resume(latest,bundle,optimizer,key,'fast_finish',state)
            atomic_json(out/'progress.json', {k:state[k] for k in ['epoch','step','presentations','best','history']})
        if end_epoch and state['epoch'] >= 2 and state['bad_epochs'] >= config['patience']:
            reason = 'fixed_patience'
            break
    state['streams'] = {'train':stream.state_dict()}
    save_resume(latest,bundle,optimizer,key,'fast_finish',state)
    metadata = dict(blob['metadata'], model_family='construct_context_refinement', full_training_completed=False, architecture=architecture,
        refinement_seed=config['seed'], refinement_identity=key,
        refinement_steps=state['step'], parent_sha256=sha256_file(config['source']))
    save_checkpoint(out/'candidate.pt',best,None,metadata)
    mu, _, y, _ = predict(best,arrays['validation'],scaler,device,128)
    if not np.allclose(mu.numpy(),state['best_mu'],atol=1e-6,rtol=1e-6):
        raise ValueError('export prediction parity failed')
    np.savez_compressed(out/'validation_predictions.npz',mu=mu.numpy(),y=y.numpy(),
        sequence_hash=arrays['validation']['sequence_hash'],locus_group=arrays['validation']['locus_group'])
    report = {'status':'COMPLETED_ARCHITECTURE_REFINEMENT', 'architecture':architecture, 'reason':reason, 'initial':state['initial'],
        'best':state['best'], 'best_step':state['best_step'], 'epochs':state['epoch'],
        'steps':state['step'], 'parameters':best.parameter_count, 'history':state['history'],
        'precision':config['precision'], 'batch_size':config['batch_size'],
        'validation_gate_pass':reference_guard(state['best'],config['reference'],config['validation_target']),
        'three_seed_confirmation':False, 'test_opened':False, 'release':'NOT_READY',
        'identity':key, 'candidate_sha256':sha256_file(out/'candidate.pt')}
    atomic_json(out/'report.json',report)
    return report
