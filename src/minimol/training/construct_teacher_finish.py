"""Teacher-dominant regression compression with explicit teacher-fit diagnostics."""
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
from minimol.models.construct_reg_v2 import ConstructRegV2
from minimol.seeding import set_seed
from minimol.tracking import sha256_file
from minimol.training.checkpoint import (
    load_checkpoint,
    restore_rng_state,
    rng_state,
    save_checkpoint,
)
from minimol.training.construct_distillation import teacher_loader
from minimol.training.construct_reg_train import reference_guard
from minimol.training.construct_teacher_objective import objective
from minimol.training.decision_workflow import atomic_json
from minimol.training.loop import move_batch
from minimol.training.reg_activity_corrector import score
from minimol.training.reg_array_train import forward_batch, predict
from minimol.training.reg_mae_refine import EMAReg
from minimol.training.reg_multisource_resume import ReplayStream, restore, save_resume


def ema_decay(batch_size):
    """Preserve the previous .999 per128-example EMA time constant."""
    return .999 ** (batch_size / 128)


def teacher_fit(model, arrays, scaler, device):
    snapshots = rng_state(include_cuda=device.type=='cuda')
    try:
        ids = np.argsort(arrays['sequence_hash'],kind='stable')[:min(8192,len(arrays['y']))]
        probe = {k:v[ids] for k,v in arrays.items()}
        mu,_,_,_ = predict(model,probe,scaler,device,128)
        difference = mu.numpy().astype(float)-np.asarray(probe['teacher_mu'],dtype=float)
        return {'rows':len(ids),'mse':float(np.mean(difference*difference)),
                'mae':float(np.mean(np.abs(difference)))}
    finally:
        restore_rng_state(snapshots)


def refine(config, arrays, out, deadline):
    if set(arrays) != {'train', 'validation'}:
        raise ValueError('train and validation only')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(json.dumps({'config':config, 'source':sha256_file(config['source']),
        'trainer':sha256_file(__file__)}, sort_keys=True).encode()).hexdigest()
    device = torch.device(config['device'])
    set_seed(config['seed'])
    student = ConstructRegV2(flanks=config.get('flanks')).to(device)
    blob = load_checkpoint(config['source'], student)
    if blob['metadata'].get('test_labels_used') is not False:
        raise ValueError('train-only initialization required')
    scaler = LabelScaler().load_state_dict(blob['metadata']['scaler'])
    model = EMAReg(student, decay=ema_decay(config['batch_size'])).to(device)
    best = copy.deepcopy(student).eval()
    optimizer = torch.optim.AdamW(model.student.parameters(), lr=config['lr'], weight_decay=.01)
    bundle = nn.ModuleDict({'model':model, 'best':best})
    loader = teacher_loader(arrays['train'], scaler, batch_size=config['batch_size'], seed=config['seed'])
    stream = ReplayStream(loader)
    total = len(loader) * config['epochs']
    latest = out / 'resume.pt'
    if latest.exists():
        state = restore(latest, bundle, optimizer, key, 'fast_finish', {'train':stream})
    else:
        mu, _, y, _ = predict(best, arrays['validation'], scaler, device, 128)
        initial = score(mu, y)
        initial_fit = teacher_fit(best,arrays['train'],scaler,device)
        initial_val_mse = float(np.mean((mu.numpy()-arrays['validation']['teacher_mu'])**2))
        state = {'step':0, 'epoch':0, 'presentations':0, 'initial':initial,
                 'initial_train_teacher_fit':initial_fit,'initial_validation_teacher_mse':initial_val_mse,
                 'best':initial, 'best_step':0, 'best_mu':mu.numpy(), 'history':[], 'bad_epochs':0}
    reason = 'max_epochs'
    while state['step'] < total:
        # Reserve time for exporting/re-evaluating a previously verified best model.
        if time.monotonic() >= deadline - config.get('export_reserve_seconds',90):
            reason = 'short_wall_cap'
            break
        batch = move_batch(next(stream), device)
        model.train()
        optimizer.param_groups[0]['lr'] = config['lr'] * .5 * (1 + math.cos(math.pi * state['step'] / max(1,total-1)))
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16,
                            enabled=device.type == 'cuda' and config['precision'] == 'bf16'):
            mu = forward_batch(model.student, batch)
            loss = objective(mu, batch)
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
            train_fit = teacher_fit(model.average,arrays['train'],scaler,device)
            validation_teacher_mse = float(np.mean((mu.numpy()-arrays['validation']['teacher_mu'])**2))
            if metric['mae'] < state['best']['mae']:
                state.update(best=metric, best_step=state['step'], best_mu=mu.numpy(), bad_epochs=0)
                best.load_state_dict(model.average.state_dict())
            else:
                state['bad_epochs'] += 1
            state['history'].append({'epoch':state['epoch'], 'step':state['step'],
                'validation':metric,'train_teacher_fit':train_fit,'validation_teacher_mse':validation_teacher_mse, 'lr':optimizer.param_groups[0]['lr']})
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
    metadata = dict(blob['metadata'], model_family='construct_teacher_regression', full_training_completed=False, teacher_used_for_train_only=True,
        refinement_seed=config['seed'], refinement_identity=key,
        refinement_steps=state['step'], parent_sha256=sha256_file(config['source']))
    save_checkpoint(out/'candidate.pt',best,None,metadata)
    mu, _, y, _ = predict(best,arrays['validation'],scaler,device,128)
    if not np.allclose(mu.numpy(),state['best_mu'],atol=1e-6,rtol=1e-6):
        raise ValueError('export prediction parity failed')
    np.savez_compressed(out/'validation_predictions.npz',mu=mu.numpy(),y=y.numpy(),
        sequence_hash=arrays['validation']['sequence_hash'],locus_group=arrays['validation']['locus_group'])
    report = {'status':'COMPLETED_DISTILLATION_REFINEMENT', 'objective':'teacher_MSE_plus_0.1_measured_Huber', 'reason':reason, 'initial':state['initial'],'initial_train_teacher_fit':state['initial_train_teacher_fit'],
        'initial_validation_teacher_mse':state['initial_validation_teacher_mse'],
        'best':state['best'], 'best_step':state['best_step'], 'epochs':state['epoch'],
        'steps':state['step'], 'parameters':best.parameter_count, 'history':state['history'],
        'precision':config['precision'], 'batch_size':config['batch_size'],
        'validation_gate_pass':reference_guard(state['best'],config['reference'],config['validation_target']),
        'three_seed_confirmation':False, 'test_opened':False, 'release':'NOT_READY',
        'identity':key, 'candidate_sha256':sha256_file(out/'candidate.pt')}
    atomic_json(out/'report.json',report)
    return report
