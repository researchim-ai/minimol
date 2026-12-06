"""Evaluate the missed low-LR endpoint of the validation-selected author checkpoint."""
import time
from pathlib import Path

import numpy as np
import torch

from minimol.data.normalize import LabelScaler
from minimol.models.reg_author_transfer import AuthorTransferReg
from minimol.seeding import set_seed
from minimol.tracking import sha256_file
from minimol.training.checkpoint import load_checkpoint, restore_rng_state, save_checkpoint
from minimol.training.decision_workflow import atomic_json
from minimol.training.loop import move_batch, resolve_device
from minimol.training.reg_author_reproduction import (
    AuthorAdam,
    AuthorExposureDataset,
    evaluate_views,
    explicit_loss,
    exposure_loader,
)


def next_cycle_end(step, period):
    if step < 0 or period < 1:
        raise ValueError('nonnegative step and positive period required')
    return (step//period+1)*period


def advance_to_cycle_end(model, optimizer, loader, loss_fn, device, target, progress=None):
    start = int(optimizer.param_groups[0]['author_step'])
    if target != next_cycle_end(start, optimizer.param_groups[0]['author_period']):
        raise ValueError('only the next original cycle endpoint is allowed')
    losses = []
    while optimizer.param_groups[0]['author_step'] < target:
        model.train()
        for batch in loader:
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model, batch)
            if not torch.isfinite(loss):
                raise ValueError('nonfinite endpoint diagnostic loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
            if progress and (len(losses) % 256 == 0 or optimizer.param_groups[0]['author_step'] == target):
                progress({'step': optimizer.param_groups[0]['author_step'], 'target': target,
                    'additional_updates': len(losses), 'effective_lr': optimizer.param_groups[0]['effective_lr']})
            if optimizer.param_groups[0]['author_step'] == target:
                break
    return {'additional_updates': len(losses), 'mean_training_loss': float(np.mean(losses)),
            'last_effective_lr': optimizer.param_groups[0]['effective_lr']}


def finish_cycle(arrays, out, *, checkpoint, reference_mae, provenance, data_sha256):
    if set(arrays) != {'train', 'validation'}:
        raise ValueError('train/validation only; no test accepted')
    out = Path(out)
    if out.exists():
        raise ValueError('endpoint run already exists')
    out.mkdir(parents=True)
    set_seed(11)
    device = resolve_device()
    model = AuthorTransferReg().to(device)
    optimizer = AuthorAdam(model.parameters())
    blob = load_checkpoint(checkpoint, model, optimizer, map_location=device)
    if blob['metadata']['data_sha256'] != data_sha256:
        raise ValueError('checkpoint and cache identities differ')
    state = blob['training_state']
    if not state['epoch_complete'] or blob['metadata']['true_batch'] != 1076:
        raise ValueError('complete author true-batch1076 checkpoint required')
    step = optimizer.param_groups[0]['author_step']
    if step != state['step']:
        raise ValueError('optimizer counter differs from checkpoint')
    target = next_cycle_end(step, optimizer.param_groups[0]['author_period'])
    scaler = LabelScaler().load_state_dict(blob['metadata']['scaler'])
    dataset = AuthorExposureDataset(arrays['train'], scaler)
    loader = exposure_loader(dataset, 1076)
    loader.generator.set_state(state['loader_generators']['train'].cpu())
    ids = np.argsort(arrays['train']['sequence_hash'], kind='stable')[:1024]
    probe = {k: v[ids] for k, v in arrays['train'].items()}
    before = evaluate_views(model, arrays['validation'], scaler, device)
    baseline_difference = abs(before['macro_mae_rc_mean']+state['best'])
    if baseline_difference > 2e-5:
        raise ValueError('selected checkpoint no longer reproduces its saved validation metric')
    # Re-create precisely the next training epoch, including dropout/RC/shuffle.
    restore_rng_state(blob['rng_state'])
    tick = time.monotonic()
    training = advance_to_cycle_end(model, optimizer, loader, explicit_loss, device, target,
        progress=lambda report: atomic_json(out/'progress.json', report))
    training['fit_seconds'] = time.monotonic()-tick
    after = evaluate_views(model, arrays['validation'], scaler, device)
    train = evaluate_views(model, probe, scaler, device)
    metadata = dict(blob['metadata']) | {'source_checkpoint_sha256': sha256_file(checkpoint),
        'endpoint_step': target, 'diagnostic': 'next_cycle_end_before_restart', 'source_hashes': provenance,
        'generic_fit_resume_supported': False, 'test_labels_used': False}
    # Stop may lie inside an epoch. Do not pass this off as an epoch-complete resume.
    save_checkpoint(out/'checkpoint_cycle.pt', model, optimizer, metadata,
        {'epoch_complete': False, 'step': target, 'generic_resume_supported': False})
    report = {'status': 'completed_diagnostic', 'source_step': step, 'endpoint_step': target,
        'source_epoch_completed': state['next_epoch'], 'baseline_recompute_difference': baseline_difference, 'before_validation': before,
        'after_validation': after, 'train_probe': train, 'training': training,
        'test_read': False, 'full_training_completed': False, 'parameters': 4107183,
        'reference_validation_mae': reference_mae,
        'relative_gain_vs_current_best': 1-after['macro_mae_rc_mean']/reference_mae,
        'promotion': 'PASS' if after['macro_mae_rc_mean'] <= reference_mae*.995 else 'NO_GO',
        'scope': 'single next-cycle endpoint, chosen in advance; reused public validation, no architecture superiority claim'}
    if report['promotion'] == 'PASS':
        save_checkpoint(out/'candidate.pt', model, None, metadata | {'validation_mae': after['macro_mae_rc_mean']})
        report['candidate_sha256'] = sha256_file(out/'candidate.pt')
    atomic_json(out/'training_result.json', report)
    return report
