"""Two-epoch smooth cooldown from the observed low-LR endpoint; no new architecture."""
import math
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


class CalmAdam(AuthorAdam):
    """Preserve loaded Adam moments, replace only future LR values by one cosine tail."""
    def step(self, closure=None):
        for g in self.param_groups:
            g['lr'] = g['calm_base_lr']*.5*(1+math.cos(math.pi*g['calm_step']/g['calm_total']))
            g['effective_lr'] = g['lr']
        result = torch.optim.Adam.step(self, closure)
        for g in self.param_groups:
            g['calm_step'] += 1
            g['author_step'] += 1
        return result


def calm_finish(arrays, manifest, out, *, source, reference_mae, provenance, epochs=2):
    if set(arrays) != {'train', 'validation'} or epochs != 2:
        raise ValueError('fixed two-epoch train/validation cooldown required')
    out = Path(out)
    if out.exists():
        raise ValueError('cooldown output exists')
    out.mkdir(parents=True)
    set_seed(11)
    device = resolve_device()
    model = AuthorTransferReg().to(device)
    optimizer = CalmAdam(model.parameters())
    blob = load_checkpoint(source, model, optimizer, map_location=device)
    if blob['metadata']['data_sha256'] != manifest['data_sha256']:
        raise ValueError('source/cache mismatch')
    scaler = LabelScaler().load_state_dict(blob['metadata']['scaler'])
    dataset = AuthorExposureDataset(arrays['train'], scaler)
    # Explicit new phase and new full-epoch shuffle. Not a claim of generic
    # epoch-resume from the incomplete original cycle-end sampler.
    loader = exposure_loader(dataset, 1076, seed=23)
    for g in optimizer.param_groups:
        g.update(calm_base_lr=.0003, calm_step=0, calm_total=epochs*len(loader))
    before = evaluate_views(model, arrays['validation'], scaler, device)
    restore_rng_state(blob['rng_state'])
    ids = np.argsort(arrays['train']['sequence_hash'], kind='stable')[:1024]
    probe = {k: v[ids] for k, v in arrays['train'].items()}
    best = before['macro_mae_rc_mean']
    best_checkpoint = source
    history = []
    tick = time.monotonic()
    metadata = dict(blob['metadata']) | {'phase': 'two_epoch_cosine_cooldown', 'new_phase_shuffle_seed': 23,
        'source_cycle_sha256': sha256_file(source), 'source_hashes': provenance,
        'optimizer_moments_preserved': True, 'future_lr_schedule_changed': True, 'test_labels_used': False}
    for epoch in range(epochs):
        model.train()
        total = 0.
        for batch in loader:
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            loss = explicit_loss(model, batch)
            if not torch.isfinite(loss):
                raise ValueError('nonfinite cooldown loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach())
            if optimizer.param_groups[0]['calm_step'] % 256 == 0:
                atomic_json(out/'progress.json', {'cooldown_step': optimizer.param_groups[0]['calm_step'],
                    'total_steps': epochs*len(loader), 'epoch': epoch+1,
                    'lr': optimizer.param_groups[0]['effective_lr']})
        validation = evaluate_views(model, arrays['validation'], scaler, device)
        row = {'epoch': epoch+1, 'loss': total/len(loader), 'validation': validation,
            'train_probe': evaluate_views(model, probe, scaler, device),
            'lr': optimizer.param_groups[0]['effective_lr']}
        history.append(row)
        atomic_json(out/'history.json', history)
        if validation['macro_mae_rc_mean'] < best:
            best = validation['macro_mae_rc_mean']
            best_checkpoint = out/'checkpoint_best.pt'
            save_checkpoint(best_checkpoint, model, optimizer, metadata | {'validation_mae': best},
                {'epoch_complete': False, 'phase_epoch_complete': True,
                 'generic_resume_supported': False, 'cooldown_epoch': epoch+1})
    report = {'status': 'completed_diagnostic', 'parameters': 4107183, 'before_validation': before,
        'best_validation_mae': best, 'history': history, 'elapsed_seconds': time.monotonic()-tick,
        'reference_validation_mae': reference_mae, 'test_read': False, 'full_training_completed': False,
        'promotion': 'PASS' if best <= reference_mae*.995 else 'NO_GO',
        'source_cycle_sha256': sha256_file(source), 'optimizer_moments_preserved': True,
        'new_phase_shuffle_seed': 23, 'future_lr_schedule_changed': True, 'calm_max_lr': .0003,
        'scope': 'fixed two-epoch cooldown with same architecture/loss/Adam moments; one validation-selected seed'}
    if report['promotion'] == 'PASS':
        load_checkpoint(best_checkpoint, model, map_location=device)
        save_checkpoint(out/'candidate.pt', model, None, metadata | {'validation_mae': best})
        report['candidate_sha256'] = sha256_file(out/'candidate.pt')
    atomic_json(out/'training_result.json', report)
    return report
