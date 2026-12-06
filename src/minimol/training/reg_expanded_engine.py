"""Full-author training of a function-preserving multiscale encoder expansion."""
import time
from pathlib import Path

import torch

from minimol.data.normalize import LabelScaler
from minimol.models.reg_expanded import ExpandedReg
from minimol.models.reg_gated import GatedReg
from minimol.seeding import set_seed
from minimol.tracking import sha256_file
from minimol.training.checkpoint import load_checkpoint, save_checkpoint
from minimol.training.decision_workflow import atomic_json
from minimol.training.loop import fit, resolve_device
from minimol.training.reg_array_train import forward_batch, make_loader, predict
from minimol.training.reg_length_train import grouped_loader
from minimol.training.reg_mae_refine import EMAReg


def attach_expansion_hooks(optimizer, model):
    """Preserve the common cosine schedule with an exact 10x inherited/new LR ratio."""
    def before(opt, args, kwargs):
        for group in opt.param_groups:
            group['lr'] *= group['lr_multiplier']
    def after(opt, args, kwargs):
        for group in opt.param_groups:
            group['lr'] /= group['lr_multiplier']
        model.update()
    optimizer.register_step_pre_hook(before)
    optimizer.register_step_post_hook(after)


def masked_mae(model, batch):
    mu, _ = forward_batch(model, batch)
    mask = batch['y_mask'].float()
    return ((mu.float()-batch['y_raw']).abs()*mask).sum()/mask.sum().clamp(min=1)


def validation_mae(model, arrays, scaler, device, batch_size=128):
    mu, _, y, mask = predict(model, arrays, scaler, device, batch_size)
    error = (mu.double()-y.double()).abs()
    observed = mask.bool()
    return float(torch.stack([error[observed[:, i], i].mean() for i in range(3)]).mean())


def train_expanded(arrays, manifest, out, *, initialization, provenance, epochs=16,
           stop_after_epochs=None, resume=False, batch_size=128):
    if set(arrays) != {'train', 'validation'}:
        raise ValueError('expansion only accepts author train and validation')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out/'training_result.json').exists():
        raise ValueError('completed expansion cannot be overwritten')
    started = time.monotonic()
    set_seed(11)
    device = resolve_device()
    student = GatedReg()
    blob = load_checkpoint(initialization, student, map_location='cpu')
    old = blob['metadata']
    if (old.get('model_family') != 'gated_full_author_v1' or old['data_sha256'] != manifest['data_sha256']
            or old.get('test_labels_used') is not False):
        raise ValueError('completed matching train-only full-author model required')
    base = student
    student = ExpandedReg()
    student.initialize_from(base)
    student.scale_head.requires_grad_(False)
    model = EMAReg(student).to(device)
    scaler = LabelScaler().load_state_dict(old['scaler'])
    baseline = validation_mae(base.to(device).eval(), arrays['validation'], scaler, device, batch_size)
    del base
    train = grouped_loader(arrays['train'], scaler, batch_size=batch_size, shuffle=True, seed=11)
    val = make_loader(arrays['validation'], scaler, batch_size=batch_size, seed=12)
    extra = model.student.expansion_parameters()
    extra_ids = {id(p) for p in extra}
    inherited = [p for p in model.student.parameters() if p.requires_grad and id(p) not in extra_ids]
    optimizer = torch.optim.AdamW([{'params': inherited, 'lr_multiplier': .1},
        {'params': extra, 'lr_multiplier': 1.}], lr=3e-4, weight_decay=.01)
    attach_expansion_hooks(optimizer, model)

    def metric(module, unused):
        return -validation_mae(module, arrays['validation'], scaler, device, batch_size)

    metadata = dict(old) | {'model_family': 'gated_expansion_training_v1', 'seed': 11,
        'objective_version': 'pure_raw_MAE_v1', 'task': 'full_author_multiscale_expansion',
        'epochs_budget': epochs, 'patience': 5, 'ema_decay': .999, 'learning_rate': 3e-4, 'inherited_learning_rate_multiplier': .1,
        'param_count': student.parameter_count, 'architecture': 'multiscale_zero_residual_v1',
        'source_hashes': dict(provenance) | {'initial_checkpoint': sha256_file(initialization)},
        'initial_checkpoint_sha256': sha256_file(initialization), 'baseline_validation_mae': baseline,
        'epoch_selection': 'full_validation_EMA_MAE', 'test_labels_used': False,
        'head_kind': 'gated_positional', 'padding_policy': 'mask_aware'}
    tick = time.monotonic()
    result = fit(model, train, val, optimizer, masked_mae, metric, epochs=epochs, patience=5,
        grad_clip=1., accumulation_steps=1, precision='bf16', device=device, max_steps=None,
        checkpoint_dir=out, metadata=metadata, base_lr=3e-4,
        resume_from=out/'checkpoint_last.pt' if resume else None, stop_after_epochs=stop_after_epochs)
    best = -result['best_metric']
    report = {'status': 'rung_completed' if result['stop_reason'] == 'epoch_boundary_interruption' else 'completed',
        'epochs': len(result['history']), 'steps': result['steps'], 'fit_seconds': time.monotonic()-tick,
        'elapsed_seconds': time.monotonic()-started, 'param_count': student.parameter_count,
        'baseline_validation_mae': baseline, 'best_validation_mae': best,
        'relative_validation_gain': 1-best/baseline, 'training_rows': len(arrays['train']['y']),
        'initial_checkpoint_sha256': sha256_file(initialization), 'test_labels_used': False,
        'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None}
    if report['status'] == 'rung_completed':
        atomic_json(out/f"rung_{report['epochs']}.json", report)
        return report
    load_checkpoint(out/'checkpoint_best.pt', model, map_location=device)
    # Require >=0.5% validation improvement before opening public test again.
    report['promotion'] = 'PASS' if best <= baseline*.995 else 'NO_GO'
    if report['promotion'] == 'PASS':
        deploy_meta = metadata | {'model_family': 'gated_expansion_v1', 'recipe': 'multiscale_expansion_MAE_EMA',
            'parent_checkpoint_sha256': sha256_file(initialization), 'validation_mae': best}
        save_checkpoint(out/'candidate.pt', model.average, None, deploy_meta)
        report['candidate_sha256'] = sha256_file(out/'candidate.pt')
    report['release_decision'] = 'NOT_READY'
    atomic_json(out/'training_result.json', report)
    return report
