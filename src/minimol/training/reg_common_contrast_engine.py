"""Intact-pretraining common/contrast training with differential LR and warmup."""
import time
from pathlib import Path

import torch

from minimol.data.normalize import LabelScaler
from minimol.models.reg_common_contrast import CommonContrastReg
from minimol.seeding import set_seed
from minimol.tracking import sha256_file
from minimol.training.checkpoint import load_checkpoint, save_checkpoint
from minimol.training.decision_workflow import atomic_json
from minimol.training.loop import fit, resolve_device
from minimol.training.reg_array_train import forward_batch, make_loader, predict
from minimol.training.reg_assay_objectives import masked_l1_assay_kl


def attach_warmup(optimizer, model, warmup_steps):
    def factor():
        return min(1., .1+.9*(int(model.optimizer_steps.item())+1)/warmup_steps)
    def before(opt, args, kwargs):
        scale = factor()
        for group in opt.param_groups:
            group['lr'] *= scale*group['lr_multiplier']
    def after(opt, args, kwargs):
        scale = factor()
        for group in opt.param_groups:
            group['lr'] /= scale*group['lr_multiplier']
        model.optimizer_steps.add_(1)
    optimizer.register_step_pre_hook(before)
    optimizer.register_step_post_hook(after)


def train_common_contrast(arrays, manifest, out, *, provenance, reference_mae, epochs=32,
                  batch_size=256, stop_after_epochs=None, resume=False):
    if set(arrays) != {'train', 'validation'}:
        raise ValueError('only author train/validation arrays allowed')
    if batch_size < 2 or len(arrays['train']['y']) % batch_size == 1:
        raise ValueError('BatchNorm training must not contain singleton batches')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out/'training_result.json').exists():
        raise ValueError('completed spatial fit cannot be overwritten')
    start = time.monotonic()
    set_seed(11)
    device = resolve_device()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    model = CommonContrastReg()
    model.initialize_target_means(arrays['train']['y'].mean(axis=0))
    scaler = LabelScaler().fit(arrays['train']['y'], arrays['train']['mask'])
    # Every insert becomes an actual600bp construct; mixed insert lengths can
    # share a batch. Unlike length buckets this cannot leave singleton BN tails.
    train = make_loader(arrays['train'], scaler, batch_size=batch_size, shuffle=True, seed=11)
    val = make_loader(arrays['validation'], scaler, batch_size=128, seed=12)
    optimizer = torch.optim.AdamW([{'params': model.network.parameters(), 'lr_multiplier': .1},
        {'params': list(model.common.parameters())+list(model.cell.parameters()), 'lr_multiplier': 1.}],
        lr=1e-3, weight_decay=.000343821)
    attach_warmup(optimizer, model, len(train))

    def loss_fn(module, batch):
        return masked_l1_assay_kl(forward_batch(module, batch), batch['y_raw'], batch['y_mask'], alpha=1., beta=5.)

    def metric(module, unused):
        mu, _, y, mask = predict(module, arrays['validation'], scaler, device, 128)
        error = (mu.double()-y.double()).abs()
        return -float(torch.stack([error[mask[:, i], i].mean() for i in range(3)]).mean())

    metadata = {'model_family': 'basset_common_contrast_v1', 'param_count': model.parameter_count,
        'scaler': scaler.state_dict(), 'assay_names': manifest['assays'], 'seed': 11,
        'data_sha256': manifest['data_sha256'], 'source_hashes': provenance,
        'task': 'full_author_common_contrast', 'head_kind': 'common_plus_zero_sum_cell_contrasts', 'padding_policy': 'full600_actual_insert',
        'epochs_budget': epochs, 'patience': 5, 'true_training_batch': batch_size,
        'objective': 'normalized_L1_plus_5assayKL_without_Brier', 'transfer': model.transfer,
        'epoch_selection': 'full_validation_macroMAE_full_construct_RC_mean', 'test_labels_used': False,
        'reference_validation_mae': reference_mae, 'activity_upsampling': False,
        'warmup_steps': len(train), 'shared_lr_multiplier': .1, 'head_max_lr': .001}
    tick = time.monotonic()
    result = fit(model, train, val, optimizer, loss_fn, metric, epochs=epochs, patience=5,
        grad_clip=1., accumulation_steps=1, precision='bf16', device=device, max_steps=None,
        checkpoint_dir=out, metadata=metadata, base_lr=1e-3,
        resume_from=out/'checkpoint_last.pt' if resume else None, stop_after_epochs=stop_after_epochs)
    best = -result['best_metric']
    report = {'status': 'rung_completed' if result['stop_reason'] == 'epoch_boundary_interruption' else 'completed',
        'epochs': len(result['history']), 'steps': result['steps'], 'fit_seconds': time.monotonic()-tick,
        'elapsed_seconds': time.monotonic()-start, 'param_count': model.parameter_count,
        'training_rows': len(arrays['train']['y']), 'validation_rows': len(arrays['validation']['y']),
        'best_validation_mae': best, 'reference_validation_mae': reference_mae,
        'relative_validation_gain': 1-best/reference_mae, 'test_labels_used': False,
        'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None}
    if report['status'] == 'rung_completed':
        atomic_json(out/f"rung_{report['epochs']}.json", report)
        return report
    load_checkpoint(out/'checkpoint_best.pt', model, map_location=device)
    report['promotion'] = 'PASS' if best <= reference_mae*.995 else 'NO_GO'
    if report['promotion'] == 'PASS':
        save_checkpoint(out/'candidate.pt', model, None, metadata | {'validation_mae': best})
        report['candidate_sha256'] = sha256_file(out/'candidate.pt')
    report['release_decision'] = 'NOT_READY'
    atomic_json(out/'training_result.json', report)
    return report
