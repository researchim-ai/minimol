"""Full-author-split GatedReg; MAE selection, no test access during fitting."""
import time
from pathlib import Path

import numpy as np
import torch

from minimol.data.normalize import LabelScaler
from minimol.evaluation.metrics import mae
from minimol.evaluation.reg_decide import TRAIN_THRESHOLDS
from minimol.models.reg_gated import GatedReg
from minimol.models.tiny_screen import event_probability
from minimol.seeding import set_seed
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import atomic_json
from minimol.training.loop import fit, resolve_device
from minimol.training.reg_array_train import forward_batch, make_loader, predict
from minimol.training.reg_assay_objectives import masked_l1_assay_kl
from minimol.training.reg_feature_transfer import load_encoder_initialization
from minimol.training.reg_length_train import grouped_loader


def train_full_author(arrays, manifest, out, *, initialization, provenance,
                      epochs=60, patience=12, seed=11, stop_after_epochs=None, resume=False,
                      batch_size=128):
    started = time.monotonic()
    if set(arrays) != {'train', 'validation'}:
        raise ValueError('only public train/validation arrays permitted during fitting')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'training_result.json').exists():
        raise ValueError('completed full-author training cannot be overwritten')
    set_seed(seed)
    device = resolve_device()
    model = GatedReg()
    pretraining = load_encoder_initialization(model, initialization)
    scaler = LabelScaler().fit(arrays['train']['y'], arrays['train']['mask'])
    loader = grouped_loader(arrays['train'], scaler, batch_size=batch_size, shuffle=True, seed=seed)
    validation = make_loader(arrays['validation'], scaler, batch_size=batch_size, seed=seed+1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=.01)

    def loss_fn(module, batch):
        mu, scale = forward_batch(module, batch)
        y, mask = batch['y_raw'], batch['y_mask']
        thresholds = mu.new_tensor(TRAIN_THRESHOLDS)
        probability = event_probability(mu, thresholds, scale)
        events = (y[..., None] > thresholds).to(mu.dtype)
        weights = mask[..., None].expand_as(probability).to(mu.dtype)
        return (6 * masked_l1_assay_kl(mu, y, mask, alpha=1., beta=5.)
                + ((probability - events).square() * weights).sum() / weights.sum().clamp(min=1))

    def metric_fn(module, unused_loader):
        mu, _, y, mask = predict(module, arrays['validation'], scaler, device, batch_size)
        values = [mae(y[:, i].numpy(), mu[:, i].numpy(), mask[:, i].numpy()) for i in range(3)]
        value = float(np.mean(values))
        return {'value': -value, 'public_validation_macro_mae': value}

    metadata = {'model_family': 'gated_full_author_v1', 'param_count': 915375,
                'assay_names': manifest['assays'], 'task': 'reg_full_author',
                'head_kind': 'gated_positional', 'padding_policy': 'mask_aware', 'seed': seed,
                'scaler': scaler.state_dict(), 'data_sha256': manifest['data_sha256'],
                'source_hashes': provenance, 'epochs_budget': epochs, 'patience': patience,
                'split_version': manifest['split_version'], 'epoch_selection': 'public_validation_MAE',
                'training_rows': len(arrays['train']['y']), 'validation_rows': len(arrays['validation']['y']),
                'objective_version': 'l1_5kl_brier_v1', 'pretraining': pretraining,
                'encoder_initialization_sha256': sha256_file(initialization), 'test_labels_used': False}
    checkpoint = out / 'checkpoint_last.pt'
    if resume and not checkpoint.exists():
        raise ValueError('resume checkpoint required')
    fit_start = time.monotonic()
    result = fit(model, loader, validation, optimizer, loss_fn, metric_fn,
                 epochs=epochs, patience=patience, grad_clip=1., accumulation_steps=1,
                 precision='bf16', device=device, max_steps=None, checkpoint_dir=out,
                 metadata=metadata, base_lr=3e-4,
                 resume_from=checkpoint if resume else None, stop_after_epochs=stop_after_epochs)
    report = {'status': 'rung_completed' if result['stop_reason'] == 'epoch_boundary_interruption' else 'completed',
              'epochs_completed': len(result['history']), 'steps': result['steps'],
              'fit_seconds': time.monotonic() - fit_start, 'elapsed_seconds': time.monotonic() - started,
              'best_validation_macro_mae': -result['best_metric'], 'param_count': 915375,
              'checkpoint_sha256': sha256_file(out / 'checkpoint_best.pt'),
              'training_rows': len(arrays['train']['y']), 'test_labels_used': False}
    filename = f"rung_{len(result['history'])}.json" if report['status'] == 'rung_completed' else 'training_result.json'
    atomic_json(out / filename, report)
    return report
