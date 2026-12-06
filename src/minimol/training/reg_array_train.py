"""Fresh Reg confirmation on verified arrays, with the original scientific recipe."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from minimol.data.normalize import LabelScaler
from minimol.errors import MinimolError
from minimol.evaluation.metrics import mae, pearson, spearman
from minimol.evaluation.reg_decide import REPORT_THRESHOLDS, TRAIN_THRESHOLDS, calibrate_temperature
from minimol.models.blocks import count_parameters
from minimol.models.tiny_screen import TinyScreen, event_probability
from minimol.seeding import set_seed
from minimol.tracking import sha256_file
from minimol.training.checkpoint import load_checkpoint
from minimol.training.decision_workflow import atomic_json
from minimol.training.loop import fit, move_batch, resolve_device
from minimol.training.losses import masked_huber
from minimol.training.reg_array_data import ArrayRegDataset
from minimol.training.train_tiny_screen import (
    _apply_scale,
    _brier,
    _constant_scale,
    _object_brier,
    _selection_probability,
)


def make_loader(arrays, scaler, *, batch_size, shuffle=False, seed=None):
    dataset = ArrayRegDataset(arrays, scaler)

    def collate(indices):
        batch = dataset.collate(indices)
        # Decide before transfer: the original blocks synchronize GPU->CPU for
        # every normalization when given a full mask. None has identical semantics.
        batch['full_length_batch'] = bool(batch['pad_mask'].all())
        return batch

    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
        generator=torch.Generator().manual_seed(seed) if seed is not None else None,
        collate_fn=collate)


def forward_batch(model, batch):
    return model(batch['x'], None if batch['full_length_batch'] else batch['pad_mask'])


def predict(model, arrays, scaler, device, batch_size):
    mus, scales = [], []
    model.eval()
    with torch.no_grad():
        for batch in make_loader(arrays, scaler, batch_size=batch_size):
            batch = move_batch(batch, device)
            output = forward_batch(model, batch)
            mu, scale = output if isinstance(output, tuple) else (output, torch.ones_like(output))
            mus.append(mu.float().cpu())
            scales.append(scale.float().cpu())
    return (torch.cat(mus), torch.cat(scales), torch.tensor(np.asarray(arrays['y']), dtype=torch.float32),
            torch.tensor(np.asarray(arrays['mask']), dtype=torch.bool))


def train_array_recipe(recipe, partitions, assays, out, *, provenance, split_version,
                       seed=11, epochs=20, patience=5, batch_size=128,
                       resume_from=None, stop_after_epochs=None):
    if recipe not in {'huber', 'distribution', 'positional'}:
        raise ValueError('only the prospective three Reg recipes are supported')
    if not provenance.get('data_sha256') or not provenance.get('source_hashes'):
        raise ValueError('verified data/code provenance required')
    started = time.monotonic()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out/'metrics.json').exists():
        raise ValueError('completed run cannot be overwritten')
    set_seed(seed)
    device = resolve_device('auto')
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    model = TinyScreen(recipe, n_assays=len(assays))
    scaler = LabelScaler().fit(partitions['train']['y'], partitions['train']['mask'])
    train_loader = make_loader(partitions['train'], scaler, batch_size=batch_size, shuffle=True, seed=seed)
    dev_loader = make_loader(partitions['validation'], scaler, batch_size=batch_size, seed=seed+1)
    lr = 3e-4
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)

    def loss_fn(module, batch):
        output = forward_batch(module, batch)
        target, weight = batch['y_raw'], batch['y_mask']
        if not isinstance(output, tuple):
            return masked_huber(output, target, weight)
        mu, scale = output
        probability = event_probability(mu, mu.new_tensor(TRAIN_THRESHOLDS), scale)
        events = (target.unsqueeze(-1) > probability.new_tensor(TRAIN_THRESHOLDS)).to(probability.dtype)
        selected = weight.unsqueeze(-1).expand_as(probability).to(probability.dtype)
        return masked_huber(mu, target, weight)+((probability-events).square()*selected).sum()/selected.sum().clamp(min=1)

    def metric_fn(module, loader):
        actuals, predictions, masks, probabilities, targets = [], [], [], [], []
        module.eval()
        with torch.no_grad():
            for batch in loader:
                batch = move_batch(batch, device)
                output = forward_batch(module, batch)
                if recipe == 'huber':
                    actuals.append(batch['y_raw'])
                    predictions.append(output)
                    masks.append(batch['y_mask'])
                else:
                    probabilities.append(_selection_probability(output, output[0].new_tensor(REPORT_THRESHOLDS)))
                    targets.append((batch['y_raw'].unsqueeze(-1) > output[0].new_tensor(REPORT_THRESHOLDS)).to(output[0].dtype))
                    masks.append(batch['y_mask'] > .5)
        if recipe != 'huber':
            return -_object_brier(torch.cat(probabilities), torch.cat(targets), torch.cat(masks))
        y, yhat, mask = torch.cat(actuals).cpu().numpy(), torch.cat(predictions).float().cpu().numpy(), torch.cat(masks).cpu().numpy() > .5
        values = [mae(y[:, i], yhat[:, i], mask[:, i]) for i in range(y.shape[1])]
        values = [v for v in values if v is not None]
        return -float(np.mean(values)) if values else None

    metadata = {'task': 'tiny_screen', 'recipe': recipe, 'seed': seed, 'training_seed': seed,
        'split_source': split_version, 'padding_policy': 'mask_aware', 'head_kind': recipe,
        'param_count': count_parameters(model), 'n_assays': len(assays), 'assay_names': assays,
        'scaler': scaler.state_dict(), 'epochs_budget': epochs, 'patience': patience, **provenance}
    fit_start = time.monotonic()
    atomic_json(out/'phase.json', {'phase': 'fit', 'started_unix': time.time()})
    result = fit(model, train_loader, dev_loader, optimizer, loss_fn, metric_fn,
        epochs=epochs, patience=patience, grad_clip=1., accumulation_steps=1, precision='bf16',
        device=device, max_steps=None, checkpoint_dir=out, metadata=metadata, base_lr=lr,
        resume_from=resume_from, stop_after_epochs=stop_after_epochs)
    fit_seconds = time.monotonic()-fit_start
    if result['stop_reason'] == 'epoch_boundary_interruption':
        raise MinimolError('epoch-boundary interruption saved; no partial metrics')
    load_checkpoint(out/'checkpoint_best.pt', model, map_location=device)
    atomic_json(out/'phase.json', {'phase': 'predict', 'started_unix': time.time()})
    predict_start = time.monotonic()
    # Match the original evaluator's fixed128 inference batch, independently of
    # the optimization batch: changing convolution batch shape changes rounding.
    mu, scale, y, mask = predict(model, partitions['validation'], scaler, device, 128)
    cmu, cscale, cy, cmask = predict(model, partitions['calibration'], scaler, device, 128)
    prediction_seconds = time.monotonic()-predict_start
    if recipe == 'huber':
        fitted = _constant_scale(cmu, cy, cmask)
        scale, cscale = _apply_scale(mu, fitted), _apply_scale(cmu, fitted)
    atomic_json(out/'phase.json', {'phase': 'calibration', 'started_unix': time.time()})
    calibration_start = time.monotonic()
    temperature = calibrate_temperature(cmu, cscale, cy, cmask)
    calibration_seconds = time.monotonic()-calibration_start
    brier = _brier(mu, scale, y, mask, None, temperature)
    per_assay = {name: {'n': int(mask[:, i].sum()),
        'mae': mae(y[:, i].numpy(), mu[:, i].numpy(), mask[:, i].numpy()),
        'pearson': pearson(y[:, i].numpy(), mu[:, i].numpy(), mask[:, i].numpy()),
        'spearman': spearman(y[:, i].numpy(), mu[:, i].numpy(), mask[:, i].numpy())}
        for i, name in enumerate(assays)}
    report = {'task': 'tiny_screen', 'recipe': recipe, 'seed': seed, 'split_version': split_version,
        'param_count': metadata['param_count'], 'epochs_ran': len(result['history']), 'steps': result['steps'],
        'development_object_macro_brier': brier,
        'development_brier_train_thresholds': _brier(mu, scale, y, mask, None, temperature, TRAIN_THRESHOLDS),
        'held_out_thresholds': list(REPORT_THRESHOLDS), 'train_thresholds': list(TRAIN_THRESHOLDS),
        'event_loss_lambda': 1., 'temperature': temperature,
        'probability_fit': 'per-assay scale and temperature fit on calibration only',
        'epoch_selection': 'development MAE' if recipe == 'huber' else 'uncalibrated development object-macro Brier on held-out thresholds, using the model\'s own scale',
        'per_assay': per_assay, 'history': result['history'], 'official_validation_used': False,
        'official_test_used': False, 'research_use_only': True, 'clinical_use': False,
        **provenance, 'checkpoint_sha256': sha256_file(out/'checkpoint_best.pt'),
        'epochs_budget': epochs, 'patience': patience, 'elapsed_seconds': time.monotonic()-started,
        'phase_seconds': {'fit': fit_seconds, 'predict': prediction_seconds, 'calibration': calibration_seconds},
        'batch_size': batch_size, 'pipeline': 'reg_array_v1',
        'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None}
    dev = partitions['validation']
    np.savez_compressed(out/'development_predictions.npz', mu=mu.numpy(), scale=scale.numpy(),
        y=y.numpy(), mask=mask.numpy(), **{k: dev[k] for k in ['sequence_hash', 'group_id', 'locus_group']},
        held_out_thresholds=np.asarray(REPORT_THRESHOLDS, dtype=np.float32),
        train_thresholds=np.asarray(TRAIN_THRESHOLDS, dtype=np.float32),
        temperature=np.asarray([temperature], dtype=np.float32))
    atomic_json(out/'metrics.json', report)
    atomic_json(out/'phase.json', {'phase': 'completed', 'finished_unix': time.time()})
    print(json.dumps({'recipe': recipe, 'brier': brier, 'phase_seconds': report['phase_seconds']}), flush=True)
    return report
