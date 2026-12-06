"""HumanLegNet adapted benchmark training, versioned independently of completed runs."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from minimol.data.normalize import LabelScaler
from minimol.evaluation.metrics import mae, pearson, spearman
from minimol.evaluation.reg_decide import REPORT_THRESHOLDS, TRAIN_THRESHOLDS, calibrate_temperature
from minimol.models.blocks import count_parameters
from minimol.models.reg_author_transfer import AuthorTransferReg
from minimol.models.tiny_screen import event_probability
from minimol.seeding import set_seed
from minimol.tracking import sha256_file
from minimol.training.checkpoint import load_checkpoint
from minimol.training.decision_workflow import atomic_json
from minimol.training.loop import fit, move_batch, resolve_device
from minimol.training.losses import masked_huber
from minimol.training.reg_array_train import forward_batch, make_loader, predict
from minimol.training.reg_assay_objectives import masked_l1_assay_kl
from minimol.training.train_tiny_screen import (
    _apply_scale,
    _brier,
    _constant_scale,
    _object_brier,
    _selection_probability,
)


def train_transfer_recipe(recipe, partitions, assays, out, *, provenance, split_version,
                       seed=11, epochs=20, patience=5, batch_size=128,
                       resume_from=None, stop_after_epochs=None, loader_factory=make_loader,
                       pipeline="reg_array_v1"):
    if recipe not in {'author_transfer'}:
        raise ValueError('unsupported control recipe')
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
    model = AuthorTransferReg(recipe, n_assays=len(assays))
    scaler = LabelScaler().fit(partitions['train']['y'], partitions['train']['mask'])
    train_loader = loader_factory(partitions['train'], scaler, batch_size=batch_size, shuffle=True, seed=seed)
    dev_loader = make_loader(partitions['validation'], scaler, batch_size=batch_size, seed=seed+1)
    lr = 3e-4
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)

    def loss_fn(module, batch):
        output = forward_batch(module, batch)
        target, weight = batch['y_raw'], batch['y_mask']
        if not isinstance(output, tuple):
            return masked_l1_assay_kl(output, target, weight)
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
                if recipe in {'author_transfer'}:
                    actuals.append(batch['y_raw'])
                    predictions.append(output)
                    masks.append(batch['y_mask'])
                else:
                    probabilities.append(_selection_probability(output, output[0].new_tensor(REPORT_THRESHOLDS)))
                    targets.append((batch['y_raw'].unsqueeze(-1) > output[0].new_tensor(REPORT_THRESHOLDS)).to(output[0].dtype))
                    masks.append(batch['y_mask'] > .5)
        if recipe not in {'author_transfer'}:
            return -_object_brier(torch.cat(probabilities), torch.cat(targets), torch.cat(masks))
        y, yhat, mask = torch.cat(actuals).cpu().numpy(), torch.cat(predictions).float().cpu().numpy(), torch.cat(masks).cpu().numpy() > .5
        values = [mae(y[:, i], yhat[:, i], mask[:, i]) for i in range(y.shape[1])]
        values = [v for v in values if v is not None]
        return -float(np.mean(values)) if values else None

    metadata = {'model_family': 'author_transfer_v1', 'initialization': 'published_basset_shared_layers', 'objective_version': 'normalized_l1kl_v1', 'task': 'tiny_screen', 'recipe': recipe, 'seed': seed, 'training_seed': seed,
        'split_source': split_version, 'padding_policy': 'mask_aware', 'head_kind': recipe,
        'param_count': count_parameters(model), 'n_assays': len(assays), 'assay_names': assays,
        'scaler': scaler.state_dict(), 'epochs_budget': epochs, 'patience': patience,
        'batching_policy': pipeline, 'transfer': model.transfer, **provenance}
    fit_start = time.monotonic()
    atomic_json(out/'phase.json', {'phase': 'fit', 'started_unix': time.time()})
    result = fit(model, train_loader, dev_loader, optimizer, loss_fn, metric_fn,
        epochs=epochs, patience=patience, grad_clip=1., accumulation_steps=1, precision='bf16',
        device=device, max_steps=None, checkpoint_dir=out, metadata=metadata, base_lr=lr,
        resume_from=resume_from, stop_after_epochs=stop_after_epochs)
    fit_seconds = time.monotonic()-fit_start
    if result['stop_reason'] == 'epoch_boundary_interruption':
        atomic_json(out/f"rung_{len(result['history'])}.json", {'status': 'rung_completed', 'epoch_completed': len(result['history']), 'steps': result['steps'], 'epochs_budget': epochs, 'param_count': metadata['param_count'], 'best_checkpoint_sha256': sha256_file(out/'checkpoint_best.pt'), 'elapsed_seconds': time.monotonic()-started, 'model_family': 'author_transfer_v1', 'initialization': 'published_basset_shared_layers', 'official_test_used': False})
        return result
    load_checkpoint(out/'checkpoint_best.pt', model, map_location=device)
    atomic_json(out/'phase.json', {'phase': 'predict', 'started_unix': time.time()})
    predict_start = time.monotonic()
    # Match the original evaluator's fixed128 inference batch, independently of
    # the optimization batch: changing convolution batch shape changes rounding.
    mu, scale, y, mask = predict(model, partitions['validation'], scaler, device, 128)
    cmu, cscale, cy, cmask = predict(model, partitions['calibration'], scaler, device, 128)
    prediction_seconds = time.monotonic()-predict_start
    if recipe in {'author_transfer'}:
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
        'epoch_selection': 'development MAE' if recipe in {'author_transfer'} else 'uncalibrated development object-macro Brier on held-out thresholds, using the model\'s own scale',
        'per_assay': per_assay, 'history': result['history'], 'official_validation_used': False,
        'official_test_used': False, 'research_use_only': True, 'clinical_use': False,
        **provenance, 'checkpoint_sha256': sha256_file(out/'checkpoint_best.pt'),
        'epochs_budget': epochs, 'patience': patience, 'elapsed_seconds': time.monotonic()-started,
        'phase_seconds': {'fit': fit_seconds, 'predict': prediction_seconds, 'calibration': calibration_seconds},
        'batch_size': batch_size, 'pipeline': pipeline, 'training_loss': '(maskedL1 + 5assayKL)/6',
        'adaptations': 'Basset shared-layer initialization; 600bp construct; fullRC; masked labels; AdamW3e-4 cosine60 instead of published warmstart/Adam/restarts; MAE selection',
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
