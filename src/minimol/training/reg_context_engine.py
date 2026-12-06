"""Measured multi-context regression, train-only scaling and paired held-out scoring."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from minimol.evaluation.metrics import mae, pearson, spearman
from minimol.models.reg_context import ContextRegressor, reverse_complement_input
from minimol.seeding import set_seed
from minimol.tracking import sha256_file
from minimol.training.checkpoint import load_checkpoint
from minimol.training.decision_workflow import atomic_json
from minimol.training.loop import fit, move_batch, resolve_device


def context_statistics(frame, n_contexts):
    means, stds = [], []
    for i in range(n_contexts):
        values = frame.loc[frame['context_id'] == i, 'activity'].to_numpy(float)
        if not len(values) or not np.isfinite(values).all():
            raise ValueError('each context needs finite train measurements')
        means.append(float(values.mean()))
        stds.append(max(.05, float(values.std())))
    return np.array(means), np.array(stds)


class ContextDataset(Dataset):
    def __init__(self, frame, means, stds, target='activity'):
        self.frame = frame.reset_index(drop=True)
        if not self.frame['sequence'].str.fullmatch('[ACGTN]{200}').all():
            raise ValueError('verified200bp inserts required')
        table = np.full(256, 255, dtype=np.uint8)
        table[np.frombuffer(b'ACGTN', dtype=np.uint8)] = np.arange(5, dtype=np.uint8)
        packed = np.frombuffer(''.join(self.frame['sequence']).encode(), dtype=np.uint8)
        self.codes = table[packed].reshape(len(frame), 200)
        self.context = self.frame['context_id'].to_numpy(dtype=np.int64)
        self.raw = self.frame[target].to_numpy(dtype=np.float32)
        self.normalized = ((self.raw - means[self.context]) / stds[self.context]).astype(np.float32)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, i):
        return i

    def collate(self, indices):
        ids = np.asarray(indices, dtype=np.int64)
        codes = torch.tensor(self.codes[ids], dtype=torch.long)
        return {'x': F.one_hot(codes, 5).permute(0, 2, 1).float(),
                'context': torch.tensor(self.context[ids], dtype=torch.long),
                'target': torch.from_numpy(self.normalized[ids])}


def context_loader(dataset, *, batch_size=128, shuffle=False, seed=11):
    generator = torch.Generator().manual_seed(seed)
    sampler = None
    if shuffle:
        counts = np.bincount(dataset.context)
        weights = 1. / counts[dataset.context]
        sampler = WeightedRandomSampler(weights, len(dataset), replacement=True, generator=generator)
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler, generator=generator,
                      collate_fn=dataset.collate)


def paired_view(frame):
    return frame.loc[frame['paired_evaluation_eligible']].drop_duplicates('object_id').reset_index(drop=True)


def predict_context(model, dataset, means, stds, device, *, average_rc=True):
    model.eval()
    result = []
    with torch.no_grad():
        for batch in context_loader(dataset):
            batch = move_batch(batch, device)
            value = model(batch['x'], batch['context'])
            if average_rc:
                value = (value + model(reverse_complement_input(batch['x']), batch['context'])) / 2
            result.append(value.float().cpu().numpy())
    predicted = np.concatenate(result)
    return predicted * stds[dataset.context] + means[dataset.context]


def score_contexts(predicted, dataset, contexts, stds):
    scores = {}
    normalized = []
    for i, name in enumerate(contexts):
        keep = dataset.context == i
        if keep.sum() < 2:
            raise ValueError('each scored context requires at least two held-out elements')
        y, mu = dataset.raw[keep], predicted[keep]
        error = mae(y, mu)
        normalized.append(error / stds[i])
        scores[name] = {'n': int(keep.sum()), 'mae': error,
                        'pearson': pearson(y, mu), 'spearman': spearman(y, mu)}
    return {'normalized_macro_mae': float(np.mean(normalized)), 'per_context': scores}


def train_context_regressor(frame, manifest, out, *, provenance, initialization=None,
                            epochs=24, patience=6, stop_after_epochs=None, resume=False,
                            batch_size=128):
    start = time.monotonic()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'result.json').exists():
        raise ValueError('completed context run cannot be overwritten')
    set_seed(11)
    device = resolve_device()
    contexts = manifest['contexts']
    train = frame.loc[frame['split'] == 'train']
    validation = paired_view(frame.loc[frame['split'] == 'validation'])
    if set(train['group_id']) & set(validation['group_id']):
        raise ValueError('train/validation group leakage')
    means, stds = context_statistics(train, len(contexts))
    model = ContextRegressor(contexts)
    if initialization is not None:
        # An explicit new-task warm-start: transfer only the shared encoder, never task heads.
        blob = torch.load(initialization, map_location='cpu', weights_only=False)
        if blob['metadata'].get('model_family') != 'gated_full_author_v1':
            raise ValueError('expected completed full-author GatedReg encoder')
        encoder = {k.removeprefix('encoder.'): v for k, v in blob['model_state'].items()
                   if k.startswith('encoder.')}
        model.encoder.load_state_dict(encoder, strict=True)
    td, vd = ContextDataset(train, means, stds), ContextDataset(validation, means, stds, 'pair_activity')
    loader = context_loader(td, batch_size=batch_size, shuffle=True)
    val_loader = context_loader(vd, batch_size=batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=.01)

    def loss_fn(module, batch):
        return F.smooth_l1_loss(module(batch['x'], batch['context']), batch['target'])

    def metric_fn(module, unused):
        prediction = predict_context(module, vd, means, stds, device)
        return -score_contexts(prediction, vd, contexts, stds)['normalized_macro_mae']

    metadata = {'model_family': 'reg_context_v1', 'contexts': contexts,
                'param_count': model.parameter_count, 'means': means.tolist(), 'stds': stds.tolist(),
                'epochs_budget': epochs, 'patience': patience, 'seed': 11, 'task': 'context_regression',
                'head_kind': 'context_regression', 'padding_policy': 'fixed200_core',
                'data_sha256': manifest['data_sha256'], 'source_hashes': provenance,
                'initialization_sha256': sha256_file(initialization) if initialization else None,
                'epoch_selection': 'validation_pair_macro_MAE_standardized_by_train_std',
                'loss': 'Huber on train-only standardized activity; balanced context sampling',
                'test_used_for_selection': False}
    checkpoint = out / 'checkpoint_last.pt'
    if resume and not checkpoint.exists():
        raise ValueError('explicit resume checkpoint missing')
    fit_start = time.monotonic()
    result = fit(model, loader, val_loader, optimizer, loss_fn, metric_fn, epochs=epochs,
        patience=patience, grad_clip=1., accumulation_steps=1, precision='bf16', device=device,
        max_steps=None, checkpoint_dir=out, metadata=metadata, base_lr=3e-4,
        resume_from=checkpoint if resume else None, stop_after_epochs=stop_after_epochs)
    report = {'status': 'rung_completed' if result['stop_reason'] == 'epoch_boundary_interruption' else 'completed',
              'epochs': len(result['history']), 'fit_seconds': time.monotonic() - fit_start,
              'elapsed_seconds': time.monotonic() - start, 'steps': result['steps'],
              'param_count': model.parameter_count, 'train_rows': len(td),
              'validation_paired_elements': len(vd), 'best_validation_score': -result['best_metric'],
              'validation_constant_train_mean': score_contexts(means[vd.context], vd, contexts, stds)}
    if report['status'] == 'rung_completed':
        atomic_json(out / f"rung_{report['epochs']}.json", report)
        return report
    load_checkpoint(out / 'checkpoint_best.pt', model, map_location=device)
    prediction = predict_context(model, vd, means, stds, device)
    report['validation'] = score_contexts(prediction, vd, contexts, stds)
    # Test is only scored after the single validation-selected checkpoint is fixed.
    test = paired_view(frame.loc[frame['split'] == 'test'])
    if set(test['group_id']) & (set(train['group_id']) | set(validation['group_id'])):
        raise ValueError('test group leakage')
    test_dataset = ContextDataset(test, means, stds, 'pair_activity')
    prediction = predict_context(model, test_dataset, means, stds, device)
    report['test'] = score_contexts(prediction, test_dataset, contexts, stds)
    report['test_constant_train_mean'] = score_contexts(means[test_dataset.context], test_dataset, contexts, stds)
    report['scope'] = 'Grouped chromosome split; reconstructed measured orientation-pair targets; not published fold-score replication'
    report['test_used_for_selection'] = False
    report['checkpoint_sha256'] = sha256_file(out / 'checkpoint_best.pt')
    report['license_status'], report['release_decision'] = 'LOCAL_USE', 'NOT_READY'
    np.savez_compressed(out / 'test_predictions.npz', mu=prediction, y=test_dataset.raw,
                        context=test_dataset.context, group_id=test['group_id'].to_numpy(dtype=str),
                        object_id=test['object_id'].to_numpy(dtype=str))
    atomic_json(out / 'result.json', report)
    return report


def load_context_data(root):
    root = Path(root)
    manifest = json.loads((root / 'manifest.json').read_text())
    if sha256_file(root / 'data.parquet') != manifest['data_sha256']:
        raise ValueError('prepared context data changed')
    return pd.read_parquet(root / 'data.parquet'), manifest
