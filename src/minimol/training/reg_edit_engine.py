"""Matched measured-SNV training, label-blind decisions and bounded resumable fitting."""
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from minimol.evaluation.reg_edit_decisions import calibrate_residual_scale, evaluate_edits
from minimol.evaluation.reg_query_replay import MeasuredPool, replay_selection
from minimol.models.reg_edit import EditRegressor
from minimol.seeding import set_seed
from minimol.tracking import sha256_file
from minimol.training.checkpoint import load_checkpoint
from minimol.training.decision_workflow import atomic_json
from minimol.training.loop import fit, resolve_device
from minimol.training.reg_context_engine import ContextDataset, context_statistics
from minimol.training.reg_feature_transfer import load_encoder_initialization


def encode(sequence):
    if len(sequence) < 4 or any(c not in 'ACGTN' for c in sequence):
        raise ValueError('at least four DNA bases required')
    return F.one_hot(torch.tensor(['ACGTN'.index(c) for c in sequence]), 5).T.float()[None]


def effect_scales(train, count):
    if not (train['split'] == 'train').all():
        raise ValueError('normalization uses training effects only')
    scales = []
    for i in range(count):
        y = train.loc[train['context_id'] == i, 'delta'].to_numpy(float)
        if not len(y) or not np.isfinite(y).all():
            raise ValueError('each edit context needs finite training effects')
        scales.append(max(.1, float(np.sqrt(np.mean(y*y)))))
    return np.array(scales)  # Scale only: an identity edit must stay exactly zero.


class EditSchedule(Dataset):
    def __init__(self, train, replay, scales, *, variants_per_step=64, replay_per_step=32):
        if not (train['split'] == 'train').all() or not (replay.frame['split'] == 'train').all():
            raise ValueError('training sampler cannot accept held-out rows')
        self.groups = [g.reset_index(drop=True) for _, g in train.groupby('reference_id', sort=True)]
        self.contexts = np.array([int(g['context_id'].iloc[0]) for g in self.groups])
        self.replay, self.scales = replay, scales
        self.variants_per_step, self.replay_per_step = variants_per_step, replay_per_step
        self.replay_groups = [np.flatnonzero(replay.context == c) for c in sorted(set(replay.context))]
        self.generator = None

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, i):
        return i

    def collate(self, indices):
        group = self.groups[indices[0]]
        ids = torch.randperm(len(group), generator=self.generator)[:self.variants_per_step].numpy()
        rows = group.iloc[ids]
        replay_ids = []
        for _ in range(self.replay_per_step):
            c = int(torch.randint(len(self.replay_groups), (1,), generator=self.generator))
            choices = self.replay_groups[c]
            replay_ids.append(int(choices[int(torch.randint(len(choices), (1,), generator=self.generator))]))
        c = int(rows['context_id'].iloc[0])
        return {'reference': encode(group['reference_sequence'].iloc[0]),
                'context': torch.tensor([c]),
                'positions': torch.tensor(rows['position_zero_based'].to_numpy(), dtype=torch.long),
                'alternatives': torch.tensor(rows['alt_index'].to_numpy(), dtype=torch.long),
                'target': torch.tensor(rows['delta'].to_numpy()/self.scales[c], dtype=torch.float32),
                'replay': self.replay.collate(replay_ids),
                'variant_ids': rows['variant_id'].tolist(), 'replay_ids': replay_ids}


def edit_loader(dataset, *, steps=32, seed=11):
    generator = torch.Generator().manual_seed(seed)
    dataset.generator = generator
    counts = np.bincount(dataset.contexts)
    sampler = WeightedRandomSampler(1./counts[dataset.contexts], steps, replacement=True, generator=generator)
    return DataLoader(dataset, batch_size=1, sampler=sampler, generator=generator, collate_fn=dataset.collate)


def edit_loss(module, batch):
    mu, sigma = module.effects(batch['reference'], batch['context'], batch['positions'], batch['alternatives'])
    mu, sigma = mu.float(), sigma.float()
    target = batch['target']
    error = mu-target
    nll = (torch.log(sigma) + .5*(error/sigma).square()).mean()
    # Deterministic within-parent target pairs; both modes see exactly the same labels.
    dy, dm = target-target.roll(1), mu-mu.roll(1)
    keep = dy.abs() > .1
    ranking = F.softplus(-dy[keep].sign()*dm[keep]).mean() if keep.any() else mu.sum()*0.
    replay = batch['replay']
    activity = module.activity(replay['x'], replay['context'])
    return F.smooth_l1_loss(mu, target) + .1*nll + .1*ranking + .25*F.smooth_l1_loss(activity, replay['target'])


def predict_edits(model, rows, scales, device):
    model.eval()
    mu, sigma = np.empty(len(rows)), np.empty(len(rows))
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    started = time.monotonic()
    with torch.no_grad():
        for _, ids in rows.groupby('reference_id', sort=False).indices.items():
            group = rows.iloc[ids]
            c = int(group['context_id'].iloc[0])
            x = encode(group['reference_sequence'].iloc[0]).to(device)
            pred, std = model.effects(x, torch.tensor([c], device=device),
                torch.tensor(group['position_zero_based'].to_numpy(), device=device),
                torch.tensor(group['alt_index'].to_numpy(), device=device))
            mu[ids], sigma[ids] = pred.float().cpu().numpy()*scales[c], std.float().cpu().numpy()*scales[c]
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    return mu, sigma, time.monotonic()-started


def macro_mae(rows, mu):
    return float(np.mean([abs(g['delta'].to_numpy()-mu[ids]).mean()
        for _, ids in rows.groupby('reference_id', sort=False).indices.items()
        for g in [rows.iloc[ids]]]))


def train_edits(variants, replay, manifest, out, *, mode, initialization, provenance,
                epochs=80, patience=15, steps=32, stop_after_epochs=None, resume=False):
    started = time.monotonic()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out/'result.json').exists():
        raise ValueError('completed effect run cannot be overwritten')
    set_seed(11)
    device = resolve_device()
    train = variants.loc[variants['split'] == 'train'].reset_index(drop=True)
    validation = variants.loc[variants['split'] == 'validation'].reset_index(drop=True)
    scales = effect_scales(train, len(manifest['contexts']))
    means, stds = context_statistics(replay, len(manifest['activity_contexts']))
    replay_data = ContextDataset(replay, means, stds)
    model = EditRegressor(manifest['contexts'], manifest['activity_contexts'], mode)
    # Feature-only prior, never the Gosai/lentiMPRA task-trained checkpoint.
    load_encoder_initialization(model, initialization)
    dataset = EditSchedule(train, replay_data, scales)
    loader = edit_loader(dataset, steps=steps)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=.01)

    def metric(module, unused):
        prediction, _, _ = predict_edits(module, validation, scales, device)
        return -macro_mae(validation, prediction)

    metadata = {'model_family': 'edit_reg_v1', 'mode': mode, 'seed': 11,
        'contexts': manifest['contexts'], 'activity_contexts': manifest['activity_contexts'],
        'effect_scales': scales.tolist(), 'activity_means': means.tolist(), 'activity_stds': stds.tolist(),
        'param_count': model.parameter_count, 'task': 'experimental_variant_coefficient',
        'head_kind': mode, 'padding_policy': 'full_genomic_forward_context_no_truncation',
        'data_sha256': manifest['variants_sha256'],
        'source_hashes': dict(provenance) | {'initialization': sha256_file(initialization),
            'activity_replay': manifest['replay_sha256'],
            'context_order': repr((manifest['contexts'], manifest['activity_contexts']))},
        'initialization_sha256': sha256_file(initialization), 'replay_sha256': manifest['replay_sha256'],
        'epoch_selection': 'validation_element_macro_MAE', 'test_used_for_selection': False,
        'loss_weights': {'Huber': 1., 'Gaussian_NLL': .1, 'ranking': .1, 'activity_replay': .25},
        'schedule': {'steps_per_epoch': steps, 'variants_per_step': 64, 'replay_per_step': 32,
                     'epochs_budget': epochs, 'patience': patience},
        'uncertainty_kind': 'learned residual scale, not epistemic certainty',
        'pretraining_exposure': 'no SatMut effect labels; Basset DNA/proxy overlap not fully audited'}
    fit_started = time.monotonic()
    result = fit(model, loader, [], optimizer, edit_loss, metric, epochs=epochs, patience=patience,
        grad_clip=1., accumulation_steps=1, precision='bf16', device=device, max_steps=None,
        checkpoint_dir=out, metadata=metadata, base_lr=3e-4,
        resume_from=out/'checkpoint_last.pt' if resume else None, stop_after_epochs=stop_after_epochs)
    report = {'status': 'rung_completed' if result['stop_reason'] == 'epoch_boundary_interruption' else 'completed',
        'epochs': len(result['history']), 'steps': result['steps'], 'mode': mode,
        'param_count': model.parameter_count, 'fit_seconds': time.monotonic()-fit_started,
        'elapsed_seconds': time.monotonic()-started, 'best_validation_mae': -result['best_metric'],
        'validation_zero_effect_mae': macro_mae(validation, np.zeros(len(validation))),
        'train_variants': len(train), 'train_families': train['family'].nunique(),
        'test_used_for_selection': False, 'metadata': metadata}
    if report['status'] == 'rung_completed':
        atomic_json(out/f"rung_{report['epochs']}.json", report)
        return report
    load_checkpoint(out/'checkpoint_best.pt', model, map_location=device)
    vmu, vsigma, _ = predict_edits(model, validation, scales, device)
    calibration = calibrate_residual_scale(validation, vmu, vsigma)
    report['calibration'] = calibration
    report['validation'] = evaluate_edits(validation, vmu, vsigma, calibration)
    # Test effects are first scored here, after fitting and checkpoint selection are final.
    test = variants.loc[variants['split'] == 'test'].reset_index(drop=True)
    mu, sigma, seconds = predict_edits(model, test, scales, device)
    report['test'] = evaluate_edits(test, mu, sigma, calibration)
    report['inference'] = {'test_pool_seconds': seconds, 'variants': len(test),
        'elements': test['reference_id'].nunique(), 'device': str(device),
        'scope': 'single un-warmed measured-pool pass, same hardware; not fastISM benchmark'}
    replays = []
    for name, ids in test.groupby('reference_id', sort=False).indices.items():
        group = test.iloc[ids]
        for policy in ['random', 'greedy', 'adaptive_ucb']:
            pool = MeasuredPool(group['variant_id'].tolist(), group['delta'].to_numpy())
            replays.append({'reference_id': name, **replay_selection(pool, mu[ids], sigma[ids],
                budget=min(20, len(group)), policy=policy)})
    atomic_json(out/'query_replays.json', replays)
    np.savez_compressed(out/'test_predictions.npz', mu=mu, sigma=sigma,
        y=test['delta'].to_numpy(), variant_id=test['variant_id'].to_numpy(dtype=str))
    report.update(checkpoint_sha256=sha256_file(out/'checkpoint_best.pt'),
                  license_status='LOCAL_USE', release_decision='NOT_READY',
                  scope='21 reconstructed genomic contexts; 3 test families, one seed; no universal superiority claim')
    atomic_json(out/'result.json', report)
    return report
