"""Bounded author-recipe reproduction on the corrected public train/validation."""
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from minimol.data.normalize import LabelScaler
from minimol.models.reg_author_transfer import AuthorTransferReg
from minimol.seeding import set_seed
from minimol.training.decision_workflow import atomic_json
from minimol.training.loop import fit, move_batch, resolve_device
from minimol.training.reg_array_data import ArrayRegDataset
from minimol.training.reg_array_train import make_loader
from minimol.training.reg_assay_objectives import masked_l1_assay_kl


class AuthorExposureDataset(Dataset):
    """Each orientation once; active inserts receive another pair of exposures."""
    def __init__(self, arrays, scaler):
        self.base = ArrayRegDataset(arrays, scaler)
        activity = np.asarray(arrays['y'], dtype=np.float32).max(1)
        self.order = np.argsort(-activity, kind='stable')
        self.active = int((activity >= .5).sum())
        self.n = len(activity)

    def __len__(self):
        return 2*(self.n+self.active)

    def __getitem__(self, i):
        return i

    def collate(self, indices):
        logical = np.asarray(indices)
        ids = self.order[(logical//2) % self.n]
        batch = self.base.collate(ids)
        batch['take_rc'] = torch.tensor(logical % 2 == 1)
        return batch


class AuthorAdam(torch.optim.Adam):
    """Own step-based warm restart wins over the generic loop's nominal LR driver.

    Persist counter in optimizer groups; report effective LR explicitly in metrics.
    The generic loop remains frozen and its post-step cosine is ignored next step.
    """
    def __init__(self, params, *, lr=.0032658700881052086, period=4096,
                 betas=(.8661062881299633, .879223105336538), weight_decay=.0003438210249762151):
        super().__init__(params, lr=lr, betas=betas, eps=1e-8, weight_decay=weight_decay, amsgrad=True)
        for g in self.param_groups:
            g.update(author_step=0, author_base_lr=lr, author_period=period, effective_lr=lr)

    def step(self, closure=None):
        for g in self.param_groups:
            phase = g['author_step'] % g['author_period']
            g['lr'] = g['author_base_lr']*.5*(1+math.cos(math.pi*phase/g['author_period']))
            g['effective_lr'] = g['lr']
        result = super().step(closure)
        for g in self.param_groups:
            g['author_step'] += 1
        return result


def exposure_loader(dataset, batch_size, seed=11):
    if batch_size < 2 or len(dataset) % batch_size == 1:
        raise ValueError('true BN batches must not contain a singleton')
    return DataLoader(dataset, batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed), collate_fn=dataset.collate)


def explicit_loss(model, batch):
    full = model.construct(batch['x'], batch['pad_mask'])
    full = torch.where(batch['take_rc'][:, None, None], full.flip([1, 2]), full)
    mu = model.network(full)
    return masked_l1_assay_kl(mu, batch['y_raw'], batch['y_mask'], alpha=1., beta=5.)


def evaluate_views(model, arrays, scaler, device):
    model.eval()
    canonical, reverse, targets = [], [], []
    with torch.no_grad():
        for batch in make_loader(arrays, scaler, batch_size=128, seed=12):
            batch = move_batch(batch, device)
            full = model.construct(batch['x'], batch['pad_mask'])
            canonical.append(model.network(full).float().cpu())
            reverse.append(model.network(full.flip([1, 2])).float().cpu())
            targets.append(batch['y_raw'].float().cpu())
    a, b, y = torch.cat(canonical), torch.cat(reverse), torch.cat(targets)
    return {'macro_mae_rc_mean': float(((a.double()+b.double())/2-y.double()).abs().mean()),
            'macro_mae_canonical': float((a.double()-y.double()).abs().mean()),
            'canonical_loss': float(masked_l1_assay_kl(a, y, torch.ones_like(y))),
            'mean_abs_RC_disagreement': float((a-b).abs().mean()), 'n': len(y)}


def reproduce(arrays, manifest, out, *, provenance, stop_after_epochs, resume=False,
              batch_size=1076, declared_epochs=64):
    if set(arrays) != {'train', 'validation'}:
        raise ValueError('only public train and validation allowed')
    if not 1 <= stop_after_epochs < declared_epochs:
        raise ValueError('bounded diagnostic must stop before declared horizon')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    set_seed(11)
    device = resolve_device()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    model = AuthorTransferReg()
    scaler = LabelScaler().fit(arrays['train']['y'], arrays['train']['mask'])
    dataset = AuthorExposureDataset(arrays['train'], scaler)
    loader = exposure_loader(dataset, batch_size)
    val = make_loader(arrays['validation'], scaler, batch_size=128, seed=12)
    ids = np.argsort(arrays['train']['sequence_hash'], kind='stable')[:1024]
    probe = {k: v[ids] for k, v in arrays['train'].items()}
    optimizer = AuthorAdam(model.parameters())

    def metric(module, unused):
        validation = evaluate_views(module, arrays['validation'], scaler, device)
        train = evaluate_views(module, probe, scaler, device)
        return {'value': -validation['macro_mae_rc_mean'], 'validation': validation,
            'train_probe': train, 'lr': optimizer.param_groups[0]['effective_lr'],
            'actual_author_updates': optimizer.param_groups[0]['author_step']}

    metadata = {'model_family': 'author_recipe_reproduction_v1', 'param_count': 4107183,
        'data_sha256': manifest['data_sha256'], 'source_hashes': provenance, 'seed': 11,
        'task': 'author_recipe_diagnostic', 'head_kind': 'original_branched',
        'padding_policy': 'full600_actual_insert', 'scaler': scaler.state_dict(),
        'transfer': model.transfer, 'true_batch': batch_size, 'declared_epochs': declared_epochs,
        'optimizer': 'Adam_AMSGrad_author_betas', 'scheduler': 'per_step_warm_restarts_T4096',
        'exposures_per_epoch': len(dataset), 'active_duplicated': dataset.active,
        'test_labels_used': False, 'precision': 'fp32', 'grad_clip': 1.,
        'selection': 'validation_RCmean_MAE; differs from historical valid_loss selection',
        'limitations': 'corrected public rows, no historical global6SD filter; exact private data/precision/clipping/seed unknown'}
    tick = time.monotonic()
    result = fit(model, loader, val, optimizer, explicit_loss, metric,
        epochs=declared_epochs, patience=0, grad_clip=1., accumulation_steps=1,
        precision='fp32', device=device, max_steps=None, checkpoint_dir=out, metadata=metadata,
        base_lr=.0032658700881052086, resume_from=out/'checkpoint_last.pt' if resume else None,
        stop_after_epochs=stop_after_epochs)
    epochs = len(result['history'])
    report = {'status': 'rung_completed', 'epoch_completed': epochs, 'optimizer_updates': result['steps'],
        'fit_seconds': time.monotonic()-tick, 'best_validation_mae': -result['best_metric'],
        'examples_per_epoch': len(dataset), 'unique_train': dataset.n, 'active_duplicated': dataset.active,
        'cumulative_train_presentations': epochs*len(dataset), 'parameters': 4107183,
        'current_metrics': result['history'][-1], 'test_read': False, 'full_training_completed': False,
        'peak_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None}
    atomic_json(out/f'rung_{epochs}.json', report)
    return report
