"""Parameterized ExpandedReg training; frozen historical engine stays unchanged."""
import hashlib
import json
import time
from dataclasses import asdict, dataclass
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
from minimol.training.reg_expanded_engine import attach_expansion_hooks
from minimol.training.reg_length_train import grouped_loader
from minimol.training.reg_mae_refine import EMAReg


def masked_mae(model, batch):
    mu, _ = forward_batch(model, batch)
    mask = batch['y_mask'].float()
    return ((mu.float()-batch['y_raw']).abs()*mask).sum()/mask.sum().clamp(min=1)


def validation_mae(model, arrays, scaler, device, batch_size=128):
    mu, _, y, mask = predict(model, arrays, scaler, device, batch_size)
    error = (mu.double()-y.double()).abs()
    observed = mask.bool()
    return float(torch.stack([error[observed[:, i], i].mean() for i in range(3)]).mean())


@dataclass(frozen=True)
class ExpandedHyperparameters:
    learning_rate: float = .0003
    inherited_lr_multiplier: float = .1
    weight_decay: float = .01
    ema_decay: float = .999
    epochs: int = 16
    patience: int = 5
    batch_size: int = 128
    seed: int = 11

    def validate(self):
        import math
        if (not all(math.isfinite(v) for v in [self.learning_rate, self.inherited_lr_multiplier,
                self.weight_decay, self.ema_decay]) or not 0 < self.learning_rate <= .01
                or not 0 < self.inherited_lr_multiplier <= 1 or self.weight_decay < 0
                or not 0 <= self.ema_decay < 1 or self.epochs < 1 or self.patience < 0
                or self.batch_size < 2 or self.seed < 0):
            raise ValueError('invalid ExpandedReg hyperparameters')
        return self


def train_tuned_expanded(arrays, manifest, out, *, initialization, provenance, hyperparameters,
                         reference_mae, stop_after_epochs=None, resume=False):
    hp = hyperparameters.validate()
    epochs, batch_size = hp.epochs, hp.batch_size
    if set(arrays) != {'train', 'validation'}:
        raise ValueError('expansion only accepts author train and validation')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out/'training_result.json').exists():
        raise ValueError('completed expansion cannot be overwritten')
    started = time.monotonic()
    set_seed(hp.seed)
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
    model = EMAReg(student, decay=hp.ema_decay).to(device)
    scaler = LabelScaler().load_state_dict(old['scaler'])
    baseline = validation_mae(base.to(device).eval(), arrays['validation'], scaler, device, batch_size)
    del base
    train = grouped_loader(arrays['train'], scaler, batch_size=batch_size, shuffle=True, seed=hp.seed)
    val = make_loader(arrays['validation'], scaler, batch_size=batch_size, seed=hp.seed+1)
    extra = model.student.expansion_parameters()
    extra_ids = {id(p) for p in extra}
    inherited = [p for p in model.student.parameters() if p.requires_grad and id(p) not in extra_ids]
    optimizer = torch.optim.AdamW([{'params': inherited, 'lr_multiplier': hp.inherited_lr_multiplier},
        {'params': extra, 'lr_multiplier': 1.}], lr=hp.learning_rate, weight_decay=hp.weight_decay)
    attach_expansion_hooks(optimizer, model)

    def metric(module, unused):
        return -validation_mae(module, arrays['validation'], scaler, device, batch_size)

    metadata = dict(old) | {'model_family': 'gated_expansion_hpo_v1', 'seed': hp.seed,
        'objective_version': 'pure_raw_MAE_v1', 'task': 'full_author_multiscale_expansion',
        'epochs_budget': epochs, 'patience': hp.patience, 'ema_decay': hp.ema_decay, 'learning_rate': hp.learning_rate,
        'inherited_learning_rate_multiplier': hp.inherited_lr_multiplier, 'hyperparameters': asdict(hp),
        'param_count': student.parameter_count, 'architecture': 'multiscale_zero_residual_v1',
        'source_hashes': dict(provenance) | {'initial_checkpoint': sha256_file(initialization),
            'hyperparameters': hashlib.sha256(json.dumps(asdict(hp), sort_keys=True).encode()).hexdigest()},
        'initial_checkpoint_sha256': sha256_file(initialization), 'baseline_validation_mae': baseline,
        'epoch_selection': 'full_validation_EMA_MAE', 'test_labels_used': False,
        'head_kind': 'gated_positional', 'padding_policy': 'mask_aware'}
    tick = time.monotonic()
    result = fit(model, train, val, optimizer, masked_mae, metric, epochs=epochs, patience=hp.patience,
        grad_clip=1., accumulation_steps=1, precision='bf16', device=device, max_steps=None,
        checkpoint_dir=out, metadata=metadata, base_lr=hp.learning_rate,
        resume_from=out/'checkpoint_last.pt' if resume else None, stop_after_epochs=stop_after_epochs)
    best = -result['best_metric']
    report = {'status': 'rung_completed' if result['stop_reason'] == 'epoch_boundary_interruption' else 'completed',
        'epochs': len(result['history']), 'steps': result['steps'], 'fit_seconds': time.monotonic()-tick,
        'elapsed_seconds': time.monotonic()-started, 'param_count': student.parameter_count,
        'baseline_validation_mae': baseline, 'best_validation_mae': best,
        'reference_validation_mae': reference_mae, 'hyperparameters': asdict(hp),
        'data_sha256': manifest['data_sha256'], 'initialization_sha256': sha256_file(initialization),
        'validation_rows': len(arrays['validation']['y']),
        'relative_gain_vs_initial_compact': 1-best/baseline, 'relative_validation_gain': 1-best/reference_mae, 'training_rows': len(arrays['train']['y']),
        'initial_checkpoint_sha256': sha256_file(initialization), 'test_labels_used': False,
        'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None}
    if report['status'] == 'rung_completed':
        atomic_json(out/f"rung_{report['epochs']}.json", report)
        return report
    selected = load_checkpoint(out/'checkpoint_best.pt', model, map_location=device)
    report['best_epoch'] = selected['metadata']['epoch']+1
    # Trial completion never opens test. Study selection owns the final gate.
    report['promotion'] = 'PASS' if best <= reference_mae*.995 else 'NO_GO'
    deploy_meta = metadata | {'model_family': 'gated_expansion_v1', 'recipe': 'expanded_hyperparameter_study',
        'parent_checkpoint_sha256': sha256_file(initialization), 'validation_mae': best}
    save_checkpoint(out/'trial_ema.pt', model.average, None, deploy_meta)
    report['trial_checkpoint_sha256'] = sha256_file(out/'trial_ema.pt')
    report['release_decision'] = 'NOT_READY'
    atomic_json(out/'training_result.json', report)
    return report
