"""Matched primary updates with orientation-preserving measured auxiliary MPRA."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from minimol.data.normalize import LabelScaler
from minimol.models.reg_expanded import ExpandedReg
from minimol.seeding import set_seed
from minimol.tracking import sha256_file
from minimol.training.checkpoint import load_checkpoint, save_checkpoint
from minimol.training.decision_workflow import atomic_json
from minimol.training.loop import move_batch
from minimol.training.reg_array_train import forward_batch, predict
from minimol.training.reg_author_split_data import load_author_cache
from minimol.training.reg_context_engine import ContextDataset, context_statistics
from minimol.training.reg_length_train import grouped_loader
from minimol.training.reg_mae_refine import EMAReg


class FunctionalReg(nn.Module):
    def __init__(self, primary=None):
        super().__init__()
        self.primary = primary if primary is not None else ExpandedReg()
        self.auxiliary = nn.Sequential(nn.Linear(144, 96), nn.GELU(), nn.Linear(96, 3))

    def forward(self, x, pad_mask=None):
        return self.primary(x, pad_mask)

    def auxiliary_prediction(self, x, context):
        return self.auxiliary(self.primary.encoder(x)).gather(1, context[:, None]).squeeze(1)


def primary_loss(model, batch):
    mu, _ = forward_batch(model, batch)
    mask = batch['y_mask']
    return ((mu.float()-batch['y_raw']).abs()*mask).sum()/mask.sum().clamp(min=1)


def auxiliary_backward(model, batch, coefficient, step, seed):
    # Skip entirely at zero weight: primary RNG and gradients remain identical.
    if coefficient == 0:
        return 0.
    devices = [batch['x'].device.index or 0] if batch['x'].is_cuda else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed+100_000+step)
        with torch.autocast(batch['x'].device.type, dtype=torch.bfloat16,
                            enabled=batch['x'].is_cuda):
            value = model.auxiliary_prediction(batch['x'], batch['context'])
            loss = F.huber_loss(value.float(), batch['target'], delta=1.)
        (coefficient*loss).backward()
    return float(loss.detach())


def guard_auxiliary(metadata, validation_hashes):
    train = metadata.loc[metadata['split'] == 'train']
    held = metadata.loc[metadata['split'] != 'train']
    if set(train['group_id']) & set(held['group_id']):
        raise ValueError('auxiliary group split crossing')
    chrom = train['chromosome'].astype(str).str.removeprefix('chr').str.upper()
    if set(chrom) & {'7', '13', '19', '21', 'X'} or chrom.isin(['', 'NONE', 'NAN']).any():
        raise ValueError('held or unknown auxiliary train chromosome')
    trans = str.maketrans('ACGTN', 'TGCAN')
    for seq in set(train['sequence']):
        if any(hashlib.sha256(s.encode()).hexdigest() in validation_hashes
               for s in (seq, seq.translate(trans)[::-1])):
            raise ValueError('auxiliary overlap with Gosai validation DNA')
    return {'group_split_crossings': 0, 'held_train_chromosomes': 0,
            'Gosai_validation_exact_RC_matches': 0}


class BalancedAuxiliary:
    def __init__(self, dataset, seed):
        self.dataset = dataset
        self.rng = np.random.default_rng(seed)
        self.indices = [np.flatnonzero(dataset.context == c) for c in range(3)]
        if any(not len(ids) for ids in self.indices):
            raise ValueError('three nonempty auxiliary contexts required')

    def batch(self, size=32):
        contexts = self.rng.integers(0, 3, size=size)
        ids = [self.rng.choice(self.indices[c]) for c in contexts]
        return self.dataset.collate(ids)


def load_inputs(config):
    manifest, arrays = load_author_cache(config['primary_cache'])
    folder = Path(config['auxiliary_cache'])
    auxiliary_manifest = json.loads((folder/'manifest.json').read_text())
    if sha256_file(folder/'data.parquet') != auxiliary_manifest['data_sha256']:
        raise ValueError('auxiliary dataset changed')
    if (auxiliary_manifest.get('gosai_activity_columns_read') is not False
            or auxiliary_manifest.get('gosai_heldout_exact_rc_train_rows_quarantined') != 0):
        raise ValueError('expected existing Gosai held metadata guard')
    metadata = pd.read_parquet(folder/'data.parquet',
        columns=['sequence', 'split', 'group_id', 'chromosome'])
    audit = guard_auxiliary(metadata, set(arrays['validation']['sequence_hash']))
    del metadata
    # Predicate pushdown: no auxiliary held-out activity is loaded.
    frame = pd.read_parquet(folder/'data.parquet', filters=[('split', '==', 'train')],
        columns=['sequence', 'split', 'context_id', 'activity'])
    if set(frame['split']) != {'train'}:
        raise ValueError('auxiliary labels must be train only')
    means, stds = context_statistics(frame, 3)
    dataset = ContextDataset(frame, means, stds)
    return manifest, arrays, dataset, {'guard': audit, 'means': means.tolist(),
        'stds': stds.tolist(), 'auxiliary_train_rows': len(frame),
        'auxiliary_data_sha256': auxiliary_manifest['data_sha256']}


def initialize(config, manifest, device):
    set_seed(config['seed'])
    primary = ExpandedReg()
    if sha256_file(config['initialization']) != config['initialization_sha256']:
        raise ValueError('initial checkpoint changed')
    blob = load_checkpoint(config['initialization'], primary)
    meta = blob['metadata']
    if (meta['data_sha256'] != manifest['data_sha256']
            or meta['model_family'] != 'gated_expansion_v1'
            or meta['test_labels_used'] is not False):
        raise ValueError('matching train-only ExpandedReg initialization required')
    primary.scale_head.requires_grad_(False)
    student = FunctionalReg(primary)
    model = EMAReg(student, decay=.999).to(device)
    scaler = LabelScaler().load_state_dict(meta['scaler'])
    extra = student.primary.expansion_parameters()
    extra_ids = {id(p) for p in extra}
    inherited = [p for p in student.primary.parameters() if p.requires_grad and id(p) not in extra_ids]
    optimizer = torch.optim.AdamW([{'params': inherited, 'initial_lr': 9e-5, 'lr': 9e-5},
        {'params': extra, 'initial_lr': 3e-4, 'lr': 3e-4},
        {'params': student.auxiliary.parameters(), 'initial_lr': 3e-4, 'lr': 3e-4}], weight_decay=.01)
    return model, optimizer, scaler, meta


def validate(model, arrays, scaler, device):
    mu, _, y, mask = predict(model, arrays, scaler, device, 128)
    errors = (mu.double()-y.double()).abs()
    per_cell = [float(errors[mask[:, c], c].mean()) for c in range(3)]
    return {'mae': float(np.mean(per_cell)), 'per_cell_mae': per_cell}, mu.numpy()


def optimizer_step(model, optimizer, batch, auxiliary, coefficient, step, seed, fraction):
    for group in optimizer.param_groups:
        group['lr'] = group['initial_lr']*.5*(1+math.cos(math.pi*fraction))
    optimizer.zero_grad(set_to_none=True)
    model.train()
    with torch.autocast(batch['x'].device.type, dtype=torch.bfloat16, enabled=batch['x'].is_cuda):
        loss = primary_loss(model.student, batch)
    if not torch.isfinite(loss):
        raise ValueError('nonfinite primary loss')
    loss.backward()
    aux_loss = auxiliary_backward(model.student, auxiliary, coefficient, step, seed)
    norm = torch.nn.utils.clip_grad_norm_(model.student.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    model.update()
    return float(loss.detach()), aux_loss, float(norm)


def profile(config, out):
    tick = time.monotonic()
    manifest, arrays, dataset, audit = load_inputs(config)
    device = torch.device('cuda:0')
    results = {}
    for mode, coefficient in [('control', 0.), ('joint', .25)]:
        model, optimizer, scaler, _ = initialize(config, manifest, device)
        sampler = BalancedAuxiliary(dataset, config['seed']+400)
        loader = grouped_loader(arrays['train'], scaler, batch_size=128, shuffle=True, seed=config['seed'])
        timings = []
        for step, batch in enumerate(loader):
            batch = move_batch(batch, device)
            auxiliary = move_batch(sampler.batch(), device) if coefficient else None
            torch.cuda.synchronize()
            start = time.monotonic()
            optimizer_step(model, optimizer, batch, auxiliary, coefficient, step, config['seed'], 0.)
            torch.cuda.synchronize()
            if step >= 5:
                timings.append(time.monotonic()-start)
            if step == 24:
                break
        results[mode] = {'seconds_per_update': float(np.mean(timings))}
        if mode == 'control':
            start = time.monotonic()
            validate(model.average, arrays['validation'], scaler, device)
            results['validation_seconds'] = time.monotonic()-start
        del model, optimizer
        torch.cuda.empty_cache()
    batches_per_epoch = len(loader)
    validations = config['epochs']*4+2
    estimates = [results[m]['seconds_per_update']*batches_per_epoch*config['epochs']*1.25
                 + results['validation_seconds']*validations*1.25+60 for m in ['control', 'joint']]
    # Fixed common quarter-epoch rung, selected on cost only, never on metrics.
    quarters = config['epochs']*4
    while quarters > 1 and any(e > config['trial_cap_seconds']-60 for e in estimates):
        quarters -= 1
        estimates = [results[m]['seconds_per_update']*math.ceil(batches_per_epoch*quarters/4)*1.25
                     + results['validation_seconds']*(quarters+2)*1.25+60 for m in ['control', 'joint']]
    if any(e > config['trial_cap_seconds']-60 for e in estimates):
        raise ValueError('even paired minimal rung does not fit budget')
    results.update(status='PASS', primary_updates=math.ceil(batches_per_epoch*quarters/4),
        validation_interval=math.ceil(batches_per_epoch/4), quarters=quarters,
        projected_seconds=estimates, primary_batches_per_epoch=batches_per_epoch,
        audit=audit, elapsed_seconds=time.monotonic()-tick, test_labels_read=False)
    atomic_json(out, results)
    return results


def train(config, mode, profile_path, out):
    out = Path(out)
    if out.exists():
        raise ValueError('new unique run directory required; implicit resume forbidden')
    out.mkdir(parents=True)
    start = time.monotonic()
    manifest, arrays, dataset, audit = load_inputs(config)
    admission = json.loads(Path(profile_path).read_text())
    if admission['status'] != 'PASS' or mode not in {'control', 'joint'}:
        raise ValueError('paired rung admission required')
    device = torch.device('cuda:0')
    model, optimizer, scaler, meta = initialize(config, manifest, device)
    loader = grouped_loader(arrays['train'], scaler, batch_size=128, shuffle=True, seed=config['seed'])
    auxiliary = BalancedAuxiliary(dataset, config['seed']+400)
    coefficient = .25 if mode == 'joint' else 0.
    baseline, baseline_mu = validate(model.average, arrays['validation'], scaler, device)
    if abs(baseline['mae']-config['initial_validation_mae']) > 1e-6:
        raise ValueError('baseline validation parity failed')
    updates, interval = admission['primary_updates'], admission['validation_interval']
    metadata = dict(meta) | {'model_family': 'functional_expanded_v1', 'mode': mode,
        'auxiliary_loss_weight': coefficient, 'auxiliary': audit, 'primary_updates_budget': updates,
        'initial_checkpoint_sha256': config['initialization_sha256'], 'test_labels_used': False,
        'generic_fit_resume_supported': False, 'seed': config['seed'],
        'functional_learner_sha256': sha256_file(__file__),
        'functional_config_sha256': sha256_file('configs/evaluation/reg_functional_v1.json')}
    best, best_step = dict(baseline), 0
    best_mu = baseline_mu
    save_checkpoint(out/'candidate.pt', model.average.primary, None, metadata | {'validation': best, 'step': 0})
    history, step, exposure = [], 0, 0
    epoch = 0
    while step < updates:
        epoch += 1
        for batch in loader:
            batch = move_batch(batch, device)
            aux_batch = move_batch(auxiliary.batch(), device) if coefficient else None
            loss, aux_loss, norm = optimizer_step(model, optimizer, batch, aux_batch, coefficient,
                step, config['seed'], step/max(1, updates-1))
            step += 1
            exposure += len(batch['x'])
            if step % interval == 0 or step == updates:
                metric, mu = validate(model.average, arrays['validation'], scaler, device)
                item = {'step': step, 'epoch': epoch, 'primary_loss_last_batch': loss,
                    'auxiliary_loss_last_batch': aux_loss, 'gradient_norm': norm,
                    'elapsed_seconds': time.monotonic()-start, **metric}
                history.append(item)
                print(json.dumps({'mode': mode, **item}), flush=True)
                atomic_json(out/'progress.json', {'status': 'training', 'mode': mode,
                    'updates_budget': updates, 'history': history, 'test_labels_read': False})
                if metric['mae'] < best['mae']:
                    best, best_step, best_mu = metric, step, mu
                    save_checkpoint(out/'candidate.pt', model.average.primary, None,
                        metadata | {'validation': best, 'step': step})
                save_checkpoint(out/'checkpoint_last.pt', model, optimizer, metadata | {'step': step},
                    training_state={'auxiliary_numpy_rng': copy.deepcopy(auxiliary.rng.bit_generator.state),
                        'note': 'diagnostic snapshot; mid-epoch replay resume is not implemented'})
            if step == updates:
                break
    # Verify removing auxiliary heads preserves primary predictions on real data.
    exported = ExpandedReg().to(device)
    load_checkpoint(out/'candidate.pt', exported, map_location=device)
    check_ids = np.arange(min(128, len(arrays['validation']['y'])))
    from minimol.training.reg_array_data import ArrayRegDataset
    check = ArrayRegDataset(arrays['validation'], scaler).collate(check_ids)
    check['full_length_batch'] = bool(check['pad_mask'].all())
    check = move_batch(check, device)
    with torch.no_grad():
        actual = forward_batch(exported.eval(), check)[0].cpu().numpy()
    export_difference = float(np.max(np.abs(actual-best_mu[:len(check_ids)])))
    if export_difference > 1e-6:
        raise ValueError('deployment export changed predictions')
    np.savez_compressed(out/'validation_predictions.npz', mu=best_mu, baseline_mu=baseline_mu,
        y=np.asarray(arrays['validation']['y']), mask=np.asarray(arrays['validation']['mask']),
        locus_group=np.asarray(arrays['validation']['locus_group']))
    report = {'status': 'completed', 'mode': mode, 'baseline': baseline, 'best': best,
        'best_step': best_step, 'steps': step, 'primary_presentations': exposure,
        'auxiliary_presentations': 32*step if coefficient else 0,
        'deploy_parameters': exported.parameter_count,
        'training_parameters': sum(p.numel() for p in model.student.parameters()),
        'auxiliary_parameters': sum(p.numel() for p in model.student.auxiliary.parameters()),
        'elapsed_seconds': time.monotonic()-start, 'history': history, 'auxiliary': audit,
        'candidate_sha256': sha256_file(out/'candidate.pt'), 'export_max_difference': export_difference,
        'initialization_sha256': config['initialization_sha256'], 'test_labels_read': False,
        'precision': 'bf16 training; FP32 full-validation predictions', 'seed': config['seed'],
        'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated()}
    atomic_json(out/'training_result.json', report)
    return report


def compare(stage):
    stage = Path(stage)
    a = json.loads((stage/'control/training_result.json').read_text())
    b = json.loads((stage/'joint/training_result.json').read_text())
    if a['steps'] != b['steps'] or a['primary_presentations'] != b['primary_presentations']:
        raise ValueError('unmatched primary updates/exposure')
    pa = np.load(stage/'control/validation_predictions.npz')
    pb = np.load(stage/'joint/validation_predictions.npz')
    for key in ['y', 'mask', 'locus_group', 'baseline_mu']:
        if not np.array_equal(pa[key], pb[key]):
            raise ValueError('unmatched validation arrays or initialization')
    ea = np.abs(pa['mu'].astype(float)-pa['y']).mean(1)
    eb = np.abs(pb['mu'].astype(float)-pb['y']).mean(1)
    groups, index = np.unique(pa['locus_group'], return_inverse=True)
    count = np.bincount(index)
    delta = np.bincount(index, weights=eb-ea)
    rng = np.random.default_rng(736)
    bootstrap = []
    for _ in range(2000):
        chosen = rng.integers(0, len(groups), len(groups))
        bootstrap.append(float(delta[chosen].sum()/count[chosen].sum()))
    ci = np.quantile(bootstrap, [.025, .975]).tolist()
    gain = 1-b['best']['mae']/a['best']['mae']
    source_gain = 1-b['best']['mae']/b['baseline']['mae']
    cell_ok = all(j <= c*1.01 for j, c in zip(b['best']['per_cell_mae'], a['best']['per_cell_mae'], strict=True))
    passed = gain >= .01 and source_gain >= .005 and cell_ok and ci[1] < 0
    result = {'status': 'PROMISING_NEEDS_PAIRED_SEED23' if passed else 'NO_GO',
        'control_validation_mae': a['best']['mae'], 'joint_validation_mae': b['best']['mae'],
        'relative_gain_vs_matched_control': gain, 'relative_gain_vs_initialization': source_gain,
        'per_cell_guard_passed': cell_ok, 'locus_bootstrap_delta_MAE_95CI': ci,
        'locus_groups': len(groups), 'steps_per_branch': a['steps'],
        'primary_presentations_per_branch': a['primary_presentations'],
        'auxiliary_presentations_joint': b['auxiliary_presentations'],
        'control_elapsed_seconds': a['elapsed_seconds'], 'joint_elapsed_seconds': b['elapsed_seconds'],
        'test_opened': False, 'release': 'NOT_READY',
        'scope': 'single seed; repeatedly used validation; different auxiliary data exposure',
        'data_advantage': 'joint has additional measured lentiMPRA train; not same-data architecture superiority'}
    atomic_json(stage/'comparison.json', result)
    return result
