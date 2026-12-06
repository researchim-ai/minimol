"""Matched low-rate head continuation and selective encoder-tail refinement."""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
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
from minimol.training.reg_joint_functional import validate
from minimol.training.reg_length_train import grouped_loader
from minimol.training.reg_mae_refine import EMAReg
from minimol.training.reg_readout_probe import ResidualReadout


class SelectiveReadout(ResidualReadout):
    """State-compatible readout; graph enabled only for declared trainable weights."""
    def __init__(self, primary=None, mode='control'):
        super().__init__(primary if primary is not None else ExpandedReg(), 'summary')
        if mode not in {'control', 'tail'}:
            raise ValueError('unknown selective finish mode')
        self.mode = mode
        if mode == 'tail':
            for module in [*self.primary.encoder.blocks[-2:], self.primary.encoder.combine,
                           self.primary.encoder.pool]:
                module.requires_grad_(True)
        self.primary.eval()

    def forward(self, x, pad_mask=None):
        if pad_mask is not None:
            pad_mask = pad_mask.bool()
            lengths = pad_mask.sum(-1)
            expected = torch.arange(x.shape[-1], device=x.device)[None] < lengths[:, None]
            if bool((lengths == 0).any()) or not torch.equal(pad_mask, expected):
                raise ValueError('nonempty right-contiguous padding required')
            x = x.masked_fill(~pad_mask[:, None], 0)
        pooled = self.primary.encoder(x, pad_mask)
        mu = self.primary.head(pooled).squeeze(-1)+self.residual(pooled)
        with torch.no_grad():
            scale = .05+F.softplus(self.primary.scale_head(pooled.detach()).squeeze(-1))
        return mu, scale


def initialize(config, manifest, mode, seed, device):
    set_seed(seed)
    model = SelectiveReadout(mode=mode)
    if sha256_file(config['initialization']) != config['initialization_sha256']:
        raise ValueError('source checkpoint changed')
    blob = load_checkpoint(config['initialization'], model)
    meta = blob['metadata']
    if (meta['model_family'] != 'frozen_residual_readout_probe_v1' or meta['basis'] != 'summary'
            or meta['data_sha256'] != manifest['data_sha256'] or meta['test_labels_used'] is not False):
        raise ValueError('matching train-only summary-readout source required')
    scaler = LabelScaler().load_state_dict(meta['scaler'])
    groups = [{'params': list(model.residual.parameters()), 'lr': 3e-5, 'initial_lr': 3e-5}]
    tail = [p for p in model.primary.parameters() if p.requires_grad]
    if tail:
        groups.append({'params': tail, 'lr': 1e-6, 'initial_lr': 1e-6})
    optimizer = torch.optim.AdamW(groups, weight_decay=.01)
    return EMAReg(model, decay=.999).to(device), optimizer, scaler, meta


def step(model, optimizer, batch, fraction):
    model.train()  # primary stays in eval, even when selected weights receive gradients
    optimizer.zero_grad(set_to_none=True)
    for group in optimizer.param_groups:
        group['lr'] = group['initial_lr']*.5*(1+math.cos(math.pi*fraction))
    mu, _ = forward_batch(model.student, batch)
    mask = batch['y_mask']
    loss = ((mu-batch['y_raw']).abs()*mask).sum()/mask.sum().clamp(min=1)
    if not bool(torch.isfinite(loss)):
        raise ValueError('nonfinite selective-finish loss')
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.student.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    model.update()
    return float(loss.detach())


def profile(config, out):
    tick = time.monotonic()
    manifest, arrays = load_author_cache(config['cache'])
    device = torch.device('cuda:0')
    timings = {}
    for mode in ['control', 'tail']:
        model, optimizer, scaler, _ = initialize(config, manifest, mode, 11, device)
        loader = grouped_loader(arrays['train'], scaler, batch_size=128, shuffle=True, seed=11)
        values = []
        for i, batch in enumerate(loader):
            batch = move_batch(batch, device)
            torch.cuda.synchronize()
            start = time.monotonic()
            step(model, optimizer, batch, 0.)
            torch.cuda.synchronize()
            if i >= 5:
                values.append(time.monotonic()-start)
            if i == 24:
                break
        timings[mode] = float(np.mean(values))
        if mode == 'control':
            start = time.monotonic()
            validate(model.average, arrays['validation'], scaler, device)
            validation_seconds = time.monotonic()-start
        del model, optimizer
        torch.cuda.empty_cache()
    epochs = 4
    while epochs:
        estimates = {mode: timings[mode]*len(loader)*epochs*1.3
            +validation_seconds*(epochs*4+2)*1.25+30 for mode in timings}
        total = estimates['control']+estimates['tail']+max(estimates.values())+210
        if (estimates['control'] < 810 and estimates['tail'] < 910
                and total < config['remaining_at_creation']-120):
            break
        epochs -= 1
    if not epochs:
        raise ValueError('paired study and conditional confirmation cannot fit inherited budget')
    report = {'status': 'PASS', 'epochs': epochs, 'updates': len(loader)*epochs,
        'validation_interval': math.ceil(len(loader)/4), 'seconds_per_step': timings,
        'projected_seconds': estimates, 'projected_total_with_confirmation': total,
        'validation_seconds': validation_seconds, 'elapsed_seconds': time.monotonic()-tick,
        'selection_uses_cost_only': True, 'test_opened': False}
    atomic_json(out, report)
    return report


def train(config, mode, seed, admission, out):
    out = Path(out)
    out.mkdir(exist_ok=False)
    tick = time.monotonic()
    manifest, arrays = load_author_cache(config['cache'])
    device = torch.device('cuda:0')
    model, optimizer, scaler, source_meta = initialize(config, manifest, mode, seed, device)
    source, baseline_mu = validate(model.average, arrays['validation'], scaler, device)
    if abs(source['mae']-config['baseline_mae']) > 1e-6:
        raise ValueError('source validation parity failed')
    loader = grouped_loader(arrays['train'], scaler, batch_size=128, shuffle=True, seed=seed)
    updates, interval = admission['updates'], admission['validation_interval']
    trainable = [name for name, p in model.student.named_parameters() if p.requires_grad]
    metadata = dict(source_meta) | {'model_family': 'selective_readout_finish_v1', 'mode': mode,
        'seed': seed, 'objective': 'raw_MAE', 'initial_checkpoint_sha256': config['initialization_sha256'],
        'param_count': 1819506, 'updates_budget': updates, 'epochs_budget': admission['epochs'],
        'test_labels_used': False, 'generic_fit_resume_supported': False,
        'dropout_policy': 'all primary eval; residual contains no dropout',
        'trainable_names': trainable, 'learner_sha256': sha256_file(__file__),
        'learning_rates': {'residual': 3e-5, 'tail': 1e-6 if mode == 'tail' else 0},
        'ema_decay': .999, 'precision': 'FP32 train and validation'}
    best, best_step, best_mu, history = dict(source), 0, baseline_mu, []
    save_checkpoint(out/'candidate.pt', model.average, None, metadata | {'validation': best, 'step': 0})
    current_step, presentations = 0, 0
    for epoch in range(admission['epochs']):
        for batch in loader:
            batch = move_batch(batch, device)
            loss = step(model, optimizer, batch, current_step/max(1, updates-1))
            current_step += 1
            presentations += len(batch['x'])
            if current_step % interval == 0 or current_step == updates:
                metric, mu = validate(model.average, arrays['validation'], scaler, device)
                item = {'epoch': epoch+1, 'step': current_step, 'loss_last_batch': loss,
                    'elapsed_seconds': time.monotonic()-tick, **metric}
                history.append(item)
                if metric['mae'] < best['mae']:
                    best, best_step, best_mu = metric, current_step, mu
                    save_checkpoint(out/'candidate.pt', model.average, None,
                        metadata | {'validation': best, 'step': current_step})
                atomic_json(out/'progress.json', {'mode': mode, 'seed': seed, 'history': history,
                    'best': best, 'updates_budget': updates})
                print(json.dumps({'mode': mode, 'seed': seed, **item}), flush=True)
        save_checkpoint(out/'checkpoint_last.pt', model, optimizer,
            metadata | {'step': current_step}, training_state={'note': 'snapshot; no implicit replay resume'})
    if current_step != updates:
        raise ValueError('updates do not match fixed paired horizon')
    export = SelectiveReadout().to(device).eval()
    load_checkpoint(out/'candidate.pt', export, map_location=device)
    sample = {key: value[:128] for key, value in arrays['validation'].items()}
    exported_mu, _, _, _ = predict(export, sample, scaler, device, 128)
    difference = float(np.max(np.abs(exported_mu.numpy()-best_mu[:128])))
    if difference > 2e-6:
        raise ValueError('export changed predictions')
    np.savez_compressed(out/'validation_predictions.npz', mu=best_mu, baseline_mu=baseline_mu,
        y=np.asarray(arrays['validation']['y'], dtype=np.float32),
        locus_group=np.asarray(arrays['validation']['locus_group']))
    result = {'status': 'completed', 'mode': mode, 'seed': seed, 'source': source, 'best': best,
        'best_step': best_step, 'updates': updates, 'presentations': presentations, 'history': history,
        'elapsed_seconds': time.monotonic()-tick, 'param_count': 1819506,
        'trainable_parameters': sum(p.numel() for p in model.student.parameters() if p.requires_grad),
        'candidate_sha256': sha256_file(out/'candidate.pt'), 'export_max_difference': difference,
        'test_opened': False}
    atomic_json(out/'report.json', result)
    return result


def ci_delta(a, b, groups):
    _, index = np.unique(groups, return_inverse=True)
    counts = np.bincount(index)
    delta = np.bincount(index, weights=np.abs(a).mean(1)-np.abs(b).mean(1))
    rng = np.random.default_rng(731)
    values = []
    for _ in range(2000):
        chosen = rng.integers(0, len(counts), len(counts))
        values.append(delta[chosen].sum()/counts[chosen].sum())
    return np.quantile(values, [.025, .975]).tolist()


def qualifies(candidate, baseline):
    return (candidate['mae'] <= baseline['mae']*.995 and
        all(c <= b*1.01 for c, b in zip(candidate['per_cell_mae'], baseline['per_cell_mae'], strict=True)))


def choose(control, tail, control_ci_source, tail_ci_source, tail_ci_control):
    baseline = control['source']
    if (qualifies(tail['best'], baseline) and qualifies(tail['best'], control['best'])
            and tail_ci_source[1] < 0 and tail_ci_control[1] < 0):
        return 'tail'
    if qualifies(control['best'], baseline) and control_ci_source[1] < 0:
        return 'control'
    return None


def select(root):
    root = Path(root)
    reports = {m: json.loads((root/m/'report.json').read_text()) for m in ['control', 'tail']}
    if (reports['control']['updates'] != reports['tail']['updates'] or
            reports['control']['presentations'] != reports['tail']['presentations']):
        raise ValueError('unmatched primary exposure')
    data = {m: np.load(root/m/'validation_predictions.npz') for m in reports}
    for key in ['y', 'baseline_mu', 'locus_group']:
        if not np.array_equal(data['control'][key], data['tail'][key]):
            raise ValueError('paired identity/source mismatch')
    y, groups = data['control']['y'], data['control']['locus_group']
    a, b, source = data['control']['mu']-y, data['tail']['mu']-y, data['control']['baseline_mu']-y
    cis = [ci_delta(a, source, groups), ci_delta(b, source, groups), ci_delta(b, a, groups)]
    winner = choose(reports['control'], reports['tail'], *cis)
    report = {'status': 'PASS' if winner else 'NO_GO', 'winner': winner,
        'control_best': reports['control']['best'], 'tail_best': reports['tail']['best'],
        'baseline': reports['control']['source'], 'control_minus_source_MAE_CI95': cis[0],
        'tail_minus_source_MAE_CI95': cis[1], 'tail_minus_control_MAE_CI95': cis[2],
        'test_opened': False, 'scope': 'reused validation; bootstrap descriptive only'}
    atomic_json(root/'selection.json', report)
    return report


def evaluate(config, root):
    root = Path(root)
    selection = json.loads((root/'selection.json').read_text())
    confirmation = json.loads((root/'confirmation/report.json').read_text())
    if selection['status'] != 'PASS' or confirmation.get('promotion') != 'PASS':
        result = {'status': 'NO_GO', 'test_opened': False, 'reason': 'validation/confirmation gate failed',
                  'selection': selection, 'release': 'NOT_READY'}
        atomic_json(root/'comparison.json', result)
        return result
    winner = selection['winner']
    candidate = root/winner/'candidate.pt'
    fit = json.loads((root/winner/'report.json').read_text())
    if sha256_file(candidate) != fit['candidate_sha256']:
        raise ValueError('fixed winner checkpoint changed')
    manifest, _ = load_author_cache(config['cache'])
    for path, digest in manifest['source_hashes'].items():
        if sha256_file(path) != digest:
            raise ValueError('source changed before fixed test evaluation')
    from minimol.training.reg_author_split_data import frame_arrays, load_public_frame
    frame, _ = load_public_frame('data/raw/malinois', 'test')
    test = frame_arrays(frame)
    previous = np.load('artifacts/reg_readout_confirmation_v1/test_predictions.npz')
    reference = np.load('artifacts/reg_full_author_v1/test_comparison/malinois.npz')
    y = test['y'].astype(np.float32)
    for blob in [previous, reference]:
        if not np.array_equal(blob['sequence_hash'], test['sequence_hash']) or not np.array_equal(blob['y'], y):
            raise ValueError('test identity/labels differ from frozen reference')
    device = torch.device('cuda:0')
    model = SelectiveReadout().to(device).eval()
    blob = load_checkpoint(candidate, model, map_location=device)
    if blob['metadata']['seed'] != 11 or blob['metadata']['mode'] != winner:
        raise ValueError('candidate seed/mode changed')
    scaler = LabelScaler().load_state_dict(blob['metadata']['scaler'])
    mu, _, actual, mask = predict(model, test, scaler, device, 128)
    if not bool(mask.all()) or not np.array_equal(actual.numpy(), y):
        raise ValueError('candidate test target/mask mismatch')
    a, base, ref, y = [np.asarray(v, dtype=float) for v in [mu.numpy(), previous['mu'], reference['mu'], y]]
    candidate_mae, source_mae, ref_mae = [float(np.abs(v-y).mean()) for v in [a, base, ref]]
    ci_source = ci_delta(a-y, base-y, reference['locus_group'])
    ci_reference = ci_delta(a-y, ref-y, reference['locus_group'])
    np.savez_compressed(root/'test_predictions.npz', mu=a, y=y,
        sequence_hash=test['sequence_hash'], locus_group=reference['locus_group'])
    report = {'status': 'completed', 'test_opened': True, 'metric': 'raw_activity_MAE',
        'winner': winner, 'selected_seed': 11, 'confirmation_seed': 23,
        'candidate_test_mae': candidate_mae, 'source_test_mae': source_mae, 'malinois_test_mae': ref_mae,
        'candidate_per_cell_mae': np.abs(a-y).mean(0).tolist(), 'gain_vs_source': 1-candidate_mae/source_mae,
        'beats_malinois': candidate_mae < ref_mae, 'test_rows': len(y), 'parameters': 1819506,
        'source_paired_group_delta_MAE_CI95': ci_source, 'malinois_paired_group_delta_MAE_CI95': ci_reference,
        'checkpoint': str(candidate), 'checkpoint_sha256': sha256_file(candidate),
        'test_predictions_sha256': sha256_file(root/'test_predictions.npz'),
        'release': 'NOT_READY', 'test_used_for_selection': False,
        'scope': 'previously inspected public test; same initialization, second-order seed confirmation only'}
    atomic_json(root/'comparison.json', report)
    return report
