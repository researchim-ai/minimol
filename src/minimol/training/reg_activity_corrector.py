"""Frozen-source activity-aware correction with matched plain readout control."""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from minimol.data.normalize import LabelScaler
from minimol.models.reg_expanded import ExpandedReg
from minimol.tracking import sha256_file
from minimol.training.checkpoint import load_checkpoint, save_checkpoint
from minimol.training.decision_workflow import atomic_json
from minimol.training.loop import move_batch
from minimol.training.reg_array_train import forward_batch, make_loader, predict
from minimol.training.reg_author_split_data import load_author_cache
from minimol.training.reg_readout_probe import ResidualReadout
from minimol.training.reg_selective_finish import ci_delta


class ActivityCorrector(nn.Module):
    def __init__(self, kind, source=None, mean=None, std=None, prior=None):
        super().__init__()
        if kind not in {'plain', 'gated'}:
            raise ValueError('unknown correction kind')
        self.kind = kind
        self.source = (source if source is not None else ResidualReadout(ExpandedReg(), 'summary'))
        self.source.requires_grad_(False).eval()
        self.register_buffer('feature_mean', torch.zeros(147) if mean is None else mean.detach().clone())
        self.register_buffer('feature_std', torch.ones(147) if std is None else std.detach().clone())
        self.register_buffer('class_prior', torch.full((3,), .1) if prior is None else prior.detach().clone())
        width = 128 if kind == 'plain' else 96
        self.expert = nn.Sequential(nn.Linear(147, width), nn.GELU(), nn.Linear(width, 3))
        nn.init.zeros_(self.expert[-1].weight)
        nn.init.zeros_(self.expert[-1].bias)
        self.gate = None
        if kind == 'gated':
            self.gate = nn.Sequential(nn.Linear(147, 32), nn.GELU(), nn.Linear(32, 3))
            nn.init.zeros_(self.gate[-1].weight)
            with torch.no_grad():
                self.gate[-1].bias.copy_(torch.logit(self.class_prior.clamp(1e-4, 1-1e-4)))

    def train(self, mode=True):
        super().train(mode)
        self.source.eval()
        return self

    def from_features(self, raw):
        normalized = (raw-self.feature_mean)/self.feature_std
        correction = self.expert(normalized)
        logits = self.gate(normalized) if self.gate is not None else None
        if logits is not None:
            correction = correction*torch.sigmoid(logits)
        return raw[:, -3:]+correction, logits

    def forward(self, x, pad_mask=None):
        captured = []
        hook = self.source.primary.encoder.register_forward_hook(lambda module, args, output: captured.append(output))
        try:
            with torch.no_grad():
                mu, scale = self.source(x, pad_mask)
        finally:
            hook.remove()
        raw = torch.cat([captured[0], mu], dim=1)
        corrected, _ = self.from_features(raw)
        return corrected, scale


def train_statistics(features, y):
    if features.ndim != 2 or features.shape[1] != 147 or y.shape != (len(features), 3):
        raise ValueError('matching train-only feature/label matrices required')
    if not bool(torch.isfinite(features).all()) or not bool(torch.isfinite(y).all()):
        raise ValueError('finite train statistics required')
    return (features.mean(0), features.std(0, unbiased=False).clamp(min=1e-3),
            (y >= 2).float().mean(0).clamp(1e-4, 1-1e-4))


def objective(model, features, y):
    mu, logits = model.from_features(features)
    loss = (mu-y).abs().mean()
    if logits is not None:
        loss = loss+.05*F.binary_cross_entropy_with_logits(logits, (y >= 2).float())
    return loss


def extract(source, arrays, scaler, device, deadline):
    n = len(arrays['y'])
    features = torch.empty((n, 147), device=device)
    captured = []
    hook = source.primary.encoder.register_forward_hook(lambda module, args, output: captured.append(output))
    position = 0
    try:
        with torch.no_grad():
            for batch in make_loader(arrays, scaler, batch_size=128):
                if time.monotonic() >= deadline:
                    raise TimeoutError('frozen feature extraction budget exhausted')
                mu, _ = forward_batch(source, move_batch(batch, device))
                end = position+len(mu)
                features[position:end] = torch.cat([captured.pop(), mu], dim=1)
                position = end
    finally:
        hook.remove()
    if position != n or not bool(np.asarray(arrays['mask']).all()):
        raise ValueError('complete observed training/validation features required')
    return {'features': features, 'y': torch.tensor(np.asarray(arrays['y']), device=device, dtype=torch.float32)}


def score(mu, y):
    error = (mu.double()-y.double()).abs()
    cells = error.mean(0)
    peak = y.max(1).values
    masks = {'weak': peak < .5, 'moderate': (peak >= .5) & (peak < 2), 'strong': peak >= 2}
    strata = {name: float(error[mask].mean()) if bool(mask.any()) else None for name, mask in masks.items()}
    return {'mae': float(cells.mean()), 'per_cell_mae': cells.tolist(), 'strata_mae': strata}


def cached_predict(model, data):
    with torch.no_grad():
        chunks = [model.from_features(f)[0] for f in data['features'].split(4096)]
        mu = torch.cat(chunks)
    return score(mu, data['y']), mu


def gate_diagnostics(model, data):
    if model.gate is None:
        return None
    with torch.no_grad():
        logits = torch.cat([model.from_features(f)[1] for f in data['features'].split(4096)])
        target = data['y'] >= 2
        probability = logits.sigmoid()
        active = probability >= .5
        tp = (active & target).sum(0)
        return {'BCE_activity_ge2': float(F.binary_cross_entropy_with_logits(logits, target.float())),
            'observed_active_rate': target.float().mean(0).tolist(),
            'predicted_active_rate_at_0_5': active.float().mean(0).tolist(),
            'precision_at_0_5': (tp/active.sum(0).clamp(min=1)).tolist(),
            'recall_at_0_5': (tp/target.sum(0).clamp(min=1)).tolist()}


def source_guard(candidate, baseline):
    if candidate['mae'] > baseline['mae']*.995:
        return False
    if any(c > b*1.01 for c, b in zip(candidate['per_cell_mae'], baseline['per_cell_mae'], strict=True)):
        return False
    a, b = candidate['strata_mae'], baseline['strata_mae']
    if any(a[k] is None or b[k] is None for k in ['weak', 'moderate', 'strong']):
        return False
    return a['weak'] <= b['weak']*1.005 and a['moderate'] <= b['moderate']*1.005 and a['strong'] <= b['strong']*.98


def choose(plain, gated, baseline, cis):
    if (source_guard(gated, baseline) and gated['mae'] <= plain['mae']*.995
            and cis['gated_source'][1] < 0 and cis['gated_plain'][1] < 0):
        return 'gated'
    if source_guard(plain, baseline) and cis['plain_source'][1] < 0:
        return 'plain'
    return None


def profile(source, data, statistics):
    results = {}
    n = len(data['train']['y'])
    for kind in ['plain', 'gated']:
        torch.manual_seed(11)
        model = ActivityCorrector(kind, source, *statistics).to('cuda:0').train()
        parameters = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=3e-4, weight_decay=.01)
        times = []
        for step in range(25):
            ids = torch.arange(step*128, (step+1)*128, device='cuda:0') % n
            torch.cuda.synchronize()
            tick = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model, data['train']['features'][ids], data['train']['y'][ids])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
            optimizer.step()
            torch.cuda.synchronize()
            if step >= 5:
                times.append(time.monotonic()-tick)
        tick = time.monotonic()
        cached_predict(model.eval(), data['validation'])
        validation_seconds = time.monotonic()-tick
        results[kind] = {'step_seconds': float(np.mean(times)), 'validation_seconds': validation_seconds}
    epochs = 16
    while epochs:
        estimates = {kind: (r['step_seconds']*math.ceil(n/128)*epochs+r['validation_seconds']*epochs)*1.5+10
                     for kind, r in results.items()}
        if sum(estimates.values()) < 240 and max(estimates.values()) < 180:
            break
        epochs -= 1
    if not epochs:
        raise ValueError('paired head fits cannot fit reserved compute budget')
    return {'status': 'PASS', 'epochs': epochs, 'estimates_seconds': estimates, 'measurements': results,
            'selection_uses_cost_only': True}


def train_branch(config, source, statistics, data, scaler, arrays, kind, seed, epochs, out, deadline):
    out = Path(out)
    out.mkdir(exist_ok=False)
    tick = time.monotonic()
    torch.manual_seed(seed)
    model = ActivityCorrector(kind, source, *statistics).to('cuda:0').train()
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=3e-4, weight_decay=.01)
    baseline, baseline_mu = cached_predict(model.eval(), data['validation'])
    expected = 1838837 if kind == 'plain' else 1838840
    if sum(p.numel() for p in model.parameters()) != expected:
        raise ValueError('parameter count differs from protocol')
    metadata = {'model_family': 'activity_corrector_v1', 'kind': kind, 'seed': seed,
        'param_count': expected, 'source_checkpoint_sha256': config['initialization_sha256'],
        'scaler': scaler.state_dict(), 'data_sha256': config['data_sha256'], 'epochs_budget': epochs,
        'test_labels_used': False, 'generic_fit_resume_supported': False,
        'learner_sha256': sha256_file(__file__), 'normalizer': 'train-only147featuremean/std',
        'objective': 'raw_MAE + .05gateBCE(activity>=2)' if kind == 'gated' else 'raw_MAE'}
    best, best_epoch, best_mu, history = dict(baseline), 0, baseline_mu.cpu().numpy(), []
    save_checkpoint(out/'candidate.pt', model, None, metadata | {'validation': best, 'epoch': 0})
    n = len(data['train']['y'])
    batches = math.ceil(n/128)
    generator = torch.Generator().manual_seed(seed)
    step = 0
    for epoch in range(epochs):
        model.train()
        ids = torch.randperm(n, generator=generator).to('cuda:0')
        for chunk in ids.split(128):
            if step % 256 == 0 and time.monotonic() >= deadline:
                raise TimeoutError('activity-corrector phase budget exhausted')
            optimizer.param_groups[0]['lr'] = 3e-4*.5*(1+math.cos(math.pi*step/max(1, epochs*batches-1)))
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model, data['train']['features'][chunk], data['train']['y'][chunk])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
            optimizer.step()
            step += 1
        metric, mu = cached_predict(model.eval(), data['validation'])
        history.append({'epoch': epoch+1, 'step': step, **metric})
        if metric['mae'] < best['mae']:
            best, best_epoch, best_mu = metric, epoch+1, mu.cpu().numpy()
            save_checkpoint(out/'candidate.pt', model, None, metadata | {'validation': best, 'epoch': best_epoch})
        print({'kind': kind, 'seed': seed, **history[-1]}, flush=True)
        atomic_json(out/'progress.json', {'history': history, 'best': best, 'seed': seed, 'kind': kind})
    load_checkpoint(out/'candidate.pt', model, map_location='cuda:0')
    # Full-DNA forward checks the deployment graph, not just cached features.
    sample = {key: value[:128] for key, value in arrays['validation'].items()}
    actual, _, _, _ = predict(model.eval(), sample, scaler, torch.device('cuda:0'), 128)
    difference = float(np.max(np.abs(actual.numpy()-best_mu[:128])))
    if difference > 2e-6:
        raise ValueError('cached and exported DNA predictions differ')
    timing_batch = move_batch(next(iter(make_loader(sample, scaler, batch_size=128))), torch.device('cuda:0'))
    timings = {}
    with torch.no_grad():
        for name, module in [('candidate', model), ('source', model.source)]:
            forward_batch(module, timing_batch)
            torch.cuda.synchronize()
            begin = time.monotonic()
            for _ in range(5):
                forward_batch(module, timing_batch)
            torch.cuda.synchronize()
            timings[name] = (time.monotonic()-begin)/5
    report = {'status': 'completed', 'kind': kind, 'seed': seed, 'baseline': baseline, 'best': best,
        'best_epoch': best_epoch, 'history': history, 'epochs': epochs, 'steps': step,
        'train_presentations': n*epochs, 'parameters': expected,
        'trainable_parameters': sum(p.numel() for p in parameters), 'export_max_difference': difference,
        'gate_diagnostics': gate_diagnostics(model, data['validation']),
        'inference_batch128_seconds': timings, 'timing_scope': 'five warmed GPU batches; descriptive only',
        'candidate_sha256': sha256_file(out/'candidate.pt'), 'elapsed_seconds': time.monotonic()-tick,
        'test_opened': False}
    atomic_json(out/'report.json', report)
    np.savez_compressed(out/'validation_predictions.npz', mu=best_mu)
    return report, best_mu


def evaluate(config, root, winner):
    from minimol.training.reg_author_split_data import frame_arrays, load_public_frame
    root = Path(root)
    manifest, _ = load_author_cache(config['cache'])
    for path, digest in manifest['source_hashes'].items():
        if sha256_file(path) != digest:
            raise ValueError('public source changed')
    frame, _ = load_public_frame('data/raw/malinois', 'test')
    test = frame_arrays(frame)
    previous = np.load('artifacts/reg_readout_confirmation_v1/test_predictions.npz')
    reference = np.load('artifacts/reg_full_author_v1/test_comparison/malinois.npz')
    for blob in [previous, reference]:
        if not np.array_equal(blob['sequence_hash'], test['sequence_hash']) or not np.array_equal(blob['y'], test['y'].astype(np.float32)):
            raise ValueError('frozen test identity/labels changed')
    model = ActivityCorrector(winner).to('cuda:0').eval()
    checkpoint = root/winner/'candidate.pt'
    report = json.loads((root/winner/'report.json').read_text())
    if sha256_file(checkpoint) != report['candidate_sha256']:
        raise ValueError('fixed candidate fingerprint changed')
    blob = load_checkpoint(checkpoint, model, map_location='cuda:0')
    if blob['metadata']['seed'] != 11:
        raise ValueError('only fixed seed11 candidate may be tested')
    scaler = LabelScaler().load_state_dict(blob['metadata']['scaler'])
    mu, _, y, mask = predict(model, test, scaler, torch.device('cuda:0'), 128)
    if not bool(mask.all()):
        raise ValueError('complete test labels required')
    a, b, r, y = [np.asarray(v, dtype=float) for v in [mu.numpy(), previous['mu'], reference['mu'], y.numpy()]]
    result = {'status': 'completed', 'winner': winner, 'selected_seed': 11, 'confirmation_seed': 23,
        'candidate_test_mae': float(np.abs(a-y).mean()), 'source_test_mae': float(np.abs(b-y).mean()),
        'malinois_test_mae': float(np.abs(r-y).mean()), 'candidate_parameters': report['parameters'],
        'candidate_test_scores': score(torch.tensor(a), torch.tensor(y)),
        'source_test_scores': score(torch.tensor(b), torch.tensor(y)),
        'delta_MAE_CI95_vs_source': ci_delta(a-y, b-y, reference['locus_group']),
        'delta_MAE_CI95_vs_malinois': ci_delta(a-y, r-y, reference['locus_group']),
        'checkpoint': str(checkpoint), 'checkpoint_sha256': sha256_file(checkpoint),
        'test_opened': True, 'test_used_for_selection': False, 'release': 'NOT_READY',
        'scope': 'repeatedly inspected public test; second readout seed on same frozen source'}
    np.savez_compressed(root/'test_predictions.npz', mu=a, y=y, sequence_hash=test['sequence_hash'])
    result['test_predictions_sha256'] = sha256_file(root/'test_predictions.npz')
    return result


def run(config, root):
    root = Path(root)
    tick = time.monotonic()
    atomic_json(root/'progress.json', {'phase': 'extract_train_validation_features', 'test_opened': False})
    manifest, arrays = load_author_cache(config['cache'])
    if manifest['data_sha256'] != config['data_sha256'] or sha256_file(config['initialization']) != config['initialization_sha256']:
        raise ValueError('source identity changed')
    source = ResidualReadout(ExpandedReg(), 'summary').to('cuda:0').eval()
    blob = load_checkpoint(config['initialization'], source, map_location='cuda:0')
    source.requires_grad_(False)
    scaler = LabelScaler().load_state_dict(blob['metadata']['scaler'])
    data = {split: extract(source, arrays[split], scaler, torch.device('cuda:0'), tick+180) for split in ['train', 'validation']}
    if time.monotonic()-tick > 180:
        raise TimeoutError('feature extraction exceeded180s')
    baseline = score(data['validation']['features'][:, -3:], data['validation']['y'])
    if abs(baseline['mae']-config['baseline_mae']) > 1e-6:
        raise ValueError('best-source validation parity failed')
    statistics = train_statistics(data['train']['features'], data['train']['y'])
    admission = profile(source, data, statistics)
    atomic_json(root/'profile.json', admission | {'extraction_seconds': time.monotonic()-tick,
        'train_only_mean': statistics[0].tolist(), 'train_only_std': statistics[1].tolist(),
        'train_only_active_prior': statistics[2].tolist(), 'baseline': baseline})
    reports, predictions = {}, {}
    deadline = time.monotonic()+240
    for kind in ['plain', 'gated']:
        reports[kind], predictions[kind] = train_branch(config, source, statistics, data, scaler, arrays,
            kind, 11, admission['epochs'], root/kind, deadline)
    y = data['validation']['y'].cpu().numpy()
    base = data['validation']['features'][:, -3:].cpu().numpy()
    groups = np.asarray(arrays['validation']['locus_group'])
    cis = {'plain_source': ci_delta(predictions['plain']-y, base-y, groups),
           'gated_source': ci_delta(predictions['gated']-y, base-y, groups),
           'gated_plain': ci_delta(predictions['gated']-y, predictions['plain']-y, groups)}
    winner = choose(reports['plain']['best'], reports['gated']['best'], baseline, cis)
    selection = {'status': 'PASS' if winner else 'NO_GO', 'winner': winner,
        'baseline': baseline, 'plain': reports['plain']['best'], 'gated': reports['gated']['best'],
        'descriptive_delta_MAE_CI95': cis, 'test_opened': False}
    atomic_json(root/'selection.json', selection)
    if winner:
        confirmation, _ = train_branch(config, source, statistics, data, scaler, arrays, winner, 23,
            admission['epochs'], root/'confirmation', time.monotonic()+180)
        passed = source_guard(confirmation['best'], baseline)
        if winner == 'gated':
            passed = passed and confirmation['best']['mae'] <= reports['plain']['best']['mae']*.995
        atomic_json(root/'confirmation/gate.json', {'status': 'PASS' if passed else 'NO_GO'})
        if passed:
            result = evaluate(config, root, winner)
        else:
            result = {'status': 'NO_GO', 'reason': 'seed23 confirmation failed', 'test_opened': False}
    else:
        atomic_json(root/'confirmation/report.json', {'status': 'NOT_RUN', 'test_opened': False})
        result = {'status': 'NO_GO', 'reason': 'seed11 quality/activity guards not passed', 'test_opened': False}
    result.update(selection=selection, elapsed_seconds=time.monotonic()-tick,
        release='NOT_READY', source_checkpoint=config['initialization'])
    atomic_json(root/'comparison.json', result)
    return result
