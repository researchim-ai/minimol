"""Frozen multi-depth feature probe with a near-matched final-layer control."""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from minimol.data.normalize import LabelScaler
from minimol.models.reg_expanded import ExpandedReg
from minimol.tracking import sha256_file
from minimol.training.checkpoint import load_checkpoint, save_checkpoint
from minimol.training.decision_workflow import atomic_json
from minimol.training.loop import move_batch
from minimol.training.reg_activity_corrector import score
from minimol.training.reg_array_train import forward_batch, make_loader, predict
from minimol.training.reg_author_split_data import load_author_cache
from minimol.training.reg_functional_transfer import guard
from minimol.training.reg_readout_probe import ResidualReadout
from minimol.training.reg_selective_finish import ci_delta

LAYERS = (2, 5, 9)


def mean_bins(hidden, pad_mask=None):
    if hidden.ndim != 3:
        raise ValueError('batch/channel/position features required')
    batch, _, length = hidden.shape
    valid = torch.ones(batch, length, dtype=torch.bool, device=hidden.device) if pad_mask is None else pad_mask.bool()
    if valid.shape != (batch, length):
        raise ValueError('feature mask shape differs')
    lengths = valid.sum(-1)
    positions = torch.arange(length, device=hidden.device)[None]
    if bool((lengths == 0).any()) or not torch.equal(valid, positions < lengths[:, None]):
        raise ValueError('nonempty right-contiguous masks required')
    bins = (positions*4)//lengths[:, None]
    return torch.cat([hidden.masked_fill(~((bins == b) & valid)[:, None], 0).sum(-1)
                      / ((bins == b) & valid).sum(-1).clamp(min=1)[:, None] for b in range(4)], dim=1)


def capture(source, x, mask, layers):
    if len(source.primary.encoder.blocks) != 10 or any(i not in LAYERS for i in layers):
        raise ValueError('verified source layer layout required')
    captured, hooks = {}, []
    for index in layers:
        def collect(module, args, output, index=index):
            captured[index] = mean_bins(output, mask)
        hooks.append(source.primary.encoder.blocks[index].register_forward_hook(collect))
    try:
        with torch.no_grad():
            mu, scale = source(x, mask)
    finally:
        for hook in hooks:
            hook.remove()
    if set(captured) != set(layers):
        raise ValueError('requested layers were not captured')
    return torch.cat([captured[index] for index in layers], dim=1), mu, scale


class MultiDepthReadout(nn.Module):
    def __init__(self, kind, source=None, mean=None, std=None):
        super().__init__()
        if kind not in {'final', 'multi'}:
            raise ValueError('unknown readout kind')
        self.kind = kind
        self.layers = LAYERS if kind == 'multi' else (9,)
        self.source = (source if source is not None else ResidualReadout(ExpandedReg(), 'summary'))
        self.source.requires_grad_(False).eval()
        width, hidden = (1728, 64) if kind == 'multi' else (576, 192)
        self.register_buffer('feature_mean', torch.zeros(width) if mean is None else mean.detach().clone())
        self.register_buffer('feature_std', torch.ones(width) if std is None else std.detach().clone())
        self.head = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, 3))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def train(self, mode=True):
        super().train(mode)
        self.source.eval()
        return self

    def correct(self, features, source_mu):
        return source_mu+self.head((features-self.feature_mean)/self.feature_std)

    def forward(self, x, pad_mask=None):
        features, mu, scale = capture(self.source, x, pad_mask, self.layers)
        return self.correct(features, mu), scale


def load_source(config):
    if sha256_file(config['initialization']) != config['initialization_sha256']:
        raise ValueError('best source changed')
    source = ResidualReadout(ExpandedReg(), 'summary').to('cuda:0').eval()
    blob = load_checkpoint(config['initialization'], source, map_location='cuda:0')
    if blob['metadata']['test_labels_used'] is not False:
        raise ValueError('source must be train only')
    return source.requires_grad_(False), LabelScaler().load_state_dict(blob['metadata']['scaler'])


def extract(source, arrays, scaler, deadline):
    bank = torch.empty((len(arrays['y']), 1728), device='cuda:0')
    mus = torch.empty((len(arrays['y']), 3), device='cuda:0')
    offset = 0
    for batch in make_loader(arrays, scaler, batch_size=128):
        if time.monotonic() >= deadline:
            raise TimeoutError('multi-depth extraction budget exhausted')
        batch = move_batch(batch, torch.device('cuda:0'))
        mask = None if batch['full_length_batch'] else batch['pad_mask']
        features, mu, _ = capture(source, batch['x'], mask, LAYERS)
        end = offset+len(mu)
        bank[offset:end], mus[offset:end] = features, mu
        offset = end
    if offset != len(arrays['y']) or not bool(np.asarray(arrays['mask']).all()):
        raise ValueError('complete observed dataset required')
    return {'bank': bank, 'mu': mus, 'y': torch.tensor(np.asarray(arrays['y']), device='cuda:0', dtype=torch.float32)}


def feature_view(data, kind):
    return data['bank'] if kind == 'multi' else data['bank'][:, -576:]


def statistics(train):
    bank = train['bank']
    if bank.shape[1] != 1728 or not bool(torch.isfinite(bank).all()):
        raise ValueError('finite train-only layer bank required')
    return bank.mean(0), bank.std(0, unbiased=False).clamp(min=1e-3)


def create(source, kind, stats, seed):
    torch.manual_seed(seed)
    mean, std = stats
    if kind == 'final':
        mean, std = mean[-576:], std[-576:]
    return MultiDepthReadout(kind, source, mean, std).to('cuda:0')


def cached_predict(model, data):
    features = feature_view(data, model.kind)
    with torch.no_grad():
        mu = torch.cat([model.correct(features[i:i+4096], data['mu'][i:i+4096])
                        for i in range(0, len(features), 4096)])
    return score(mu, data['y']), mu


def profile(source, data, stats, deadline):
    costs = {}
    batches = math.ceil(len(data['train']['y'])/128)
    for kind in ['final', 'multi']:
        model = create(source, kind, stats, 11).train()
        optimizer = torch.optim.AdamW(model.head.parameters(), lr=3e-4, weight_decay=.01)
        features = feature_view(data['train'], kind)
        measurements = []
        for step in range(25):
            ids = torch.arange(step*128, (step+1)*128, device='cuda:0') % len(features)
            torch.cuda.synchronize()
            tick = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            mu = model.correct(features[ids], data['train']['mu'][ids])
            loss = (mu-data['train']['y'][ids]).abs().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.head.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            torch.cuda.synchronize()
            if step >= 5:
                measurements.append(time.monotonic()-tick)
        tick = time.monotonic()
        cached_predict(model.eval(), data['validation'])
        costs[kind] = {'step_seconds': float(np.mean(measurements)), 'validation_seconds': time.monotonic()-tick}
    for epochs in range(16, 0, -1):
        estimates = {k: (c['step_seconds']*batches+c['validation_seconds'])*epochs*1.5+10 for k, c in costs.items()}
        if sum(estimates.values())+max(estimates.values())+140 < deadline-time.monotonic():
            return {'status': 'PASS', 'epochs': epochs, 'estimates_seconds': estimates,
                    'timing': costs, 'timing_only_selection': True}
    raise ValueError('complete paired run/confirmation cannot fit budget')


def train(source, data, stats, scaler, arrays, kind, seed, epochs, config, out, deadline):
    out = Path(out)
    out.mkdir(exist_ok=False)
    tick = time.monotonic()
    model = create(source, kind, stats, seed).train()
    count = sum(p.numel() for p in model.parameters())
    if count != {'final': 1930869, 'multi': 1930357}[kind]:
        raise ValueError('parameter count differs from protocol')
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=3e-4, weight_decay=.01)
    baseline, mu = cached_predict(model.eval(), data['validation'])
    if abs(baseline['mae']-config['baseline_mae']) > 1e-6:
        raise ValueError('best checkpoint baseline parity failed')
    best, best_epoch, best_mu, history = dict(baseline), 0, mu.cpu().numpy(), []
    meta = {'model_family': 'multidepth_readout_v1', 'kind': kind, 'seed': seed, 'layers': list(model.layers),
        'param_count': count, 'source_checkpoint_sha256': config['initialization_sha256'],
        'scaler': scaler.state_dict(), 'test_labels_used': False, 'generic_fit_resume_supported': False,
        'epochs_budget': epochs, 'feature_statistics': 'TRAIN only', 'precision': 'FP32'}
    save_checkpoint(out/'candidate.pt', model, None, meta | {'validation': best, 'epoch': 0})
    features, n = feature_view(data['train'], kind), len(data['train']['y'])
    batches, step = math.ceil(n/128), 0
    generator = torch.Generator().manual_seed(seed)
    for epoch in range(epochs):
        order = torch.randperm(n, generator=generator).to('cuda:0')
        for ids in order.split(128):
            if step % 256 == 0 and time.monotonic() >= deadline:
                raise TimeoutError('multi-depth study budget exhausted')
            optimizer.param_groups[0]['lr'] = 3e-4*.5*(1+math.cos(math.pi*step/max(1, epochs*batches-1)))
            optimizer.zero_grad(set_to_none=True)
            mu = model.correct(features[ids], data['train']['mu'][ids])
            loss = (mu-data['train']['y'][ids]).abs().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.head.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            step += 1
        metric, mu = cached_predict(model.eval(), data['validation'])
        history.append({'epoch': epoch+1, **metric})
        if metric['mae'] < best['mae']:
            best, best_epoch, best_mu = metric, epoch+1, mu.cpu().numpy()
            save_checkpoint(out/'candidate.pt', model, None, meta | {'validation': best, 'epoch': best_epoch})
        print(json.dumps({'kind': kind, 'seed': seed, **history[-1]}), flush=True)
        atomic_json(out/'progress.json', {'history': history, 'best': best})
    load_checkpoint(out/'candidate.pt', model, map_location='cuda:0')
    sample = {k: v[:128] for k, v in arrays['validation'].items()}
    actual, _, _, _ = predict(model.eval(), sample, scaler, torch.device('cuda:0'), 128)
    difference = float(np.max(np.abs(actual.numpy()-best_mu[:128])))
    if difference > 3e-6:
        raise ValueError('actual DNA export differs from cached features')
    batch = move_batch(next(iter(make_loader(sample, scaler, batch_size=128))), torch.device('cuda:0'))
    timings = {}
    with torch.no_grad():
        for name, module in [('candidate', model), ('source', model.source)]:
            forward_batch(module, batch)
            torch.cuda.synchronize()
            begin = time.monotonic()
            for _ in range(5):
                forward_batch(module, batch)
            torch.cuda.synchronize()
            timings[name] = (time.monotonic()-begin)/5
    result = {'status': 'completed', 'kind': kind, 'seed': seed, 'baseline': baseline, 'best': best,
        'best_epoch': best_epoch, 'epochs': epochs, 'steps': step, 'train_presentations': n*epochs,
        'history': history, 'param_count': count, 'head_parameters': sum(p.numel() for p in model.head.parameters()),
        'export_max_difference': difference, 'warm_batch128_seconds': timings, 'candidate_sha256': sha256_file(out/'candidate.pt'),
        'elapsed_seconds': time.monotonic()-tick, 'test_opened': False}
    atomic_json(out/'report.json', result)
    np.savez_compressed(out/'validation_predictions.npz', mu=best_mu)
    return result, best_mu


def choose(final, multi, baseline, cis):
    if (guard(multi, baseline) and multi['mae'] <= final['mae']*.995
            and cis['multi_source'][1] < 0 and cis['multi_final'][1] < 0):
        return 'multi'
    if guard(final, baseline) and cis['final_source'][1] < 0:
        return 'final'
    return None


def evaluate(config, root, kind):
    from minimol.training.reg_author_split_data import frame_arrays, load_public_frame
    manifest, _ = load_author_cache(config['cache'])
    for path, digest in manifest['source_hashes'].items():
        if sha256_file(path) != digest:
            raise ValueError('public source changed before final evaluation')
    frame, _ = load_public_frame('data/raw/malinois', 'test')
    test = frame_arrays(frame)
    old = np.load('artifacts/reg_readout_confirmation_v1/test_predictions.npz')
    ref = np.load('artifacts/reg_full_author_v1/test_comparison/malinois.npz')
    for b in [old, ref]:
        if not np.array_equal(b['sequence_hash'], test['sequence_hash']) or not np.array_equal(b['y'], test['y'].astype(np.float32)):
            raise ValueError('test alignment changed')
    candidate = root/kind/'candidate.pt'
    report = json.loads((root/kind/'report.json').read_text())
    if sha256_file(candidate) != report['candidate_sha256']:
        raise ValueError('fixed checkpoint changed')
    model = MultiDepthReadout(kind).to('cuda:0').eval()
    blob = load_checkpoint(candidate, model, map_location='cuda:0')
    if blob['metadata']['seed'] != 11:
        raise ValueError('test model must be fixed seed11')
    scaler = LabelScaler().load_state_dict(blob['metadata']['scaler'])
    mu, _, y, mask = predict(model, test, scaler, torch.device('cuda:0'), 128)
    if not bool(mask.all()):
        raise ValueError('all observed test labels required')
    a, b, r, y = [np.asarray(v, dtype=float) for v in [mu.numpy(), old['mu'], ref['mu'], y.numpy()]]
    result = {'status': 'completed', 'kind': kind, 'candidate_test_mae': float(np.abs(a-y).mean()),
        'source_test_mae': float(np.abs(b-y).mean()), 'malinois_test_mae': float(np.abs(r-y).mean()),
        'parameters': report['param_count'], 'candidate_test_scores': score(torch.tensor(a), torch.tensor(y)),
        'delta_MAE_CI95_vs_source': ci_delta(a-y, b-y, ref['locus_group']),
        'delta_MAE_CI95_vs_malinois': ci_delta(a-y, r-y, ref['locus_group']),
        'checkpoint': str(candidate), 'checkpoint_sha256': sha256_file(candidate),
        'selected_seed': 11, 'confirmation_seed': 23, 'test_opened': True, 'test_used_for_selection': False,
        'release': 'NOT_READY', 'scope': 'reused public test; same source encoder across both head seeds'}
    np.savez_compressed(root/'test_predictions.npz', mu=a, y=y, sequence_hash=test['sequence_hash'])
    result['test_predictions_sha256'] = sha256_file(root/'test_predictions.npz')
    return result


def run(config, root):
    root = Path(root)
    tick, deadline = time.monotonic(), time.monotonic()+770
    source, scaler = load_source(config)
    torch.cuda.reset_peak_memory_stats()
    _, arrays = load_author_cache(config['cache'])
    atomic_json(root/'progress.json', {'phase': 'extract_three_depths', 'test_opened': False})
    data = {k: extract(source, arrays[k], scaler, deadline) for k in ['train', 'validation']}
    stats = statistics(data['train'])
    admitted = profile(source, data, stats, deadline)
    atomic_json(root/'admission.json', admitted | {'extraction_and_profile_seconds': time.monotonic()-tick,
        'train_only_mean': stats[0].tolist(), 'train_only_std': stats[1].tolist(),
        'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated()})
    reports, predictions = {}, {}
    for kind in ['final', 'multi']:
        reports[kind], predictions[kind] = train(source, data, stats, scaler, arrays, kind, 11,
            admitted['epochs'], config, root/kind, deadline)
    baseline = reports['final']['baseline']
    y, original = data['validation']['y'].cpu().numpy(), data['validation']['mu'].cpu().numpy()
    groups = np.asarray(arrays['validation']['locus_group'])
    cis = {'final_source': ci_delta(predictions['final']-y, original-y, groups),
           'multi_source': ci_delta(predictions['multi']-y, original-y, groups),
           'multi_final': ci_delta(predictions['multi']-y, predictions['final']-y, groups)}
    winner = choose(reports['final']['best'], reports['multi']['best'], baseline, cis)
    selection = {'status': 'PASS' if winner else 'NO_GO', 'winner': winner, 'baseline': baseline,
        'final': reports['final']['best'], 'multi': reports['multi']['best'],
        'descriptive_delta_MAE_CI95': cis, 'test_opened': False}
    atomic_json(root/'selection.json', selection)
    if winner:
        confirmation, _ = train(source, data, stats, scaler, arrays, winner, 23,
            admitted['epochs'], config, root/'confirmation', deadline)
        passed = guard(confirmation['best'], baseline)
        if winner == 'multi':
            passed = passed and confirmation['best']['mae'] <= reports['final']['best']['mae']*.995
        atomic_json(root/'confirmation/gate.json', {'status': 'PASS' if passed else 'NO_GO'})
        result = evaluate(config, root, winner) if passed else {'status': 'NO_GO', 'reason': 'confirmation failed', 'test_opened': False}
    else:
        atomic_json(root/'confirmation/report.json', {'status': 'NOT_RUN', 'test_opened': False})
        result = {'status': 'NO_GO', 'reason': 'no practical mean/activity/control gain', 'test_opened': False}
    result.update(selection=selection, elapsed_seconds=time.monotonic()-tick,
                  cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(), release='NOT_READY')
    atomic_json(root/'comparison.json', result)
    return result
