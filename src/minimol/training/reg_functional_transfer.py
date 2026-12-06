"""Warm-start functional transfer pilot; measured SHARPR and exposure control."""
import copy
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
from minimol.training.reg_activity_corrector import extract, score
from minimol.training.reg_array_train import forward_batch, make_loader, predict
from minimol.training.reg_author_split_data import load_author_cache
from minimol.training.reg_length_train import grouped_loader
from minimol.training.reg_readout_probe import ResidualReadout
from minimol.training.reg_selective_finish import ci_delta


class AuxiliaryEncoder(nn.Module):
    def __init__(self, encoder, outputs):
        super().__init__()
        self.encoder = encoder.requires_grad_(True)
        self.head = nn.Sequential(nn.Linear(144, 128), nn.GELU(), nn.Linear(128, outputs))

    def forward(self, x, pad_mask=None):
        return self.head(self.encoder(x, pad_mask))


def load_source(config):
    if sha256_file(config['initialization']) != config['initialization_sha256']:
        raise ValueError('best source changed')
    source = ResidualReadout(ExpandedReg(), 'summary').to('cuda:0').eval()
    blob = load_checkpoint(config['initialization'], source, map_location='cuda:0')
    if blob['metadata']['test_labels_used'] is not False:
        raise ValueError('train-only source required')
    return source.requires_grad_(False), LabelScaler().load_state_dict(blob['metadata']['scaler'])


def load_auxiliary(config):
    root = Path(config['auxiliary_cache'])
    manifest = json.loads((root/'manifest.json').read_text())
    if sha256_file(root/'data.parquet') != manifest['data_sha256']:
        raise ValueError('SHARPR prepared data changed')
    columns = ['sequence', 'chromosome', 'split', 'group_id', *[f'y{i}' for i in range(4)], *[f'mask{i}' for i in range(4)]]
    frame = pd.read_parquet(root/'data.parquet', filters=[('split', '==', 'train')], columns=columns)
    if set(frame['split']) != {'train'} or set(frame['chromosome']) & {'7', '13', '19', '21', 'X'}:
        raise ValueError('auxiliary train scope violation')
    table = np.full(256, 255, dtype=np.uint8)
    table[np.frombuffer(b'ACGTN', dtype=np.uint8)] = np.arange(5, dtype=np.uint8)
    codes = table[np.frombuffer(''.join(frame['sequence']).encode(), dtype=np.uint8)].reshape(len(frame), 145)
    if codes.max() > 4:
        raise ValueError('invalid SHARPR sequence')
    arrays = {'codes': codes, 'lengths': np.full(len(frame), 145, dtype=np.int32),
        'y': frame[[f'y{i}' for i in range(4)]].to_numpy(np.float32),
        'mask': frame[[f'mask{i}' for i in range(4)]].to_numpy(bool)}
    return arrays, LabelScaler().fit(arrays['y'], arrays['mask']), manifest


def pretrain(config, source, arrays, scaler, updates, seed, out=None, profile=False):
    set_seed(seed)
    module = AuxiliaryEncoder(source.primary.encoder, arrays['y'].shape[1]).to('cuda:0').train()
    optimizer = torch.optim.AdamW([
        {'params': module.encoder.parameters(), 'lr': 3e-6, 'initial_lr': 3e-6},
        {'params': module.head.parameters(), 'lr': 3e-4, 'initial_lr': 3e-4}], weight_decay=.01)
    loader = grouped_loader(arrays, scaler, batch_size=128, shuffle=True, seed=seed)
    tick, step, presentations = time.monotonic(), 0, 0
    timings, history, running = [], [], []
    while step < updates:
        for batch in loader:
            batch = move_batch(batch, torch.device('cuda:0'))
            if profile:
                torch.cuda.synchronize()
            begin = time.monotonic()
            if time.monotonic() >= config['deadline']:
                raise TimeoutError('transfer pilot compute exhausted')
            for group in optimizer.param_groups:
                group['lr'] = group['initial_lr']*.5*(1+math.cos(math.pi*step/max(1, updates-1)))
            optimizer.zero_grad(set_to_none=True)
            prediction = forward_batch(module, batch)
            mask = batch['y_mask']
            loss = (F.huber_loss(prediction, batch['y'], reduction='none')*mask).sum()/mask.sum().clamp(min=1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(module.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            value = float(loss.detach())
            running.append(value)
            step += 1
            presentations += len(batch['x'])
            if profile:
                torch.cuda.synchronize()
                if step > 5:
                    timings.append(time.monotonic()-begin)
            if step % 1000 == 0 or step == updates:
                history.append({'step': step, 'normalized_train_Huber_mean': float(np.mean(running))})
                running = []
                if out:
                    atomic_json(Path(out)/'pretrain_progress.json', {'history': history, 'updates': updates})
                    print(json.dumps({'phase': str(out), **history[-1]}), flush=True)
            if step == updates:
                break
    source.requires_grad_(False).eval()
    for parameter in source.parameters():
        parameter.grad = None
    result = {'updates': updates, 'presentations': presentations, 'elapsed_seconds': time.monotonic()-tick,
              'history': history, 'seconds_per_update': float(np.mean(timings)) if timings else None}
    if out:
        save_checkpoint(Path(out)/'encoder_pretrained.pt', source.primary.encoder, None,
            {'source': config.get('phase_source', config['auxiliary_cache']), 'seed': seed, 'test_labels_used': False})
        atomic_json(Path(out)/'pretrain_report.json', result)
    return result


def admission(config, primary, aux, aux_scaler):
    timing = {}
    for arm, arrays, scaler in [('gosai', primary['train'], LabelScaler().fit(primary['train']['y'], primary['train']['mask'])),
                                 ('sharpr', aux, aux_scaler)]:
        source, _ = load_source(config)
        r = pretrain(config, source, arrays, scaler, 25, 11, profile=True)
        timing[arm] = r['seconds_per_update']
        del source
    source, scaler = load_source(config)
    examples = iter(make_loader(primary['validation'], scaler, batch_size=128))
    times = []
    with torch.no_grad():
        for i in range(15):
            batch = move_batch(next(examples), torch.device('cuda:0'))
            torch.cuda.synchronize()
            tick = time.monotonic()
            forward_batch(source, batch)
            torch.cuda.synchronize()
            if i >= 5:
                times.append(time.monotonic()-tick)
    extraction = (len(primary['train']['y'])+len(primary['validation']['y']))/128*np.mean(times)*1.35+10
    for epochs in [2, 1]:
        updates = math.ceil(len(aux['y'])/128)*epochs
        costs = {k: updates*v*1.35+10 for k, v in timing.items()}
        projected = 3*(extraction+65)+sum(costs.values())+extraction+65+max(costs.values())+140
        if projected < 1750:
            return {'status': 'PASS', 'auxiliary_epochs': epochs, 'pretrain_updates': updates,
                'readout_epochs': 16, 'pretrain_estimates': costs, 'feature_extraction_estimate': extraction,
                'projected_with_conditional_confirmation': projected, 'timing_only_selection': True}
    raise ValueError('complete matched pilot cannot fit1800s cap')


def train_arm(config, arm, seed, admitted, arrays, aux, aux_scaler, out):
    out = Path(out)
    out.mkdir(exist_ok=False)
    tick = time.monotonic()
    source, scaler = load_source(config)
    before = {k: v.detach().cpu().clone() for k, v in source.primary.encoder.state_dict().items()}
    if arm != 'none':
        inputs, target_scaler = (aux, aux_scaler) if arm == 'sharpr' else (arrays['train'], scaler)
        phase = pretrain(dict(config, phase_source=arm), source, inputs, target_scaler, admitted['pretrain_updates'], seed, out=out)
    else:
        phase = {'updates': 0, 'presentations': 0}
    encoder_changed = any(not torch.equal(before[k], v.detach().cpu()) for k, v in source.primary.encoder.state_dict().items())
    if encoder_changed != (arm != 'none'):
        raise ValueError('encoder mutation/freeze check failed')
    del before
    data = {}
    for split in ['train', 'validation']:
        raw = extract(source, arrays[split], scaler, torch.device('cuda:0'), config['deadline'])
        x = raw['features'][:, :144].contiguous()
        with torch.no_grad():
            base = torch.cat([source.primary.head(h).squeeze(-1) for h in x.split(4096)])
        data[split] = {'x': x, 'base': base, 'y': raw['y']}
    source.requires_grad_(False)
    head = source.residual.requires_grad_(True)
    optimizer = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=.01)

    def validation():
        with torch.no_grad():
            mu = torch.cat([data['validation']['base'][i:i+4096]+head(data['validation']['x'][i:i+4096])
                            for i in range(0, len(data['validation']['y']), 4096)])
        return score(mu, data['validation']['y']), mu.cpu().numpy()

    initial, best_mu = validation()
    if arm == 'none' and abs(initial['mae']-config['baseline_mae']) > 1e-6:
        raise ValueError('current best baseline parity failed')
    best, best_epoch, history = copy.deepcopy(initial), 0, []
    meta = {'model_family': 'sharpr_functional_transfer_v1', 'mode': arm, 'seed': seed,
        'param_count': 1819506, 'scaler': scaler.state_dict(), 'test_labels_used': False,
        'generic_fit_resume_supported': False, 'source_checkpoint_sha256': config['initialization_sha256'],
        'auxiliary_data_sha256': config['auxiliary_data_sha256'], 'precision': 'FP32',
        'scope': 'warm-start sequential functional transfer and frozen readout refit; not from-scratch pretraining'}
    save_checkpoint(out/'candidate.pt', source, None, meta | {'validation': best, 'epoch': 0})
    n = len(data['train']['y'])
    generator = torch.Generator().manual_seed(seed)
    batches, step = math.ceil(n/128), 0
    for epoch in range(admitted['readout_epochs']):
        order = torch.randperm(n, generator=generator).to('cuda:0')
        for ids in order.split(128):
            if step % 256 == 0 and time.monotonic() >= config['deadline']:
                raise TimeoutError('transfer readout budget exhausted')
            optimizer.param_groups[0]['lr'] = 3e-4*.5*(1+math.cos(math.pi*step/(admitted['readout_epochs']*batches-1)))
            optimizer.zero_grad(set_to_none=True)
            mu = data['train']['base'][ids]+head(data['train']['x'][ids])
            loss = (mu-data['train']['y'][ids]).abs().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            step += 1
        metric, mu = validation()
        history.append({'epoch': epoch+1, **metric})
        if metric['mae'] < best['mae']:
            best, best_epoch, best_mu = metric, epoch+1, mu
            save_checkpoint(out/'candidate.pt', source, None, meta | {'validation': best, 'epoch': best_epoch})
        print(json.dumps({'arm': arm, 'seed': seed, **history[-1]}), flush=True)
        atomic_json(out/'readout_progress.json', {'history': history, 'best': best})
    load_checkpoint(out/'candidate.pt', source, map_location='cuda:0')
    sample = {k: v[:128] for k, v in arrays['validation'].items()}
    actual, _, _, _ = predict(source.eval(), sample, scaler, torch.device('cuda:0'), 128)
    difference = float(np.max(np.abs(actual.numpy()-best_mu[:128])))
    if difference > 3e-6:
        raise ValueError('cached versus actualDNA export parity failed')
    report = {'status': 'completed', 'arm': arm, 'seed': seed, 'initial_after_pretrain': initial, 'best': best,
        'best_epoch': best_epoch, 'readout_history': history, 'encoder_changed': encoder_changed,
        'pretrain': phase, 'head_updates': step, 'candidate_sha256': sha256_file(out/'candidate.pt'),
        'export_max_difference': difference, 'elapsed_seconds': time.monotonic()-tick, 'test_opened': False}
    atomic_json(out/'report.json', report)
    np.savez_compressed(out/'validation_predictions.npz', mu=best_mu)
    return report, best_mu


def guard(candidate, baseline):
    a, b = candidate['strata_mae'], baseline['strata_mae']
    return (candidate['mae'] <= baseline['mae']*.995
        and all(c <= s*1.01 for c, s in zip(candidate['per_cell_mae'], baseline['per_cell_mae'], strict=True))
        and a['weak'] <= b['weak']*1.005 and a['moderate'] <= b['moderate']*1.005
        and a['strong'] <= b['strong']*.99)


def select(reports, baseline):
    if (guard(reports['sharpr']['best'], baseline)
            and reports['sharpr']['best']['mae'] <= min(reports['none']['best']['mae'], reports['gosai']['best']['mae'])*.995):
        return 'sharpr'
    eligible = [k for k in ['none', 'gosai'] if guard(reports[k]['best'], baseline)]
    return min(eligible, key=lambda k: reports[k]['best']['mae']) if eligible else None


def run(config, root):
    root = Path(root)
    tick = time.monotonic()
    config = dict(config) | {'deadline': tick+1750}
    _, arrays = load_author_cache(config['primary_cache'])
    aux, aux_scaler, aux_manifest = load_auxiliary(config)
    admitted = admission(config, arrays, aux, aux_scaler)
    atomic_json(root/'admission.json', admitted)
    reports, predictions = {}, {}
    for arm in ['none', 'gosai', 'sharpr']:
        atomic_json(root/'progress.json', {'phase': arm, 'test_opened': False})
        reports[arm], predictions[arm] = train_arm(config, arm, 11, admitted, arrays, aux, aux_scaler, root/arm)
    baseline = reports['none']['initial_after_pretrain']
    winner = select(reports, baseline)
    groups, y = np.asarray(arrays['validation']['locus_group']), np.asarray(arrays['validation']['y'], dtype=np.float32)
    if winner:
        original = np.load('artifacts/reg_readout_probe_v1/validation_predictions.npz')
        if not np.array_equal(original['y'], y) or not np.array_equal(original['locus_group'], groups):
            raise ValueError('baseline validation identity changed')
        ci = ci_delta(predictions[winner]-y, original['summary']-y, groups)
        if ci[1] >= 0:
            winner = None
    else:
        ci = None
    selection = {'status': 'PASS' if winner else 'NO_GO', 'winner': winner, 'baseline': baseline,
        'results': {k: r['best'] for k, r in reports.items()}, 'descriptive_delta_MAE_CI95_vs_initial_source': ci,
        'test_opened': False, 'auxiliary_train_rows': len(aux['y']), 'auxiliary_loci': aux_manifest['split_locus_components']['train']}
    atomic_json(root/'selection.json', selection)
    if winner:
        result, _ = train_arm(config, winner, 23, admitted, arrays, aux, aux_scaler, root/'confirmation')
        passed = guard(result['best'], baseline)
        if winner == 'sharpr':
            passed = passed and result['best']['mae'] <= min(r['best']['mae'] for k, r in reports.items() if k != 'sharpr')*.995
        result['promotion'] = 'PASS' if passed else 'NO_GO'
        atomic_json(root/'confirmation/report.json', result)
        if passed:
            from minimol.training.reg_selective_finish import evaluate
            evaluation_config = dict(config) | {'cache': config['primary_cache']}
            comparison = evaluate(evaluation_config, root)
        else:
            comparison = {'status': 'NO_GO', 'test_opened': False, 'reason': 'confirmation failed'}
    else:
        atomic_json(root/'confirmation/report.json', {'status': 'NOT_RUN', 'promotion': 'NO_GO'})
        comparison = {'status': 'NO_GO', 'test_opened': False, 'reason': 'no source/control/activity gate winner'}
    comparison.update(selection=selection, elapsed_seconds=time.monotonic()-tick,
        scope='warm-start representation transfer pilot; same published source; not broad from-scratch pretraining')
    atomic_json(root/'comparison.json', comparison)
    return comparison
