"""Matched target end-to-end refinement with and without prior SHARPR transfer."""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from minimol.data.normalize import LabelScaler
from minimol.seeding import set_seed
from minimol.tracking import sha256_file
from minimol.training.checkpoint import load_checkpoint, save_checkpoint
from minimol.training.decision_workflow import atomic_json
from minimol.training.loop import move_batch
from minimol.training.reg_activity_corrector import score
from minimol.training.reg_array_train import predict
from minimol.training.reg_author_split_data import load_author_cache
from minimol.training.reg_functional_transfer import guard
from minimol.training.reg_joint_functional import validate
from minimol.training.reg_length_train import grouped_loader
from minimol.training.reg_mae_refine import EMAReg
from minimol.training.reg_selective_finish import SelectiveReadout, ci_delta, step


class FullPointReg(SelectiveReadout):
    def __init__(self):
        super().__init__(mode='control')
        self.primary.encoder.requires_grad_(True)
        self.primary.head.requires_grad_(True)
        self.primary.scale_head.requires_grad_(False)


def initialize(config, arm, seed):
    set_seed(seed)
    entry = config['sources'][arm]
    if sha256_file(entry['checkpoint']) != entry['sha256']:
        raise ValueError('initialization checkpoint changed')
    student = FullPointReg()
    blob = load_checkpoint(entry['checkpoint'], student)
    if blob['metadata']['test_labels_used'] is not False:
        raise ValueError('train-only source required')
    scaler = LabelScaler().load_state_dict(blob['metadata']['scaler'])
    optimizer = torch.optim.AdamW([
        {'params': student.primary.encoder.parameters(), 'lr': 3e-6, 'initial_lr': 3e-6},
        {'params': [*student.primary.head.parameters(), *student.residual.parameters()], 'lr': 3e-5, 'initial_lr': 3e-5}],
        weight_decay=.01)
    return EMAReg(student, decay=.999).to('cuda:0'), optimizer, scaler


def measure(model, arrays, scaler):
    _, mu = validate(model, arrays, scaler, torch.device('cuda:0'))
    return score(torch.from_numpy(mu), torch.tensor(np.asarray(arrays['y']), dtype=torch.float32)), mu


def profile(config, arrays, deadline):
    timings = {}
    for arm in ['none', 'sharpr']:
        model, optimizer, scaler = initialize(config, arm, 11)
        loader = grouped_loader(arrays['train'], scaler, batch_size=128, shuffle=True, seed=11)
        samples = []
        for i, batch in enumerate(loader):
            batch = move_batch(batch, torch.device('cuda:0'))
            torch.cuda.synchronize()
            tick = time.monotonic()
            step(model, optimizer, batch, 0.)
            torch.cuda.synchronize()
            if i >= 5:
                samples.append(time.monotonic()-tick)
            if i == 24:
                break
        timings[arm] = float(np.mean(samples))
        if arm == 'none':
            tick = time.monotonic()
            measure(model.average, arrays['validation'], scaler)
            validation_seconds = time.monotonic()-tick
        del model, optimizer
        torch.cuda.empty_cache()
    for epochs in [2, 1]:
        costs = {k: (value*len(loader)*epochs+validation_seconds*(2*epochs+2))*1.2+15
                 for k, value in timings.items()}
        total = sum(costs.values())+max(costs.values())+90
        if total < deadline-time.monotonic():
            return {'status': 'PASS', 'epochs': epochs, 'updates': epochs*len(loader),
                'validation_interval': math.ceil(len(loader)/2), 'costs_seconds': costs,
                'projected_total_with_confirmation': total, 'seconds_per_update': timings,
                'validation_seconds': validation_seconds, 'selection_uses_cost_only': True}
    raise ValueError('even one paired full epoch with confirmation cannot fit inherited budget')


def train(config, arrays, admitted, arm, seed, out, deadline):
    out = Path(out)
    out.mkdir(exist_ok=False)
    tick = time.monotonic()
    model, optimizer, scaler = initialize(config, arm, seed)
    initial, best_mu = measure(model.average, arrays['validation'], scaler)
    if abs(initial['mae']-config['sources'][arm]['validation_mae']) > 1e-6:
        raise ValueError('initial validation parity failed')
    best, best_step, history = dict(initial), 0, []
    meta = {'model_family': 'target_endtoend_v1', 'mode': arm, 'seed': seed,
        'scaler': scaler.state_dict(), 'source_checkpoint_sha256': config['sources'][arm]['sha256'],
        'test_labels_used': False, 'param_count': 1819506, 'epochs_budget': admitted['epochs'],
        'precision': 'FP32', 'ema_decay': .999, 'generic_fit_resume_supported': False,
        'trainable_scope': 'all encoder + original mean head + residual head; scale head frozen',
        'dropout_policy': 'primary eval/dropoutoff; GroupNorm unchanged',
        'encoder_lr': 3e-6, 'mean_head_lr': 3e-5, 'learner_sha256': sha256_file(__file__)}
    save_checkpoint(out/'candidate.pt', model.average, None, meta | {'validation': best, 'step': 0})
    loader = grouped_loader(arrays['train'], scaler, batch_size=128, shuffle=True, seed=seed)
    current, presentations = 0, 0
    encoder_before = model.student.primary.encoder.stem.conv.weight.detach().clone()
    scale_before = {k: v.detach().clone() for k, v in model.student.primary.scale_head.state_dict().items()}
    for epoch in range(admitted['epochs']):
        for batch in loader:
            if current % 256 == 0 and time.monotonic() >= deadline:
                raise TimeoutError('target full fine-tune budget exhausted')
            batch = move_batch(batch, torch.device('cuda:0'))
            loss = step(model, optimizer, batch, current/max(1, admitted['updates']-1))
            current += 1
            presentations += len(batch['x'])
            if current % admitted['validation_interval'] == 0 or current == admitted['updates']:
                metric, mu = measure(model.average, arrays['validation'], scaler)
                history.append({'epoch': epoch+1, 'step': current, 'loss_last_batch': loss, **metric})
                if metric['mae'] < best['mae']:
                    best, best_step, best_mu = metric, current, mu
                    save_checkpoint(out/'candidate.pt', model.average, None, meta | {'validation': best, 'step': current})
                print(json.dumps({'arm': arm, 'seed': seed, **history[-1]}), flush=True)
                atomic_json(out/'progress.json', {'history': history, 'best': best, 'updates_budget': admitted['updates']})
        save_checkpoint(out/'checkpoint_last.pt', model, optimizer, meta | {'step': current})
    if current != admitted['updates'] or torch.equal(encoder_before, model.student.primary.encoder.stem.conv.weight):
        raise ValueError('full encoder update/horizon check failed')
    if any(not torch.equal(v, model.student.primary.scale_head.state_dict()[k]) for k, v in scale_before.items()):
        raise ValueError('frozen scale-head weights changed')
    exported = FullPointReg().to('cuda:0').eval()
    load_checkpoint(out/'candidate.pt', exported, map_location='cuda:0')
    # Exported model gradients are irrelevant; inference runs under no_grad.
    sample = {k: v[:128] for k, v in arrays['validation'].items()}
    actual, _, _, _ = predict(exported, sample, scaler, torch.device('cuda:0'), 128)
    difference = float(np.max(np.abs(actual.numpy()-best_mu[:128])))
    if difference > 3e-6:
        raise ValueError('deployment export parity failed')
    result = {'status': 'completed', 'arm': arm, 'seed': seed, 'initial': initial, 'best': best,
        'best_step': best_step, 'updates': current, 'presentations': presentations, 'epochs': admitted['epochs'],
        'encoder_stem_updated': True, 'scale_head_weights_unchanged': True,
        'trainable_parameters': sum(p.numel() for p in model.student.parameters() if p.requires_grad),
        'history': history, 'export_max_difference': difference, 'candidate_sha256': sha256_file(out/'candidate.pt'),
        'elapsed_seconds': time.monotonic()-tick, 'test_opened': False}
    atomic_json(out/'report.json', result)
    np.savez_compressed(out/'validation_predictions.npz', mu=best_mu)
    return result, best_mu


def choose(none, sharpr, original, cis):
    if (guard(sharpr, original) and sharpr['mae'] <= none['mae']*.995
            and cis['sharpr_source'][1] < 0 and cis['sharpr_none'][1] < 0):
        return 'sharpr'
    if guard(none, original) and cis['none_source'][1] < 0:
        return 'none'
    return None


def run(config, root):
    root = Path(root)
    tick, deadline = time.monotonic(), time.monotonic()+1170
    _, arrays = load_author_cache(config['cache'])
    admitted = profile(config, arrays, deadline)
    atomic_json(root/'admission.json', admitted)
    reports, predictions = {}, {}
    for arm in ['none', 'sharpr']:
        reports[arm], predictions[arm] = train(config, arrays, admitted, arm, 11, root/arm, deadline)
    if reports['none']['presentations'] != reports['sharpr']['presentations']:
        raise ValueError('unmatched primary exposure')
    old = np.load('artifacts/reg_readout_probe_v1/validation_predictions.npz')
    y, groups = np.asarray(arrays['validation']['y'], dtype=np.float32), np.asarray(arrays['validation']['locus_group'])
    if not np.array_equal(y, old['y']) or not np.array_equal(groups, old['locus_group']):
        raise ValueError('source baseline identity changed')
    original = score(torch.tensor(old['summary']), torch.tensor(y))
    cis = {'none_source': ci_delta(predictions['none']-y, old['summary']-y, groups),
           'sharpr_source': ci_delta(predictions['sharpr']-y, old['summary']-y, groups),
           'sharpr_none': ci_delta(predictions['sharpr']-y, predictions['none']-y, groups)}
    winner = choose(reports['none']['best'], reports['sharpr']['best'], original, cis)
    selection = {'status': 'PASS' if winner else 'NO_GO', 'winner': winner, 'original_best': original,
        'none': reports['none']['best'], 'sharpr': reports['sharpr']['best'],
        'descriptive_delta_MAE_CI95': cis, 'test_opened': False}
    atomic_json(root/'selection.json', selection)
    if winner:
        confirmation, _ = train(config, arrays, admitted, winner, 23, root/'confirmation', deadline)
        passed = guard(confirmation['best'], original)
        if winner == 'sharpr':
            passed = passed and confirmation['best']['mae'] <= reports['none']['best']['mae']*.995
        confirmation['promotion'] = 'PASS' if passed else 'NO_GO'
        atomic_json(root/'confirmation/report.json', confirmation)
        if passed:
            from minimol.training.reg_selective_finish import evaluate
            result = evaluate(config, root)
        else:
            result = {'status': 'NO_GO', 'test_opened': False, 'reason': 'confirmation failed'}
    else:
        atomic_json(root/'confirmation/report.json', {'status': 'NOT_RUN', 'promotion': 'NO_GO'})
        result = {'status': 'NO_GO', 'test_opened': False, 'reason': 'no practical source/control/activity gain'}
    result.update(selection=selection, elapsed_seconds=time.monotonic()-tick,
        scope='short matched full-mean-path fine-tuning; original checkpoints shared across shuffle seeds')
    atomic_json(root/'comparison.json', result)
    return result
