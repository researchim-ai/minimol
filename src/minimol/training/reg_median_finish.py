"""Train-only LAD intercept fit, folded into the existing residual output bias."""
import json
import time
from pathlib import Path

import numpy as np
import torch

from minimol.data.normalize import LabelScaler
from minimol.tracking import sha256_file
from minimol.training.checkpoint import load_checkpoint, save_checkpoint
from minimol.training.decision_workflow import atomic_json
from minimol.training.reg_activity_corrector import extract, score
from minimol.training.reg_array_train import predict
from minimol.training.reg_author_split_data import load_author_cache
from minimol.training.reg_functional_transfer import guard
from minimol.training.reg_head_alignment import AlignedReadout, fit
from minimol.training.reg_selective_finish import ci_delta


def fit_intercept(mu, y, mask):
    mu, y, mask = np.asarray(mu, dtype=np.float64), np.asarray(y, dtype=np.float64), np.asarray(mask, dtype=bool)
    if mu.shape != y.shape or mask.shape != y.shape or y.ndim != 2 or y.shape[1] != 3:
        raise ValueError('matching three-context train predictions required')
    if not mask.any(0).all() or not np.isfinite(mu[mask]).all() or not np.isfinite(y[mask]).all():
        raise ValueError('finite observed training targets required')
    return np.array([np.median((y-mu)[mask[:, i], i]) for i in range(3)], dtype=np.float32)


def fold_intercept(model, bias):
    with torch.no_grad():
        value = torch.as_tensor(bias, device=model.residual[-1].bias.device,
                                dtype=model.residual[-1].bias.dtype)
        if value.shape != (3,) or not bool(torch.isfinite(value).all()):
            raise ValueError('three finite shifts required')
        model.residual[-1].bias.add_(value)


def source(entry):
    if sha256_file(entry['checkpoint']) != entry['sha256']:
        raise ValueError('fixed source changed')
    model = AlignedReadout('both').to('cuda:0').requires_grad_(False).eval()
    blob = load_checkpoint(entry['checkpoint'], model)
    if blob['metadata']['test_labels_used'] is not False:
        raise ValueError('train-only checkpoint required')
    return model, LabelScaler().load_state_dict(blob['metadata']['scaler'])


def apply(model, scaler, train_mu, val_mu, arrays, out, mode, seed):
    out = Path(out)
    out.mkdir(exist_ok=True)
    bias = fit_intercept(train_mu, arrays['train']['y'], arrays['train']['mask'])
    fold_intercept(model, bias)
    # Match actual float32 inference addition; verify the folded output on real DNA.
    corrected = np.asarray(val_mu, dtype=np.float32)+bias
    sample = {k: v[:128] for k, v in arrays['validation'].items()}
    actual, _, _, _ = predict(model, sample, scaler, torch.device('cuda:0'), 128)
    difference = float(np.max(np.abs(actual.numpy()-corrected[:128])))
    if difference > 3e-6:
        raise ValueError('folded intercept export mismatch')
    metric = score(torch.tensor(corrected), torch.tensor(np.asarray(arrays['validation']['y']), dtype=torch.float32))
    save_checkpoint(out/'candidate.pt', model, None, {'model_family': 'train_median_intercept_v1',
        'mode': mode, 'seed': seed, 'scaler': scaler.state_dict(), 'test_labels_used': False,
        'bias_fit_split': 'train', 'offsets': bias.tolist(), 'param_count': 1819506})
    np.savez_compressed(out/'validation_predictions.npz', mu=corrected)
    report = {'status': 'completed', 'best': metric, 'offsets': bias.tolist(), 'seed': seed,
        'mode': mode, 'train_fit_rows': len(train_mu), 'bias_fit_split': 'train',
        'candidate_sha256': sha256_file(out/'candidate.pt'), 'export_max_difference': difference,
        'parameters': sum(p.numel() for p in model.parameters()), 'test_opened': False}
    atomic_json(out/'report.json', report)
    return report, corrected


def eligible(candidate, control, original, ci_source, ci_control):
    return (guard(candidate, original) and candidate['mae'] <= control['mae']
            and ci_source[1] < 0 and ci_control[1] < 0)


def run(config, root, deadline):
    root = Path(root)
    tick = time.monotonic()
    _, arrays = load_author_cache(config['cache'])
    reports, predictions, aligned_features = {}, {}, {}
    for mode in ['control', 'calibrated']:
        model, scaler = source(config['sources'][mode])
        if mode == 'calibrated':
            # These features also support the conditional independent head-shuffle refit.
            mus = {}
            for split in ['train', 'validation']:
                raw = extract(model, arrays[split], scaler, torch.device('cuda:0'), deadline)
                aligned_features[split] = {'x': raw['features'][:, :144], 'y': raw['y']}
                mus[split] = raw['features'][:, -3:].cpu().numpy()
        else:
            mus = {}
            for split in ['train', 'validation']:
                if time.monotonic() >= deadline:
                    raise TimeoutError('calibration budget exhausted')
                mu, _, _, _ = predict(model, arrays[split], scaler, torch.device('cuda:0'), 128)
                mus[split] = mu.numpy()
        reports[mode], predictions[mode] = apply(model, scaler, mus['train'], mus['validation'], arrays,
            root/mode, mode, 11)
        print(json.dumps({'phase': mode, **reports[mode]}), flush=True)
    old = np.load('artifacts/reg_readout_probe_v1/validation_predictions.npz')
    y = np.asarray(arrays['validation']['y'], dtype=np.float32)
    groups = arrays['validation']['locus_group']
    if not np.array_equal(y, old['y']) or not np.array_equal(groups, old['locus_group']):
        raise ValueError('baseline alignment changed')
    original = score(torch.tensor(old['summary']), torch.tensor(y))
    cis = {'source': ci_delta(predictions['calibrated']-y, old['summary']-y, groups),
        'control': ci_delta(predictions['calibrated']-y, predictions['control']-y, groups)}
    passed = eligible(reports['calibrated']['best'], reports['control']['best'], original, cis['source'], cis['control'])
    selection = {'status': 'PASS' if passed else 'NO_GO', 'winner': 'calibrated' if passed else None,
        'results': reports, 'original': original, 'descriptive_delta_MAE_CI95': cis, 'test_opened': False}
    atomic_json(root/'selection.json', selection)
    if passed:
        align_config = json.loads(Path(config['head_confirmation_config']).read_text())
        fit(align_config, aligned_features, 'both', 23, root/'confirmation_raw', deadline)
        model, scaler = source({'checkpoint': str(root/'confirmation_raw/candidate.pt'),
            'sha256': sha256_file(root/'confirmation_raw/candidate.pt')})
        mus = {}
        for split, data in aligned_features.items():
            with torch.no_grad():
                mus[split] = torch.cat([model.from_features(x) for x in data['x'].split(4096)]).cpu().numpy()
        report, _ = apply(model, scaler, mus['train'], mus['validation'], arrays, root/'confirmation', 'calibrated', 23)
        report['promotion'] = ('PASS' if guard(report['best'], original)
            and report['best']['mae'] <= reports['control']['best']['mae'] else 'NO_GO')
        atomic_json(root/'confirmation/report.json', report)
        if report['promotion'] == 'PASS':
            from minimol.training.reg_selective_finish import evaluate
            result = evaluate(config, root)
        else:
            result = {'status': 'NO_GO', 'reason': 'head-shuffle confirmation failed', 'test_opened': False}
    else:
        atomic_json(root/'confirmation/report.json', {'status': 'NOT_RUN', 'promotion': 'NO_GO'})
        result = {'status': 'NO_GO', 'reason': 'fixed quality or calibrated-control gate failed', 'test_opened': False}
    result.update(selection=selection, elapsed_seconds=time.monotonic()-tick,
        scope='train-only intercept fit; shared encoder, head-shuffle confirmation conditional; known public test')
    atomic_json(root/'comparison.json', result)
    return result
