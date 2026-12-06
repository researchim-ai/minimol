"""Fixed-seed regression confirmation; preserves all frozen v1 runtimes and defaults."""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from minimol import research_regression as frozen
from minimol.hub.assembly import molecule
from minimol.hub.core import cache_destination, digest, read_json, write_json
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file


def prepare(base):
    _, stats, report = frozen.runtime(base)
    config, bundle, dataset, task = frozen.preflight(Path(base)/'experiment.json')
    if report['experiment_identity'] != digest(config.model_dump()) or report['bundle_identity'] != bundle['identity']:
        raise ValueError('base experiment/report identity mismatch')
    frames = [pd.read_parquet(Path(dataset.assembly)/f'{s}.parquet') for s in ['train', 'validation']]
    t, v = frames
    bits, descriptors = frozen.raw_features(t, dataset.modality)
    x, refitted = frozen.scale_features(bits, descriptors)
    y = t.value.to_numpy(float)
    mean, scale = float(y.mean()), max(float(y.std()), 1e-6)
    if refitted != stats['features'] or stats['target'] != dict(mean=mean, scale=scale):
        raise ValueError('normalization must match original TRAIN-only statistics')
    vx, _ = frozen.scale_features(*frozen.raw_features(v, dataset.modality), stats['features'])
    saved = pd.read_parquet(Path(base)/'validation_predictions.parquet')
    if not np.array_equal(saved.record_id, v.record_id) or not np.array_equal(saved.target, v.value):
        raise ValueError('exact same validation records/targets required')
    return config, bundle, report, stats, t, v, torch.tensor(x.toarray()), torch.tensor(vx.toarray()), saved


def fit_seed(x, target, vx, vy, mean, scale, config, seed):
    """Same update/epoch-selection recipe as v1; independent seed, no other changes."""
    if seed not in {11, 29, 47}:
        raise ValueError('only predeclared seeds11/29/47 supported')
    torch.manual_seed(seed)
    model = frozen.network(x.shape[1])
    initial = copy.deepcopy(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=.01)
    generator = torch.Generator().manual_seed(seed)
    best, best_score, best_epoch, stale, history = None, None, 0, 0, []
    partial_batches, stop = 0, 'max_epochs'
    started = time.monotonic()
    for _ in range(config.epochs):
        model.train()
        order = torch.randperm(len(x), generator=generator)
        losses, interrupted = [], False
        for batch in order.split(config.batch_size):
            if time.monotonic()-started >= config.seconds:
                interrupted = True
                break
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.smooth_l1_loss(model(x[batch]).squeeze(1), target[batch], beta=1.)
            if not torch.isfinite(loss):
                raise ValueError('nonfinite regression loss')
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), 1.)
            if not torch.isfinite(norm):
                raise ValueError('nonfinite regression gradient')
            optimizer.step()
            losses.append(float(loss.detach()))
        if interrupted:
            partial_batches, stop = len(losses), 'walltime'
            break
        p = frozen.values(model, vx, mean, scale)
        metrics = frozen.metrics(vy, p)
        history.append(dict(epoch=len(history)+1, train_loss=float(np.mean(losses)), validation=metrics))
        key = metrics['mae'], metrics['rmse']
        if best_score is None or key < best_score:
            best, best_score, best_epoch, stale = copy.deepcopy(model.state_dict()), key, len(history), 0
        else:
            stale += 1
        if len(history) >= 10 and stale >= 8:
            stop = 'patience'
            break
    if best is None or all(torch.equal(initial[k], value) for k, value in best.items()):
        raise ValueError('a changed model and at least one full epoch required')
    model.load_state_dict(best)
    return model, dict(history=history, best_epoch=best_epoch, completed_epochs=len(history),
                       partial_epoch_batches_discarded=partial_batches, stop=stop, training_seconds=time.monotonic()-started)


def train_seed(base, out, seed):
    torch.set_num_threads(2)
    if seed not in {29, 47}:
        raise ValueError('seed11 is reused; only two new fits29/47 allowed')
    out = cache_destination(out, 'artifacts')
    config, bundle, ref, stats, t, v, x, vx, controls = prepare(base)
    mean, scale = stats['target']['mean'], stats['target']['scale']
    target = torch.tensor((t.value.to_numpy(float)-mean)/scale, dtype=torch.float32)
    model, trace = fit_seed(x, target, vx, v.value.to_numpy(float), mean, scale, config, seed)
    pred = frozen.values(model, vx, mean, scale)
    out.mkdir(parents=True)
    torch.save(dict(model=model.state_dict(), input_width=x.shape[1]), out/'model.pt')
    controls = controls.copy()
    controls['prediction'] = pred
    controls.to_parquet(out/'validation_predictions.parquet', index=False)
    report = dict(schema='minimol_neural_regression_seed_v2', status='COMPLETED_FIXED_RECIPE_SEED',
                  seed=seed, base=str(Path(base).resolve()), base_report_sha256=sha256_file(Path(base)/'report.json'),
                  bundle_identity=bundle['identity'], assembly_identity=ref['assembly_identity'],
                  parameters=sum(p.numel() for p in model.parameters()), modality=ref['modality'], units=ref['units'],
                  context=ref['context'], input_field=ref['input_field'], metrics=frozen.metrics(v.value.to_numpy(float), pred),
                  controls=ref['controls'], train_rows=len(t), validation_rows=len(v), **trace,
                  code_sha256=sha256_file(__file__), frozen_runtime_sha256=sha256_file(frozen.__file__),
                  test_labels_read=False, device='cpu', publication=False,
                  files={p.name: sha256_file(p) for p in out.iterdir()},
                  scope='same development split,checkpoint selection used validation; not independent test or best-seed selection')
    write_json(out/'report.json', report)
    return report


def runtime(run):
    root = Path(run).resolve()
    report = read_json(root/'report.json')
    if (report.get('schema') != 'minimol_neural_regression_seed_v2' or report['code_sha256'] != sha256_file(__file__)
            or report['frozen_runtime_sha256'] != sha256_file(frozen.__file__)):
        raise ValueError('series runtime changed')
    for name, sha in report['files'].items():
        path = (root/name).resolve()
        if not path.is_relative_to(root) or sha256_file(path) != sha:
            raise ValueError('seed model artifact changed')
    if sha256_file(Path(report['base'])/'report.json') != report['base_report_sha256']:
        raise ValueError('original model report changed')
    _, stats, base = frozen.runtime(report['base'])
    blob = torch.load(root/'model.pt', map_location='cpu', weights_only=True)
    model = frozen.network(blob['input_width'])
    model.load_state_dict(blob['model'])
    model.eval()
    return model, stats, report, base


def predict(run, records):
    if not records:
        raise ValueError('nonempty inputs required')
    model, stats, report, base = runtime(run)
    rows = []
    for row in records:
        for key in ['assay_id', 'target_id', 'chemistry', 'cell', 'cds_context']:
            expected = base['context'].get(key, [])
            if expected and row.get(key) not in expected:
                raise ValueError('explicit matched assay/target/context required')
        value = row[base['input_field']]
        if base['modality'] == 'molecule':
            value = molecule(value)[0]
        rows.append(dict(row, **{base['input_field']: value}))
    x, _ = frozen.scale_features(*frozen.raw_features(pd.DataFrame(rows), base['modality']), stats['features'])
    values = frozen.values(model, torch.tensor(x.toarray()), stats['target']['mean'], stats['target']['scale'])
    return [dict(id=str(row.get('id', i)), prediction=float(p), seed=report['seed'], units=base['units'],
                 endpoint=base['source']['endpoint'], kind='model_prediction_not_measurement')
            for i, (row, p) in enumerate(zip(records, values, strict=True))]


def verify_seed(run):
    model, stats, report, _ = runtime(run)
    _, _, _, _, _, v, _, vx, _ = prepare(report['base'])
    p = frozen.values(model, vx, stats['target']['mean'], stats['target']['scale'])
    saved = pd.read_parquet(Path(run)/'validation_predictions.parquet')
    if not np.array_equal(saved.record_id, v.record_id) or not np.allclose(p, saved.prediction, atol=1e-7, rtol=0):
        raise ValueError('seed native reload differs')
    if frozen.metrics(v.value.to_numpy(float), p) != report['metrics']:
        raise ValueError('seed metrics differ from predictions')
    return dict(status='VERIFIED_NATIVE_SEED', seed=report['seed'], rows=len(v))


def summarize(reports):
    if len(reports) != 3:
        raise ValueError('three fixed seed reports required')
    result = {}
    for key in ['mae', 'rmse', 'spearman']:
        values = [r['metrics'][key] for r in reports]
        valid = all(v is not None and np.isfinite(v) for v in values)
        result[key] = dict(values=values, mean=float(np.mean(values)) if valid else None,
                           sample_std=float(np.std(values, ddof=1)) if valid else None,
                           defined_seeds=int(sum(v is not None and np.isfinite(v) for v in values)))
    return result


def suite(protocol_path, out):
    protocol = read_json(protocol_path)
    if (protocol.get('schema') != 'minimol_regression_stability_protocol_v1' or protocol['seeds'] != [11, 29, 47]
            or protocol['new_network_fits'] != 2*len(protocol['tasks']) or not protocol['reuse_seed11']
            or not 1 <= len(protocol['tasks']) <= 3 or protocol['automatic_retry_or_sweep']
            or protocol['gpu'] or protocol['test_access'] or protocol['publication']):
        raise ValueError('fixed train-only-budget/no-test/no-publication protocol required')
    paths = [workspace_path(p, 'artifacts') for p in protocol['tasks'].values()]
    if len(set(paths)) != len(paths):
        raise ValueError('distinct task bases required')
    out = cache_destination(out, 'artifacts')
    out.mkdir(parents=True)
    write_json(out/'protocol.json', protocol)
    results = {}
    for name, relative_base in protocol['tasks'].items():
        if not name or Path(name).name != name or name in {'.', '..'}:
            raise ValueError('safe task name required')
        base = workspace_path(relative_base, 'artifacts')
        frozen.verify(base)
        reports = [read_json(base/'report.json')]
        model_paths = [str(base)]
        for seed in [29, 47]:
            path = out/name/f'seed{seed}'
            reports.append(train_seed(base, path, seed))
            verify_seed(path)
            model_paths.append(str(path.resolve()))
        results[name] = dict(models=model_paths, report_sha256=[sha256_file(Path(p)/'report.json') for p in model_paths],
                             statistics=summarize(reports), ridge=reports[0]['controls']['ridge'],
                             all_three_beat_ridge_mae=all(r['metrics']['mae'] < reports[0]['controls']['ridge']['mae'] for r in reports),
                             default_seed=11, default_model=str(base), best_seed_selected=False,
                             parameters_per_model=reports[0]['parameters'])
        write_json(out/name/'series_card.json', results[name] | dict(status='REPEATED_DEVELOPMENT_EVALUATION',
                   scope='same split,3initializations;sample std is not independent-data CI;no ensemble or promotion'))
    report = dict(schema='minimol_regression_stability_v1', status='COMPLETED_FIXED_SEED_CONFIRMATION',
                  seeds=[11, 29, 47], tasks=results, new_network_fits=2*len(results), seed11_refit=False,
                  protocol_identity=digest(protocol), code_sha256=sha256_file(__file__),
                  frozen_runtime_sha256=sha256_file(frozen.__file__),
                  files={str(p.relative_to(out)): sha256_file(p) for p in out.rglob('*') if p.is_file()},
                  default_models_changed=False, ensemble=False, test_labels_read=False, publication=False,
                  scope='development checkpoint selection; no claim of independent test,SOTA or complete robustness')
    write_json(out/'report.json', report)
    return report


def verify_suite(path):
    root = Path(path).resolve()
    report = read_json(root/'report.json')
    if (report.get('schema') != 'minimol_regression_stability_v1' or report['code_sha256'] != sha256_file(__file__)
            or report['frozen_runtime_sha256'] != sha256_file(frozen.__file__)):
        raise ValueError('series confirmation runtime changed')
    for name, sha in report['files'].items():
        p = (root/name).resolve()
        if not p.is_relative_to(root) or sha256_file(p) != sha:
            raise ValueError('series confirmation files changed')
    if digest(read_json(root/'protocol.json')) != report['protocol_identity']:
        raise ValueError('confirmation protocol changed')
    for task in report['tasks'].values():
        records = []
        for index, (model, sha) in enumerate(zip(task['models'], task['report_sha256'], strict=True)):
            if sha256_file(Path(model)/'report.json') != sha:
                raise ValueError('series model report changed')
            frozen.verify(model) if index == 0 else verify_seed(model)
            records.append(read_json(Path(model)/'report.json'))
        if summarize(records) != task['statistics']:
            raise ValueError('series aggregate metrics changed')
    return dict(status='VERIFIED_ALL_SEEDS_AND_AGGREGATES', tasks=len(report['tasks']), seeds=3)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    run = sub.add_parser('run')
    run.add_argument('protocol')
    run.add_argument('--out', required=True)
    check = sub.add_parser('verify')
    check.add_argument('suite')
    args = parser.parse_args(argv)
    try:
        result = suite(args.protocol, args.out) if args.command == 'run' else verify_suite(args.suite)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f'research-series: {error}\n')


if __name__ == '__main__':
    main()
