"""Predeclared RNA encoder seed confirmation without changing the frozen v1 runtime."""
import argparse
import copy
import json
import time
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import torch
from pydantic import BaseModel, ConfigDict, Field
from torch import nn

from minimol import research_rna_encoder as frozen
from minimol import research_series
from minimol.hub.core import cache_destination, digest, read_json, write_json
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file


class Protocol(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    schema_version: Literal['minimol_rna_encoder_stability_protocol_v1']
    base: str
    base_report_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    seeds: tuple[Literal[11], Literal[29], Literal[47]] = (11, 29, 47)
    new_network_fits: Literal[2] = 2
    reuse_seed11: Literal[True] = True
    automatic_retry_or_sweep: Literal[False] = False
    test_access: Literal[False] = False
    gpu: Literal[False] = False
    publication: Literal[False] = False


def load_protocol(path):
    # JSON arrays become tuples only at this explicitly JSON boundary.
    return Protocol.model_validate_json(Path(path).read_text())


def dependencies():
    return frozen.dependencies() | {
        'research_rna_encoder.py': sha256_file(frozen.__file__),
        'research_series.py': sha256_file(research_series.__file__),
    }


def prepare(base):
    _, stats, report = frozen.runtime(base)
    config, _, reference, bundle, dataset, _ = frozen.preflight(Path(base)/'experiment.json')
    if (report['seed'] != 11 or report['experiment_identity'] != digest(config.model_dump())
            or report['bundle_identity'] != bundle['identity'] or report['completed_epochs'] != config.epochs
            or report['stop'] != 'max_epochs'):
        raise ValueError('complete original seed11 and exact experiment identity required')
    t, v = [pd.read_parquet(Path(dataset.assembly)/f'{s}.parquet') for s in ['train', 'validation']]
    y = t.value.to_numpy(float)
    mean, scale = float(y.mean()), max(float(y.std()), 1e-6)
    if stats != dict(mean=mean, scale=scale, fit_split='train'):
        raise ValueError('TRAIN-only normalization changed')
    controls = pd.read_parquet(Path(base)/'validation_predictions.parquet')
    if not np.array_equal(controls.record_id, v.record_id) or not np.array_equal(controls.target, v.value):
        raise ValueError('exact same validation records/targets required')
    target = torch.tensor((t.value.to_numpy(float)-mean)/scale, dtype=torch.float32)
    return config, stats, report, reference, t, v, frozen.encode(t.sequence), frozen.encode(v.sequence), target, controls


def fit_seed(x, target, vx, vy, stats, config, seed):
    """Numerically matches v1 for seed11; only initialization/shuffle seed differs."""
    if seed not in {11, 29, 47}:
        raise ValueError('only predeclared seeds11/29/47 supported')
    torch.manual_seed(seed)
    model = frozen.Encoder()
    initial = copy.deepcopy(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    generator = torch.Generator().manual_seed(seed)
    best, best_key, best_epoch, history = None, None, 0, []
    partial_batches, stop = 0, 'max_epochs'
    started = time.monotonic()
    for _ in range(config.epochs):
        model.train()
        losses, interrupted = [], False
        for batch in torch.randperm(len(x), generator=generator).split(config.batch_size):
            if time.monotonic()-started >= config.seconds:
                interrupted = True
                break
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.smooth_l1_loss(model(x[batch]), target[batch], beta=1.)
            if not torch.isfinite(loss):
                raise ValueError('nonfinite encoder loss')
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), 1.)
            if not torch.isfinite(norm):
                raise ValueError('nonfinite encoder gradient')
            optimizer.step()
            losses.append(float(loss.detach()))
        if interrupted:
            partial_batches, stop = len(losses), 'walltime'
            break
        pred = frozen.values(model, vx, stats['mean'], stats['scale'])
        metrics = frozen.reference_runtime.metrics(vy, pred)
        history.append(dict(epoch=len(history)+1, train_loss=float(np.mean(losses)), validation=metrics))
        key = metrics['mae'], metrics['rmse']
        if best_key is None or key < best_key:
            best, best_key, best_epoch = copy.deepcopy(model.state_dict()), key, len(history)
    elapsed = time.monotonic()-started
    if best is None or all(torch.equal(initial[k], value) for k, value in best.items()):
        raise ValueError('at least one changed complete encoder epoch required')
    model.load_state_dict(best)
    return model, dict(history=history, best_epoch=best_epoch, completed_epochs=len(history),
                       partial_epoch_batches_discarded=partial_batches, stop=stop, training_seconds=elapsed)


def train_seed(base, out, seed):
    if seed not in {29, 47}:
        raise ValueError('seed11 reused; only two new fits29/47 allowed')
    torch.set_num_threads(2)
    out = cache_destination(out, 'artifacts')
    config, stats, ref, _, t, v, x, vx, target, controls = prepare(base)
    model, trace = fit_seed(x, target, vx, v.value.to_numpy(float), stats, config, seed)
    pred = frozen.values(model, vx, stats['mean'], stats['scale'])
    out.mkdir(parents=True)
    torch.save(model.state_dict(), out/'model.pt')
    write_json(out/'normalization.json', stats)
    controls['prediction'] = pred
    controls.to_parquet(out/'validation_predictions.parquet', index=False)
    report = dict(schema='minimol_rna_sequence_encoder_seed_v2', status='COMPLETED_FIXED_RECIPE_SEED',
                  seed=seed, base=str(Path(base).resolve()), base_report_sha256=sha256_file(Path(base)/'report.json'),
                  parameters=sum(p.numel() for p in model.parameters()), metrics=frozen.reference_runtime.metrics(v.value.to_numpy(float), pred),
                  controls=ref['controls'], bundle_identity=ref['bundle_identity'], assembly_identity=ref['assembly_identity'],
                  context=ref['context'], source=ref['source'], units=ref['units'], rights=ref['rights'],
                  train_rows=len(t), validation_rows=len(v), **trace,
                  code_sha256=sha256_file(__file__), dependencies=dependencies(),
                  files={p.name: sha256_file(p) for p in out.iterdir()},
                  test_labels_read=False, device='cpu', publication=False,
                  scope='same development split; validation checkpoint selection; no best-seed promotion or independent-test claim')
    write_json(out/'report.json', report)
    return report


def runtime(run):
    root = Path(run).resolve()
    report = read_json(root/'report.json')
    if (report.get('schema') != 'minimol_rna_sequence_encoder_seed_v2'
            or report['code_sha256'] != sha256_file(__file__) or report['dependencies'] != dependencies()):
        raise ValueError('RNA seed runtime changed')
    for name, sha in report['files'].items():
        p = (root/name).resolve()
        if not p.is_relative_to(root) or sha256_file(p) != sha:
            raise ValueError('RNA seed artifact changed')
    model = frozen.Encoder()
    model.load_state_dict(torch.load(root/'model.pt', map_location='cpu', weights_only=True))
    model.eval()
    return model, read_json(root/'normalization.json'), report


def predict(run, records):
    if not records:
        raise ValueError('nonempty RNA inputs required')
    model, stats, report = runtime(run)
    for row in records:
        for key in ['assay_id', 'chemistry', 'cell', 'cds_context']:
            if row.get(key) not in report['context'][key]:
                raise ValueError('explicit matched RNA assay/chemistry/cell/CDS required')
    values = frozen.values(model, frozen.encode([r['sequence'] for r in records]), stats['mean'], stats['scale'])
    return [dict(id=str(row.get('id', i)), prediction=float(p), seed=report['seed'], units=report['units'],
                 endpoint=report['source']['endpoint'], kind='model_prediction_not_measurement')
            for i, (row, p) in enumerate(zip(records, values, strict=True))]


def verify_seed(run):
    model, stats, report = runtime(run)
    if sha256_file(Path(report['base'])/'report.json') != report['base_report_sha256']:
        raise ValueError('original RNA report changed')
    _, original_stats, ref, _, _, v, _, vx, _, controls = prepare(report['base'])
    if stats != original_stats or report['bundle_identity'] != ref['bundle_identity']:
        raise ValueError('seed source/normalization differs')
    pred = frozen.values(model, vx, stats['mean'], stats['scale'])
    saved = pd.read_parquet(Path(run)/'validation_predictions.parquet')
    if (not np.array_equal(saved.record_id, v.record_id) or not np.array_equal(saved.target, v.value)
            or not np.allclose(pred, saved.prediction, atol=1e-7, rtol=0)):
        raise ValueError('RNA seed native reload differs')
    for column in ['mlp', 'ridge', 'constant']:
        if not np.array_equal(saved[column], controls[column]):
            raise ValueError('matched control predictions differ')
    if frozen.reference_runtime.metrics(v.value.to_numpy(float), pred) != report['metrics']:
        raise ValueError('RNA seed metric mismatch')
    return dict(status='VERIFIED_NATIVE_RNA_SEED', seed=report['seed'], rows=len(v))


def aggregate(reports):
    if [r['seed'] for r in reports] != [11, 29, 47]:
        raise ValueError('ordered seeds11/29/47 required')
    if any(r['parameters'] != 40065 or r['bundle_identity'] != reports[0]['bundle_identity']
           or r['controls'] != reports[0]['controls'] or r['completed_epochs'] != reports[0]['completed_epochs']
           or r['stop'] != 'max_epochs' for r in reports):
        raise ValueError('same architecture/data/complete epoch budget/controls required')
    return dict(statistics=research_series.summarize(reports), controls=reports[0]['controls'],
                all_three_beat_mlp_mae=all(r['metrics']['mae'] < r['controls']['mlp']['mae'] for r in reports),
                all_three_beat_ridge_mae=all(r['metrics']['mae'] < r['controls']['ridge']['mae'] for r in reports),
                parameters_per_model=40065, best_seed_selected=False, ensemble=False, default_seed=11)


def suite(protocol_path, out):
    protocol = load_protocol(protocol_path)
    base = workspace_path(protocol.base, 'artifacts')
    if sha256_file(base/'report.json') != protocol.base_report_sha256:
        raise ValueError('original RNA report changed')
    frozen.verify(base)
    prepare(base)
    out = cache_destination(out, 'artifacts')
    out.mkdir(parents=True)
    write_json(out/'protocol.json', protocol.model_dump(mode='json'))
    paths, reports = [base], [read_json(base/'report.json')]
    for seed in [29, 47]:
        path = out/f'seed{seed}'
        reports.append(train_seed(base, path, seed))
        verify_seed(path)
        paths.append(path.resolve())
    evidence = aggregate(reports)
    write_json(out/'series_card.json', evidence | dict(status='REPEATED_DEVELOPMENT_EVALUATION', seeds=[11, 29, 47],
               scope='same development,three initializations; sample std is not independent-data CI; no ensemble/promotion'))
    report = dict(schema='minimol_rna_encoder_stability_v1', status='COMPLETED_FIXED_SEED_CONFIRMATION',
                  models=[str(p) for p in paths], report_sha256=[sha256_file(p/'report.json') for p in paths],
                  protocol_identity=digest(protocol.model_dump(mode='json')), seeds=[11, 29, 47], **evidence,
                  new_network_fits=2, seed11_refit=False, default_models_changed=False,
                  code_sha256=sha256_file(__file__), dependencies=dependencies(),
                  files={str(p.relative_to(out)): sha256_file(p) for p in out.rglob('*') if p.is_file()},
                  test_labels_read=False, publication=False)
    write_json(out/'report.json', report)
    return report


def verify_suite(run):
    root = Path(run).resolve()
    report = read_json(root/'report.json')
    if (report.get('schema') != 'minimol_rna_encoder_stability_v1'
            or report['code_sha256'] != sha256_file(__file__) or report['dependencies'] != dependencies()):
        raise ValueError('RNA confirmation runtime changed')
    for name, sha in report['files'].items():
        path = (root/name).resolve()
        if not path.is_relative_to(root) or sha256_file(path) != sha:
            raise ValueError('RNA confirmation files changed')
    protocol = load_protocol(root/'protocol.json')
    if (digest(protocol.model_dump(mode='json')) != report['protocol_identity']
            or report['models'][0] != str(workspace_path(protocol.base, 'artifacts'))
            or report['report_sha256'][0] != protocol.base_report_sha256 or len(report['models']) != 3):
        raise ValueError('RNA protocol/model identity differs')
    reports = []
    for index, (path, sha) in enumerate(zip(report['models'], report['report_sha256'], strict=True)):
        if sha256_file(Path(path)/'report.json') != sha:
            raise ValueError('RNA series model report changed')
        frozen.verify(path) if index == 0 else verify_seed(path)
        reports.append(read_json(Path(path)/'report.json'))
    evidence = aggregate(reports)
    if any(report[k] != value for k, value in evidence.items()):
        raise ValueError('RNA aggregate differs')
    card = read_json(root/'series_card.json')
    if any(card[k] != value for k, value in evidence.items()):
        raise ValueError('RNA series card differs')
    return dict(status='VERIFIED_RNA_SEEDS_AND_AGGREGATES', seeds=3, rows=reports[0]['validation_rows'])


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
        parser.exit(2, f'rna-series: {error}\n')


if __name__ == '__main__':
    main()
