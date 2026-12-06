"""One fixed longer-training recipe for the frozen 40k RNA architecture."""
import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import torch
from pydantic import BaseModel, ConfigDict, Field
from torch import nn

from minimol import research_rna_encoder as encoder
from minimol import research_rna_series as baseline
from minimol.hub.core import cache_destination, digest, read_json, write_json
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file


class Protocol(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    schema_version: Literal['minimol_rna_long_recipe_protocol_v1']
    baseline_series: str
    baseline_report_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    seeds: tuple[Literal[11], Literal[29], Literal[47]] = (11, 29, 47)
    epochs: Literal[30] = 30
    fixed_lr_epochs: Literal[10] = 10
    seconds_per_fit: Literal[150] = 150
    minimum_relative_mae_gain: Literal[0.02] = .02
    architecture_changed: Literal[False] = False
    automatic_retry_or_sweep: Literal[False] = False
    training_test_access: Literal[False] = False
    gpu: Literal[False] = False
    publication: Literal[False] = False


def dependencies():
    return baseline.dependencies() | {'research_rna_series.py': sha256_file(baseline.__file__)}


def preflight(path):
    protocol = Protocol.model_validate_json(Path(path).read_text())
    root = workspace_path(protocol.baseline_series, 'artifacts')
    if sha256_file(root/'report.json') != protocol.baseline_report_sha256:
        raise ValueError('baseline confirmation changed')
    baseline.verify_suite(root)
    report = read_json(root/'report.json')
    if report['seeds'] != [11, 29, 47]:
        raise ValueError('matched three seed baseline required')
    config, *_ = baseline.prepare(report['models'][0])
    if config.epochs != 10 or config.batch_size != 256:
        raise ValueError('original ten-epoch batch256 recipe required')
    return protocol, report


def learning_rate(epoch, epochs=30, fixed_epochs=10):
    if not 1 <= epoch <= epochs or not 1 <= fixed_epochs < epochs:
        raise ValueError('valid complete-epoch schedule required')
    if epoch <= fixed_epochs:
        return .001
    return .00005+.5*.00095*(1+math.cos(math.pi*(epoch-fixed_epochs)/(epochs-fixed_epochs)))


def fit(x, target, vx, vy, stats, seed, *, epochs=30, fixed_epochs=10, seconds=150, batch_size=256):
    if seed not in {11, 29, 47}:
        raise ValueError('only predeclared seeds11/29/47 supported')
    torch.manual_seed(seed)
    model = encoder.Encoder()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    generator = torch.Generator().manual_seed(seed)
    best, best_key, best_epoch, history = None, None, 0, []
    discarded, stop = 0, 'max_epochs'
    initial = copy.deepcopy(model.state_dict())
    started = time.monotonic()
    for epoch in range(1, epochs+1):
        lr = learning_rate(epoch, epochs, fixed_epochs)
        for group in optimizer.param_groups:
            group['lr'] = lr
        model.train()
        losses, interrupted = [], False
        for batch in torch.randperm(len(x), generator=generator).split(batch_size):
            if time.monotonic()-started >= seconds:
                interrupted = True
                break
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.smooth_l1_loss(model(x[batch]), target[batch], beta=1.)
            if not torch.isfinite(loss):
                raise ValueError('nonfinite loss')
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), 1.)
            if not torch.isfinite(norm):
                raise ValueError('nonfinite gradient')
            optimizer.step()
            losses.append(float(loss.detach()))
        if interrupted:
            discarded, stop = len(losses), 'walltime'
            break
        p = encoder.values(model, vx, stats['mean'], stats['scale'])
        metrics = encoder.reference_runtime.metrics(vy, p)
        history.append(dict(epoch=epoch, learning_rate=lr, train_loss=float(np.mean(losses)), validation=metrics))
        key = metrics['mae'], metrics['rmse']
        if best_key is None or key < best_key:
            best, best_key, best_epoch = copy.deepcopy(model.state_dict()), key, epoch
    elapsed = time.monotonic()-started
    if best is None or all(torch.equal(initial[k], value) for k, value in best.items()):
        raise ValueError('changed complete checkpoint required')
    model.load_state_dict(best)
    return model, dict(history=history, completed_epochs=len(history), best_epoch=best_epoch, stop=stop,
                       partial_epoch_batches_discarded=discarded, training_seconds=elapsed)


def train(protocol_path, seed, out):
    torch.set_num_threads(2)
    protocol, series = preflight(protocol_path)
    if seed not in protocol.seeds:
        raise ValueError('predeclared seed required')
    out = cache_destination(out, 'artifacts')
    config, stats, ref, _, t, v, x, vx, target, controls = baseline.prepare(series['models'][0])
    model, trace = fit(x, target, vx, v.value.to_numpy(float), stats, seed, epochs=protocol.epochs,
                       fixed_epochs=protocol.fixed_lr_epochs, seconds=protocol.seconds_per_fit, batch_size=config.batch_size)
    # The unchanged prefix must reproduce the archived same-seed history exactly.
    old = read_json(Path(series['models'][list(protocol.seeds).index(seed)])/'report.json')
    prefix = [{k: row[k] for k in ['epoch', 'train_loss', 'validation']} for row in trace['history'][:10]]
    prefix_equal = prefix == old['history']
    if not prefix_equal:
        raise ValueError('unchanged first ten epochs differ from archived matched seed')
    p = encoder.values(model, vx, stats['mean'], stats['scale'])
    controls['old_cnn'] = pd.read_parquet(Path(series['models'][list(protocol.seeds).index(seed)])/'validation_predictions.parquet').prediction.to_numpy()
    controls['prediction'] = p
    out.mkdir(parents=True)
    write_json(out/'protocol.json', protocol.model_dump(mode='json'))
    write_json(out/'normalization.json', stats)
    controls.to_parquet(out/'validation_predictions.parquet', index=False)
    torch.save(model.state_dict(), out/'model.pt')
    report = dict(schema='minimol_rna_long_recipe_model_v1', seed=seed,
                  status='COMPLETED_FIXED_LONG_RECIPE' if trace['completed_epochs'] == protocol.epochs else 'INCOMPLETE_BUDGET',
                  parameters=sum(p.numel() for p in model.parameters()), **trace, first_ten_epochs_identical=prefix_equal,
                  metrics=encoder.reference_runtime.metrics(v.value.to_numpy(float), p), baseline_metrics=old['metrics'],
                  baseline_model=series['models'][list(protocol.seeds).index(seed)], base=series['models'][0],
                  baseline_report_sha256=sha256_file(Path(series['models'][list(protocol.seeds).index(seed)])/'report.json'),
                  bundle_identity=ref['bundle_identity'], assembly_identity=ref['assembly_identity'],
                  context=ref['context'], source=ref['source'], units=ref['units'], rights=ref['rights'],
                  train_rows=len(t), validation_rows=len(v), architecture_changed=False, fresh_initialization=True,
                  device='cpu', threads=2, test_labels_read=False, publication=False,
                  code_sha256=sha256_file(__file__), dependencies=dependencies(),
                  files={p.name: sha256_file(p) for p in out.iterdir()},
                  scope='same architecture,three times epoch budget;validation checkpoint selection;not architecture or external-model superiority')
    write_json(out/'report.json', report)
    return report


def runtime(run):
    root = Path(run).resolve()
    report = read_json(root/'report.json')
    if (report.get('schema') != 'minimol_rna_long_recipe_model_v1' or report['code_sha256'] != sha256_file(__file__)
            or report['dependencies'] != dependencies()):
        raise ValueError('long recipe runtime changed')
    for name, sha in report['files'].items():
        path = (root/name).resolve()
        if not path.is_relative_to(root) or sha256_file(path) != sha:
            raise ValueError('long recipe artifact changed')
    model = encoder.Encoder()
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
                raise ValueError('explicit matched RNA context required')
    values = encoder.values(model, encoder.encode([r['sequence'] for r in records]), stats['mean'], stats['scale'])
    return [dict(id=str(row.get('id', i)), prediction=float(p), seed=report['seed'], units=report['units'],
                 endpoint=report['source']['endpoint'], kind='model_prediction_not_measurement')
            for i, (row, p) in enumerate(zip(records, values, strict=True))]


def verify(run):
    model, stats, report = runtime(run)
    protocol, _ = preflight(Path(run)/'protocol.json')
    _, original_stats, ref, _, _, v, _, vx, _, _ = baseline.prepare(report['base'])
    if (stats != original_stats or report['bundle_identity'] != ref['bundle_identity']
            or sha256_file(Path(report['baseline_model'])/'report.json') != report['baseline_report_sha256']):
        raise ValueError('long recipe source identity differs')
    p = encoder.values(model, vx, stats['mean'], stats['scale'])
    saved = pd.read_parquet(Path(run)/'validation_predictions.parquet')
    if (not np.array_equal(saved.record_id, v.record_id) or not np.array_equal(saved.target, v.value)
            or not np.allclose(p, saved.prediction, atol=1e-7, rtol=0)
            or encoder.reference_runtime.metrics(v.value.to_numpy(float), p) != report['metrics']):
        raise ValueError('long recipe reload differs')
    return dict(status='VERIFIED_LONG_RECIPE_NATIVE', rows=len(v), seed=report['seed'],
                complete_budget=report['completed_epochs'] == protocol.epochs)


def summarize(protocol_path, models, out):
    protocol, old_series = preflight(protocol_path)
    if len(models) != 3:
        raise ValueError('exactly three predeclared seed models required')
    reports = []
    for path in models:
        verify(path)
        reports.append(read_json(Path(path)/'report.json'))
    if [r['seed'] for r in reports] != list(protocol.seeds) or any(r['completed_epochs'] != 30 or r['stop'] != 'max_epochs' for r in reports):
        raise ValueError('all three complete thirty-epoch fits required')
    if any(read_json(Path(path)/'protocol.json') != protocol.model_dump(mode='json') for path in models):
        raise ValueError('identical preregistered protocol required')
    statistics = baseline.research_series.summarize(reports)
    relative = 1-statistics['mae']['mean']/old_series['statistics']['mae']['mean']
    no_regression = all(r['metrics']['mae'] <= r['baseline_metrics']['mae'] for r in reports)
    result = dict(schema='minimol_rna_long_recipe_summary_v1', statistics=statistics,
                  models=[str(Path(p).resolve()) for p in models], report_sha256=[sha256_file(Path(p)/'report.json') for p in models],
                  baseline_series=protocol.baseline_series, baseline_report_sha256=protocol.baseline_report_sha256,
                  protocol_identity=digest(protocol.model_dump(mode='json')), relative_mae_gain=relative,
                  all_seeds_non_regressing=no_regression, development_gate_passed=relative >= .02 and no_regression,
                  parameters_per_model=40065, best_seed_selected=False, default_seed=11,
                  independent_test=False, publication=False,
                  scope='same development,three seeds,larger training budget;gate does not prove external superiority',
                  code_sha256=sha256_file(__file__), dependencies=dependencies())
    out = cache_destination(out, 'artifacts')
    out.mkdir(parents=True)
    write_json(out/'protocol.json', protocol.model_dump(mode='json'))
    write_json(out/'report.json', result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('train')
    p.add_argument('protocol')
    p.add_argument('--seed', required=True, type=int, choices=[11, 29, 47])
    p.add_argument('--out', required=True)
    p = sub.add_parser('verify')
    p.add_argument('run')
    p = sub.add_parser('summarize')
    p.add_argument('protocol')
    p.add_argument('--models', nargs=3, required=True)
    p.add_argument('--out', required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'train':
            result = train(args.protocol, args.seed, args.out)
        elif args.command == 'verify':
            result = verify(args.run)
        else:
            result = summarize(args.protocol, args.models, args.out)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f'rna-recipe: {error}\n')


if __name__ == '__main__':
    main()
