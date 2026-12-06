"""Freeze candidates before scoring the existing, previously unscored RNA hash holdout."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from minimol import research_regression as mlp
from minimol import research_rna_encoder as cnn
from minimol import research_rna_recipe as recipe
from minimol import research_rna_series as cnn_series
from minimol import research_series as mlp_series
from minimol.hub import rna
from minimol.hub.core import cache_destination, digest, read_json, write_json
from minimol.hub.learning import bootstrap_delta
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file


def freeze(plan_path, summary_path, out):
    plan, summary = read_json(plan_path), read_json(Path(summary_path)/'report.json')
    if (plan.get('schema') != 'minimol_rna_final_evaluation_plan_v1' or plan['candidate_seeds'] != [11, 29, 47]
            or plan['split_seed'] != 11 or plan['expected_test_rows'] != 24456
            or plan['source_sha256'] != rna.PAYLOAD_SHA or plan['publication'] or plan['gpu']
            or plan['bootstrap']['seed'] != 11 or plan['bootstrap']['replicates'] != 1000):
        raise ValueError('fixed RNA own-holdout evaluation plan required')
    if (summary.get('schema') != 'minimol_rna_long_recipe_summary_v1' or not summary['development_gate_passed']
            or summary['code_sha256'] != sha256_file(recipe.__file__) or summary['dependencies'] != recipe.dependencies()):
        raise ValueError('verified complete development gate required before opening holdout')
    protocol, old = recipe.preflight(plan['candidate_protocol'])
    if summary['protocol_identity'] != digest(protocol.model_dump(mode='json')):
        raise ValueError('candidate protocol differs')
    # Recompute the development gate rather than trusting its boolean.
    candidates = []
    if len(summary['models']) != 3 or len(summary['report_sha256']) != 3:
        raise ValueError('exactly three candidate seeds required')
    for i, (path, sha) in enumerate(zip(summary['models'], summary['report_sha256'], strict=True)):
        recipe.verify(path)
        report = read_json(Path(path)/'report.json')
        if (sha256_file(Path(path)/'report.json') != sha or report['seed'] != [11, 29, 47][i]
                or report['completed_epochs'] != 30 or report['stop'] != 'max_epochs'
                or read_json(Path(path)/'protocol.json') != protocol.model_dump(mode='json')):
            raise ValueError('candidate seed, budget or frozen report differs')
        candidates.append(report)
    if len(candidates) != 3:
        raise ValueError('exactly three candidate seeds required')
    statistics = mlp_series.summarize(candidates)
    relative = 1-statistics['mae']['mean']/old['statistics']['mae']['mean']
    if (statistics != summary['statistics'] or relative < .02
            or any(r['metrics']['mae'] > r['baseline_metrics']['mae'] for r in candidates)):
        raise ValueError('development gate recomputation failed')
    old_root = workspace_path(plan['baseline_cnn_series'], 'artifacts')
    if old_root != workspace_path(protocol.baseline_series, 'artifacts'):
        raise ValueError('original CNN series differs from recipe reference')
    cnn_series.verify_suite(old_root)
    mlp_root = workspace_path(plan['baseline_mlp_series'], 'artifacts')
    mlp_series.verify_suite(mlp_root)
    old_mlp = read_json(mlp_root/'report.json')['tasks']['rna']
    ridge = workspace_path(plan['ridge'], 'artifacts')
    mlp.verify(ridge)
    families = dict(candidate=summary['models'], old_cnn=old['models'], mlp=old_mlp['models'], ridge=[str(ridge)])
    reports = [read_json(Path(path)/'report.json') for paths in families.values() for path in paths]
    if len({r['bundle_identity'] for r in reports}) != 1:
        raise ValueError('identical training/development bundle required for all models')
    source_assembly = mlp.preflight(ridge/'experiment.json')[2].assembly
    out = cache_destination(out, 'artifacts')
    out.mkdir(parents=True)
    write_json(out/'plan.json', plan)
    pins = {str(Path(path).resolve()/'report.json'): sha256_file(Path(path)/'report.json')
            for paths in families.values() for path in paths}
    pins[str(Path(summary_path).resolve()/'report.json')] = sha256_file(Path(summary_path)/'report.json')
    pins[str(Path(plan_path).resolve())] = sha256_file(plan_path)
    lock = dict(schema='minimol_rna_final_evaluation_lock_v1', families=families, report_pins=pins,
                plan_sha256=sha256_file(out/'plan.json'), assembly=str(source_assembly),
                assembly_manifest_sha256=sha256_file(Path(source_assembly)/'manifest.json'),
                code_sha256=sha256_file(__file__), recipe_sha256=sha256_file(recipe.__file__),
                plan_identity=digest(plan), test_labels_read=False, publication=False,
                scope='all fixed model report hashes locked before source holdout scoring;no refit or selection on test')
    lock['identity'] = digest(lock)
    write_json(out/'lock.json', lock)
    return lock


def validate_lock(root):
    root = Path(root)
    lock, plan = read_json(root/'lock.json'), read_json(root/'plan.json')
    without_identity = {k: v for k, v in lock.items() if k != 'identity'}
    if (lock.get('schema') != 'minimol_rna_final_evaluation_lock_v1' or digest(without_identity) != lock['identity']
            or lock['code_sha256'] != sha256_file(__file__) or lock['recipe_sha256'] != sha256_file(recipe.__file__)
            or sha256_file(root/'plan.json') != lock['plan_sha256'] or digest(plan) != lock['plan_identity']
            or sha256_file(Path(lock['assembly'])/'manifest.json') != lock['assembly_manifest_sha256']):
        raise ValueError('evaluation lock changed')
    for path, sha in lock['report_pins'].items():
        if sha256_file(path) != sha:
            raise ValueError('frozen model/plan report changed')
    return lock, plan


def score_arrays(y, predictions, groups):
    y = np.asarray(y, float)
    if y.ndim != 1 or len(y) < 2 or not np.isfinite(y).all() or len(groups) != len(y):
        raise ValueError('aligned finite heldout targets/groups required')
    metrics, losses = {}, {}
    for name in ['candidate', 'old_cnn', 'mlp', 'ridge']:
        p = np.asarray(predictions[name], float)
        if p.shape != (1 if name == 'ridge' else 3, len(y)) or not np.isfinite(p).all():
            raise ValueError('all fixed-seed prediction rows required,not a best seed or ensemble')
        per_seed = [mlp.metrics(y, row) for row in p]
        metrics[name] = dict(per_seed=per_seed, mean_seed_mae=float(np.mean([r['mae'] for r in per_seed])),
                             mean_seed_rmse=float(np.mean([r['rmse'] for r in per_seed])))
        losses[name] = np.abs(p-y).mean(axis=0)
    comparisons = {}
    for name in ['old_cnn', 'mlp', 'ridge']:
        paired = bootstrap_delta(losses['candidate'], losses[name], np.asarray(groups), 11)
        paired['candidate_minus_reference'] = paired.pop('candidate_minus_constant')
        paired['relative_mae_gain'] = 1-metrics['candidate']['mean_seed_mae']/metrics[name]['mean_seed_mae'] if metrics[name]['mean_seed_mae'] else None
        comparisons[name] = paired
    primary = comparisons['old_cnn']
    return dict(metrics=metrics, comparisons=comparisons,
                primary_success=primary['relative_mae_gain'] is not None and primary['relative_mae_gain'] >= .02 and primary['descriptive_CI95'][1] < 0,
                primary='mean seed absolute error vs original CNN,not averaged predictions',
                interval_scope='sequence-group bootstrap conditional on fixed seeds;not across independent experiments or sequence-homology groups')


def load_holdout(lock, plan):
    payload = workspace_path(plan['source_payload'], 'data/raw')
    if sha256_file(payload) != rna.PAYLOAD_SHA:
        raise ValueError('pinned original RNA payload changed')
    assembly = Path(lock['assembly'])
    manifest = read_json(assembly/'manifest.json')
    if manifest['preprocessing'] != rna.pin() or manifest['seed'] != 11:
        raise ValueError('original split/preprocessing differs')
    for name, sha in manifest['files'].items():
        if sha256_file(assembly/name) != sha:
            raise ValueError('original assembly changed')
    frame, audit = rna.normalize(pd.read_csv(payload, usecols=['utr', 'total', 'rl']), seed=11)
    cols = ['record_id', 'entity_id', 'group_id', 'sequence', 'value']
    for split in ['train', 'validation']:
        original = pd.read_parquet(assembly/f'{split}.parquet')
        regenerated = frame[frame.split == split]
        if not original[cols].reset_index(drop=True).equals(regenerated[cols].reset_index(drop=True)):
            raise ValueError('regenerated source differs from archived train/development')
    test = frame[frame.split == 'test'].reset_index(drop=True)
    if len(test) != plan['expected_test_rows'] or set(test.entity_id) & set(frame.loc[frame.split != 'test', 'entity_id']):
        raise ValueError('heldout count or exact identity separation differs')
    return test, audit


def evaluate(lock_path, out):
    torch.set_num_threads(2)
    lock, plan = validate_lock(lock_path)
    out = cache_destination(out, 'artifacts')
    # Verify all native model hashes before accessing the raw source outcomes.
    for family, paths in lock['families'].items():
        for i, path in enumerate(paths):
            if family == 'candidate':
                recipe.runtime(path)
            elif family == 'old_cnn':
                cnn.runtime(path) if i == 0 else cnn_series.runtime(path)
            else:
                mlp.runtime(path) if i == 0 else mlp_series.runtime(path)
    test, audit = load_holdout(lock, plan)
    x, feature_stats = mlp.scale_features(*mlp.raw_features(test, 'rna'))
    if feature_stats != dict(mean=[], scale=[]):
        raise ValueError('unexpected RNA fitted feature statistics')
    tensor = torch.tensor(x.toarray())
    onehot = cnn.encode(test.sequence)
    predictions = {}
    for family, paths in lock['families'].items():
        values = []
        for i, path in enumerate(paths):
            if family == 'candidate':
                model, stats, _ = recipe.runtime(path)
                pred = cnn.values(model, onehot, stats['mean'], stats['scale'])
            elif family == 'old_cnn':
                model, stats, _ = cnn.runtime(path) if i == 0 else cnn_series.runtime(path)
                pred = cnn.values(model, onehot, stats['mean'], stats['scale'])
            else:
                _, stats, _ = mlp.runtime(path) if i == 0 else mlp_series.runtime(path)[:3]
                if family == 'ridge':
                    pred = joblib.load(Path(path)/'ridge.joblib').predict(x).astype(float)*stats['target']['scale']+stats['target']['mean']
                else:
                    model = mlp.runtime(path)[0] if i == 0 else mlp_series.runtime(path)[0]
                    pred = mlp.values(model, tensor, stats['target']['mean'], stats['target']['scale'])
            values.append(pred)
        predictions[family] = np.asarray(values)
    result = score_arrays(test.value.to_numpy(float), predictions, test.group_id.to_numpy())
    out.mkdir(parents=True)
    saved = test[['record_id', 'entity_id', 'group_id', 'value']].rename(columns={'value': 'target'}).copy()
    for family, values in predictions.items():
        for index, row in enumerate(values):
            saved[f'{family}_{[11,29,47][index]}'] = row
    saved.to_parquet(out/'test_predictions.parquet', index=False)
    report = dict(schema='minimol_rna_final_evaluation_v1', status='COMPLETED_LOCKED_OWN_HOLDOUT_EVALUATION', **result,
                  lock_identity=lock['identity'], lock_path=str(Path(lock_path).resolve()),
                  test_rows=len(test), test_labels_read=True, model_selection_on_test=False,
                  source_sha256=rna.PAYLOAD_SHA, preprocessing=rna.pin(), source_audit=audit,
                  code_sha256=sha256_file(__file__), files={'test_predictions.parquet':sha256_file(out/'test_predictions.parquet')},
                  rights='LOCAL_USE;no data/model release approval', publication=False,
                  scope='own previously unscored exact-sequence hash holdout;source-wide label QC already used at ingestion;not author split,external dataset,SOTA,homology split or new biological replicate')
    write_json(out/'report.json', report)
    return report


def verify(run):
    root = Path(run).resolve()
    report = read_json(root/'report.json')
    if report.get('schema') != 'minimol_rna_final_evaluation_v1' or report['code_sha256'] != sha256_file(__file__):
        raise ValueError('holdout evaluation runtime changed')
    lock, _ = validate_lock(report['lock_path'])
    if report['lock_identity'] != lock['identity']:
        raise ValueError('holdout lock identity differs')
    for name, sha in report['files'].items():
        path = (root/name).resolve()
        if not path.is_relative_to(root) or sha256_file(path) != sha:
            raise ValueError('heldout prediction artifact changed')
    saved = pd.read_parquet(root/'test_predictions.parquet')
    predictions = {family: np.stack([saved[f'{family}_{seed}'].to_numpy(float) for seed in ([11] if family == 'ridge' else [11,29,47])])
                   for family in ['candidate','old_cnn','mlp','ridge']}
    recomputed = score_arrays(saved.target.to_numpy(float), predictions, saved.group_id.to_numpy())
    if len(saved) != report['test_rows'] or any(report[k] != value for k, value in recomputed.items()):
        raise ValueError('heldout aggregate metrics differ')
    return dict(status='VERIFIED_LOCKED_HOLDOUT_METRICS',rows=len(saved),primary_success=report['primary_success'])


def collect(config_path, out):
    config = read_json(config_path)
    if config.get('schema') != 'minimol_rna_recipe_collection_v1' or len(config['models']) != 3:
        raise ValueError('fixed three-model collection required')
    protocol = workspace_path(config['protocol'], 'configs')
    models = [workspace_path(path, 'artifacts') for path in config['models']]
    return recipe.summarize(protocol, models, out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('freeze')
    p.add_argument('plan')
    p.add_argument('--summary', required=True)
    p.add_argument('--out', required=True)
    p = sub.add_parser('evaluate')
    p.add_argument('lock')
    p.add_argument('--out', required=True)
    p = sub.add_parser('verify')
    p.add_argument('run')
    p = sub.add_parser('summarize')
    p.add_argument('config')
    p.add_argument('--out', required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'freeze':
            result = freeze(args.plan, args.summary, args.out)
        elif args.command == 'evaluate':
            result = evaluate(args.lock, args.out)
        elif args.command == 'summarize':
            result = collect(args.config, args.out)
        else:
            result = verify(args.run)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f'rna-evaluation: {error}\n')


if __name__ == '__main__':
    main()
