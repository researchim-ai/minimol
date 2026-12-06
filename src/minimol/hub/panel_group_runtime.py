"""Operational exports and fixed-pool replay for the sealed v3 diagnostic."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from minimol.hub.core import cache_destination, read_json, write_json
from minimol.hub.panel_benchmark import (
    STRATEGIES,
    evaluate,
    load_pools,
    paired,
    replay,
    write_pools,
)
from minimol.hub.panel_calibration_v2 import apply, raw_logits
from minimol.hub.panel_data import ASSAYS
from minimol.hub.panel_group_calibration import verify
from minimol.tracking import sha256_file


def export(diagnostic, name, out):
    verify(diagnostic)
    out = cache_destination(out, 'artifacts')
    seal = read_json(Path(diagnostic)/'selection.json')
    if name not in seal['models']:
        raise ValueError('unknown predeclared model')
    model = seal['models'][name]
    scalars = sum(0 if p['method'] == 'identity' else 1 if p['method'] == 'group_temperature' else 2
                  for p in model['parameters'])
    report = dict(schema='minimol_panel_group_calibration_v3', name=name,
                  diagnostic=str(Path(diagnostic).resolve()),
                  diagnostic_report_sha256=sha256_file(Path(diagnostic)/'report.json'),
                  code_sha256=sha256_file(__file__), assembly_identity=seal['assembly_identity'],
                  selection_identity=seal['identity'], model_count=model['model_count'],
                  base_parameters=model['base_parameters'], calibration_parameters=scalars,
                  parameters_total=model['base_parameters']+scalars,
                  validation_used_for_calibration_selection=False, base_checkpoint_selection_used_validation=True,
                  test_labels_read=False, rights='LOCAL_USE; no publication',
                  scope='all four predeclared exports; no validation winner promotion')
    out.mkdir(parents=True)
    write_json(out/'report.json', report)
    return report


def runtime(run):
    report = read_json(Path(run)/'report.json')
    if report.get('schema') != 'minimol_panel_group_calibration_v3' or report['code_sha256'] != sha256_file(__file__):
        raise ValueError('group calibration runtime changed')
    diagnostic = Path(report['diagnostic'])
    if sha256_file(diagnostic/'report.json') != report['diagnostic_report_sha256']:
        raise ValueError('diagnostic report changed')
    verify(diagnostic)
    seal = read_json(diagnostic/'selection.json')
    if seal['identity'] != report['selection_identity'] or seal['assembly_identity'] != report['assembly_identity']:
        raise ValueError('diagnostic identity changed')
    return seal['models'][report['name']], report


def probabilities(run, frame):
    model, report = runtime(run)
    z, _ = raw_logits([p['path'] for p in model['base_runs']], frame)
    return apply(z, model['parameters']), report


def predict(run, records):
    from minimol.hub.assembly import molecule
    if not records:
        raise ValueError('nonempty structures required')
    frame = pd.DataFrame([dict(smiles=molecule(r['smiles'])[0]) for r in records])
    values, report = probabilities(run, frame)
    return [dict(id=str(r.get('id', i)), probabilities={a: float(values[i, j]) for j, a in enumerate(ASSAYS)},
                 model_count=report['model_count'], parameters_total=report['parameters_total'],
                 kind='scaffold_balanced_calibration_assay_probabilities_not_clinical_risk') for i, r in enumerate(records)]


def benchmark(predictor, reference, out):
    """All six fixed strategies, same pools/budgets/random repeats as v1/v2."""
    out = cache_destination(out, 'artifacts')
    evaluate(reference)
    baseline = read_json(Path(reference)/'report.json')
    tasks, private, manifest = load_pools(Path(reference)/'validation_pools')
    schema = read_json(Path(predictor)/'report.json')['schema']
    if schema == 'minimol_panel_raw_ensemble_v1':
        from minimol.hub.panel_raw_ensemble import probabilities as infer
    elif schema == 'minimol_panel_group_calibration_v3':
        infer = probabilities
    else:
        raise ValueError('v3 wrapper or fixed raw ensemble required')
    frame = pd.DataFrame([dict(smiles=s) for task in tasks for s in task['smiles']])
    values, model = infer(predictor, frame)
    if model['assembly_identity'] != manifest['assembly_identity']:
        raise ValueError('predictor and pools must share assembly identity')
    public = copy.deepcopy(tasks)
    columns = [ASSAYS.index(a) for a in tasks[0]['assays']]
    offset = 0
    for task in public:
        n = len(task['candidate_ids'])
        task['probabilities'] = values[offset:offset+n][:, columns].tolist()
        offset += n
    write_pools(out/'validation_pools', public, private, manifest['assembly_identity'], sha256_file(Path(predictor)/'report.json'))
    results = {name: [] for name in STRATEGIES}
    keys = ['accuracy', 'brier', 'certified_coverage', 'spent', 'queries', 'false_active', 'false_inactive']
    for i, task in enumerate(public):
        for name in STRATEGIES:
            episodes = [replay(task, private[task['task_id']], name, baseline['seed']+i*100+r)
                        for r in range(20 if name == 'random' else 1)]
            curves = [{key: float(np.mean([r['curve'][k][key] for r in episodes])) for key in keys}
                      for k in range(task['budget']+1)]
            results[name].append(dict(task_id=task['task_id'], curve=curves, example_actions=episodes[0]['actions']))
    summaries = {name: dict(curve=[{key: float(np.mean([r['curve'][k][key] for r in rows])) for key in keys}
                                   for k in range(len(rows[0]['curve']))]) for name, rows in results.items()}
    old = read_json(Path(reference)/'episodes.json')
    comparison = {name: {metric: paired([r['curve'][-1][metric] for r in results[name]],
                                        [r['curve'][-1][metric] for r in old[name]], baseline['seed'])
                          for metric in ['accuracy', 'brier', 'certified_coverage']} for name in STRATEGIES}
    write_json(out/'episodes.json', results)
    report = dict(schema='minimol_panel_group_benchmark_v3', code_sha256=sha256_file(__file__),
                  predictor=str(Path(predictor).resolve()), predictor_report_sha256=sha256_file(Path(predictor)/'report.json'),
                  reference=str(Path(reference).resolve()), reference_report_sha256=sha256_file(Path(reference)/'report.json'),
                  assembly_identity=model['assembly_identity'], pools=len(public), budget=tasks[0]['budget'],
                  seed=baseline['seed'], metrics=summaries, paired_against_seed11_platt_same_strategy=comparison,
                  model_count=model['model_count'], parameters_total=model['parameters_total'],
                  files={name: sha256_file(out/name) for name in ['episodes.json', 'validation_pools/manifest.json']},
                  test_labels_read=False, learned_acquisition_policy=False,
                  scope='fixed development pools and all query curves; no independent test or clinical claim')
    write_json(out/'report.json', report)
    return report


def verify_benchmark(run):
    root = Path(run)
    report = read_json(root/'report.json')
    if report.get('schema') != 'minimol_panel_group_benchmark_v3' or report['code_sha256'] != sha256_file(__file__):
        raise ValueError('benchmark code changed')
    for name, expected in report['files'].items():
        path = (root/name).resolve()
        if not path.is_relative_to(root.resolve()) or sha256_file(path) != expected:
            raise ValueError('benchmark files changed')
    if sha256_file(Path(report['predictor'])/'report.json') != report['predictor_report_sha256']:
        raise ValueError('predictor report changed')
    if sha256_file(Path(report['reference'])/'report.json') != report['reference_report_sha256']:
        raise ValueError('reference report changed')
    evaluate(report['reference'])
    tasks, private, _ = load_pools(root/'validation_pools')
    stored = read_json(root/'episodes.json')
    for name in STRATEGIES:
        for i, task in enumerate(tasks):
            episodes = [replay(task, private[task['task_id']], name, report['seed']+i*100+r)
                        for r in range(20 if name == 'random' else 1)]
            for k, point in enumerate(stored[name][i]['curve']):
                for key, value in point.items():
                    if not np.isclose(value, np.mean([r['curve'][k][key] for r in episodes]), atol=1e-12, rtol=0):
                        raise ValueError('benchmark replay mismatch')
        for k, point in enumerate(report['metrics'][name]['curve']):
            for key, value in point.items():
                if not np.isclose(value, np.mean([r['curve'][k][key] for r in stored[name]]), atol=1e-12, rtol=0):
                    raise ValueError('benchmark summary mismatch')
    return dict(status='VERIFIED_ALL_STRATEGIES_AND_QUERY_CURVES', pools=len(tasks), strategies=len(STRATEGIES))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    ex = sub.add_parser('export')
    ex.add_argument('diagnostic')
    ex.add_argument('--name', required=True)
    ex.add_argument('--out', required=True)
    bench = sub.add_parser('benchmark')
    bench.add_argument('predictor')
    bench.add_argument('--reference', required=True)
    bench.add_argument('--out', required=True)
    check = sub.add_parser('verify-benchmark')
    check.add_argument('run')
    args = parser.parse_args(argv)
    try:
        if args.command == 'export':
            result = export(args.diagnostic, args.name, args.out)
        elif args.command == 'benchmark':
            result = benchmark(args.predictor, args.reference, args.out)
        else:
            result = verify_benchmark(args.run)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f'group-runtime: {error}\n')


if __name__ == '__main__':
    main()
