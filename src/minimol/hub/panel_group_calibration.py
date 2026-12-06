"""Bounded, versioned scaffold-balanced calibration diagnostic; no network fits."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from minimol.hub.core import cache_destination, digest, read_json, write_json
from minimol.hub.learning import bootstrap_delta
from minimol.hub.multitask import metrics
from minimol.hub.panel_calibration_v2 import apply, dependency_hashes, raw_logits
from minimol.hub.panel_data import ASSAYS, load
from minimol.tracking import sha256_file

METHODS = ['identity', 'group_temperature', 'group_platt']
PROTOCOL = Path(__file__).resolve().parents[3]/'configs/hub/panel/group_calibration_v3.json'


def group_weights(groups):
    groups = np.asarray(groups)
    if groups.ndim != 1 or len(groups) == 0:
        raise ValueError('nonempty one-dimensional scaffold groups required')
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    weights = 1./counts[inverse]
    return weights/weights.mean()


def fit(z, y, groups, method):
    if method not in METHODS:
        raise ValueError('unknown group calibration method')
    identity = dict(method='identity', a=1., b=0.)
    if method == 'identity' or len(np.unique(y)) < 2:
        return identity
    w = group_weights(groups)
    if method == 'group_temperature':
        def objective(log_temperature):
            value = z/np.exp(log_temperature)
            return float(np.average(np.logaddexp(0., value)-y*value, weights=w))
        result = minimize_scalar(objective, bounds=(-np.log(4.), np.log(4.)), method='bounded')
        return dict(method=method, a=float(np.exp(-result.x)), b=0.) if result.success else identity
    model = LogisticRegression(C=1., solver='liblinear', max_iter=1000, random_state=11)
    model.fit(z.reshape(-1, 1), y, sample_weight=w)
    a, b = float(model.coef_[0, 0]), float(model.intercept_[0])
    return dict(method=method, a=a, b=b) if a > 0 else identity


def group_mean(values, groups):
    return float(np.average(values, weights=group_weights(groups)))


def select(z, labels, groups):
    """Only calibration inputs; selection uses both row and group risk guards."""
    z, labels, groups = np.asarray(z, float), np.asarray(labels, float), np.asarray(groups)
    if z.ndim != 2 or z.shape != labels.shape or groups.shape != (len(z),) or not np.isfinite(z).all():
        raise ValueError('aligned finite logits, sparse labels and one-dimensional groups required')
    if np.isinf(labels).any() or not np.isin(labels[np.isfinite(labels)], [0., 1.]).all():
        raise ValueError('observed binary labels or NaN required')
    parameters, reports, folds = [], [], []
    for j in range(z.shape[1]):
        known = np.flatnonzero(np.isfinite(labels[:, j]))
        zz, y, g = z[known, j], labels[known, j], groups[known]
        identity = dict(method='identity', a=1., b=0.)
        if len(y) < 50 or min(np.bincount(y.astype(int), minlength=2)) < 5 or len(np.unique(g)) < 6:
            parameters.append(identity)
            reports.append(dict(selected='identity', reason='insufficient_calibration_support', observed=len(y)))
            continue
        predictions = {name: np.zeros(len(y)) for name in METHODS}
        for k, (train, held) in enumerate(GroupKFold(n_splits=3).split(zz, y, g)):
            if set(g[train]) & set(g[held]):
                raise ValueError('cross-fold scaffold leakage')
            for name in METHODS:
                p = fit(zz[train], y[train], g[train], name)
                predictions[name][held] = expit(p['a']*zz[held]+p['b'])
            folds.extend(dict(head=j, calibration_row=int(i), fold=k) for i in known[held])
        losses = {name: (p-y)**2 for name, p in predictions.items()}
        row = {name: float(v.mean()) for name, v in losses.items()}
        group = {name: group_mean(v, g) for name, v in losses.items()}
        best = min(METHODS, key=lambda name: group[name])
        chosen, comparisons = 'identity', None
        if best != 'identity':
            row_ci = bootstrap_delta(losses[best], losses['identity'], g)
            unique = np.unique(g)
            per_group = [np.array([losses[name][g == v].mean() for v in unique]) for name in [best, 'identity']]
            group_ci = bootstrap_delta(*per_group, unique)
            comparisons = dict(molecule=row_ci, scaffold=group_ci)
            if (row[best] <= .99*row['identity'] and group[best] <= .99*group['identity']
                    and row_ci['descriptive_CI95'][1] < 0 and group_ci['descriptive_CI95'][1] < 0):
                chosen = best
        parameters.append(fit(zz, y, g, chosen))
        reports.append(dict(selected=chosen, effective=parameters[-1]['method'], best_candidate=best,
                            observed=len(y), groups=len(np.unique(g)), positive=int(y.sum()),
                            oof_molecule_brier=row, oof_scaffold_brier=group, comparisons=comparisons,
                            reason='calibration_only_dual_risk_heuristic_guard'))
    return parameters, reports, folds


def dependencies():
    return dependency_hashes() | {'panel_calibration_v2.py': sha256_file(Path(__file__).with_name('panel_calibration_v2.py'))}


def run(assembly, base_runs, out):
    root, manifest = load(assembly)
    out = cache_destination(out, 'artifacts')
    if len(base_runs) != 3 or len({str(Path(p).resolve()) for p in base_runs}) != 3:
        raise ValueError('three distinct fixed base models required')
    torch.set_num_threads(2)
    calibration = pd.read_parquet(root/'calibration.parquet')
    runs = [[p] for p in base_runs]+[base_runs]
    sealed = dict(schema='minimol_group_calibration_seal_v3', assembly_identity=manifest['identity'],
                  protocol_sha256=sha256_file(PROTOCOL), code_sha256=sha256_file(__file__),
                  dependency_hashes=dependencies(), validation_used_for_calibration_selection=False,
                  base_checkpoint_selection_used_validation=True, test_labels_read=False, models={})
    for name, paths, expected in zip(['seed11', 'seed29', 'seed47', 'ensemble3'], runs,
                                    [[11], [29], [47], [11, 29, 47]], strict=True):
        z, reports = raw_logits(paths, calibration[['smiles']])
        if [r['seed'] for r in reports] != expected or any(
                r['assembly_identity'] != manifest['identity'] or r['pretrained_weights_used']
                or r['status'] != 'COMPLETED_DEVELOPMENT_PILOT' for r in reports):
            raise ValueError('fixed fresh seeds on same assembly required')
        parameters, heads, folds = select(z, calibration[ASSAYS].to_numpy(float), calibration.group_id.to_numpy())
        sealed['models'][name] = dict(parameters=parameters, heads=heads,
                                     model_count=len(paths), base_parameters=sum(r['parameters'] for r in reports),
                                     base_runs=[dict(path=str(Path(p).resolve()), report_sha256=sha256_file(Path(p)/'report.json')) for p in paths])
        # Fold assignments have no validation information; keep every head's OOF audit.
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(folds).to_parquet(out/f'{name}_folds.parquet', index=False)
    sealed['identity'] = digest(sealed)
    write_json(out/'selection.json', sealed)  # all four decisions sealed before validation read
    val = pd.read_parquet(root/'validation.parquet')
    evaluations, rows = {}, []
    for name, model in sealed['models'].items():
        z, _ = raw_logits([p['path'] for p in model['base_runs']], val[['smiles']])
        probabilities = dict(raw=expit(z), selected=apply(z, model['parameters']))
        heads = {}
        for j, assay in enumerate(ASSAYS):
            mask = val[assay].notna().to_numpy()
            y, g = val.loc[mask, assay].to_numpy(float), val.loc[mask, 'group_id'].to_numpy()
            heads[assay] = {mode: metrics(y, p[mask, j], 'binary') | dict(scaffold_brier=group_mean((p[mask, j]-y)**2, g))
                            for mode, p in probabilities.items()}
            rows.extend(dict(model=name, assay=assay, entity_id=val.iloc[i].entity_id,
                             target=float(val.iloc[i][assay]), raw=float(probabilities['raw'][i, j]),
                             selected=float(probabilities['selected'][i, j])) for i in np.flatnonzero(mask))
        evaluations[name] = dict(heads=heads, macro={mode: {metric: float(np.mean([h[mode][metric] for h in heads.values()]))
                                             for metric in ['auroc', 'auprc', 'brier', 'scaffold_brier']} for mode in probabilities},
                                 selected_methods=[p['method'] for p in model['parameters']])
    pd.DataFrame(rows).to_parquet(out/'validation_predictions.parquet', index=False)
    report = dict(schema='minimol_group_calibration_diagnostic_v3', selection_identity=sealed['identity'],
                  code_sha256=sha256_file(__file__), dependency_hashes=dependencies(),
                  protocol_sha256=sha256_file(PROTOCOL), evaluations=evaluations,
                  files={p.name: sha256_file(p) for p in out.iterdir()}, new_network_fits=0,
                  test_labels_read=False, gpu_used=False, publication=False,
                  automatic_promotion=False, scope='development diagnostic; heuristic CIs, no independent test or SOTA claim')
    write_json(out/'report.json', report)
    return report


def verify(run_path):
    root = Path(run_path)
    report = read_json(root/'report.json')
    if (report.get('schema') != 'minimol_group_calibration_diagnostic_v3'
            or report['code_sha256'] != sha256_file(__file__)
            or report['dependency_hashes'] != dependencies() or report['protocol_sha256'] != sha256_file(PROTOCOL)):
        raise ValueError('diagnostic code or protocol changed')
    for name, expected in report['files'].items():
        path = (root/name).resolve()
        if not path.is_relative_to(root.resolve()) or sha256_file(path) != expected:
            raise ValueError('diagnostic file changed')
    sealed = read_json(root/'selection.json')
    identity = sealed.pop('identity')
    if digest(sealed) != identity or identity != report['selection_identity']:
        raise ValueError('selection identity changed')
    from minimol.hub.panel_model import runtime
    for model in sealed['models'].values():
        for base in model['base_runs']:
            if sha256_file(Path(base['path'])/'report.json') != base['report_sha256']:
                raise ValueError('base report changed')
            runtime(base['path'])
    return dict(status='VERIFIED_GROUP_CALIBRATION_DIAGNOSTIC', models=4, new_network_fits=0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    stage = sub.add_parser('run')
    stage.add_argument('assembly')
    stage.add_argument('--bases', nargs=3, required=True)
    stage.add_argument('--out', required=True)
    check = sub.add_parser('verify')
    check.add_argument('run')
    args = parser.parse_args(argv)
    try:
        result = verify(args.run) if args.command == 'verify' else run(args.assembly, args.bases, args.out)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f'group-calibration: {error}\n')


if __name__ == '__main__':
    main()
