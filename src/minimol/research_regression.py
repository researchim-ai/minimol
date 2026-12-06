"""Own compact regression networks over immutable molecule/RNA task contracts."""
import argparse
import copy
import json
import time
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
import torch
from pydantic import BaseModel, ConfigDict, Field
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from torch import nn

from minimol.hub.assembly import molecule
from minimol.hub.core import cache_destination, digest, environment, read_json, write_json
from minimol.hub.learning import bootstrap_delta, encode
from minimol.hub.rna import features as rna_features
from minimol.research_specs import validate_bundle, workspace_path
from minimol.tracking import sha256_file

DESCRIPTORS = ['MolWt', 'MolLogP', 'TPSA', 'NumHDonors', 'NumHAcceptors', 'NumRotatableBonds', 'RingCount', 'FractionCSP3']


class Experiment(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    schema_version: Literal['minimol_neural_regression_experiment_v1'] = 'minimol_neural_regression_experiment_v1'
    bundle: str
    bundle_identity: str = Field(pattern=r'^[0-9a-f]{64}$')
    seed: Literal[11] = 11
    epochs: int = Field(default=60, ge=1, le=60)
    seconds: int = Field(default=45, ge=1, le=120)
    batch_size: int = Field(default=256, ge=1, le=2048)
    learning_rate: float = Field(default=.001, gt=0, le=.01)


def make_experiment(bundle_path, out, *, epochs=60, seconds=45):
    path = workspace_path(bundle_path, 'artifacts')
    bundle = read_json(path)
    dataset, _, _ = validate_bundle(bundle)
    if dataset.target_kind != 'regression':
        raise ValueError('regression task contract required')
    config = Experiment(bundle=str(path), bundle_identity=bundle['identity'], epochs=epochs, seconds=seconds)
    out = cache_destination(out, 'artifacts')
    write_json(out, config.model_dump())
    return config.model_dump()


def preflight(path):
    config = Experiment.model_validate(read_json(path))
    bundle = read_json(workspace_path(config.bundle, 'artifacts'))
    dataset, task, _ = validate_bundle(bundle)
    if bundle['identity'] != config.bundle_identity or dataset.target_kind != 'regression':
        raise ValueError('fixed regression task bundle required')
    return config, bundle, dataset, task


def raw_features(frame, modality):
    if modality == 'rna':
        return rna_features(frame.sequence).astype(np.float32), np.zeros((len(frame), 0), np.float32)
    if modality != 'molecule':
        raise ValueError('molecule/RNA features required')
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    descriptors = []
    for text in frame.smiles:
        mol = Chem.MolFromSmiles(text)
        if mol is None:
            raise ValueError('valid molecular structure required')
        descriptors.append([float(getattr(Descriptors, name)(mol)) for name in DESCRIPTORS])
    d = np.asarray(descriptors, np.float32)
    if not np.isfinite(d).all():
        raise ValueError('finite computed molecular descriptors required')
    return encode(frame, 'molecule')[:, :1024].astype(np.float32), d


def scale_features(bits, descriptors, stats=None):
    if stats is None:
        stats = dict(mean=descriptors.mean(0).tolist() if descriptors.shape[1] else [],
                     scale=np.maximum(descriptors.std(0), 1e-6).tolist() if descriptors.shape[1] else [])
    if descriptors.shape[1] != len(stats['mean']) or descriptors.shape[1] != len(stats['scale']):
        raise ValueError('descriptor normalization shape mismatch')
    if not descriptors.shape[1]:
        return bits, stats
    normalized = (descriptors-np.asarray(stats['mean'], np.float32))/np.asarray(stats['scale'], np.float32)
    return sparse.hstack([bits, sparse.csr_matrix(normalized)], format='csr', dtype=np.float32), stats


def network(width):
    return nn.Sequential(nn.Linear(width, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(.1),
                         nn.Linear(128, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(.1), nn.Linear(64, 1))


def metrics(y, p):
    if not np.isfinite(p).all():
        raise ValueError('finite regression predictions required')
    corr = spearmanr(y, p).statistic if np.ptp(y) and np.ptp(p) else None
    return dict(mae=float(np.abs(y-p).mean()), rmse=float(np.sqrt(np.mean((y-p)**2))),
                spearman=float(corr) if corr is not None and np.isfinite(corr) else None)


def values(model, x, mean, scale):
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(chunk).squeeze(1).numpy() for chunk in x.split(2048)]).astype(float)*scale+mean


def dependencies():
    root = Path(__file__).parent
    return {name: sha256_file(root/name) for name in ['research_specs.py', 'hub/learning.py', 'hub/rna.py', 'hub/assembly.py']}


def train(config_path, out):
    torch.set_num_threads(2)
    torch.manual_seed(11)
    config, bundle, dataset, task = preflight(config_path)
    out = cache_destination(out, 'artifacts')
    root = Path(dataset.assembly)
    t, v = [pd.read_parquet(root/f'{split}.parquet') for split in ['train', 'validation']]
    bits, descriptors = raw_features(t, dataset.modality)
    x, feature_stats = scale_features(bits, descriptors)
    vb, vd = raw_features(v, dataset.modality)
    vx, _ = scale_features(vb, vd, feature_stats)  # never fit normalization on validation
    y, vy = t.value.to_numpy(float), v.value.to_numpy(float)
    mean, scale = float(y.mean()), max(float(y.std()), 1e-6)
    target = torch.tensor((y-mean)/scale, dtype=torch.float32)
    ridge = Ridge(alpha=1., solver='lsqr', tol=1e-6, max_iter=1000).fit(x, (y-mean)/scale)
    control = ridge.predict(vx).astype(float)*scale+mean
    constant = np.full(len(v), float(np.median(y)))
    x, vx = torch.tensor(x.toarray()), torch.tensor(vx.toarray())
    model = network(x.shape[1])
    initial = copy.deepcopy(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=.01)
    generator = torch.Generator().manual_seed(config.seed)
    best, best_score, best_epoch, stale, history = None, None, 0, 0, []
    completed, partial_batches, stop = 0, 0, 'max_epochs'
    started = time.monotonic()
    for epoch in range(config.epochs):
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
        completed += 1
        prediction = values(model, vx, mean, scale)
        scored = metrics(vy, prediction)
        history.append(dict(epoch=completed, train_loss=float(np.mean(losses)), validation=scored))
        key = (scored['mae'], scored['rmse'])
        if best_score is None or key < best_score:
            best, best_score, best_epoch, stale = copy.deepcopy(model.state_dict()), key, completed, 0
        else:
            stale += 1
        if completed >= 10 and stale >= 8:
            stop = 'patience'
            break
    if best is None:
        raise ValueError('no complete training epoch; enlarge explicit budget')
    training_elapsed = time.monotonic()-started
    model.load_state_dict(best)
    if all(torch.equal(initial[k], value) for k, value in best.items()):
        raise ValueError('no learned neural weight update')
    prediction = values(model, vx, mean, scale)
    out.mkdir(parents=True)
    write_json(out/'experiment.json', config.model_dump())
    write_json(out/'bundle.json', bundle)
    write_json(out/'normalization.json', dict(features=feature_stats, target=dict(mean=mean, scale=scale), fit_split='train'))
    torch.save(dict(model=best, input_width=x.shape[1]), out/'model.pt')
    joblib.dump(ridge, out/'ridge.joblib')
    pd.DataFrame(dict(record_id=v.record_id, entity_id=v.entity_id, group_id=v.group_id, target=vy,
                      prediction=prediction, ridge=control, constant=constant)).to_parquet(out/'validation_predictions.parquet', index=False)
    comparisons = {}
    for name, reference in [('ridge', control), ('constant', constant)]:
        delta = bootstrap_delta(np.abs(vy-prediction), np.abs(vy-reference), v.group_id.to_numpy(), 11)
        delta['candidate_minus_reference'] = delta.pop('candidate_minus_constant')
        comparisons[name] = delta
    report = dict(schema='minimol_neural_regression_v1', status='COMPLETED_DEVELOPMENT_PILOT',
                  assembly_identity=dataset.assembly_identity, bundle_identity=bundle['identity'],
                  task_identity=digest(task.model_dump()), experiment_identity=digest(config.model_dump()),
                  source=dataset.source.model_dump(), modality=dataset.modality, units=dataset.units,
                  input_field=dataset.input_field, context=dataset.context, feature_width=x.shape[1],
                  feature_schema='MorganR2_1024+8train_scaled_RDKit_descriptors' if dataset.modality == 'molecule' else 'directional50nt_position+3mer+4mer520',
                  descriptors=DESCRIPTORS if dataset.modality == 'molecule' else [],
                  parameters=sum(p.numel() for p in model.parameters()), train_rows=len(t), validation_rows=len(v),
                  metrics=metrics(vy, prediction), controls=dict(ridge=metrics(vy, control), constant=metrics(vy, constant)),
                  paired_mae=comparisons, best_epoch=best_epoch, completed_epochs=completed,
                  partial_epoch_batches_discarded=partial_batches, stop=stop, training_seconds=training_elapsed,
                  history=history, normalization_fit_split='train', loss='SmoothL1 beta1 on train-standardized targets',
                  checkpoint_selection='validation MAE then RMSE; seed11,one recipe,no sweep',
                  test_labels_read=False, device='cpu', threads=2, pretrained_weights_used=False,
                  code_sha256=sha256_file(__file__), dependencies=dependencies(),
                  environment=environment() | dict(torch=str(torch.__version__)), rights=dataset.rights,
                  files={p.name: sha256_file(p) for p in out.iterdir()},
                  scope='one fixed development split/seed; computed descriptors are inputs, not measured labels; no release/SOTA claim')
    write_json(out/'report.json', report)
    write_json(out/'model_card.json', dict(model_id=dataset.source.id+'.neural-regression.v1', family='Mol' if dataset.modality == 'molecule' else 'RNA',
               parameters=report['parameters'], input_field=dataset.input_field, units=dataset.units, task=task.model_dump(),
               report_sha256=sha256_file(out/'report.json'), status='LOCAL_RESEARCH_CANDIDATE', publication_approved=False,
               validation=report['metrics'], controls=report['controls'], rights=dataset.rights,
               limitations=[dataset.split_policy, dataset.source.notes, 'one seed; checkpoint selected on validation; not independent test']))
    return report


def runtime(run):
    root = Path(run).resolve()
    report = read_json(root/'report.json')
    if report.get('schema') != 'minimol_neural_regression_v1' or report['code_sha256'] != sha256_file(__file__) or report['dependencies'] != dependencies():
        raise ValueError('regression runtime/dependencies changed')
    for name, sha in report['files'].items():
        path = (root/name).resolve()
        if not path.is_relative_to(root) or sha256_file(path) != sha:
            raise ValueError('regression artifact changed')
    blob = torch.load(root/'model.pt', map_location='cpu', weights_only=True)
    model = network(blob['input_width'])
    model.load_state_dict(blob['model'])
    model.eval()
    return model, read_json(root/'normalization.json'), report


def predict(run, records):
    if not records:
        raise ValueError('nonempty inputs required')
    model, stats, report = runtime(run)
    rows = []
    for row in records:
        for key in ['assay_id', 'target_id', 'chemistry', 'cell', 'cds_context']:
            expected = report['context'].get(key, [])
            if expected and row.get(key) not in expected:
                raise ValueError('explicit matched assay/target/context required')
        value = row[report['input_field']]
        if report['modality'] == 'molecule':
            value = molecule(value)[0]
        rows.append(dict(row, **{report['input_field']: value}))
    frame = pd.DataFrame(rows)
    x, _ = scale_features(*raw_features(frame, report['modality']), stats['features'])
    p = values(model, torch.tensor(x.toarray()), stats['target']['mean'], stats['target']['scale'])
    return [dict(id=str(row.get('id', i)), prediction=float(value), units=report['units'],
                 endpoint=report['source']['endpoint'], kind='model_prediction_not_measurement') for i, (row, value) in enumerate(zip(records, p, strict=True))]


def verify(run):
    model, stats, report = runtime(run)
    _, bundle, dataset, _ = preflight(Path(run)/'experiment.json')
    v = pd.read_parquet(Path(dataset.assembly)/'validation.parquet')
    x, _ = scale_features(*raw_features(v, dataset.modality), stats['features'])
    actual = values(model, torch.tensor(x.toarray()), stats['target']['mean'], stats['target']['scale'])
    saved = pd.read_parquet(Path(run)/'validation_predictions.parquet')
    if not np.array_equal(saved.record_id, v.record_id) or not np.allclose(actual, saved.prediction, atol=1e-7, rtol=0):
        raise ValueError('regression reload predictions differ')
    card = read_json(Path(run)/'model_card.json')
    if card['report_sha256'] != sha256_file(Path(run)/'report.json'):
        raise ValueError('model card report link changed')
    if card['parameters'] != report['parameters'] or card['validation'] != report['metrics'] or card['controls'] != report['controls'] or card['task'] != bundle['task']:
        raise ValueError('model card content differs from saved experiment')
    return dict(status='VERIFIED_NATIVE_REGRESSION_RELOAD', rows=len(v), parameters=report['parameters'], bundle_identity=bundle['identity'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    make = sub.add_parser('experiment')
    make.add_argument('bundle')
    make.add_argument('--out', required=True)
    make.add_argument('--epochs', type=int, default=60)
    make.add_argument('--seconds', type=int, default=45)
    fit = sub.add_parser('train')
    fit.add_argument('config')
    fit.add_argument('--out', required=True)
    check = sub.add_parser('verify')
    check.add_argument('run')
    ready = sub.add_parser('preflight')
    ready.add_argument('config')
    infer = sub.add_parser('predict')
    infer.add_argument('run')
    infer.add_argument('--input', required=True)
    infer.add_argument('--out', required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'experiment':
            result = make_experiment(args.bundle, args.out, epochs=args.epochs, seconds=args.seconds)
        elif args.command == 'train':
            result = train(args.config, args.out)
        elif args.command == 'verify':
            result = verify(args.run)
        elif args.command == 'preflight':
            config, bundle, dataset, task = preflight(args.config)
            result = dict(status='PREFLIGHT_PASSED', experiment=config.model_dump(),
                          bundle_identity=bundle['identity'], primary_metric=task.primary_metric,
                          modality=dataset.modality, units=dataset.units, rows={k: v.rows for k, v in dataset.splits.items()})
        else:
            result = predict(args.run, [json.loads(line) for line in Path(args.input).read_text().splitlines() if line.strip()])
            write_json(cache_destination(args.out, 'artifacts'), result)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f'research-regression: {error}\n')


if __name__ == '__main__':
    main()
