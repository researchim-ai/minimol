"""Compact order-sensitive RNA encoder, independent of all frozen feature/LM runtimes."""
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

from minimol import research_regression as reference_runtime
from minimol.hub.core import cache_destination, digest, environment, read_json, write_json
from minimol.hub.learning import bootstrap_delta
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file


class Experiment(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    schema_version: Literal['minimol_rna_encoder_experiment_v1'] = 'minimol_rna_encoder_experiment_v1'
    reference: str
    reference_report_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    seed: Literal[11] = 11
    epochs: int = Field(default=10, ge=1, le=10)
    seconds: int = Field(default=45, ge=1, le=120)
    batch_size: int = Field(default=256, ge=1, le=1024)


def make_experiment(reference, out, *, epochs=10, seconds=45):
    root = workspace_path(reference, 'artifacts')
    _, _, report = reference_runtime.runtime(root)
    if report['modality'] != 'rna':
        raise ValueError('reviewed RNA regression reference required')
    config = Experiment(reference=str(root), reference_report_sha256=sha256_file(root/'report.json'), epochs=epochs, seconds=seconds)
    out = cache_destination(out, 'artifacts')
    write_json(out, config.model_dump())
    return config.model_dump()


def preflight(config_path):
    config = Experiment.model_validate(read_json(config_path))
    root = workspace_path(config.reference, 'artifacts')
    if sha256_file(root/'report.json') != config.reference_report_sha256:
        raise ValueError('RNA reference report changed')
    _, stats, report = reference_runtime.runtime(root)
    _, bundle, dataset, task = reference_runtime.preflight(root/'experiment.json')
    if dataset.modality != 'rna' or dataset.target_kind != 'regression' or bundle['identity'] != report['bundle_identity']:
        raise ValueError('same reviewed RNA regression dataset/task required')
    return config, stats, report, bundle, dataset, task


def encode(sequences):
    seqs = list(sequences)
    if not seqs or any(not isinstance(s, str) or len(s) != 50 or set(s)-set('ACGT') for s in seqs):
        raise ValueError('exactly50 directional ACGT RNA bases required; no padding,RC or U conversion')
    lookup = np.full(256, -1, dtype=np.int16)
    lookup[np.frombuffer(b'ACGT', dtype=np.uint8)] = np.arange(4)
    codes = lookup[np.frombuffer(''.join(seqs).encode(), dtype=np.uint8)].reshape(-1, 50)
    array = np.eye(4, dtype=np.float32)[codes].transpose(0, 2, 1).copy()
    return torch.from_numpy(array)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(4, 24, 7, padding=3), nn.GroupNorm(4, 24), nn.SiLU())
        self.motifs = nn.Sequential(nn.Conv1d(24, 24, 5, padding=4, dilation=2, groups=24),
                                    nn.Conv1d(24, 24, 1), nn.GroupNorm(4, 24), nn.SiLU())
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(24*50, 32), nn.LayerNorm(32),
                                  nn.SiLU(), nn.Dropout(.1), nn.Linear(32, 1))

    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != (4, 50):
            raise ValueError('RNA encoder requires batch,4channels,50positions')
        hidden = self.stem(x)
        return self.head(hidden+.5*self.motifs(hidden)).squeeze(1)


def values(model, x, mean, scale):
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(chunk).numpy() for chunk in x.split(1024)]).astype(float)*scale+mean


def dependencies():
    root = Path(__file__).parent
    names = ['research_regression.py', 'research_specs.py', 'hub/learning.py', 'hub/rna.py', 'hub/assembly.py']
    return {name: sha256_file(root/name) for name in names}


def train(config_path, out):
    torch.set_num_threads(2)
    torch.manual_seed(11)
    config, stats, reference, bundle, dataset, task = preflight(config_path)
    # Reference loading initializes a network, so reset before creating the new encoder.
    torch.manual_seed(config.seed)
    out = cache_destination(out, 'artifacts')
    t, v = [pd.read_parquet(Path(dataset.assembly)/f'{s}.parquet') for s in ['train', 'validation']]
    y, vy = t.value.to_numpy(float), v.value.to_numpy(float)
    mean, scale = float(y.mean()), max(float(y.std()), 1e-6)
    if stats['target'] != dict(mean=mean, scale=scale):
        raise ValueError('target normalization differs from train-only reference')
    controls = pd.read_parquet(Path(config.reference)/'validation_predictions.parquet')
    if not np.array_equal(controls.record_id, v.record_id) or not np.array_equal(controls.target, vy):
        raise ValueError('exact matched reference validation rows required')
    x, vx = encode(t.sequence), encode(v.sequence)
    target = torch.tensor((y-mean)/scale, dtype=torch.float32)
    model = Encoder()
    initial = copy.deepcopy(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    generator = torch.Generator().manual_seed(config.seed)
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
        pred = values(model, vx, mean, scale)
        metrics = reference_runtime.metrics(vy, pred)
        history.append(dict(epoch=len(history)+1, train_loss=float(np.mean(losses)), validation=metrics))
        key = metrics['mae'], metrics['rmse']
        if best_key is None or key < best_key:
            best, best_key, best_epoch = copy.deepcopy(model.state_dict()), key, len(history)
    elapsed = time.monotonic()-started
    if best is None or all(torch.equal(initial[k], value) for k, value in best.items()):
        raise ValueError('at least one changed complete encoder epoch required')
    model.load_state_dict(best)
    pred = values(model, vx, mean, scale)
    comparisons = {}
    for name, column in [('mlp', 'prediction'), ('ridge', 'ridge'), ('constant', 'constant')]:
        delta = bootstrap_delta(np.abs(vy-pred), np.abs(vy-controls[column].to_numpy(float)), v.group_id.to_numpy(), 11)
        delta['candidate_minus_reference'] = delta.pop('candidate_minus_constant')
        comparisons[name] = delta
    out.mkdir(parents=True)
    write_json(out/'experiment.json', config.model_dump())
    write_json(out/'bundle.json', bundle)
    write_json(out/'normalization.json', dict(mean=mean, scale=scale, fit_split='train'))
    torch.save(model.state_dict(), out/'model.pt')
    controls = controls.rename(columns={'prediction': 'mlp'})
    controls['prediction'] = pred
    controls.to_parquet(out/'validation_predictions.parquet', index=False)
    report = dict(schema='minimol_rna_sequence_encoder_v1', status='COMPLETED_BOUNDED_DEVELOPMENT_PILOT',
                  experiment_identity=digest(config.model_dump()), bundle_identity=bundle['identity'],
                  task_identity=digest(task.model_dump()), assembly_identity=dataset.assembly_identity,
                  parameters=sum(p.numel() for p in model.parameters()), source=dataset.source.model_dump(),
                  units=dataset.units, context=dataset.context, architecture='Conv24-k7+depthwise-dilated-motifs+position-head32',
                  input_schema='directional50nt RNA,ACGTspelling,onehot4x50', train_rows=len(t), validation_rows=len(v),
                  metrics=reference_runtime.metrics(vy, pred), controls={'mlp': reference['metrics'], **reference['controls']},
                  paired_mae=comparisons, best_epoch=best_epoch, completed_epochs=len(history), history=history,
                  partial_epoch_batches_discarded=partial_batches, stop=stop, training_seconds=elapsed,
                  reference_report_sha256=config.reference_report_sha256, reference_path=config.reference,
                  reference_parameters=reference['parameters'], parameter_reduction=1-sum(p.numel() for p in model.parameters())/reference['parameters'],
                  normalized_on='train only', seed=11, device='cpu', threads=2, pretrained_weights_used=False,
                  validation_used_for_checkpoint=True, test_labels_read=False, publication=False,
                  code_sha256=sha256_file(__file__), dependencies=dependencies(),
                  environment=environment() | dict(torch=str(torch.__version__)), rights=dataset.rights,
                  files={p.name: sha256_file(p) for p in out.iterdir()},
                  scope='one fixed architecture/seed,development checkpoint selection; no external/test quality or structural-RNA claim')
    write_json(out/'report.json', report)
    write_json(out/'model_card.json', dict(model_id='minimol-rna-seq-40k-v1', family='RNA', status='LOCAL_RESEARCH_CANDIDATE',
               parameters=report['parameters'], source=report['source'], context=dataset.context, units=dataset.units,
               validation=report['metrics'], controls=report['controls'], rights=dataset.rights,
               report_sha256=sha256_file(out/'report.json'), publication_approved=False,
               limits=['fixed50nt/reporter/cell/chemistry', 'one seed,same development', 'not RNA folding or endogenous transcript validation']))
    return report


def runtime(run):
    root = Path(run).resolve()
    report = read_json(root/'report.json')
    if report.get('schema') != 'minimol_rna_sequence_encoder_v1' or report['code_sha256'] != sha256_file(__file__) or report['dependencies'] != dependencies():
        raise ValueError('RNA encoder runtime changed')
    for name, sha in report['files'].items():
        path = (root/name).resolve()
        if not path.is_relative_to(root) or sha256_file(path) != sha:
            raise ValueError('RNA encoder artifact changed')
    model = Encoder()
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
    p = values(model, encode([r['sequence'] for r in records]), stats['mean'], stats['scale'])
    return [dict(id=str(r.get('id', i)), prediction=float(value), units=report['units'],
                 kind='model_prediction_not_measurement', endpoint=report['source']['endpoint'])
            for i, (r, value) in enumerate(zip(records, p, strict=True))]


def verify(run):
    model, stats, report = runtime(run)
    _, _, reference, bundle, dataset, _ = preflight(Path(run)/'experiment.json')
    v = pd.read_parquet(Path(dataset.assembly)/'validation.parquet')
    p = values(model, encode(v.sequence), stats['mean'], stats['scale'])
    saved = pd.read_parquet(Path(run)/'validation_predictions.parquet')
    if not np.array_equal(saved.record_id, v.record_id) or not np.array_equal(saved.target, v.value) or not np.allclose(p, saved.prediction, atol=1e-7, rtol=0):
        raise ValueError('encoder native reload differs')
    if reference_runtime.metrics(v.value.to_numpy(float), p) != report['metrics'] or report['bundle_identity'] != bundle['identity']:
        raise ValueError('encoder metric/task identity mismatch')
    card = read_json(Path(run)/'model_card.json')
    if card['report_sha256'] != sha256_file(Path(run)/'report.json') or card['parameters'] != report['parameters'] or card['validation'] != report['metrics']:
        raise ValueError('encoder card changed')
    return dict(status='VERIFIED_NATIVE_RNA_ENCODER', rows=len(v), parameters=report['parameters'], reference_parameters=reference['parameters'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    make = sub.add_parser('experiment')
    make.add_argument('reference')
    make.add_argument('--out', required=True)
    make.add_argument('--epochs', type=int, default=10)
    make.add_argument('--seconds', type=int, default=45)
    for name in ['preflight', 'train']:
        p = sub.add_parser(name)
        p.add_argument('config')
        if name == 'train':
            p.add_argument('--out', required=True)
    check = sub.add_parser('verify')
    check.add_argument('run')
    args = parser.parse_args(argv)
    try:
        if args.command == 'experiment':
            result = make_experiment(args.reference, args.out, epochs=args.epochs, seconds=args.seconds)
        elif args.command == 'preflight':
            config, _, _, bundle, dataset, _ = preflight(args.config)
            result = dict(status='PREFLIGHT_PASSED', experiment=config.model_dump(), bundle_identity=bundle['identity'],
                          parameters=sum(p.numel() for p in Encoder().parameters()), rows={k: s.rows for k, s in dataset.splits.items()})
        elif args.command == 'verify':
            result = verify(args.run)
        else:
            result = train(args.config, args.out)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f'rna-encoder: {error}\n')


if __name__ == '__main__':
    main()
