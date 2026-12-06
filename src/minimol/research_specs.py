"""Versioned dataset, task, experiment and artifact contracts for real Hub assemblies."""
import argparse
import json
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from minimol.hub.assembly import load_assembly
from minimol.hub.core import (
    Source,
    cache_destination,
    digest,
    read_json,
    require_usable,
    write_json,
)
from minimol.tracking import sha256_file

SHA = r'^[0-9a-f]{64}$'


class Contract(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)


class SplitSpec(Contract):
    file: str
    sha256: str = Field(pattern=SHA)
    rows: int = Field(ge=2)
    entities: int = Field(ge=2)
    groups: int = Field(ge=2)


class DatasetSpec(Contract):
    schema_version: Literal['minimol_dataset_spec_v1'] = 'minimol_dataset_spec_v1'
    id: str
    assembly: str
    assembly_identity: str = Field(pattern=SHA)
    source: Source
    source_payload_sha256: str = Field(pattern=SHA)
    modality: Literal['molecule', 'rna']
    input_field: Literal['smiles', 'sequence']
    target_field: Literal['value'] = 'value'
    target_kind: Literal['binary', 'regression']
    endpoint: str
    units: str
    context: dict[str, list[str]]
    split_policy: str
    splits: dict[Literal['train', 'validation'], SplitSpec]
    rights: str
    independence_scope: str

    @model_validator(mode='after')
    def compatible(self):
        require_usable(self.source)
        if set(self.splits) != {'train', 'validation'}:
            raise ValueError('exactly train/validation development splits required')
        if self.input_field != ('sequence' if self.modality == 'rna' else 'smiles'):
            raise ValueError('input field incompatible with modality')
        if self.target_kind != self.source.kind:
            raise ValueError('target kind differs from source')
        if self.modality == 'rna' and (self.source.adapter != 'geo_utr' or self.target_kind != 'regression'):
            raise ValueError('v1 RNA requires reviewed geo_utr regression adapter')
        if self.modality == 'molecule' and self.source.domain not in {'molecule', 'molecule_target'}:
            raise ValueError('molecular source required')
        for key in ['assay_id', 'endpoint', 'units', 'relation', 'label_kind', 'source_id', 'source_version']:
            if not self.context.get(key):
                raise ValueError('explicit assay/target measurement context required')
        if self.context['relation'] != ['=']:
            raise ValueError('v1 point-target contract does not support censored labels')
        if self.context['endpoint'] != [self.endpoint] or self.context['units'] != [self.units]:
            raise ValueError('endpoint/unit context mismatch')
        if self.context['source_id'] != [self.source.id] or self.context['source_version'] != [self.source.version]:
            raise ValueError('row source identity/version differs from manifest')
        if self.source.endpoint and self.endpoint != self.source.endpoint:
            raise ValueError('row endpoint differs from source')
        if self.source.assay_id and self.context['assay_id'] != [self.source.assay_id]:
            raise ValueError('row assay differs from source')
        if not set(self.context['label_kind']) <= {'experimental_measurement', 'experimental_fit'}:
            raise ValueError('measured/experimental-fit labels required; synthetic labels not supported')
        if not self.units or not self.endpoint or not self.rights or not self.split_policy:
            raise ValueError('units, endpoint, rights and split policy required')
        return self


class TaskSpec(Contract):
    schema_version: Literal['minimol_task_spec_v1'] = 'minimol_task_spec_v1'
    id: str
    dataset_identity: str = Field(pattern=SHA)
    modality: Literal['molecule', 'rna']
    target_kind: Literal['binary', 'regression']
    target_transform: Literal['identity'] = 'identity'
    primary_metric: Literal['auroc', 'mae']
    direction: Literal['maximize', 'minimize']
    metrics: list[str]
    evaluation_scope: Literal['development; no independent test or release claim'] = 'development; no independent test or release claim'

    @model_validator(mode='after')
    def objective(self):
        expected = ('auroc', 'maximize', ['auroc', 'auprc', 'brier']) if self.target_kind == 'binary' else ('mae', 'minimize', ['mae', 'rmse', 'spearman'])
        if (self.primary_metric, self.direction, self.metrics) != expected:
            raise ValueError('metrics/direction incompatible with target kind')
        return self


class ExperimentSpec(Contract):
    schema_version: Literal['minimol_experiment_spec_v1'] = 'minimol_experiment_spec_v1'
    id: str
    task_identity: str = Field(pattern=SHA)
    backend: Literal['molecular_baseline', 'rna_ridge', 'molecular_mlp']
    seed: Literal[11] = 11
    device: Literal['cpu'] = 'cpu'
    threads: Literal[2] = 2
    wall_seconds: int = Field(default=60, ge=1, le=300)
    train_seconds: int = Field(default=30, ge=1, le=120)
    max_epochs: int = Field(default=10, ge=1, le=40)
    reference: str | None = None
    reference_report_sha256: str | None = Field(default=None, pattern=SHA)

    @model_validator(mode='after')
    def budget(self):
        if self.backend == 'molecular_mlp' and (not self.reference or not self.reference_report_sha256 or self.train_seconds >= self.wall_seconds):
            raise ValueError('MLP requires reference and wall budget above training budget')
        if self.backend != 'molecular_mlp' and (self.reference is not None or self.reference_report_sha256 is not None):
            raise ValueError('reference only applies to molecular_mlp')
        return self


class ArtifactManifest(Contract):
    schema_version: Literal['minimol_research_artifact_v1'] = 'minimol_research_artifact_v1'
    role: Literal['research_contract', 'experiment_run']
    dataset_identity: str = Field(pattern=SHA)
    task_identity: str = Field(pattern=SHA)
    experiment_identity: str = Field(pattern=SHA)
    files: dict[str, str]
    rights: str
    code_sha256: str = Field(pattern=SHA)

    @model_validator(mode='after')
    def local_files(self):
        for name, value in self.files.items():
            if Path(name).is_absolute() or '..' in Path(name).parts or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
                raise ValueError('relative artifact names and SHA256 required')
        return self


def workspace_path(path, area):
    from minimol.hub import core
    path = Path(path)
    path = (core.WORKSPACE/path).resolve() if not path.is_absolute() else path.resolve()
    if not path.is_relative_to((core.WORKSPACE/area).resolve()):
        raise ValueError(f'path must be below {area}')
    return path


def dataset_spec(assembly):
    root, manifest = load_assembly(workspace_path(assembly, 'data/processed'))
    source = Source.model_validate(manifest['source'])
    require_usable(source)
    if source.adapter == 'geo_utr' and manifest.get('biopolymer') == 'RNA':
        modality, field = 'rna', 'sequence'
    elif source.domain in {'molecule', 'molecule_target'}:
        modality, field = 'molecule', 'smiles'
    else:
        raise ValueError('v1 contracts support molecular-property and reviewed RNA assemblies only')
    splits, frames, context = {}, {}, {}
    context_keys = ['assay_id', 'target_id', 'endpoint', 'units', 'relation', 'label_kind', 'source_id', 'source_version']
    if modality == 'rna':
        context_keys += ['chemistry', 'sequence_alphabet', 'cds_context', 'cell']
    for split in ['train', 'validation']:
        filename = f'{split}.parquet'
        if filename not in manifest['files']:
            raise ValueError('manifest must pin both development partitions')
        frame = pd.read_parquet(root/filename)  # test/heldout never parsed
        required = {field, 'value', 'record_id', 'entity_id', 'group_id', 'split', *context_keys}
        if not required <= set(frame.columns) or frame[list(required-{'target_id'})].isna().any().any():
            raise ValueError('complete explicit inputs, labels, identities and contexts required')
        if set(frame.split) != {split} or frame.record_id.duplicated().any():
            raise ValueError('row split mismatch or duplicate record identity')
        if any(not isinstance(v, str) or not v.strip() for v in frame[field]):
            raise ValueError('nonempty input strings required')
        if modality == 'rna' and not frame.sequence.str.fullmatch('[ACGT]{50}').all():
            raise ValueError('v1 RNA requires directional50nt ACGT spelling')
        if not np.isfinite(frame.value.to_numpy(float)).all():
            raise ValueError('finite observed targets required')
        if source.kind == 'binary' and set(frame.value) != {0., 1.}:
            raise ValueError('both binary classes required in each development partition')
        frames[split] = frame
        splits[split] = SplitSpec(file=filename, sha256=manifest['files'][filename], rows=len(frame),
                                 entities=int(frame.entity_id.nunique()), groups=int(frame.group_id.nunique()))
        for key in context_keys:
            values = sorted(frame[key].dropna().astype(str).unique())
            if key in context and context[key] != values:
                raise ValueError('train/validation context mismatch; no implicit pooling')
            context[key] = values
    a, b = frames.values()
    if set(a.entity_id) & set(b.entity_id) or set(a.group_id) & set(b.group_id) or set(a[field]) & set(b[field]):
        raise ValueError('train/validation input, entity or group overlap')
    if any(len(context[k]) != 1 for k in ['assay_id', 'endpoint', 'units']):
        raise ValueError('one explicit assay/endpoint/unit per v1 task required')
    if source.domain == 'molecule_target' and (not source.target_id or context['target_id'] != [source.target_id]):
        raise ValueError('explicit matched molecular target required')
    return DatasetSpec(id=source.id+'.development.v1', assembly=str(root), assembly_identity=manifest['identity'],
                       source=source, source_payload_sha256=manifest['source_payload_sha256'], modality=modality,
                       input_field=field, target_kind=source.kind, endpoint=context['endpoint'][0], units=context['units'][0],
                       context=context, split_policy=manifest['split_policy'], splits=splits, rights=manifest['rights'],
                       independence_scope='exact input/entity and supplied group disjoint; no additional similarity/homology independence guarantee')


def validate_bundle(bundle, *, recheck_data=True):
    payload = {k: v for k, v in bundle.items() if k != 'identity'}
    if set(payload) != {'schema_version', 'dataset', 'task', 'experiment'} or payload['schema_version'] != 'minimol_research_bundle_v1' or digest(payload) != bundle.get('identity'):
        raise ValueError('research bundle identity/schema mismatch')
    dataset = DatasetSpec.model_validate(payload['dataset'])
    task = TaskSpec.model_validate(payload['task'])
    experiment = ExperimentSpec.model_validate(payload['experiment'])
    if task.dataset_identity != digest(dataset.model_dump()) or experiment.task_identity != digest(task.model_dump()):
        raise ValueError('dataset/task/experiment reference mismatch')
    if (task.modality, task.target_kind) != (dataset.modality, dataset.target_kind):
        raise ValueError('task modality/target incompatible with dataset')
    if experiment.backend == 'rna_ridge' and dataset.modality != 'rna':
        raise ValueError('RNA backend requires RNA modality')
    if experiment.backend.startswith('molecular_') and dataset.modality != 'molecule':
        raise ValueError('molecular backend requires molecular modality')
    if experiment.backend == 'molecular_mlp':
        if dataset.target_kind != 'binary' or dataset.source.domain != 'molecule':
            raise ValueError('existing MLP supports binary molecule tasks only')
        reference = workspace_path(experiment.reference, 'artifacts')
        if sha256_file(reference/'report.json') != experiment.reference_report_sha256:
            raise ValueError('reference report changed from experiment contract')
        report = read_json(reference/'report.json')
        if report.get('schema') != 'minimol_baseline_v1' or 'validation_predictions.parquet' not in report.get('files', {}):
            raise ValueError('MLP reference requires a saved molecular baseline with validation predictions')
        if report['assembly_identity'] != dataset.assembly_identity:
            raise ValueError('reference model belongs to another assembly')
        for name, sha in report['files'].items():
            p = (reference/name).resolve()
            if not p.is_relative_to(reference) or sha256_file(p) != sha:
                raise ValueError('reference model files changed')
    if recheck_data and dataset_spec(dataset.assembly).model_dump() != dataset.model_dump():
        raise ValueError('dataset contract differs from current assembly')
    return dataset, task, experiment


def build(assembly, out, *, backend=None, reference=None):
    dataset = dataset_spec(assembly)
    binary = dataset.target_kind == 'binary'
    task = TaskSpec(id=dataset.id+'.prediction', dataset_identity=digest(dataset.model_dump()), modality=dataset.modality,
                    target_kind=dataset.target_kind, primary_metric='auroc' if binary else 'mae',
                    direction='maximize' if binary else 'minimize', metrics=['auroc', 'auprc', 'brier'] if binary else ['mae', 'rmse', 'spearman'])
    experiment = ExperimentSpec(id=task.id+'.seed11', task_identity=digest(task.model_dump()),
                                backend=backend or ('rna_ridge' if dataset.modality == 'rna' else 'molecular_baseline'),
                                reference=str(workspace_path(reference, 'artifacts')) if reference else None,
                                reference_report_sha256=sha256_file(workspace_path(reference, 'artifacts')/'report.json') if reference else None)
    bundle = dict(schema_version='minimol_research_bundle_v1', dataset=dataset.model_dump(), task=task.model_dump(), experiment=experiment.model_dump())
    bundle['identity'] = digest(bundle)
    validate_bundle(bundle, recheck_data=False)
    out = cache_destination(out, 'artifacts')
    out.mkdir(parents=True)
    write_json(out/'bundle.json', bundle)
    artifact = ArtifactManifest(role='research_contract', dataset_identity=digest(dataset.model_dump()),
                                task_identity=digest(task.model_dump()), experiment_identity=digest(experiment.model_dump()),
                                files={'bundle.json': sha256_file(out/'bundle.json')}, rights=dataset.rights, code_sha256=sha256_file(__file__))
    write_json(out/'artifact_manifest.json', artifact.model_dump())
    return dict(status='CONTRACT_BUILT', bundle_identity=bundle['identity'], modality=dataset.modality,
                backend=experiment.backend, splits={k: v.rows for k, v in dataset.splits.items()}, test_labels_read=False)


def preflight(path):
    return preflight_bundle(read_json(path))


def preflight_bundle(bundle):
    dataset, task, experiment = validate_bundle(bundle)
    parameters = dict(assembly=dataset.assembly)
    operation = 'rna.baseline' if experiment.backend == 'rna_ridge' else 'ml.baseline'
    if experiment.backend == 'molecular_mlp':
        operation = 'ml.neural'
        parameters.update(reference=experiment.reference, seconds=str(experiment.train_seconds), max_epochs=str(experiment.max_epochs))
    return dict(status='PREFLIGHT_PASSED', bundle_identity=bundle['identity'], dataset_identity=task.dataset_identity,
                task_identity=experiment.task_identity, experiment_identity=digest(experiment.model_dump()),
                modality=dataset.modality, primary_metric=task.primary_metric, output_units=dataset.units,
                request=dict(schema_version='minimol_research_request_v1', operation=operation, parameters=parameters,
                             wall_seconds=experiment.wall_seconds), rights=dataset.rights, test_labels_read=False)


def run(path, out):
    from minimol.research import execute
    payload = read_json(path)
    checked = preflight_bundle(payload)
    report = execute(checked['request'], out)
    root = Path(out).resolve()
    write_json(root/'preflight.json', checked)
    write_json(root/'bundle.json', payload)
    scientific = dict(status='NOT_COMPLETED', process_status=report['status'],
                      bundle_identity=payload['identity'], scope='development only; not a model release or superiority claim')
    if report['status'] == 'SUCCEEDED':
        backend = read_json(root/'model/report.json')
        units = backend.get('units')
        if units == [checked['output_units']]:
            units = units[0]
        completed = backend['status'] in {'COMPLETED_DEVELOPMENT_BASELINE', 'COMPLETED_DEVELOPMENT_PILOT'}
        if (backend['assembly_identity'] != payload['dataset']['assembly_identity']
                or (units is not None and units != checked['output_units']) or (completed and units is None)):
            raise ValueError('trained model dataset/units differ from frozen contract')
        scientific.update(status='COMPLETED' if completed else 'INCOMPLETE',
                          backend_status=backend['status'], primary_metric=checked['primary_metric'],
                          primary_metric_value=backend.get('metrics', {}).get(checked['primary_metric']),
                          output_units=units, learned_parameters=backend.get('learned_parameters'))
    write_json(root/'experiment_result.json', scientific)
    names = ['bundle.json', 'preflight.json', 'report.json', 'experiment_result.json']
    if (root/'model/report.json').exists():
        names.append('model/report.json')
    artifact = ArtifactManifest(role='experiment_run', dataset_identity=checked['dataset_identity'],
                                task_identity=checked['task_identity'], experiment_identity=checked['experiment_identity'],
                                files={n: sha256_file(root/n) for n in names},
                                rights=checked['rights'], code_sha256=sha256_file(__file__))
    write_json(root/'artifact_manifest.json', artifact.model_dump())
    return dict(report, experiment_result=scientific)


def verify_artifact(path):
    root = Path(path).resolve()
    artifact = ArtifactManifest.model_validate(read_json(root/'artifact_manifest.json'))
    for name, sha in artifact.files.items():
        candidate = (root/name).resolve()
        if not candidate.is_relative_to(root) or sha256_file(candidate) != sha:
            raise ValueError('research artifact files changed')
    dataset, task, experiment = validate_bundle(read_json(root/'bundle.json'))
    if (artifact.dataset_identity, artifact.task_identity, artifact.experiment_identity) != (
            digest(dataset.model_dump()), digest(task.model_dump()), digest(experiment.model_dump())):
        raise ValueError('artifact contract identity mismatch')
    if (root/'model/report.json').exists():
        backend = read_json(root/'model/report.json')
        for name, sha in backend['files'].items():
            candidate = (root/'model'/name).resolve()
            if not candidate.is_relative_to(root/'model') or sha256_file(candidate) != sha:
                raise ValueError('model artifact changed')
    return dict(status='VERIFIED_RESEARCH_ARTIFACT', role=artifact.role, test_labels_read=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    inspect = sub.add_parser('inspect')
    inspect.add_argument('assembly')
    inspect.add_argument('--out', required=True)
    inspect.add_argument('--backend', choices=['molecular_baseline', 'rna_ridge', 'molecular_mlp'])
    inspect.add_argument('--reference')
    for name in ['preflight', 'run']:
        p = sub.add_parser(name)
        p.add_argument('bundle')
        if name == 'run':
            p.add_argument('--out', required=True)
    sub.add_parser('schemas')
    verify = sub.add_parser('verify')
    verify.add_argument('artifact')
    args = parser.parse_args(argv)
    try:
        if args.command == 'schemas':
            result = {c.__name__: c.model_json_schema() for c in [DatasetSpec, TaskSpec, ExperimentSpec, ArtifactManifest]}
        elif args.command == 'inspect':
            result = build(args.assembly, args.out, backend=args.backend, reference=args.reference)
        elif args.command == 'preflight':
            result = preflight(args.bundle)
        elif args.command == 'verify':
            result = verify_artifact(args.artifact)
        else:
            result = run(args.bundle, args.out)
        print(json.dumps(result, indent=2, allow_nan=False))
        return int(args.command == 'run' and (result['status'] != 'SUCCEEDED' or result['experiment_result']['status'] != 'COMPLETED'))
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f'research-specs: {error}\n')


if __name__ == '__main__':
    raise SystemExit(main())
