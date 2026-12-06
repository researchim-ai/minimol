"""Measured-task chat exports and strict numeric scoring shared by LLM and ML workflows."""
import argparse
import json
import math
from itertools import zip_longest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from minimol.hub.core import cache_destination, digest, read_json, write_json
from minimol.research_specs import validate_bundle
from minimol.tracking import sha256_file

FILES = {'bundle.json', 'train.jsonl', 'validation_prompts.jsonl', 'validation_answers.jsonl'}


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate JSON field')
        result[key] = value
    return result


def read_lines(path):
    with Path(path).open() as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line, object_pairs_hook=unique_object)


def write_lines(path, rows):
    with Path(path).open('w') as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False)+'\n')


def selected_rows(dataset, split, limit):
    if split not in {'train', 'validation'} or type(limit) is not int or limit < 0:
        raise ValueError('train/validation split and nonnegative integer row limit required')
    frame = pd.read_parquet(Path(dataset.assembly)/dataset.splits[split].file)
    # Selection is independent of targets; a limited cohort need not retain both classes.
    frame = frame.copy()
    frame['_export_id'] = [digest(dict(assembly=dataset.assembly_identity, split=split, record_id=str(v))) for v in frame.record_id]
    frame = frame.sort_values('_export_id', kind='stable')
    return frame.iloc[:limit] if limit else frame


def example(row, dataset, task, split):
    binary = dataset.target_kind == 'binary'
    instruction = ('Estimate the probability that the recorded binary assay outcome is 1. '
                   'Use a number from 0 to 1; this is not clinical risk.' if binary else
                   'Predict the recorded numeric endpoint in the specified units.')
    system = instruction+' Return only a JSON object with one numeric field: prediction. Do not generate an explanation.'
    context = {k: str(row[k]) for k in dataset.context if pd.notna(row[k])}
    user = dict(task_id=task.id, endpoint=dataset.endpoint, units=dataset.units,
                input=dict(modality=dataset.modality, field=dataset.input_field, value=str(row[dataset.input_field])),
                measurement_context=context)
    # The user prompt is built by an allowlist; value/targets never enter the prompt.
    result = dict(id=row['_export_id'], split=split, entity_id=str(row.entity_id), group_id=str(row.group_id),
                  source_record_id=str(row.record_id),
                  provenance=dict(source_id=dataset.source.id, source_version=dataset.source.version,
                                  source_payload_sha256=dataset.source_payload_sha256, assembly_identity=dataset.assembly_identity),
                  messages=[dict(role='system', content=system), dict(role='user', content=json.dumps(user, sort_keys=True, allow_nan=False))])
    answer = dict(id=result['id'], target=float(row.value), units=dataset.units,
                  entity_id=result['entity_id'], group_id=result['group_id'])
    if split == 'train':
        result['messages'].append(dict(role='assistant', content=json.dumps(dict(prediction=float(row.value)), allow_nan=False)))
    return result, answer


def export(bundle_path, out, *, max_train=0, max_validation=0):
    if any(type(n) is not int or n < 0 for n in [max_train, max_validation]):
        raise ValueError('nonnegative integer export limits required;0means all rows')
    bundle = read_json(bundle_path)
    dataset, task, _ = validate_bundle(bundle)
    out = cache_destination(out, 'artifacts')
    out.mkdir(parents=True)
    write_json(out/'bundle.json', bundle)
    counts = {}
    for split, limit in [('train', max_train), ('validation', max_validation)]:
        rows = selected_rows(dataset, split, limit)
        if rows.empty:
            raise ValueError('nonempty train and validation export required')
        write_lines(out/('train.jsonl' if split == 'train' else 'validation_prompts.jsonl'),
                    (example(row, dataset, task, split)[0] for _, row in rows.iterrows()))
        if split == 'validation':
            write_lines(out/'validation_answers.jsonl', (example(row, dataset, task, split)[1] for _, row in rows.iterrows()))
        counts[split] = dict(rows=len(rows), source_rows=dataset.splits[split].rows,
                             complete=len(rows) == dataset.splits[split].rows,
                             groups=int(rows.group_id.nunique()), positive=int(rows.value.sum()) if dataset.target_kind == 'binary' and split == 'train' else None)
    manifest = dict(schema='minimol_supervised_export_v1', bundle_identity=bundle['identity'],
                    dataset_identity=digest(dataset.model_dump()), task_identity=digest(task.model_dump()),
                    modality=dataset.modality, target_kind=dataset.target_kind, units=dataset.units,
                    limits=dict(train=max_train, validation=max_validation), splits=counts,
                    selection='ascending SHA256(assembly,split,record_id), no label-value selection',
                    validation_answers_host_only=True, train_file='train.jsonl', test_labels_read=False,
                    template_version='numeric_measured_task_chat_v1', source=dataset.source.model_dump(), rights=dataset.rights,
                    labels='observed experimental measurements/fits only; no generated explanations or teacher labels',
                    code_sha256=sha256_file(__file__), files={n: sha256_file(out/n) for n in sorted(FILES)},
                    scope='local task-format export; not LLM training, scientific reasoning, calibrated probability or model release evidence')
    manifest['identity'] = digest(manifest)
    write_json(out/'manifest.json', manifest)
    return dict(status='EXPORTED_REAL_TASK_DATA', export_identity=manifest['identity'], splits=counts,
                modality=dataset.modality, test_labels_read=False)


def metadata(root):
    root = Path(root).resolve()
    manifest = read_json(root/'manifest.json')
    payload = {k: v for k, v in manifest.items() if k != 'identity'}
    if (manifest.get('schema') != 'minimol_supervised_export_v1' or digest(payload) != manifest.get('identity')
            or set(manifest['files']) != FILES or manifest['train_file'] != 'train.jsonl'):
        raise ValueError('export manifest identity/schema/file inventory changed')
    if sha256_file(root/'bundle.json') != manifest['files']['bundle.json']:
        raise ValueError('export bundle changed')
    bundle = read_json(root/'bundle.json')
    dataset, task, _ = validate_bundle(bundle, recheck_data=False)
    if (bundle['identity'] != manifest['bundle_identity'] or digest(dataset.model_dump()) != manifest['dataset_identity']
            or digest(task.model_dump()) != manifest['task_identity'] or dataset.rights != manifest['rights']
            or dataset.source.model_dump() != manifest['source'] or dataset.units != manifest['units']
            or dataset.target_kind != manifest['target_kind'] or dataset.modality != manifest['modality']):
        raise ValueError('export and source/task contract mismatch')
    return root, manifest, bundle, dataset, task


def training_rows(path, *, split='train'):
    """The training adapter has no route to validation prompts or private targets."""
    if split != 'train':
        raise ValueError('training adapter rejects evaluation split before private file access')
    root, manifest, _, _, _ = metadata(path)
    if sha256_file(root/'train.jsonl') != manifest['files']['train.jsonl']:
        raise ValueError('training export changed')
    for row in read_lines(root/'train.jsonl'):
        if row.get('split') != 'train' or [m['role'] for m in row['messages']] != ['system', 'user', 'assistant']:
            raise ValueError('only train examples with explicit assistant targets accepted')
        yield row


def verify(path):
    root, manifest, bundle, dataset, task = metadata(path)
    validate_bundle(bundle)  # checks current source assembly; never parses test Parquet
    for name, sha in manifest['files'].items():
        if sha256_file(root/name) != sha:
            raise ValueError('supervised export file changed')
    ids, groups, counts = {}, {}, {}
    for split in ['train', 'validation']:
        rows = selected_rows(dataset, split, manifest['limits'][split])
        expected = (example(row, dataset, task, split)[0] for _, row in rows.iterrows())
        actual = read_lines(root/('train.jsonl' if split == 'train' else 'validation_prompts.jsonl'))
        ids[split], groups[split], count = set(), set(), 0
        for observed, reference in zip_longest(actual, expected):
            if observed != reference:
                raise ValueError('export prompts/labels differ from measured source or frozen template')
            ids[split].add(observed['id'])
            groups[split].add(observed['group_id'])
            count += 1
        if split == 'validation':
            answers = read_lines(root/'validation_answers.jsonl')
            expected_answers = (example(row, dataset, task, split)[1] for _, row in rows.iterrows())
            if any(a != b for a, b in zip_longest(answers, expected_answers)):
                raise ValueError('validation targets differ from source')
        if len(ids[split]) != count or count != manifest['splits'][split]['rows']:
            raise ValueError('duplicate example IDs or row count mismatch')
        counts[split] = count
    if ids['train'] & ids['validation'] or groups['train'] & groups['validation']:
        raise ValueError('export split leakage')
    return dict(status='VERIFIED_MEASURED_CHAT_EXPORT', rows=counts, test_labels_read=False)


def parsed_prediction(row, binary):
    if set(row) == {'id', 'response'} and isinstance(row['response'], str):
        try:
            response = json.loads(row['response'], object_pairs_hook=unique_object)
        except (ValueError, TypeError):
            return None
        if not isinstance(response, dict) or set(response) != {'prediction'}:
            return None
        value = response['prediction']
    elif set(row) == {'id', 'prediction'}:
        value = row['prediction']
    else:
        return None
    if type(value) not in {int, float} or not math.isfinite(value) or (binary and not 0 <= value <= 1):
        return None
    return float(value)


def score(path, predictions, out):
    verify(path)
    root, manifest, _, _, task = metadata(path)
    truth = {r['id']: r['target'] for r in read_lines(root/'validation_answers.jsonl')}
    provided = list(read_lines(predictions))
    seen, pairs, invalid = set(), [], []
    for row in provided:
        if not isinstance(row, dict) or not isinstance(row.get('id'), str) or row['id'] not in truth or row['id'] in seen:
            raise ValueError('unknown, missing or duplicate prediction ID')
        seen.add(row['id'])
        p = parsed_prediction(row, manifest['target_kind'] == 'binary')
        if p is None:
            invalid.append(row['id'])
        else:
            pairs.append((truth[row['id']], p))
    complete = len(pairs) == len(truth)
    metrics = None
    if complete:
        y, p = np.asarray(pairs, float).T
        if manifest['target_kind'] == 'binary':
            metrics = dict(auroc=float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
                           auprc=float(average_precision_score(y, p)) if y.any() else None,
                           brier=float(np.mean((p-y)**2)), accuracy=float(np.mean((p >= .5) == y)))
        else:
            with np.errstate(over='ignore'):
                residual = np.abs(p-y)
            if not np.isfinite(residual).all():
                raise ValueError('finite representable regression residuals required')
            scale = float(residual.max())
            normalized = residual/scale if scale else residual
            corr = spearmanr(y, p).statistic if len(np.unique(y)) > 1 and len(np.unique(p)) > 1 else None
            metrics = dict(mae=float(scale*np.mean(normalized)), rmse=float(scale*np.sqrt(np.mean(normalized**2))),
                           spearman=float(corr) if corr is not None and math.isfinite(corr) else None)
    supported = complete and metrics[task.primary_metric] is not None
    result = dict(schema='minimol_numeric_task_score_v1', status='SCORED' if supported else 'INSUFFICIENT_METRIC_SUPPORT' if complete else 'NOT_SCORABLE',
                  export_identity=manifest['identity'], examples=len(truth), submitted=len(provided), valid=len(pairs),
                  missing_ids=sorted(set(truth)-seen), invalid_ids=invalid, valid_coverage=len(pairs)/len(truth),
                  metrics=metrics, primary_metric=task.primary_metric, units=manifest['units'],
                  prediction_sha256=sha256_file(predictions), test_labels_read=False,
                  scope='strict measured development-task scoring; all expected predictions required for metrics, not scientific reasoning or independent test evidence')
    out = cache_destination(out, 'artifacts')
    write_json(out, result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    ex = sub.add_parser('export')
    ex.add_argument('bundle')
    ex.add_argument('--out', required=True)
    ex.add_argument('--max-train', type=int, default=0)
    ex.add_argument('--max-validation', type=int, default=0)
    check = sub.add_parser('verify')
    check.add_argument('export')
    evaluate = sub.add_parser('score')
    evaluate.add_argument('export')
    evaluate.add_argument('--predictions', required=True)
    evaluate.add_argument('--out', required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'export':
            result = export(args.bundle, args.out, max_train=args.max_train, max_validation=args.max_validation)
        elif args.command == 'verify':
            result = verify(args.export)
        else:
            result = score(args.export, args.predictions, args.out)
        print(json.dumps(result, indent=2, allow_nan=False))
        return int(args.command == 'score' and result['status'] != 'SCORED')
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f'research-data: {error}\n')


if __name__ == '__main__':
    raise SystemExit(main())
