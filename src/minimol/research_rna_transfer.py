"""Frozen-model RNA replicate transfer with exact and Hamming-one source exclusion."""
import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from minimol import research_regression as mlp
from minimol import research_rna_encoder as cnn
from minimol import research_rna_evaluation as evaluation
from minimol import research_rna_recipe as recipe
from minimol import research_rna_series as cnn_series
from minimol import research_series as mlp_series
from minimol.hub import rna
from minimol.hub.core import cache_destination, digest, read_json, write_json
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file

SOURCE_ID = 'geo.sample2019_egfp_unmod_rep1'
URL = 'https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM3130nnn/GSM3130435/suppl/GSM3130435_egfp_unmod_1.csv.gz'
PAYLOAD_SHA = '23bbd468ff6c6905f11e7dfdd7509601730e0f99c8ad2a78f37f3dfe99c31719'
PAYLOAD_BYTES = 63726742


def fetch(out):
    out = cache_destination(out, 'data/raw')
    out.mkdir(parents=True)
    temp = out/'download.part'
    target = out/URL.rsplit('/',1)[1]
    started, size = time.monotonic(), 0
    try:
        with urllib.request.urlopen(URL, timeout=30) as response, temp.open('wb') as handle:
            while block := response.read(1024*1024):
                size += len(block)
                if size > PAYLOAD_BYTES or time.monotonic()-started > 120:
                    raise ValueError('pinned source download limit exceeded')
                handle.write(block)
        if size != PAYLOAD_BYTES or sha256_file(temp) != PAYLOAD_SHA:
            raise ValueError('RNA replicate payload changed; review revision')
        temp.rename(target)
    finally:
        temp.unlink(missing_ok=True)
    result = dict(source_id=SOURCE_ID,url=URL,bytes=size,sha256=PAYLOAD_SHA,payload=str(target),
                  raw_rows_parsed=False,rights='LOCAL_USE;GEO/submitter rights;no release approval')
    write_json(out/'acquisition.json',result)
    return result


def exclude_neighbors(sequences, source_sequences):
    """Two disjoint exact25nt keys catch every Hamming<=1 match at length50."""
    source = set(source_sequences)
    sequences = list(sequences)
    if any(not isinstance(s,str) or len(s)!=50 or set(s)-set('ACGT') for s in [*source,*sequences]):
        raise ValueError('exact directional50nt ACGT required')
    left, right = {}, {}
    for s in source:
        left.setdefault(s[:25],set()).add(s[25:])
        right.setdefault(s[25:],set()).add(s[:25])
    result = []
    for s in sequences:
        if s in source:
            result.append('exact_source_overlap')
            continue
        near = any(sum(a!=b for a,b in zip(s[25:],suffix,strict=True)) <= 1 for suffix in left.get(s[:25],()))
        near = near or any(sum(a!=b for a,b in zip(s[:25],prefix,strict=True)) <= 1 for prefix in right.get(s[25:],()))
        result.append('source_hamming_one' if near else 'eligible_unseen_distance_at_least_two')
    return result


def normalize_target(raw):
    if not {'utr','total_reads','rl'} <= set(raw):
        raise ValueError('original replicate1 utr/total_reads/rl required')
    seq = raw.utr.astype(str)
    total = pd.to_numeric(raw.total_reads,errors='coerce')
    values = pd.to_numeric(raw.rl,errors='coerce')
    valid = seq.str.fullmatch('[ACGT]{50}') & np.isfinite(total) & (total>=100) & np.isfinite(values) & values.between(0,11)
    frame = pd.DataFrame(dict(sequence=seq[valid],value=values[valid],total_reads=total[valid]))
    frame['entity_id'] = frame.sequence.map(lambda s:'rna:'+hashlib.sha256(s.encode()).hexdigest())
    conflicts = frame.groupby('entity_id').value.nunique()
    bad = set(conflicts[conflicts>1].index)
    n_conflicting = int(frame.entity_id.isin(bad).sum())
    before = len(frame)
    frame = frame[~frame.entity_id.isin(bad)].drop_duplicates('entity_id').copy()
    frame['group_id'] = frame.entity_id
    frame['record_id'] = 'GSM3130435:'+frame.entity_id
    for key,value in dict(assay_id='GSM3130435|HEK293T|eGFP|unmodified_U',source_id=SOURCE_ID,
                          source_version='GSM3130435-2018-05-04-sha256-23bbd468ff6c',cell='HEK293T',
                          units='ribosomes_per_mRNA',chemistry='unmodified_U',label_kind='experimental_fit',
                          cds_context='not sequenced in target table;eGFP from GEO metadata').items():
        frame[key] = value
    audit = dict(raw_rows=len(raw),rejected_quality_or_context=int((~valid).sum()),
                 conflicting_rows_quarantined=n_conflicting,exact_duplicate_rows_removed=before-n_conflicting-len(frame),
                 minimum_total_reads=100,input_format='exact50nt UTR only;CDS not in table',read_depth_field='total_reads',
                 bases_added_or_removed=False,rc_equivalence=False,replicate_pooling=False,chemistry_pooling=False,
                 partition='external-to-trained-replicate evaluation only;no train/test repartition')
    return frame.reset_index(drop=True),audit


def dependencies():
    return recipe.dependencies() | {'research_rna_recipe.py':sha256_file(recipe.__file__),
                                    'research_rna_evaluation.py':sha256_file(evaluation.__file__)}


def freeze(plan_path, out):
    plan = read_json(plan_path)
    if (plan.get('schema') != 'minimol_rna_transfer_plan_v3' or plan['source_id'] != SOURCE_ID
            or plan['target_sha256'] != PAYLOAD_SHA or plan['exclusion'] != 'all_source_raw_exact_and_hamming_le1'
            or plan['training'] or plan['calibration'] or plan['publication'] or plan['gpu']
            or plan['target_read_depth_field'] != 'total_reads' or plan['target_sequence_format'] != '50nt_utr_only' or plan['minimum_rows'] != 100 or plan['cell_mapping'] != {'legacy_training':'HEK293','primary_metadata':'HEK293T'}):
        raise ValueError('reviewed fixed no-fit replicate-transfer plan required')
    reference = workspace_path(plan['reference_lock'],'artifacts')
    if sha256_file(reference/'lock.json') != plan['reference_lock_sha256']:
        raise ValueError('original frozen model lock changed')
    old_lock,_ = evaluation.validate_lock(reference)
    if len(old_lock['families']['candidate']) != 3:
        raise ValueError('all fixed candidate seeds required')
    out = cache_destination(out,'artifacts')
    out.mkdir(parents=True)
    write_json(out/'plan.json',plan)
    result = dict(schema='minimol_rna_transfer_lock_v3',plan_sha256=sha256_file(out/'plan.json'),
                  reference_lock=str(reference),reference_lock_sha256=sha256_file(reference/'lock.json'),
                  families=old_lock['families'],report_pins=old_lock['report_pins'],
                  code_sha256=sha256_file(__file__),dependencies=dependencies(),target_labels_read=False,
                  scope='fixed previously trained models;no fit/calibration/model selection on replicate')
    result['identity'] = digest(result)
    write_json(out/'lock.json',result)
    return result


def validate_lock(root):
    root = Path(root)
    lock,plan = read_json(root/'lock.json'),read_json(root/'plan.json')
    if (lock.get('schema') != 'minimol_rna_transfer_lock_v3'
            or digest({k:v for k,v in lock.items() if k!='identity'}) != lock['identity']
            or lock['code_sha256'] != sha256_file(__file__) or lock['dependencies'] != dependencies()
            or sha256_file(root/'plan.json') != lock['plan_sha256']
            or sha256_file(Path(lock['reference_lock'])/'lock.json') != lock['reference_lock_sha256']):
        raise ValueError('transfer lock/code/plan changed')
    evaluation.validate_lock(lock['reference_lock'])
    for path,sha in lock['report_pins'].items():
        if sha256_file(path)!=sha:
            raise ValueError('frozen transfer model changed')
    return lock,plan


def prepare(lock_path, out):
    lock,plan = validate_lock(lock_path)
    payload = workspace_path(plan['target_payload'],'data/raw')
    source = workspace_path(plan['original_payload'],'data/raw')
    if sha256_file(payload)!=PAYLOAD_SHA or sha256_file(source)!=rna.PAYLOAD_SHA:
        raise ValueError('original or target replicate bytes changed')
    out = cache_destination(out,'artifacts')
    # Source exclusion uses ALL valid raw sequence identities, not labels or QC membership.
    raw_source = pd.read_csv(source,usecols=['utr']).utr.astype(str)
    source_sequences = set(raw_source[raw_source.str.fullmatch('[ACGT]{50}ATGGGCGAA')].str[:50])
    frame,audit = normalize_target(pd.read_csv(payload,usecols=['utr','total_reads','rl']))
    frame['eligibility'] = exclude_neighbors(frame.sequence,source_sequences)
    counts = {str(k):int(v) for k,v in frame.eligibility.value_counts().items()}
    selected = frame[frame.eligibility=='eligible_unseen_distance_at_least_two'].copy()
    out.mkdir(parents=True)
    frame[['record_id','entity_id','eligibility']].to_parquet(out/'eligibility.parquet',index=False)
    selected.to_parquet(out/'evaluation.parquet',index=False)
    report = dict(schema='minimol_rna_transfer_data_v3',status='READY_FOR_TRANSFER' if len(selected)>=plan['minimum_rows'] else 'INSUFFICIENT_UNSEEN_ROWS',
                  lock_path=str(Path(lock_path).resolve()),lock_identity=lock['identity'],source_raw_unique_sequences=len(source_sequences),
                  quality_audit=audit,eligibility_counts=counts,rows=len(selected),source_id=SOURCE_ID,
                  target_labels_read=True,training=False,units='ribosomes_per_mRNA',cell='HEK293T',
                  code_sha256=sha256_file(__file__),files={p.name:sha256_file(p) for p in out.iterdir()},
                  scope='same study/different replicate;exact and Hamming1 excluded against all source raw;not arbitrary homology or independent laboratory guarantee')
    write_json(out/'report.json',report)
    return report


def checked_data(root):
    root = Path(root)
    report = read_json(root/'report.json')
    if report.get('schema')!='minimol_rna_transfer_data_v3' or report['code_sha256']!=sha256_file(__file__):
        raise ValueError('transfer data runtime changed')
    lock,_ = validate_lock(report['lock_path'])
    if report['lock_identity']!=lock['identity']:
        raise ValueError('transfer data identity differs')
    for name,sha in report['files'].items():
        p = (root/name).resolve()
        if not p.is_relative_to(root.resolve()) or sha256_file(p)!=sha:
            raise ValueError('transfer data file changed')
    if report['status']!='READY_FOR_TRANSFER':
        raise ValueError('insufficient unseen sequences;no model scoring')
    frame = pd.read_parquet(root/'evaluation.parquet')
    if len(frame)!=report['rows'] or frame.entity_id.duplicated().any():
        raise ValueError('transfer rows/identities differ')
    return lock,report,frame


def predict_families(families, frame):
    x,_ = mlp.scale_features(*mlp.raw_features(frame,'rna'))
    tensor,onehot = torch.tensor(x.toarray()),cnn.encode(frame.sequence)
    predictions = {}
    for family,paths in families.items():
        rows = []
        for i,path in enumerate(paths):
            if family in {'candidate','old_cnn'}:
                loader = recipe.runtime if family=='candidate' else cnn.runtime if i==0 else cnn_series.runtime
                model,stats,_ = loader(path)
                pred = cnn.values(model,onehot,stats['mean'],stats['scale'])
            else:
                model,stats,_ = mlp.runtime(path) if i==0 else mlp_series.runtime(path)[:3]
                if family=='ridge':
                    pred = joblib.load(Path(path)/'ridge.joblib').predict(x).astype(float)*stats['target']['scale']+stats['target']['mean']
                else:
                    pred = mlp.values(model,tensor,stats['target']['mean'],stats['target']['scale'])
            rows.append(pred)
        predictions[family] = np.asarray(rows)
    return predictions


def evaluate(data, out):
    torch.set_num_threads(2)
    lock,manifest,frame = checked_data(data)
    out = cache_destination(out,'artifacts')
    predictions = predict_families(lock['families'],frame)
    result = evaluation.score_arrays(frame.value.to_numpy(float),predictions,frame.group_id.to_numpy())
    out.mkdir(parents=True)
    saved = frame[['record_id','group_id','value']].rename(columns={'value':'target'}).copy()
    for family,values in predictions.items():
        for seed,row in zip([11,29,47],values):
            saved[f'{family}_{seed}'] = row
    saved.to_parquet(out/'predictions.parquet',index=False)
    report = dict(schema='minimol_rna_replicate_transfer_v3',status='COMPLETED_FROZEN_REPLICATE_TRANSFER',**result,
                  data=str(Path(data).resolve()),data_report_sha256=sha256_file(Path(data)/'report.json'),
                  lock_identity=lock['identity'],rows=len(frame),training=False,calibration=False,
                  target_labels_read=True,source_id=SOURCE_ID,units=manifest['units'],cell='HEK293T',
                  code_sha256=sha256_file(__file__),dependencies=dependencies(),
                  files={'predictions.parquet':sha256_file(out/'predictions.parquet')},publication=False,
                  scope=manifest['scope']+';zero shot across replicate;not comparison to published external model;no release approval')
    write_json(out/'report.json',report)
    return report


def verify(run):
    root = Path(run).resolve()
    report = read_json(root/'report.json')
    if report.get('schema')!='minimol_rna_replicate_transfer_v3' or report['code_sha256']!=sha256_file(__file__) or report['dependencies']!=dependencies():
        raise ValueError('transfer evaluation runtime changed')
    if sha256_file(Path(report['data'])/'report.json')!=report['data_report_sha256']:
        raise ValueError('transfer data report changed')
    lock,_,frame = checked_data(report['data'])
    if lock['identity']!=report['lock_identity']:
        raise ValueError('transfer evaluation lock differs')
    for name,sha in report['files'].items():
        p = (root/name).resolve()
        if not p.is_relative_to(root) or sha256_file(p)!=sha:
            raise ValueError('transfer predictions changed')
    saved = pd.read_parquet(root/'predictions.parquet')
    if not np.array_equal(saved.record_id,frame.record_id) or not np.array_equal(saved.target,frame.value):
        raise ValueError('transfer predictions/targets misaligned')
    predictions = {family:np.stack([saved[f'{family}_{s}'].to_numpy(float) for s in ([11] if family=='ridge' else [11,29,47])]) for family in ['candidate','old_cnn','mlp','ridge']}
    result = evaluation.score_arrays(frame.value.to_numpy(float),predictions,frame.group_id.to_numpy())
    if any(report[k]!=value for k,value in result.items()):
        raise ValueError('transfer metrics differ')
    return dict(status='VERIFIED_TRANSFER_METRICS_AND_IDENTITIES',rows=len(frame),primary_success=report['primary_success'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command',required=True)
    p = sub.add_parser('fetch')
    p.add_argument('--out',required=True)
    for name,parameter in [('freeze','config'),('prepare','run'),('evaluate','run'),('verify','run')]:
        p = sub.add_parser(name)
        p.add_argument(parameter)
        if name!='verify':
            p.add_argument('--out',required=True)
    args = parser.parse_args(argv)
    try:
        if args.command=='fetch':
            result=fetch(args.out)
        elif args.command=='freeze':
            result=freeze(args.config,args.out)
        elif args.command=='prepare':
            result=prepare(args.run,args.out)
        elif args.command=='evaluate':
            result=evaluate(args.run,args.out)
        else:
            result=verify(args.run)
        print(json.dumps(result,indent=2,allow_nan=False))
    except (ValueError,KeyError,OSError) as error:
        parser.exit(2,f'rna-transfer: {error}\n')


if __name__=='__main__':
    main()
