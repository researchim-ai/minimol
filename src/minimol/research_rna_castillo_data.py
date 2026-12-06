"""CC-BY-only RNA train/validation task;transfer and future-test targets excluded."""

import argparse
import hashlib

import numpy as np
import pandas as pd

from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_rna_castillo_partition import role as allocated_role
from minimol.research_rna_castillo_source import verify
from minimol.tracking import sha256_file


def training_role(group):
    n=int(hashlib.sha256(('rna-castillo-development-v1:'+group).encode()).hexdigest()[:16],16)%100
    return 'validation' if n<20 else 'train'


def prepare(config,out):
    c=read_json(config)
    if c['schema']!='minimol_rna_castillo_training_data_protocol_v1':
        raise ValueError('new-only measured RNA task required')
    for name,digest in c['pins'].items():
        if sha256_file(WORKSPACE/name)!=digest:
            raise ValueError('RNA training-task dependency changed')
    root=(WORKSPACE/c['partition']).resolve()
    if not root.is_relative_to((WORKSPACE/'artifacts').resolve()):
        raise ValueError('local target-blind source allocation required')
    report=read_json(root/'report.json')
    raw,_=verify(c['source'])
    parts=[]
    future=[]
    for cohort,file,field in [('n50','Fig_S14.csv','MRL'),('n25','Fig_S13.csv','MRL_avg')]:
        p=root/f'{cohort}_development_inputs.parquet'
        if sha256_file(p)!=report['files'][p.name]:
            raise ValueError('development inputs changed')
        f=pd.read_parquet(p)
        if not f.role.eq('development').all() or not f.group_id.map(allocated_role).eq('development').all():
            raise ValueError('only allocated development groups may train')
        f['role']=f.group_id.map(training_role)
        # The group role above is fixed before any new development MRL decoding.
        text=pd.read_csv(raw/file,usecols=['UTR',field],dtype=str,keep_default_na=False).iloc[f.source_row.to_numpy()]
        if not np.array_equal(text.UTR,f.sequence):
            raise ValueError('development source sequence alignment changed')
        f['value']=pd.to_numeric(text[field],errors='coerce').to_numpy(float)
        if np.isfinite(f.value).mean()<.99:
            raise ValueError('development finite-target QC failed')
        parts.append(f)
        p=root/f'{cohort}_future_test_inputs.parquet'
        if sha256_file(p)!=report['files'][p.name]:
            raise ValueError('future test inputs changed')
        closed=pd.read_parquet(p)
        if not closed.role.eq('future_test').all():
            raise ValueError('closed future inputs required')
        future.append(closed)
    frame=pd.concat(parts,ignore_index=True)
    invalid=int((~np.isfinite(frame.value)).sum())
    frame=frame.loc[np.isfinite(frame.value)].copy()
    out=cache_destination(out,'artifacts')
    out.mkdir(parents=True)
    write_json(out/'protocol.json',c)
    roles={}
    for name in ['train','validation']:
        f=frame.loc[frame.role==name].drop(columns='role').reset_index(drop=True)
        if f.empty:
            raise ValueError('nonempty grouped training roles required')
        f.drop(columns='value').to_parquet(out/f'{name}_inputs.parquet',index=False)
        f[['record_id','value']].to_parquet(out/f'{name}_labels.parquet',index=False)
        roles[name]=dict(rows=len(f),groups=f.group_id.nunique(),cohorts=f.cohort.value_counts().to_dict())
    if set(frame.loc[frame.role=='train'].group_id)&set(frame.loc[frame.role=='validation'].group_id):
        raise ValueError('training family grouping leaked')
    closed=pd.concat(future,ignore_index=True).drop(columns='role')
    closed.to_parquet(out/'future_test_inputs.parquet',index=False)
    result=dict(schema='minimol_rna_castillo_training_data_v1',status='READY_NEW_ONLY_RNA_TRAIN_VALIDATION',
        target='processed experimental MRL,ribosomes_per_mRNA;N25authorMRL_avg/N50MRL',roles=roles,
        rows=len(frame),nonfinite_development_targets_excluded=invalid,future_test_inputs=len(closed),
        future_test_labels_materialized=False,future_test_targets_numerically_decoded=False,
        transfer_targets_used_for_training=False,originalSample2019_data_used_for_training=False,
        chemistry='unmodifiedU per study',reporter='eGFP',cell_context='HEK293T',leader_context='fullyrandom_end',
        biological_gene_ids_available=False,independent_laboratory=False,source_license='CC-BY-4.0',
        new_model_fits=0,automatic_publication=False,files={p.name:sha256_file(p) for p in out.iterdir()})
    write_json(out/'report.json',result)
    return result


def load(run,roles=('train','validation')):
    root=(WORKSPACE/run).resolve()
    if not root.is_relative_to((WORKSPACE/'artifacts').resolve()):
        raise ValueError('local prepared task required')
    report=read_json(root/'report.json')
    if report['schema']!='minimol_rna_castillo_training_data_v1':
        raise ValueError('new-only RNA task required')
    result={}
    for name in roles:
        if name not in {'train','validation'}:
            raise ValueError('future test labels are unavailable until a separate frozen assessment')
        frames=[]
        for suffix in ['inputs','labels']:
            p=root/f'{name}_{suffix}.parquet'
            if sha256_file(p)!=report['files'][p.name]:
                raise ValueError('RNA task part changed')
            frames.append(pd.read_parquet(p))
        if not np.array_equal(frames[0].record_id,frames[1].record_id) or 'value' in frames[0]:
            raise ValueError('separate aligned prediction inputs/labels required')
        result[name]=frames[0].merge(frames[1],on='record_id',validate='1:1')
    return report,result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('config')
    p.add_argument('--out',required=True)
    args=p.parse_args(argv)
    prepare(args.config,args.out)


if __name__=='__main__':
    main()
