"""Target-blind source allocation before the first MRL decode;reserve future model test."""

import argparse
import hashlib

import pandas as pd

from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.tracking import sha256_file

ROLES=['transfer','development','future_test']


def role(group):
    n=int(hashlib.sha256(('rna-castillo-roles-v1:'+group).encode()).hexdigest()[:16],16)%100
    return 'transfer' if n<20 else 'development' if n<90 else 'future_test'


def prepare(config,out):
    c=read_json(config)
    if c['schema']!='minimol_rna_castillo_partition_protocol_v1':
        raise ValueError('prospective target-blind source partition required')
    for name,digest in c['pins'].items():
        if sha256_file(WORKSPACE/name)!=digest:
            raise ValueError('partition input changed')
    root=(WORKSPACE/c['inputs']).resolve()
    if not root.is_relative_to((WORKSPACE/'artifacts').resolve()):
        raise ValueError('local sequence inputs required')
    r=read_json(root/'report.json')
    if r['schema']!='minimol_rna_castillo_inputs_v1' or r['outcomes_numerically_decoded']:
        raise ValueError('inputs must precede numerical target decoding')
    out=cache_destination(out,'artifacts')
    out.mkdir(parents=True)
    rows=[]
    for cohort in ['n50','n25']:
        p=root/f'{cohort}_inputs.parquet'
        if sha256_file(p)!=r['files'][p.name]:
            raise ValueError('sequence inputs changed')
        f=pd.read_parquet(p)
        f['role']=f.group_id.map(role)
        if f.record_id.duplicated().any():
            raise ValueError('unique record IDs required')
        for name in ROLES:
            part=f.loc[f.role==name].reset_index(drop=True)
            if part.empty:
                raise ValueError('all allocated cohorts must be nonempty')
            part.to_parquet(out/f'{cohort}_{name}_inputs.parquet',index=False)
            rows.append(dict(cohort=cohort,role=name,rows=len(part),groups=part.group_id.nunique()))
    write_json(out/'protocol.json',c)
    result=dict(schema='minimol_rna_castillo_partition_v1',status='READY_TARGET_BLIND_ROLES',cohorts=rows,
        rule='group hash:20%transfer,70%development,10%futuretest;no sequence splits within group',
        outcomes_numerically_decoded=False,model_predictions_read=False,
        amendment='Supersedes all-input scoring scope before any targets;frozen models/metric/QC unchanged.',
        future_test_labels_closed=True,development_labels_closed=True,automatic_publication=False,
        files={p.name:sha256_file(p) for p in out.iterdir()})
    write_json(out/'report.json',result)
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('config')
    p.add_argument('--out',required=True)
    args=p.parse_args(argv)
    prepare(args.config,args.out)


if __name__=='__main__':
    main()
