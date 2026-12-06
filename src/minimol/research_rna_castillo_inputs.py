"""Outcome-blind new-library inputs and conservative prior-sequence exclusion."""

import argparse
import hashlib

import numpy as np
import pandas as pd

from minimol import research_rna_variable as old
from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_rna_castillo_source import verify
from minimol.tracking import sha256_file

SPEC={'n25':('Fig_S13.csv',['Reads_rep1','Reads_rep2'],25),'n50':('Fig_S14.csv',['Reads'],50)}


def metadata_frame(path,cohort):
    file,reads,length=SPEC[cohort]
    raw=pd.read_csv(path/file,usecols=['UTR',*reads],dtype=str,keep_default_na=False)
    valid=raw.UTR.str.fullmatch('[ACGT]{'+str(length)+'}')
    frame=pd.DataFrame(dict(sequence=raw.UTR,source_row=np.arange(len(raw)),cohort=cohort,valid=valid))
    counts=np.column_stack([pd.to_numeric(raw[col],errors='coerce').to_numpy(float) for col in reads])
    frame['reads_min']=np.min(counts,axis=1)
    frame['reads_valid']=np.isfinite(counts).all(1)&(counts>=0).all(1)&(counts==np.floor(counts)).all(1)
    return frame


def prepare(config,out):
    c=read_json(config)
    if c['schema']!='minimol_rna_castillo_inputs_protocol_v1' or c['minimum_reads']!=100:
        raise ValueError('fixed outcome-blind sequence protocol required')
    for name,digest in c['pins'].items():
        if sha256_file(WORKSPACE/name)!=digest:
            raise ValueError('input audit dependency changed')
    raw,source=verify(c['source'])
    frames=[metadata_frame(raw,name) for name in ['n25','n50']]
    frame=pd.concat(frames,ignore_index=True)
    prior=old.source_inputs()
    variable=WORKSPACE/c['prior_variable']
    if sha256_file(variable)!=c['prior_variable_sha256']:
        raise ValueError('prior variable input identity changed')
    seq=pd.read_csv(variable,usecols=['utr'],dtype=str,keep_default_na=False).utr
    if not seq.str.fullmatch('[ACGT]{25,100}').all():
        raise ValueError('prior input schema changed')
    prior.update(seq)
    valid=frame.loc[frame.valid].copy().reset_index(drop=True)
    print('GROUPING_NEW_AND_PRIOR_INPUTS_NO_TARGETS',len(valid),len(prior),flush=True)
    groups,blocked,audit=old.suffix_groups(valid.sequence,prior)
    valid['group_id']=groups
    valid['prior_neighbor']=blocked
    duplicate=valid.sequence.duplicated(keep=False)
    eligible=~blocked&~duplicate&valid.reads_valid&valid.reads_min.ge(100)
    selected=valid.loc[eligible].copy()
    filehash={name:next(row['sha256'] for row in source['files'] if row['file']==SPEC[name][0]) for name in SPEC}
    selected['record_id']=[hashlib.sha256((filehash[row.cohort]+':'+str(row.source_row)).encode()).hexdigest() for row in selected.itertuples()]
    out=cache_destination(out,'artifacts')
    out.mkdir(parents=True)
    write_json(out/'protocol.json',c)
    cohorts={}
    for name in SPEC:
        part=selected.loc[selected.cohort==name].drop(columns=['valid','reads_valid','prior_neighbor']).reset_index(drop=True)
        if part.empty:
            raise ValueError('empty new-library cohort;do not weaken exclusion')
        part.to_parquet(out/f'{name}_inputs.parquet',index=False)
        cohorts[name]=dict(rows=len(part),groups=part.group_id.nunique(),length=SPEC[name][2])
    result=dict(schema='minimol_rna_castillo_inputs_v1',status='READY_FROZEN_CROSS_LEADER_INPUTS',
        raw_rows=len(frame),invalid_sequences=int((~frame.valid).sum()),valid_rows=len(valid),
        duplicate_sequence_rows=int(duplicate.sum()),prior_neighbor_rows=int(blocked.sum()),
        low_or_invalid_read_rows=int((~valid.reads_valid|valid.reads_min.lt(100)).sum()),cohorts=cohorts,
        cross_library_shared_groups=len(set(selected.loc[selected.cohort=='n25'].group_id)&set(selected.loc[selected.cohort=='n50'].group_id)),
        grouping=audit,outcome_columns_selected=[],outcomes_numerically_decoded=False,
        context='CastilloHair2024 fully random end 25/50nt;HEK293T/eGFP;unmodifiedU per study;different5primeleader from Sample2019',
        independent_laboratory=False,new_experimental_library=True,assay_identity_equals_training=False,
        sequence_operations='no crop,reverse-complement,prefix invention or sequence repair',
        automatic_training=False,automatic_publication=False,files={p.name:sha256_file(p) for p in out.iterdir()})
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
