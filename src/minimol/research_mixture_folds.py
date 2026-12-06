"""Outcome-blind, row-balanced family folds inside the original mixture TRAIN set."""

import argparse
import hashlib

import pandas as pd

from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.tracking import sha256_file


def assign(frame):
    if frame.empty or frame.record_id.duplicated().any() or frame.family_id.isna().any():
        raise ValueError('unique family-labelled records required')
    sizes=frame.groupby('family_id').size().to_dict()
    if len(sizes)<3:
        raise ValueError('at least three families required')
    ordered=sorted(sizes,key=lambda g:(-sizes[g],hashlib.sha256(('mixture-inner-v1:'+g).encode()).hexdigest()))
    totals=[0,0,0]
    lookup={}
    for family in ordered:
        fold=min(range(3),key=lambda f:(totals[f],f))
        lookup[family]=fold
        totals[fold]+=sizes[family]
    return pd.DataFrame(dict(record_id=frame.record_id,family_id=frame.family_id,fold=frame.family_id.map(lookup)))


def prepare(config,out):
    c=read_json(config)
    if c['schema']!='minimol_mixture_folds_protocol_v1':
        raise ValueError('fixed metadata-only folds required')
    for name,digest in c['pins'].items():
        if sha256_file(WORKSPACE/name)!=digest:
            raise ValueError('fold dependency changed')
    root=(WORKSPACE/c['data']).resolve()
    if not root.is_relative_to((WORKSPACE/'artifacts').resolve()):
        raise ValueError('local prepared data required')
    report=read_json(root/'report.json')
    path=root/'train_inputs.parquet'
    if report['schema']!='minimol_mixture_data_v1' or sha256_file(path)!=report['files'][path.name]:
        raise ValueError('mixture TRAIN identity changed')
    frame=pd.read_parquet(path)
    ids=assign(frame)
    summaries=[]
    for fold in range(3):
        train,evaluation=frame.loc[ids.fold!=fold],frame.loc[ids.fold==fold]
        if set(train.family_id)&set(evaluation.family_id) or set(train.solute_smiles)&set(evaluation.solute_smiles):
            raise ValueError('group leakage')
        summaries.append(dict(fold=fold,train_rows=len(train),evaluation_rows=len(evaluation),
            train_families=train.family_id.nunique(),evaluation_families=evaluation.family_id.nunique(),
            shared_publications=len(set(train.publication_id)&set(evaluation.publication_id)),
            evaluation_solutes_seen_as_training_solvents=len(set(evaluation.solute_smiles)&(set(train.solvent_a_smiles)|set(train.solvent_b_smiles)))))
    out=cache_destination(out,'artifacts')
    out.mkdir(parents=True)
    ids.to_parquet(out/'folds.parquet',index=False)
    write_json(out/'protocol.json',c)
    result=dict(schema='minimol_mixture_folds_v1',status='READY_TRAIN_ONLY_FAMILY_FOLDS',rows=len(frame),folds=summaries,
        assignment='greedy largest family first,stable hashed ties,minimum row-count fold;metadata only',
        outcomes_read=False,outer_validation_read=False,holdout_read=False,study_independent=False,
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
