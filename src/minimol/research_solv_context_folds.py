"""Freeze TRAIN-only family folds without opening any outcome files."""

import argparse
import hashlib

import pandas as pd

from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.tracking import sha256_file


def assignment(frame):
    if frame.empty or frame.record_id.duplicated().any() or frame.family_id.isna().any():
        raise ValueError('unique nonempty family-labelled TRAIN records required')
    folds = frame.family_id.map(lambda g: int(hashlib.sha256(('solv-context-inner-v1:'+g).encode()).hexdigest()[:16],16)%3)
    if set(folds) != {0,1,2}:
        raise ValueError('three nonempty family folds required')
    return pd.DataFrame(dict(record_id=frame.record_id, family_id=frame.family_id, fold=folds))


def prepare(config, out):
    c=read_json(config)
    if c['schema']!='minimol_solv_context_folds_config_v1' or sha256_file(__file__)!=c['code_sha256']:
        raise ValueError('fixed family fold protocol required')
    root=(WORKSPACE/c['data']).resolve()
    if not root.is_relative_to((WORKSPACE/'artifacts').resolve()):
        raise ValueError('local prepared data required')
    if sha256_file(root/'report.json')!=c['data_report_sha256']:
        raise ValueError('data contract changed')
    r=read_json(root/'report.json')
    path=root/'train_inputs.parquet'
    if sha256_file(path)!=r['files'][path.name]:
        raise ValueError('TRAIN inputs changed')
    frame=pd.read_parquet(path)
    ids=assignment(frame)
    rows=[]
    for fold in range(3):
        a,b=frame.loc[ids.fold!=fold],frame.loc[ids.fold==fold]
        if set(a.family_id)&set(b.family_id) or set(a.solute_smiles)&set(b.solute_smiles):
            raise ValueError('family/solute leakage')
        rows.append(dict(fold=fold,train_rows=len(a),validation_rows=len(b),train_families=a.family_id.nunique(),
            validation_families=b.family_id.nunique(),validation_solutes=b.solute_smiles.nunique(),
            shared_publications=len(set(a.publication_id)&set(b.publication_id)),
            validation_solutes_seen_as_training_solvents=len(set(b.solute_smiles)&set(a.solvent_smiles))))
    out=cache_destination(out,'artifacts')
    out.mkdir(parents=True)
    ids.to_parquet(out/'folds.parquet',index=False)
    write_json(out/'protocol.json',c)
    result=dict(schema='minimol_solv_context_folds_v1',status='READY_TRAIN_ONLY_INNER_FOLDS',folds=rows,
        rows=len(frame),outcome_files_read=False,outer_validation_read=False,holdout_read=False,
        source_input_sha256=sha256_file(path),study_independent=False,
        fitting_rule='TRAIN-only fold normalization;fixed controls;predeclare bounded candidates before fitting;do not reuse outer holdout as independent',
        files={p.name:sha256_file(p) for p in out.iterdir()})
    write_json(out/'report.json',result)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config')
    parser.add_argument('--out',required=True)
    args=parser.parse_args(argv)
    prepare(args.config,args.out)


if __name__=='__main__':
    main()
