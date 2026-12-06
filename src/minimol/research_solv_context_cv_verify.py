"""Verify a frozen TRAIN-only CV run and replay all checkpoints on CPU."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from minimol import research_solv_context as base
from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_bigsol_data import load
from minimol.research_solv_context_cv import RECIPES, Model, split, summarize
from minimol.tracking import sha256_file


def verify(run, out):
    root=(WORKSPACE/run).resolve()
    if not root.is_relative_to((WORKSPACE/'artifacts').resolve()):
        raise ValueError('local CV artifact required')
    report=read_json(root/'report.json')
    if report['schema']!='minimol_solv_context_cv_v1' or report['neural_fits']!=18:
        raise ValueError('complete fixed CV run required')
    for name,digest in report['files'].items():
        p=(root/name).resolve()
        if not p.is_relative_to(root) or sha256_file(p)!=digest:
            raise ValueError('CV artifact changed')
    c=read_json(root/'protocol.json')
    for name,digest in c['pins'].items():
        if sha256_file(WORKSPACE/name)!=digest:
            raise ValueError('CV dependency changed')
    _,parts=load(c['data'],('train',))
    frame=parts['train']
    assignment=pd.read_parquet(WORKSPACE/c['folds'])
    foldids=assignment.set_index('record_id').loc[frame.record_id].fold.to_numpy()
    candidates={}
    with np.load(root/'out_of_fold_predictions.npz',allow_pickle=False) as archive:
        if not np.array_equal(archive['record_id'],frame.record_id.to_numpy(str)) or not np.array_equal(archive['fold'],foldids):
            raise ValueError('OOF alignment changed')
        control=archive['control'].copy()
        for name in RECIPES:
            candidates[name]=[archive[f'{name}_seed{seed}'].copy() for seed in [11,29]]
    reference,results=summarize(frame,foldids,control,candidates)
    if reference!=report['control'] or results!=report['results']:
        raise ValueError('OOF metrics or selection gates disagree')
    eligible=all(read_json(root/f'fold{fold}/{name}_seed{seed}.json')['status']=='FIT_COMPLETE'
                 for fold in range(3) for name in RECIPES for seed in [11,29])
    passing=[name for name,r in results.items() if r['robustness_gate'] and eligible]
    selected=min(passing,key=lambda name:results[name]['mean_fold_mae']) if passing else None
    if eligible!=report['all_fits_eligible'] or selected!=report['selected']:
        raise ValueError('selection disagrees')
    torch.set_num_threads(2)
    replay=[]
    for fold in range(3):
        parts=split(frame,assignment,fold)
        molecules,inputs,state=base.representation(parts)
        if state!=read_json(root/f'fold{fold}/normalization.json'):
            raise ValueError('normalization not fit-partition-only')
        x,ds=base.tensors(molecules,inputs,'cpu')
        for name in RECIPES:
            for i,seed in enumerate([11,29]):
                model=Model(name)
                model.load_state_dict(torch.load(root/f'fold{fold}/{name}_seed{seed}.pt',map_location='cpu',weights_only=True))
                actual=base.predict(model,x,ds['evaluation'],state)
                error=float(np.max(np.abs(actual-candidates[name][i][foldids==fold])))
                if error>1e-5:
                    raise ValueError('CPU prediction replay mismatch')
                replay.append(dict(fold=fold,recipe=name,seed=seed,max_absolute_error=error))
    out=cache_destination(out,'artifacts')
    out.mkdir(parents=True)
    result=dict(schema='minimol_solv_context_cv_verification_v1',status='PASS',
        source_report_sha256=sha256_file(root/'report.json'),selected=selected,
        independent_quality_claim=False,outer_validation_read=False,old_holdout_read=False,
        folds=3,models_replayed=18,normalization_recomputed_from_core_train=True,
        control_pickle_loaded=False,replay=replay,files_checked=len(report['files']))
    write_json(out/'report.json',result)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--out',required=True)
    args=parser.parse_args(argv)
    verify(args.run,args.out)


if __name__=='__main__':
    main()
