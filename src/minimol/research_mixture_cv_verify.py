"""Recompute mixture OOF gates and replay every checkpoint without heldout data."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from minimol import research_mixture_baseline as controls
from minimol import research_mixture_neural as neural
from minimol import research_solv_context as base
from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_mixture_cv import RECIPES, summarize
from minimol.research_mixture_data import load
from minimol.research_solv_context_cv import split
from minimol.tracking import sha256_file


def verify(run,out):
    root=(WORKSPACE/run).resolve()
    if not root.is_relative_to((WORKSPACE/'artifacts').resolve()):
        raise ValueError('local CV artifact required')
    r=read_json(root/'report.json')
    if r['schema']!='minimol_mixture_cv_v1' or r['neural_fits']!=18:
        raise ValueError('complete fixed CV run required')
    for name,digest in r['files'].items():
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
    series={}
    with np.load(root/'out_of_fold_predictions.npz',allow_pickle=False) as archive:
        if not np.array_equal(archive['record_id'],frame.record_id.to_numpy(str)) or not np.array_equal(archive['fold'],foldids):
            raise ValueError('OOF record alignment changed')
        reference=archive['control'].copy()
        for name in RECIPES:
            series[name]=[archive[f'{name}_seed{seed}'].copy() for seed in [11,29]]
    control,results=summarize(frame,foldids,reference,series)
    if control!=r['control'] or results!=r['results']:
        raise ValueError('metrics or robustness gates disagree')
    eligible=all(read_json(root/f'fold{fold}/{name}_seed{seed}.json')['status']=='FIT_COMPLETE' for fold in range(3) for name in RECIPES for seed in [11,29])
    passing=[name for name,row in results.items() if row['robustness_gate'] and eligible]
    selected=min(passing,key=lambda name:results[name]['mean_fold_mae']) if passing else None
    if eligible!=r['all_fits_eligible'] or selected!=r['selected']:
        raise ValueError('development selection disagrees')
    torch.set_num_threads(2)
    replay=[]
    for fold in range(3):
        nested=split(frame,assignment,fold)
        molecules,inputs,state=neural.representation(nested)
        _,control_state=controls.representation(nested)
        if state!=read_json(root/f'fold{fold}/normalization.json') or control_state!=read_json(root/f'fold{fold}/control_normalization.json'):
            raise ValueError('normalization must use core training only')
        x,ds=base.tensors(molecules,inputs,'cpu')
        for name in RECIPES:
            for i,seed in enumerate([11,29]):
                model=neural.MixtureNet()
                model.load_state_dict(torch.load(root/f'fold{fold}/{name}_seed{seed}.pt',map_location='cpu',weights_only=True))
                pred=neural.predict(model,x,ds['evaluation'],state)
                error=float(np.abs(pred-series[name][i][foldids==fold]).max())
                if error>1e-5:
                    raise ValueError('native CPU prediction mismatch')
                replay.append(dict(fold=fold,recipe=name,seed=seed,max_absolute_error=error))
    out=cache_destination(out,'artifacts')
    out.mkdir(parents=True)
    result=dict(schema='minimol_mixture_cv_verification_v1',status='PASS',selected=selected,
        source_report_sha256=sha256_file(root/'report.json'),models_replayed=18,replay=replay,
        core_train_only_normalization_verified=True,control_pickle_loaded=False,
        outer_validation_read=False,holdout_inputs_read=False,holdout_labels_read=False,independent_quality_claim=False)
    write_json(out/'report.json',result)
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('--out',required=True)
    args=p.parse_args(argv)
    verify(args.run,args.out)


if __name__=='__main__':
    main()
