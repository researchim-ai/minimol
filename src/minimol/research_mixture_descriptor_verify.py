"""Independent metric,normalization,Ridge and neural replay for descriptor development."""

import argparse

import numpy as np
import pandas as pd
import torch

from minimol import research_mixture_baseline as features
from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_mixture_cv import score, summarize
from minimol.research_mixture_data import load
from minimol.research_mixture_descriptor import (
    RECIPES,
    DescriptorNet,
    normalize,
    normalized_linear,
    predict,
    protocol,
)
from minimol.research_solv_context_cv import split
from minimol.tracking import sha256_file


def verify(run,out):
    root=(WORKSPACE/run).resolve()
    if not root.is_relative_to((WORKSPACE/'artifacts').resolve()):
        raise ValueError('local descriptor run required')
    r=read_json(root/'report.json')
    if r['schema']!='minimol_mixture_descriptor_v1' or r['neural_fits']!=12:
        raise ValueError('complete descriptor run required')
    for name,digest in r['files'].items():
        p=(root/name).resolve()
        if not p.is_relative_to(root) or sha256_file(p)!=digest:
            raise ValueError('descriptor artifact changed')
    c=protocol(root/'protocol.json')
    prior=WORKSPACE/c['cv']
    cv=read_json(prior/'protocol.json')
    _,parts=load(cv['data'],('train',))
    frame=parts['train']
    assignment=pd.read_parquet(WORKSPACE/cv['folds'])
    foldids=assignment.set_index('record_id').loc[frame.record_id].fold.to_numpy()
    with np.load(root/'out_of_fold_predictions.npz',allow_pickle=False) as archive:
        if not np.array_equal(archive['record_id'],frame.record_id.to_numpy(str)) or not np.array_equal(archive['fold'],foldids):
            raise ValueError('OOF alignment changed')
        control=archive['control'].copy()
        controls={name:archive[name].copy() for name in ['extra_trees','ridge']}
        series={name:[archive[f'{name}_seed{seed}'].copy() for seed in [11,29]] for name in RECIPES}
    with np.load(prior/'out_of_fold_predictions.npz',allow_pickle=False) as archive:
        if not np.array_equal(archive['control'],controls['extra_trees']):
            raise ValueError('matched ExtraTrees reference changed')
    control_scores={name:dict(pooled=score(frame,p),mean_fold_mae=float(np.mean([score(frame.loc[foldids==f],p[foldids==f])['mae'] for f in range(3)]))) for name,p in controls.items()}
    primary=min(control_scores,key=lambda name:(control_scores[name]['mean_fold_mae'],name))
    if primary!=r['primary_control'] or control_scores!=r['controls'] or not np.array_equal(control,controls[primary]):
        raise ValueError('primary control selection disagrees')
    reference,results=summarize(frame,foldids,control,series)
    eligible=all(read_json(root/f'fold{f}/{name}_seed{seed}.json')['status']=='FIT_COMPLETE' for f in range(3) for name in RECIPES for seed in [11,29])
    passing=[name for name,row in results.items() if eligible and row['robustness_gate']]
    selected=min(passing,key=lambda name:results[name]['mean_fold_mae']) if passing else None
    if reference!=r['control'] or results!=r['results'] or selected!=r['selected'] or eligible!=r['all_fits_eligible']:
        raise ValueError('descriptor metrics/gate mismatch')
    torch.set_num_threads(2)
    replay=[]
    ridge_errors=[]
    for fold in range(3):
        nested=split(frame,assignment,fold)
        raw,state=features.representation(nested)
        y=nested['train'].value.to_numpy(float)
        state.update(target_mean=float(y.mean()),target_scale=max(float(y.std()),1e-6))
        matrices,state=normalize(raw,state)
        if state!=read_json(root/f'fold{fold}/normalization.json'):
            raise ValueError('normalization must be core-TRAIN-only')
        ridge=read_json(root/f'fold{fold}/ridge.json')
        ridge_raw=raw['evaluation']@np.array(ridge['coef'],np.float32)+np.float32(ridge['intercept'])
        ridge_pred=np.minimum(ridge_raw.astype(float)*state['target_scale']+state['target_mean'],0.)
        error=float(np.abs(ridge_pred-controls['ridge'][foldids==fold]).max())
        if error>1e-5:
            raise ValueError('Ridge replay mismatch')
        ridge_errors.append(error)
        coef,bias=normalized_linear(ridge,state)
        x=torch.from_numpy(matrices['evaluation'])
        for name in RECIPES:
            for i,seed in enumerate([11,29]):
                model=DescriptorNet(name)
                model.load_state_dict(torch.load(root/f'fold{fold}/{name}_seed{seed}.pt',map_location='cpu',weights_only=True))
                expected_coef=coef if name=='descriptor_ridge_residual' else np.zeros(35)
                expected_bias=bias if name=='descriptor_ridge_residual' else 0.
                if not np.array_equal(model.linear_coef.numpy(),np.asarray(expected_coef,np.float32)) or model.linear_intercept.item()!=np.float32(expected_bias):
                    raise ValueError('fixed Ridge buffers changed')
                pred=predict(model,x,state)
                error=float(np.abs(pred-series[name][i][foldids==fold]).max())
                if error>1e-5:
                    raise ValueError('descriptor CPU replay mismatch')
                replay.append(dict(fold=fold,recipe=name,seed=seed,max_absolute_error=error))
    out=cache_destination(out,'artifacts')
    out.mkdir(parents=True)
    result=dict(schema='minimol_mixture_descriptor_verification_v1',status='PASS',selected=selected,
        source_report_sha256=sha256_file(root/'report.json'),models_replayed=12,replay=replay,ridge_replay_errors=ridge_errors,
        fixed_ridge_buffers_verified=True,core_train_only_normalization_verified=True,control_pickle_loaded=False,
        outer_validation_read=False,holdout_inputs_read=False,holdout_labels_read=False,independent_quality_claim=False)
    write_json(out/'report.json',result)
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run')
    p.add_argument('--out',required=True)
    args=p.parse_args(argv)
    verify(args.run,args.out)


if __name__=='__main__':
    main()
