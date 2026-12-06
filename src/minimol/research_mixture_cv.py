"""Three fixed samplers for one symmetric network; nested family TRAIN-only development."""

import argparse
import copy
import json
import time

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import ExtraTreesRegressor
from torch import nn

from minimol import research_mixture_baseline as controls
from minimol import research_mixture_neural as neural
from minimol import research_solv_context as base
from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_mixture_data import load
from minimol.research_solv_context_cv import split
from minimol.tracking import sha256_file

RECIPES=['curve_uniform','row_uniform','family_uniform']


def score(frame,pred):
    result=controls.scores(frame,pred)
    errors=frame[neural.CURVE].copy()
    errors['error']=np.abs(frame.value.to_numpy(float)-pred)
    result['system_macro_mae']=float(errors.groupby(neural.CURVE,dropna=False).error.mean().mean())
    return result


def sample(curves,family_curves,length,recipe,rng):
    if recipe not in RECIPES:
        raise ValueError('fixed sampler required')
    if recipe=='row_uniform':
        selected=rng.choice(length,size=len(curves),replace=False)
    elif recipe=='curve_uniform':
        selected=np.array([rows[rng.integers(len(rows))] for rows in curves])
    else:
        selected=[]
        for _ in range(len(curves)):
            group=family_curves[rng.integers(len(family_curves))]
            rows=curves[group[rng.integers(len(group))]]
            selected.append(rows[rng.integers(len(rows))])
        selected=np.array(selected)
    rng.shuffle(selected)
    return selected


def grouping(frame):
    curves=list(frame.groupby(neural.CURVE,sort=True,dropna=False).indices.values())
    families={}
    for i,rows in enumerate(curves):
        group=frame.iloc[rows[0]].family_id
        if frame.iloc[rows].family_id.nunique()!=1:
            raise ValueError('a mixture system cannot span chemical families')
        families.setdefault(group,[]).append(i)
    return curves,[families[k] for k in sorted(families)]


def fit(recipe,seed,parts,molecules,inputs,state,device,budget):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=neural.MixtureNet().to(device)
    x,ds=base.tensors(molecules,inputs,device)
    y=torch.from_numpy(((parts['train'].value.to_numpy(float)-state['target_mean'])/state['target_scale']).astype(np.float32)).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01)
    curves,families=grouping(parts['train'])
    best,best_score,best_epoch,history=None,float('inf'),0,[]
    start,stop,steps=time.monotonic(),'epoch_cap',0
    for epoch in range(1,budget['epochs']+1):
        model.train()
        selected=sample(curves,families,len(y),recipe,rng)
        complete=True
        for offset in range(0,len(selected),budget['batch']):
            if time.monotonic()-start>=budget['fit_seconds']:
                complete=False
                break
            ids=torch.from_numpy(selected[offset:offset+budget['batch']]).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss=nn.functional.l1_loss(neural.forward(model,x,ds['train'],ids),y[ids])
            if not torch.isfinite(loss):
                raise ValueError('nonfinite loss')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            optimizer.step()
            steps+=1
        if not complete:
            stop='fit_time_cap'
            break
        # Only separate core-training calibration families choose an epoch.
        values=neural.predict(model,x,ds['calibration'],state)
        mae=float(np.abs(parts['calibration'].value.to_numpy(float)-values).mean())
        history.append(dict(epoch=epoch,calibration_mae=mae))
        if mae<best_score:
            best,best_score,best_epoch=copy.deepcopy(model.state_dict()),mae,epoch
        if epoch>=20 and epoch-best_epoch>=30:
            stop='calibration_patience'
            break
    if best is None:
        raise ValueError('no complete epoch')
    model.load_state_dict(best)
    pred=neural.predict(model,x,ds['evaluation'],state)
    return dict(recipe=recipe,seed=seed,parameters=sum(p.numel() for p in model.parameters()),completed_epochs=len(history),
        best_epoch=best_epoch,optimizer_steps=steps,samples_per_epoch=len(curves),calibration_mae=best_score,history=history,
        fit_seconds=time.monotonic()-start,stop=stop,evaluation=score(parts['evaluation'],pred),
        status='FIT_COMPLETE' if len(history)>=5 else 'INSUFFICIENT_EPOCHS'),{k:v.cpu() for k,v in best.items()},pred


def summarize(frame,foldids,reference,series):
    if not np.isfinite(reference).all() or len(reference)!=len(frame):
        raise ValueError('finite aligned control predictions required')
    cf=[score(frame.loc[foldids==f],reference[foldids==f]) for f in range(3)]
    control=dict(folds=cf,pooled=score(frame,reference),mean_fold_mae=float(np.mean([r['mae'] for r in cf])))
    results={}
    for name,preds in series.items():
        if len(preds)!=2 or not all(len(p)==len(frame) and np.isfinite(p).all() for p in preds):
            raise ValueError('two complete aligned prediction arrays required')
        pred=np.mean(preds,axis=0)
        folds=[score(frame.loc[foldids==f],pred[foldids==f]) for f in range(3)]
        pooled=score(frame,pred)
        average=float(np.mean([r['mae'] for r in folds]))
        gain=1-average/control['mean_fold_mae']
        relative=[1-a['mae']/b['mae'] for a,b in zip(folds,cf,strict=True)]
        seed_means=[float(np.mean([score(frame.loc[foldids==f],p[foldids==f])['mae'] for f in range(3)])) for p in preds]
        passed=(gain>=.02 and min(relative)>=-.02 and pooled['mae']<control['pooled']['mae'] and
            pooled['family_macro_mae']<=control['pooled']['family_macro_mae'] and
            pooled['system_macro_mae']<=control['pooled']['system_macro_mae'] and
            all(v<control['mean_fold_mae'] for v in seed_means))
        results[name]=dict(folds=folds,pooled=pooled,mean_fold_mae=average,relative_mean_fold_mae_gain=gain,
            fold_relative_mae_gains=relative,seed_mean_fold_mae=seed_means,robustness_gate=bool(passed),
            aggregation='fixed seed11/29 arithmetic mean of clipped log predictions')
    return control,results


def run(config,out,device='cpu'):
    c=read_json(config)
    if c['schema']!='minimol_mixture_cv_protocol_v1' or c['recipes']!=RECIPES or c['seeds']!=[11,29]:
        raise ValueError('fixed three-sampler two-seed protocol required')
    if c['budget']!=dict(epochs=160,batch=1024,fit_seconds=90):
        raise ValueError('fixed compute bounds required')
    for path,digest in c['pins'].items():
        if sha256_file(WORKSPACE/path)!=digest:
            raise ValueError('CV dependency changed')
    torch.set_num_threads(2)
    if device=='cuda:0':
        torch.cuda.set_per_process_memory_fraction(.15,0)
        torch.backends.cuda.matmul.allow_tf32=False
    elif device!='cpu':
        raise ValueError('CPU/GPU0 only')
    torch.use_deterministic_algorithms(True)
    _,parts=load(c['data'],('train',))
    frame=parts['train']
    assignment=pd.read_parquet(WORKSPACE/c['folds'])
    # Reuse the frozen generic record-aligned family split,including inner calibration.
    nested=[split(frame,assignment,f) for f in range(3)]
    foldids=assignment.set_index('record_id').loc[frame.record_id].fold.to_numpy()
    out=cache_destination(out,'artifacts')
    out.mkdir(parents=True)
    write_json(out/'protocol.json',c)
    reference=np.full(len(frame),np.nan)
    series={name:[np.full(len(frame),np.nan) for _ in [11,29]] for name in RECIPES}
    rows,metadata=[],[]
    for fold,parts in enumerate(nested):
        folder=out/f'fold{fold}'
        folder.mkdir()
        molecules,inputs,state=neural.representation(parts)
        matrices,control_state=controls.representation(parts)
        write_json(folder/'normalization.json',state)
        write_json(folder/'control_normalization.json',control_state)
        mask=foldids==fold
        if not np.array_equal(frame.loc[mask].record_id,parts['evaluation'].record_id):
            raise ValueError('OOF ordering mismatch')
        metadata.append(dict(fold=fold,partitions={k:dict(rows=len(f),families=f.family_id.nunique()) for k,f in parts.items()},
            shared_fit_evaluation_publications=len(set(parts['train'].publication_id)&set(parts['evaluation'].publication_id))))
        y=((parts['train'].value.to_numpy(float)-state['target_mean'])/state['target_scale']).astype(np.float32)
        model=ExtraTreesRegressor(n_estimators=64,max_depth=16,min_samples_leaf=8,max_features=.5,n_jobs=2,random_state=11)
        start=time.monotonic()
        model.fit(matrices['train'],y)
        pred=np.minimum(model.predict(matrices['evaluation'])*state['target_scale']+state['target_mean'],0.)
        reference[mask]=pred
        joblib.dump(model,folder/'extra_trees.joblib')
        row=dict(fold=fold,control='extra_trees',fit_seconds=time.monotonic()-start,evaluation=score(parts['evaluation'],pred))
        write_json(folder/'control.json',row)
        print(json.dumps(row),flush=True)
        for name in RECIPES:
            for i,seed in enumerate([11,29]):
                row,weights,pred=fit(name,seed,parts,molecules,inputs,state,device,c['budget'])
                row['fold']=fold
                rows.append(row)
                series[name][i][mask]=pred
                torch.save(weights,folder/f'{name}_seed{seed}.pt')
                write_json(folder/f'{name}_seed{seed}.json',row)
                print(json.dumps({k:v for k,v in row.items() if k!='history'}),flush=True)
    control,results=summarize(frame,foldids,reference,series)
    eligible=all(r['status']=='FIT_COMPLETE' for r in rows)
    passing=[name for name,r in results.items() if eligible and r['robustness_gate']]
    selected=min(passing,key=lambda name:results[name]['mean_fold_mae']) if passing else None
    np.savez(out/'out_of_fold_predictions.npz',record_id=frame.record_id.to_numpy(str),fold=foldids,control=reference,
        **{f'{name}_seed{seed}':pred for name,values in series.items() for seed,pred in zip([11,29],values,strict=True)})
    result=dict(schema='minimol_mixture_cv_v1',status='DEVELOPMENT_GATE_PASSED' if selected else 'NO_ROBUST_DEVELOPMENT_WIN',
        selected=selected,results=results,control=control,fold_metadata=metadata,neural_fits=len(rows),all_fits_eligible=eligible,
        parameters_single=190785,parameters_ensemble=381570,total_neural_fit_seconds=sum(r['fit_seconds'] for r in rows),
        checkpoint_selection='separate family calibration within each fold training partition;not evaluation fold',
        outer_validation_read=False,holdout_inputs_read=False,holdout_labels_read=False,independent_quality_claim=False,
        study_independent=False,stable_phase_verified=False,automatic_publication=False,
        limitations=['development selection across three samplers,not independent confirmation',
                     'shared publications and reduced fit sets due to calibration',
                     'equal sample budgets per epoch;early stopping changes total steps'],
        files={str(p.relative_to(out)):sha256_file(p) for p in out.rglob('*') if p.is_file()})
    write_json(out/'report.json',result)
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('config')
    p.add_argument('--out',required=True)
    p.add_argument('--device',choices=['cpu','cuda:0'],default='cpu')
    args=p.parse_args(argv)
    run(args.config,args.out,args.device)


if __name__=='__main__':
    main()
