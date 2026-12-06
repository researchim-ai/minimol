"""Two fixed tiny descriptor estimators; nested TRAIN-only mixture development."""

import argparse
import copy
import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from torch import nn

from minimol import research_mixture_baseline as features
from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_mixture_cv import score, summarize
from minimol.research_mixture_data import load
from minimol.research_solv_context_cv import split
from minimol.tracking import sha256_file

RECIPES=['descriptor_mlp','descriptor_ridge_residual']


class DescriptorNet(nn.Module):
    def __init__(self,recipe,coef=None,intercept=0.):
        super().__init__()
        if recipe not in RECIPES:
            raise ValueError('fixed descriptor recipe required')
        self.network=nn.Sequential(nn.Linear(35,64),nn.LayerNorm(64),nn.SiLU(),nn.Dropout(.1),
            nn.Linear(64,64),nn.LayerNorm(64),nn.SiLU(),nn.Dropout(.1),nn.Linear(64,1))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)
        if recipe=='descriptor_ridge_residual' and coef is not None:
            c=torch.as_tensor(coef,dtype=torch.float32)
            bias=float(intercept)
        else:
            c=torch.zeros(35)
            bias=0.
        if c.shape!=(35,):
            raise ValueError('35 fixed linear coefficients required')
        self.register_buffer('linear_coef',c)
        self.register_buffer('linear_intercept',torch.tensor(bias,dtype=torch.float32))

    def forward(self,x):
        return self.network(x).squeeze(1)+x@self.linear_coef+self.linear_intercept


def normalize(matrices,state):
    mean=matrices['train'].mean(0)
    scale=np.maximum(matrices['train'].std(0),1e-6)
    out=dict(state,feature_mean=mean.tolist(),feature_scale=scale.tolist())
    return {k:((x-mean)/scale).astype(np.float32) for k,x in matrices.items()},out


def normalized_linear(ridge,state):
    coef=np.asarray(ridge['coef'],float)
    mean=np.asarray(state['feature_mean'],float)
    scale=np.asarray(state['feature_scale'],float)
    return coef*scale,float(ridge['intercept']+coef@mean)


def predict(model,x,state):
    model.eval()
    with torch.no_grad():
        pred=torch.cat([model(x[i:i+4096]).cpu() for i in range(0,len(x),4096)]).numpy().astype(float)
    return np.minimum(pred*state['target_scale']+state['target_mean'],0.)


def fit(recipe,seed,parts,matrices,state,ridge,device,budget):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    coef,bias=normalized_linear(ridge,state)
    model=DescriptorNet(recipe,coef,bias).to(device)
    x={k:torch.from_numpy(v).to(device) for k,v in matrices.items()}
    y=torch.from_numpy(((parts['train'].value.to_numpy(float)-state['target_mean'])/state['target_scale']).astype(np.float32)).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01)
    best,best_score,best_epoch,history=None,float('inf'),0,[]
    start,stop,steps=time.monotonic(),'epoch_cap',0
    for epoch in range(1,budget['epochs']+1):
        model.train()
        ids=rng.permutation(len(y))
        complete=True
        for offset in range(0,len(ids),budget['batch']):
            if time.monotonic()-start>=budget['fit_seconds']:
                complete=False
                break
            idx=torch.from_numpy(ids[offset:offset+budget['batch']]).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss=nn.functional.l1_loss(model(x['train'][idx]),y[idx])
            if not torch.isfinite(loss):
                raise ValueError('nonfinite descriptor loss')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            optimizer.step()
            steps+=1
        if not complete:
            stop='fit_time_cap'
            break
        values=predict(model,x['calibration'],state)
        mae=float(np.abs(parts['calibration'].value.to_numpy(float)-values).mean())
        history.append(dict(epoch=epoch,calibration_mae=mae))
        if mae<best_score:
            best,best_score,best_epoch=copy.deepcopy(model.state_dict()),mae,epoch
        if epoch>=20 and epoch-best_epoch>=30:
            stop='calibration_patience'
            break
    if best is None:
        raise ValueError('no complete descriptor epoch')
    model.load_state_dict(best)
    values=predict(model,x['evaluation'],state)
    trainable=sum(p.numel() for p in model.parameters())
    return dict(recipe=recipe,seed=seed,trainable_parameters=trainable,
        fitted_linear_coefficients=36 if recipe=='descriptor_ridge_residual' else 0,
        total_fitted_parameters=trainable+(36 if recipe=='descriptor_ridge_residual' else 0),
        completed_epochs=len(history),best_epoch=best_epoch,optimizer_steps=steps,samples_per_epoch=len(y),row_coverage_at_checkpoint=1.,
        history=history,calibration_mae=best_score,fit_seconds=time.monotonic()-start,stop=stop,evaluation=score(parts['evaluation'],values),
        status='FIT_COMPLETE' if len(history)>=5 else 'INSUFFICIENT_EPOCHS'),{k:v.cpu() for k,v in best.items()},values


def protocol(config):
    c=read_json(config)
    if c['schema']!='minimol_mixture_descriptor_protocol_v1' or c['recipes']!=RECIPES or c['seeds']!=[11,29]:
        raise ValueError('fixed two-recipe two-seed descriptor protocol required')
    if c['budget']!=dict(epochs=160,batch=1024,fit_seconds=90):
        raise ValueError('fixed compute bounds required')
    for path,digest in c['pins'].items():
        if sha256_file(WORKSPACE/path)!=digest:
            raise ValueError('descriptor dependency changed')
    return c


def run(config,out,device='cpu'):
    c=protocol(config)
    prior=WORKSPACE/c['cv']
    cv=read_json(prior/'protocol.json')
    torch.set_num_threads(2)
    if device=='cuda:0':
        torch.cuda.set_per_process_memory_fraction(.15,0)
        torch.backends.cuda.matmul.allow_tf32=False
    elif device!='cpu':
        raise ValueError('CPU/GPU0 only')
    torch.use_deterministic_algorithms(True)
    _,parts=load(cv['data'],('train',))
    frame=parts['train']
    assignment=pd.read_parquet(WORKSPACE/cv['folds'])
    foldids=assignment.set_index('record_id').loc[frame.record_id].fold.to_numpy()
    with np.load(prior/'out_of_fold_predictions.npz',allow_pickle=False) as archive:
        if not np.array_equal(archive['record_id'],frame.record_id.to_numpy(str)) or not np.array_equal(archive['fold'],foldids):
            raise ValueError('matched control ordering required')
        et=archive['control'].copy()
    out=cache_destination(out,'artifacts')
    out.mkdir(parents=True)
    write_json(out/'protocol.json',c)
    ridge_values=np.full(len(frame),np.nan)
    cached=[]
    for fold in range(3):
        nested=split(frame,assignment,fold)
        raw,state=features.representation(nested)
        if state!=read_json(prior/f'fold{fold}/control_normalization.json'):
            raise ValueError('descriptor fit partition changed')
        y=nested['train'].value.to_numpy(float)
        state.update(target_mean=float(y.mean()),target_scale=max(float(y.std()),1e-6))
        model=Ridge(alpha=10.,solver='lsqr',tol=1e-6,max_iter=500)
        model.fit(raw['train'],((y-state['target_mean'])/state['target_scale']).astype(np.float32))
        ridge=dict(coef=model.coef_.tolist(),intercept=float(model.intercept_),alpha=10.)
        ridge_values[foldids==fold]=np.minimum(model.predict(raw['evaluation']).astype(float)*state['target_scale']+state['target_mean'],0.)
        matrices,state=normalize(raw,state)
        folder=out/f'fold{fold}'
        folder.mkdir()
        write_json(folder/'normalization.json',state)
        write_json(folder/'ridge.json',ridge)
        cached.append((nested,matrices,state,ridge))
    # Fixed control-selection rule,computed before any neural evaluation.
    candidates={'extra_trees':et,'ridge':ridge_values}
    control_scores={name:dict(pooled=score(frame,p),mean_fold_mae=float(np.mean([score(frame.loc[foldids==f],p[foldids==f])['mae'] for f in range(3)]))) for name,p in candidates.items()}
    primary=min(control_scores,key=lambda name:(control_scores[name]['mean_fold_mae'],name))
    reference=candidates[primary]
    write_json(out/'controls.json',dict(primary=primary,results=control_scores))
    rows=[]
    series={name:[np.full(len(frame),np.nan) for _ in [11,29]] for name in RECIPES}
    for fold,(nested,matrices,state,ridge) in enumerate(cached):
        for name in RECIPES:
            for i,seed in enumerate([11,29]):
                row,weights,values=fit(name,seed,nested,matrices,state,ridge,device,c['budget'])
                row['fold']=fold
                rows.append(row)
                series[name][i][foldids==fold]=values
                torch.save(weights,out/f'fold{fold}/{name}_seed{seed}.pt')
                write_json(out/f'fold{fold}/{name}_seed{seed}.json',row)
                print(json.dumps({k:v for k,v in row.items() if k!='history'}),flush=True)
    reference_scores,results=summarize(frame,foldids,reference,series)
    eligible=all(r['status']=='FIT_COMPLETE' for r in rows)
    passing=[name for name,r in results.items() if eligible and r['robustness_gate']]
    selected=min(passing,key=lambda name:results[name]['mean_fold_mae']) if passing else None
    np.savez(out/'out_of_fold_predictions.npz',record_id=frame.record_id.to_numpy(str),fold=foldids,control=reference,
        extra_trees=et,ridge=ridge_values,**{f'{name}_seed{seed}':p for name,values in series.items() for seed,p in zip([11,29],values,strict=True)})
    result=dict(schema='minimol_mixture_descriptor_v1',status='DEVELOPMENT_GATE_PASSED' if selected else 'NO_ROBUST_DEVELOPMENT_WIN',
        selected=selected,results=results,primary_control=primary,controls=control_scores,control=reference_scores,
        neural_fits=len(rows),all_fits_eligible=eligible,total_neural_fit_seconds=sum(r['fit_seconds'] for r in rows),
        parameter_counts={name:dict(trainable_parameters=next(r['trainable_parameters'] for r in rows if r['recipe']==name),
            total_fitted_parameters=next(r['total_fitted_parameters'] for r in rows if r['recipe']==name)) for name in RECIPES},
        row_coverage_at_every_selected_checkpoint=1.,outer_validation_read=False,holdout_inputs_read=False,holdout_labels_read=False,
        independent_quality_claim=False,study_independent=False,stable_phase_verified=False,automatic_publication=False,
        limitations=['development selection across two descriptor estimators,not independent confirmation',
            'shared publications;Ridge-selected residual uses core TRAIN only',
            'row-L1 differs from earlier fingerprint fullpass system-weighted objective;not isolated feature causality'],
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
