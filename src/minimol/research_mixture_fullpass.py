"""One fixed follow-up:exact curve-balanced objective,full row coverage per epoch."""

import argparse
import copy
import json
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from minimol import research_mixture_neural as neural
from minimol import research_solv_context as base
from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_mixture_cv import score, summarize
from minimol.research_mixture_data import load
from minimol.research_solv_context_cv import split
from minimol.tracking import sha256_file

NAME='curve_full_pass'


def weights(frame):
    sizes=frame.groupby(neural.CURVE,sort=True,dropna=False).transform('size').to_numpy(float)
    w=1/sizes
    return (w/w.mean()).astype(np.float32)


def fit(seed,parts,molecules,inputs,state,device,budget):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=neural.MixtureNet().to(device)
    x,ds=base.tensors(molecules,inputs,device)
    y=torch.from_numpy(((parts['train'].value.to_numpy(float)-state['target_mean'])/state['target_scale']).astype(np.float32)).to(device)
    w=torch.from_numpy(weights(parts['train'])).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01)
    best,best_score,best_epoch,history=None,float('inf'),0,[]
    start,stop,steps=time.monotonic(),'epoch_cap',0
    for epoch in range(1,budget['epochs']+1):
        model.train()
        selected=rng.permutation(len(y))
        complete=True
        for offset in range(0,len(selected),budget['batch']):
            if time.monotonic()-start>=budget['fit_seconds']:
                complete=False
                break
            ids=torch.from_numpy(selected[offset:offset+budget['batch']]).to(device)
            optimizer.zero_grad(set_to_none=True)
            error=(neural.forward(model,x,ds['train'],ids)-y[ids]).abs()
            loss=(error*w[ids]).mean()
            if not torch.isfinite(loss):
                raise ValueError('nonfinite weighted loss')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            optimizer.step()
            steps+=1
        if not complete:
            stop='fit_time_cap'
            break
        # No checkpoint is eligible before a complete permutation of all fit rows.
        values=neural.predict(model,x,ds['calibration'],state)
        mae=float(np.abs(parts['calibration'].value.to_numpy(float)-values).mean())
        history.append(dict(epoch=epoch,calibration_mae=mae))
        if mae<best_score:
            best,best_score,best_epoch=copy.deepcopy(model.state_dict()),mae,epoch
        if epoch>=20 and epoch-best_epoch>=30:
            stop='calibration_patience'
            break
    if best is None:
        raise ValueError('no complete full-pass epoch')
    model.load_state_dict(best)
    pred=neural.predict(model,x,ds['evaluation'],state)
    return dict(seed=seed,recipe=NAME,parameters=sum(p.numel() for p in model.parameters()),completed_epochs=len(history),best_epoch=best_epoch,
        optimizer_steps=steps,samples_per_epoch=len(y),row_coverage_at_checkpoint=1.,calibration_mae=best_score,history=history,
        fit_seconds=time.monotonic()-start,stop=stop,evaluation=score(parts['evaluation'],pred),
        status='FIT_COMPLETE' if len(history)>=5 else 'INSUFFICIENT_EPOCHS'),{k:v.cpu() for k,v in best.items()},pred


def protocol(path):
    c=read_json(path)
    if c['schema']!='minimol_mixture_fullpass_protocol_v1' or c['seeds']!=[11,29] or c['budget']!=dict(epochs=160,batch=1024,fit_seconds=90):
        raise ValueError('one fixed full-coverage follow-up required')
    for name,digest in c['pins'].items():
        if sha256_file(WORKSPACE/name)!=digest:
            raise ValueError('follow-up dependency changed')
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
            raise ValueError('matched control alignment required')
        reference=archive['control'].copy()
    out=cache_destination(out,'artifacts')
    out.mkdir(parents=True)
    write_json(out/'protocol.json',c)
    rows=[]
    values=[np.full(len(frame),np.nan) for _ in [11,29]]
    for fold in range(3):
        nested=split(frame,assignment,fold)
        molecules,inputs,state=neural.representation(nested)
        if state!=read_json(prior/f'fold{fold}/normalization.json'):
            raise ValueError('identical TRAIN normalization required')
        folder=out/f'fold{fold}'
        folder.mkdir()
        write_json(folder/'normalization.json',state)
        for i,seed in enumerate([11,29]):
            row,model,pred=fit(seed,nested,molecules,inputs,state,device,c['budget'])
            row['fold']=fold
            torch.save(model,folder/f'seed{seed}.pt')
            write_json(folder/f'seed{seed}.json',row)
            values[i][foldids==fold]=pred
            rows.append(row)
            print(json.dumps({k:v for k,v in row.items() if k!='history'}),flush=True)
    control,results=summarize(frame,foldids,reference,{NAME:values})
    eligible=all(r['status']=='FIT_COMPLETE' for r in rows)
    passed=eligible and results[NAME]['robustness_gate']
    np.savez(out/'out_of_fold_predictions.npz',record_id=frame.record_id.to_numpy(str),fold=foldids,control=reference,seed11=values[0],seed29=values[1])
    result=dict(schema='minimol_mixture_fullpass_v1',status='DEVELOPMENT_GATE_PASSED' if passed else 'NO_ROBUST_DEVELOPMENT_WIN',
        results=results,control=control,neural_fits=6,all_fits_eligible=eligible,development_gate=bool(passed),
        parameters_single=190785,parameters_ensemble=381570,total_neural_fit_seconds=sum(r['fit_seconds'] for r in rows),
        old_cv_preserved=True,row_coverage_at_every_selected_checkpoint=1.,
        outer_validation_read=False,holdout_inputs_read=False,holdout_labels_read=False,independent_quality_claim=False,
        scope='single diagnostic-driven follow-up,not equal compute vs sampled baseline;more steps per epoch,objective unchanged',
        automatic_publication=False,files={str(p.relative_to(out)):sha256_file(p) for p in out.rglob('*') if p.is_file()})
    write_json(out/'report.json',result)
    return result


def verify(run,out):
    root=(WORKSPACE/run).resolve()
    if not root.is_relative_to((WORKSPACE/'artifacts').resolve()):
        raise ValueError('local full-pass artifact required')
    report=read_json(root/'report.json')
    if report['schema']!='minimol_mixture_fullpass_v1':
        raise ValueError('full-pass run required')
    for name,digest in report['files'].items():
        p=(root/name).resolve()
        if not p.is_relative_to(root) or sha256_file(p)!=digest:
            raise ValueError('full-pass artifact changed')
    c=protocol(root/'protocol.json')
    cv=read_json(WORKSPACE/c['cv']/'protocol.json')
    _,parts=load(cv['data'],('train',))
    frame=parts['train']
    assignment=pd.read_parquet(WORKSPACE/cv['folds'])
    foldids=assignment.set_index('record_id').loc[frame.record_id].fold.to_numpy()
    with np.load(root/'out_of_fold_predictions.npz',allow_pickle=False) as archive:
        if not np.array_equal(archive['record_id'],frame.record_id.to_numpy(str)) or not np.array_equal(archive['fold'],foldids):
            raise ValueError('full-pass alignment changed')
        reference=archive['control'].copy()
        values=[archive[f'seed{seed}'].copy() for seed in [11,29]]
    control,results=summarize(frame,foldids,reference,{NAME:values})
    eligible=all(read_json(root/f'fold{f}/seed{s}.json')['status']=='FIT_COMPLETE' for f in range(3) for s in [11,29])
    if control!=report['control'] or results!=report['results'] or bool(eligible and results[NAME]['robustness_gate'])!=report['development_gate']:
        raise ValueError('full-pass metrics/gate mismatch')
    torch.set_num_threads(2)
    replay=[]
    for fold in range(3):
        nested=split(frame,assignment,fold)
        molecules,inputs,state=neural.representation(nested)
        if state!=read_json(root/f'fold{fold}/normalization.json'):
            raise ValueError('non-TRAIN normalization')
        x,ds=base.tensors(molecules,inputs,'cpu')
        for i,seed in enumerate([11,29]):
            model=neural.MixtureNet()
            model.load_state_dict(torch.load(root/f'fold{fold}/seed{seed}.pt',map_location='cpu',weights_only=True))
            pred=neural.predict(model,x,ds['evaluation'],state)
            error=float(np.abs(pred-values[i][foldids==fold]).max())
            if error>1e-5:
                raise ValueError('CPU replay mismatch')
            replay.append(dict(fold=fold,seed=seed,max_absolute_error=error))
    out=cache_destination(out,'artifacts')
    out.mkdir(parents=True)
    result=dict(schema='minimol_mixture_fullpass_verification_v1',status='PASS',models_replayed=6,replay=replay,
        source_report_sha256=sha256_file(root/'report.json'),outer_validation_read=False,holdout_inputs_read=False,holdout_labels_read=False)
    write_json(out/'report.json',result)
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='operation',required=True)
    fit=sub.add_parser('run')
    fit.add_argument('config')
    fit.add_argument('--out',required=True)
    fit.add_argument('--device',choices=['cpu','cuda:0'],default='cpu')
    v=sub.add_parser('verify')
    v.add_argument('run')
    v.add_argument('--out',required=True)
    args=p.parse_args(argv)
    if args.operation=='run':
        run(args.config,args.out,args.device)
    else:
        verify(args.run,args.out)


if __name__=='__main__':
    main()
