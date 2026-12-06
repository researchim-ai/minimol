"""One fixed follow-up: fragment dropout and curve-balanced sampling, no holdout access."""

import argparse
import copy
import json
import time

import numpy as np
import torch
from torch import nn

from minimol import research_solv_context as base
from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_bigsol_data import load
from minimol.tracking import sha256_file


class RegularizedContext(base.ContextNet):
    def __init__(self):
        super().__init__('pair_inverse_t',128)
        self.fragment_dropout=nn.Dropout(.35)

    def forward(self,solute,solvent,temperature):
        solute=torch.cat([self.fragment_dropout(solute[:,:1024]),solute[:,1024:]],dim=1)
        solvent=torch.cat([self.fragment_dropout(solvent[:,:1024]),solvent[:,1024:]],dim=1)
        return super().forward(solute,solvent,temperature)


def fit(seed,parts,molecules,inputs,state,device,seconds):
    torch.manual_seed(seed)
    model=RegularizedContext().to(device)
    x,ds=base.tensors(molecules,inputs,device)
    y=torch.from_numpy(((parts['train'].value.to_numpy(float)-state['target_mean'])/state['target_scale']).astype(np.float32)).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01)
    columns=['solute_smiles','solvent_smiles','publication_id','solid_form_label']
    curves=list(parts['train'].groupby(columns,sort=True,dropna=False).indices.values())
    rng=np.random.default_rng(seed)
    best,best_score,best_epoch,history=None,float('inf'),0,[]
    start,stop=time.monotonic(),'epoch_cap'
    for epoch in range(1,161):
        model.train()
        # All measured points remain eligible;one random temperature point per curve per epoch.
        selected=np.array([rows[rng.integers(len(rows))] for rows in curves])
        rng.shuffle(selected)
        complete=True
        for offset in range(0,len(selected),1024):
            if time.monotonic()-start>=seconds:
                complete=False
                break
            ids=torch.from_numpy(selected[offset:offset+1024]).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss=nn.functional.l1_loss(base.forward(model,x,ds['train'],ids),y[ids])
            if not torch.isfinite(loss):
                raise ValueError('nonfinite curve-balanced loss')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            optimizer.step()
        if not complete:
            stop='fit_time_cap'
            break
        values=base.predict(model,x,ds['validation'],state)
        score=base.scores(parts['validation'],values)
        history.append(dict(epoch=epoch,**score))
        if score['mae']<best_score:
            best,best_score,best_epoch=copy.deepcopy(model.state_dict()),score['mae'],epoch
        if epoch>=20 and epoch-best_epoch>=30:
            stop='validation_patience'
            break
    if best is None:
        raise ValueError('no complete follow-up epoch')
    model.load_state_dict(best)
    values=base.predict(model,x,ds['validation'],state)
    return dict(seed=seed,parameters=sum(p.numel() for p in model.parameters()),family='pair_inverse_t',width=128,
        completed_epochs=len(history),best_epoch=best_epoch,history=history,train_curves=len(curves),
        fit_seconds=time.monotonic()-start,stop=stop,validation=base.scores(parts['validation'],values),
        status='FIT_COMPLETE' if len(history)>=5 else 'INSUFFICIENT_EPOCHS'),{k:v.cpu() for k,v in best.items()},values


def run(config_path,out,device='cpu',screen=None):
    c=read_json(config_path)
    if c.get('schema')!='minimol_solv_context_regularized_protocol_v1' or sha256_file(__file__)!=c['code_sha256']:
        raise ValueError('fixed two-seed follow-up required')
    protocol=WORKSPACE/c['base_protocol']
    if sha256_file(protocol)!=c['base_protocol_sha256']:
        raise ValueError('base protocol changed')
    p=base.protocol(protocol)
    initial=WORKSPACE/c['initial_screen']
    if sha256_file(initial/'report.json')!=c['initial_screen_report_sha256']:
        raise ValueError('initial screen changed')
    old=read_json(initial/'report.json')
    if old['selected']['family']!='pair_inverse_t' or old['selected']['width']!=128:
        raise ValueError('follow-up architecture must match the development finding')
    torch.set_num_threads(2)
    if device=='cuda:0':
        torch.cuda.set_per_process_memory_fraction(.15,0)
        torch.backends.cuda.matmul.allow_tf32=False
    elif device!='cpu':
        raise ValueError('CPU/GPU0 only')
    torch.use_deterministic_algorithms(True)
    _,parts=load(p['data'],('train','validation'))
    molecules,inputs,state=base.representation(parts)
    out=cache_destination(out,'artifacts')
    out.mkdir(parents=True)
    write_json(out/'protocol.json',c)
    write_json(out/'normalization.json',state)
    if screen is None:
        seeds=[11,29]
        prior=[]
    else:
        folder=WORKSPACE/screen
        sr=read_json(folder/'report.json')
        if read_json(folder/'protocol.json')!=c or sr['schema']!='minimol_solv_context_regularized_screen_v1':
            raise ValueError('matching follow-up screen required')
        if not sr['confirmation_gate']:
            raise ValueError('no confirmation:both development seeds must improve reference')
        prior=sr['results']
        seeds=[47]
    rows=[]
    for seed in seeds:
        row,weights,values=fit(seed,parts,molecules,inputs,state,device,120 if screen is None else 180)
        torch.save(weights,out/f'seed{seed}.pt')
        np.savez(out/f'seed{seed}_validation.npz',prediction=values,record_id=parts['validation'].record_id.to_numpy(str))
        rows.append(row)
        print(json.dumps({k:v for k,v in row.items() if k!='history'}),flush=True)
    reference=old['primary_control']
    all_rows=prior+rows
    passed=all(r['status']=='FIT_COMPLETE' and r['validation']['mae']<old['controls'][reference]['mae'] for r in all_rows)
    result=dict(schema='minimol_solv_context_regularized_screen_v1' if screen is None else 'minimol_solv_context_regularized_confirmation_v1',
        results=rows,primary_control=reference,reference=old['controls'][reference],confirmation_gate=passed,
        holdout_eval_gate=passed and screen is not None,mean_validation_mae=float(np.mean([r['validation']['mae'] for r in all_rows])),
        holdout_inputs_read=False,holdout_labels_read=False,automatic_publication=False,
        screen=None if screen is None else dict(path=screen,report_sha256=sha256_file(folder/'report.json')),
        total_fit_seconds=sum(r['fit_seconds'] for r in rows),files={p.name:sha256_file(p) for p in out.iterdir()})
    write_json(out/'report.json',result)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config')
    parser.add_argument('--out',required=True)
    parser.add_argument('--device',choices=['cpu','cuda:0'],default='cpu')
    parser.add_argument('--screen')
    args=parser.parse_args(argv)
    run(args.config,args.out,args.device,args.screen)


if __name__=='__main__':
    main()
