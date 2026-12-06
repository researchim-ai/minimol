"""One fixed symmetric mixture network,two development seeds;holdout stays unscored."""

import argparse
import copy
import json
import time

import numpy as np
import torch
from torch import nn

from minimol import research_solv_context as base
from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_mixture_baseline import scores
from minimol.research_mixture_data import load
from minimol.tracking import sha256_file

CURVE=['solute_smiles','solvent_a_smiles','solvent_b_smiles','publication_id']


class MixtureNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fragments=nn.Dropout(.35)
        self.encoder=nn.Sequential(nn.Linear(1032,128),nn.LayerNorm(128),nn.SiLU(),nn.Dropout(.1),nn.Linear(128,64),nn.SiLU())
        self.head=nn.Sequential(nn.Linear(323,128),nn.LayerNorm(128),nn.SiLU(),nn.Dropout(.1),nn.Linear(128,64),nn.SiLU(),nn.Linear(64,1))

    def embed(self,x):
        return self.encoder(torch.cat([self.fragments(x[:,:1024]),x[:,1024:]],1))

    def forward(self,solute,a,b,fraction,temperature):
        s,a,b=self.embed(solute),self.embed(a),self.embed(b)
        x=fraction[:,None]
        mixed=x*a+(1-x)*b
        contrast=x*(1-x)*(a-b)**2
        return self.head(torch.cat([s,mixed,s*mixed,(s-mixed).abs(),contrast,x*(1-x),temperature],1)).squeeze(1)


def representation(parts):
    columns=['solute_smiles','solvent_a_smiles','solvent_b_smiles']
    smiles=sorted(set().union(*(set(f[col]) for f in parts.values() for col in columns)))
    lookup={s:i for i,s in enumerate(smiles)}
    molecules=base.molecule_features(smiles)
    fit=set().union(*(set(parts['train'][col]) for col in columns))
    descriptors=molecules[[lookup[s] for s in sorted(fit)],1024:]
    mean,scale=descriptors.mean(0),np.maximum(descriptors.std(0),1e-6)
    molecules[:,1024:]=np.clip((molecules[:,1024:]-mean)/scale,-10,10)
    y=parts['train'].value.to_numpy(float)
    state=dict(descriptor_mean=mean.tolist(),descriptor_scale=scale.tolist(),target_mean=float(y.mean()),target_scale=max(float(y.std()),1e-6))
    inputs={}
    for role,frame in parts.items():
        t=frame.temperature_K.to_numpy(np.float32)
        inputs[role]={col:np.array([lookup[s] for s in frame[col]],dtype=np.int64) for col in columns}
        inputs[role]['fraction']=frame.solvent_a_mole_fraction.to_numpy(np.float32)
        inputs[role]['temperature']=np.column_stack([(t-300)/50,10*(300/t-1)]).astype(np.float32)
    return molecules,inputs,state


def forward(model,x,part,ids):
    return model(*(x[part[col][ids]] for col in ['solute_smiles','solvent_a_smiles','solvent_b_smiles']),part['fraction'][ids],part['temperature'][ids])


def predict(model,x,part,state):
    model.eval()
    with torch.no_grad():
        values=torch.cat([forward(model,x,part,slice(i,i+2048)).cpu() for i in range(0,len(part['fraction']),2048)]).numpy().astype(float)
    return np.minimum(values*state['target_scale']+state['target_mean'],0.)


def fit(seed,parts,molecules,inputs,state,device):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=MixtureNet().to(device)
    x,ds=base.tensors(molecules,inputs,device)
    y=torch.from_numpy(((parts['train'].value.to_numpy(float)-state['target_mean'])/state['target_scale']).astype(np.float32)).to(device)
    curves=list(parts['train'].groupby(CURVE,sort=True,dropna=False).indices.values())
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01)
    best,best_score,best_epoch,history=None,float('inf'),0,[]
    start,stop=time.monotonic(),'epoch_cap'
    for epoch in range(1,161):
        model.train()
        selected=np.array([rows[rng.integers(len(rows))] for rows in curves])
        rng.shuffle(selected)
        complete=True
        for offset in range(0,len(selected),1024):
            if time.monotonic()-start>=90:
                complete=False
                break
            ids=torch.from_numpy(selected[offset:offset+1024]).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss=nn.functional.l1_loss(forward(model,x,ds['train'],ids),y[ids])
            if not torch.isfinite(loss):
                raise ValueError('nonfinite loss')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            optimizer.step()
        if not complete:
            stop='fit_time_cap'
            break
        values=predict(model,x,ds['validation'],state)
        mae=float(np.abs(parts['validation'].value.to_numpy(float)-values).mean())
        history.append(dict(epoch=epoch,validation_mae=mae))
        if mae<best_score:
            best,best_score,best_epoch=copy.deepcopy(model.state_dict()),mae,epoch
        if epoch>=20 and epoch-best_epoch>=30:
            stop='validation_patience'
            break
    if best is None:
        raise ValueError('no complete epoch')
    model.load_state_dict(best)
    values=predict(model,x,ds['validation'],state)
    return dict(seed=seed,parameters=sum(p.numel() for p in model.parameters()),completed_epochs=len(history),best_epoch=best_epoch,history=history,
        train_curves=len(curves),fit_seconds=time.monotonic()-start,stop=stop,validation=scores(parts['validation'],values),
        status='FIT_COMPLETE' if len(history)>=5 else 'INSUFFICIENT_EPOCHS'),{k:v.cpu() for k,v in best.items()},values


def run(config,out,device='cpu'):
    c=read_json(config)
    if c['schema']!='minimol_mixture_neural_protocol_v1' or c['seeds']!=[11,29]:
        raise ValueError('fixed two-seed mixture protocol required')
    for name,digest in c['pins'].items():
        if sha256_file(WORKSPACE/name)!=digest:
            raise ValueError('neural dependency changed')
    torch.set_num_threads(2)
    if device=='cuda:0':
        torch.cuda.set_per_process_memory_fraction(.15,0)
        torch.backends.cuda.matmul.allow_tf32=False
    elif device!='cpu':
        raise ValueError('CPU/GPU0 only')
    torch.use_deterministic_algorithms(True)
    _,parts=load(c['data'],('train','validation'))
    molecules,inputs,state=representation(parts)
    out=cache_destination(out,'artifacts')
    out.mkdir(parents=True)
    write_json(out/'protocol.json',c)
    write_json(out/'normalization.json',state)
    rows,values=[],[]
    for seed in [11,29]:
        row,weights,pred=fit(seed,parts,molecules,inputs,state,device)
        torch.save(weights,out/f'seed{seed}.pt')
        np.savez(out/f'seed{seed}_validation.npz',prediction=pred,record_id=parts['validation'].record_id.to_numpy(str))
        write_json(out/f'seed{seed}.json',row)
        rows.append(row)
        values.append(pred)
        print(json.dumps({k:v for k,v in row.items() if k!='history'}),flush=True)
    control=read_json(WORKSPACE/c['controls'])['results']['extra_trees']
    ensemble=scores(parts['validation'],np.mean(values,axis=0))
    passed=all(row['status']=='FIT_COMPLETE' and row['validation']['mae']<control['mae'] for row in rows) and ensemble['family_macro_mae']<=control['family_macro_mae']
    result=dict(schema='minimol_mixture_neural_screen_v1',results=[{k:v for k,v in row.items() if k!='history'} for row in rows],
        parameters_single=rows[0]['parameters'],parameters_ensemble=sum(row['parameters'] for row in rows),control=control,
        validation_ensemble=ensemble,development_gate=bool(passed),independent_quality_claim=False,
        holdout_inputs_read=False,holdout_labels_read=False,stable_phase_verified=False,
        scope='measured binary mixtures;VAL checkpoint selection,not nestedCV or independent assessment',automatic_publication=False,
        files={p.name:sha256_file(p) for p in out.iterdir()})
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
