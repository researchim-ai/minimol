"""Bounded solvent/temperature experts and strong controls on BigSol TRAIN/VAL only."""

import argparse
import copy
import json
import time

import joblib
import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from torch import nn

from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_admet_continuous_checks import metrics
from minimol.research_bigsol_data import load
from minimol.research_lipo import features as bit_descriptors
from minimol.tracking import sha256_file

FAMILIES = ["concat", "pair_inverse_t"]
SIZES = [128, 256]


def molecule_features(smiles):
    basic, valid = bit_descriptors(smiles)
    if not valid.all():
        raise ValueError("curated molecule representation unexpectedly invalid")
    x = np.zeros((len(smiles), 1032), np.float32)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024, includeChirality=True)
    for i, s in enumerate(smiles):
        DataStructs.ConvertToNumpyArray(gen.GetCountFingerprint(Chem.MolFromSmiles(s)), x[i, :1024])
    x[:, :1024] = np.log1p(x[:, :1024])
    x[:, 1024:] = basic[:, 2048:]
    return x


def representation(parts):
    smiles = sorted(set().union(*(set(f.solute_smiles)|set(f.solvent_smiles) for f in parts.values())))
    lookup = {s: i for i, s in enumerate(smiles)}
    molecules = molecule_features(smiles)
    training = set(parts["train"].solute_smiles)|set(parts["train"].solvent_smiles)
    ids = [lookup[s] for s in sorted(training)]
    mean = molecules[ids, 1024:].mean(0)
    scale = np.maximum(molecules[ids, 1024:].std(0), 1e-6)
    molecules[:, 1024:] = np.clip((molecules[:, 1024:]-mean)/scale, -10, 10)
    y = parts["train"].value.to_numpy(float)
    state = dict(descriptor_mean=mean.tolist(), descriptor_scale=scale.tolist(),
                 target_mean=float(y.mean()), target_scale=max(float(y.std()), 1e-6), train_median=float(np.median(y)))
    result = {}
    for role, f in parts.items():
        t = f.temperature_K.to_numpy(np.float32)
        result[role] = dict(solute=np.array([lookup[s] for s in f.solute_smiles]),
                            solvent=np.array([lookup[s] for s in f.solvent_smiles]),
                            temperature=np.column_stack([(t-300)/50, 10*(300/t-1)]).astype(np.float32))
    return molecules, result, state


def control_features(molecules, inputs, descriptors=False):
    a, b = molecules[inputs["solute"]], molecules[inputs["solvent"]]
    if descriptors:
        a, b = a[:, 1024:], b[:, 1024:]
        return np.concatenate([a,b,a-b,a*b,inputs["temperature"]], axis=1)
    return np.concatenate([a,b,inputs["temperature"]], axis=1)


class ContextNet(nn.Module):
    def __init__(self, family, width):
        super().__init__()
        if family not in FAMILIES or width not in SIZES:
            raise ValueError("fixed context architecture required")
        self.family, self.width = family, width
        if family == "concat":
            self.encoder = nn.Identity()
            self.head = nn.Sequential(nn.Linear(2066,width),nn.LayerNorm(width),nn.SiLU(),nn.Dropout(.1),
                                      nn.Linear(width,width//2),nn.SiLU(),nn.Linear(width//2,1))
        else:
            self.encoder = nn.Sequential(nn.Linear(1032,width),nn.LayerNorm(width),nn.SiLU(),nn.Dropout(.1),
                                         nn.Linear(width,width),nn.SiLU())
            self.head = nn.Sequential(nn.Linear(4*width,width),nn.LayerNorm(width),nn.SiLU(),nn.Dropout(.1),
                                      nn.Linear(width,2))

    def forward(self, solute, solvent, temperature):
        if self.family == "concat":
            return self.head(torch.cat([solute,solvent,temperature],dim=1)).squeeze(1)
        a,b = self.encoder(solute),self.encoder(solvent)
        coefficients = self.head(torch.cat([a,b,a*b,(a-b).abs()],dim=1))
        # Unrestricted inverse-temperature slope;no universal monotonicity or exact thermodynamic claim.
        return coefficients[:,0] + coefficients[:,1]*temperature[:,1]


def forward(model, molecules, part, ids):
    return model(molecules[part["solute"][ids]],molecules[part["solvent"][ids]],part["temperature"][ids])


def tensors(molecules, parts, device):
    return torch.from_numpy(molecules).to(device), {
        r: {k:torch.from_numpy(v).to(device) for k,v in p.items()} for r,p in parts.items()}


def predict(model, molecules, part, state):
    model.eval()
    with torch.no_grad():
        values = torch.cat([forward(model,molecules,part,slice(i,i+2048)).cpu()
                            for i in range(0,len(part["solute"]),2048)]).numpy().astype(float)
    return np.minimum(values*state["target_scale"]+state["target_mean"],0.)


def scores(frame, values):
    result = metrics(frame.value.to_numpy(float),values)
    errors = pd.DataFrame(dict(family=frame.family_id.to_numpy(),error=np.abs(frame.value.to_numpy(float)-values)))
    result["family_macro_mae"] = float(errors.groupby("family").error.mean().mean())
    return result


def protocol(config_path):
    c = read_json(config_path)
    if c.get("schema") != "minimol_solv_context_protocol_v1" or c["families"]!=FAMILIES or c["sizes"]!=SIZES or c["seeds"]!=[11,29]:
        raise ValueError("fixed eight-fit context protocol required")
    if c["batch"]!=1024 or c["epochs"]!=160 or c["fit_seconds"]!=120 or c["confirmation_seconds"]!=180:
        raise ValueError("fixed compute bounds required")
    for path,digest in c["code_pins"].items():
        if sha256_file(WORKSPACE/path)!=digest:
            raise ValueError("frozen context code changed")
    if sha256_file(WORKSPACE/c["data"]/'report.json')!=c["data_report_sha256"]:
        raise ValueError("prepared context contract changed")
    return c


def fit_controls(parts, molecules, inputs, state, out):
    result = {}
    y = ((parts['train'].value.to_numpy(float)-state['target_mean'])/state['target_scale']).astype(np.float32)
    small = {r:control_features(molecules,p,True) for r,p in inputs.items()}
    full = {r:control_features(molecules,p) for r,p in inputs.items()}
    candidates = [
        ('descriptor_ridge',Ridge(alpha=10.,solver='lsqr',tol=1e-6,max_iter=500),small),
        ('hgb_squared',HistGradientBoostingRegressor(loss='squared_error',max_iter=200,max_leaf_nodes=31,
            min_samples_leaf=40,l2_regularization=.01,early_stopping=False,random_state=11),small),
        ('hgb_absolute',HistGradientBoostingRegressor(loss='absolute_error',max_iter=200,max_leaf_nodes=31,
            min_samples_leaf=40,l2_regularization=.01,early_stopping=False,random_state=11),small),
        ('extra_trees',ExtraTreesRegressor(n_estimators=64,max_depth=16,min_samples_leaf=8,
            max_features=.25,n_jobs=2,random_state=11),full)]
    for name,model,arrays in candidates:
        start=time.monotonic()
        model.fit(arrays['train'],y)
        values=np.minimum(model.predict(arrays['validation']).astype(float)*state['target_scale']+state['target_mean'],0.)
        joblib.dump(model,out/(name+'.joblib'))
        np.savez(out/(name+'_validation.npz'),prediction=values,record_id=parts['validation'].record_id.to_numpy(str))
        result[name]=scores(parts['validation'],values)|dict(fit_seconds=time.monotonic()-start)
        print(json.dumps(dict(control=name,**result[name])),flush=True)
    medians=parts['train'].groupby('solvent_smiles').value.median().to_dict()
    for name,values in [('median',np.full(len(parts['validation']),state['train_median'])),
                        ('solvent_median',parts['validation'].solvent_smiles.map(medians).fillna(state['train_median']).to_numpy(float))]:
        result[name]=scores(parts['validation'],values)
        np.savez(out/(name+'_validation.npz'),prediction=values,record_id=parts['validation'].record_id.to_numpy(str))
    write_json(out/'solvent_medians.json',medians)
    write_json(out/'controls.json',result)
    return result


def fit(family,width,seed,parts,molecules,inputs,state,seconds,device):
    torch.manual_seed(seed)
    model=ContextNet(family,width).to(device)
    if sum(p.numel() for p in model.parameters())>1_500_000:
        raise ValueError("parameter cap exceeded")
    x, ds=tensors(molecules,inputs,device)
    y=torch.from_numpy(((parts['train'].value.to_numpy(float)-state['target_mean'])/state['target_scale']).astype(np.float32)).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    generator=torch.Generator().manual_seed(seed)
    best,best_score,best_epoch,history=None,float('inf'),0,[]
    start,stop=time.monotonic(),'epoch_cap'
    for epoch in range(1,161):
        model.train()
        complete=True
        for ids in torch.randperm(len(y),generator=generator).split(1024):
            if time.monotonic()-start>=seconds:
                complete=False
                break
            ids=ids.to(device)
            optimizer.zero_grad(set_to_none=True)
            value=nn.functional.l1_loss(forward(model,x,ds['train'],ids),y[ids])
            if not torch.isfinite(value):
                raise ValueError("nonfinite training loss")
            value.backward()
            nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            optimizer.step()
        if not complete:
            stop='fit_time_cap'
            break
        values=predict(model,x,ds['validation'],state)
        score=scores(parts['validation'],values)
        history.append(dict(epoch=epoch,**score))
        if score['mae']<best_score:
            best,best_score,best_epoch=copy.deepcopy(model.state_dict()),score['mae'],epoch
        if epoch>=20 and epoch-best_epoch>=20:
            stop='validation_patience'
            break
    if best is None:
        raise ValueError("no complete context fit epoch")
    model.load_state_dict(best)
    values=predict(model,x,ds['validation'],state)
    row=dict(family=family,width=width,seed=seed,parameters=sum(p.numel() for p in model.parameters()),
        completed_epochs=len(history),best_epoch=best_epoch,history=history,fit_seconds=time.monotonic()-start,
        stop=stop,validation=scores(parts['validation'],values),status='FIT_COMPLETE' if len(history)>=5 else 'INSUFFICIENT_EPOCHS')
    return row,{k:v.cpu() for k,v in best.items()},values


def run(config_path,out,device='cpu',screen=None):
    c=protocol(config_path)
    torch.set_num_threads(2)
    if device not in {'cpu','cuda:0'}:
        raise ValueError("CPU or GPU0 only")
    if device=='cuda:0':
        torch.cuda.set_per_process_memory_fraction(.15,0)
        torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    _,parts=load(c['data'],('train','validation'))
    molecules,inputs,state=representation(parts)
    out=cache_destination(out,'artifacts')
    out.mkdir(parents=True)
    write_json(out/'protocol.json',c)
    write_json(out/'normalization.json',state)
    if screen is None:
        controls=fit_controls(parts,molecules,inputs,state,out)
        candidates=[(f,w,s) for f in FAMILIES for w in SIZES for s in [11,29]]
        selected=None
    else:
        root=WORKSPACE/screen
        old=read_json(root/'report.json')
        if old['schema']!='minimol_solv_context_screen_v1' or old['selected'] is None or read_json(root/'protocol.json')!=c:
            raise ValueError("matching eligible screen required")
        if sha256_file(root/'protocol.json')!=old['files']['protocol.json']:
            raise ValueError("screen protocol changed")
        controls=old['controls']
        selected=old['selected']
        candidates=[(selected['family'],selected['width'],47)]
    results=[]
    for family,width,seed in candidates:
        row,weights,values=fit(family,width,seed,parts,molecules,inputs,state,c['fit_seconds'] if screen is None else c['confirmation_seconds'],device)
        name=f'{family}_{width}_{seed}'
        row['name']=name
        torch.save(weights,out/(name+'.pt'))
        np.savez(out/(name+'_validation.npz'),prediction=values,record_id=parts['validation'].record_id.to_numpy(str))
        results.append(row)
        write_json(out/'progress.json',dict(results=results,controls=controls,holdout_read=False))
        print(json.dumps({k:v for k,v in row.items() if k!='history'}),flush=True)
        if device!='cpu':
            torch.cuda.empty_cache()
    groups=[]
    if screen is None:
        for family in FAMILIES:
            for width in SIZES:
                rows=[r for r in results if r['family']==family and r['width']==width]
                if all(r['status']=='FIT_COMPLETE' for r in rows):
                    groups.append(dict(family=family,width=width,mean_validation_mae=float(np.mean([r['validation']['mae'] for r in rows]))))
        selected=min(groups,key=lambda g:g['mean_validation_mae']) if groups else None
    reference=min(controls,key=lambda n:controls[n]['mae'])
    eligible=False
    if screen is not None:
        rows=[r for r in old['results'] if r['family']==selected['family'] and r['width']==selected['width']]+results
        eligible=all(r['status']=='FIT_COMPLETE' and r['validation']['mae']<controls[reference]['mae'] for r in rows)
    result=dict(schema='minimol_solv_context_screen_v1' if screen is None else 'minimol_solv_context_confirmation_v1',
        results=results,controls=controls,groups=groups,selected=selected,primary_control=reference,
        status='DEVELOPMENT_COMPLETE' if selected and all(r['status']=='FIT_COMPLETE' for r in results) else 'INCOMPLETE_DEVELOPMENT',
        holdout_eval_gate=eligible,total_fit_seconds=sum(r['fit_seconds'] for r in results),
        screen=None if screen is None else dict(path=screen,report_sha256=sha256_file(root/'report.json')),
        holdout_inputs_read=False,holdout_labels_read=False,source_study_disjoint=False,
        automatic_publication=False,files={p.name:sha256_file(p) for p in out.iterdir()})
    write_json(out/'report.json',result)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config')
    parser.add_argument('--out',required=True)
    parser.add_argument('--device',choices=['cpu','cuda:0'],default='cpu')
    parser.add_argument('--screen')
    args=parser.parse_args(argv)
    with rdBase.BlockLogs():
        run(args.config,args.out,args.device,args.screen)


if __name__=='__main__':
    main()
