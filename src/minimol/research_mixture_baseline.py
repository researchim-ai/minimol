"""Symmetric binary-composition descriptor controls; TRAIN/validation only."""

import argparse
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge

from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_admet_continuous_checks import metrics
from minimol.research_lipo import features
from minimol.research_mixture_data import load
from minimol.tracking import sha256_file

COLUMNS=['solute_smiles','solvent_a_smiles','solvent_b_smiles']


def representation(parts):
    smiles=sorted(set().union(*(set(f[col]) for f in parts.values() for col in COLUMNS)))
    lookup={s:i for i,s in enumerate(smiles)}
    descriptors,valid=features(smiles)
    if not valid.all():
        raise ValueError('curated structures unexpectedly invalid')
    descriptors=descriptors[:,2048:].copy()
    train_smiles=set().union(*(set(parts['train'][col]) for col in COLUMNS))
    fit=descriptors[[lookup[s] for s in sorted(train_smiles)]]
    mean,scale=fit.mean(0),np.maximum(fit.std(0),1e-6)
    descriptors=np.clip((descriptors-mean)/scale,-10,10)
    state=dict(descriptor_mean=mean.tolist(),descriptor_scale=scale.tolist())
    matrices={}
    for name,f in parts.items():
        s,a,b=[descriptors[[lookup[v] for v in f[col]]] for col in COLUMNS]
        x=f.solvent_a_mole_fraction.to_numpy(np.float32)[:,None]
        mixed=x*a+(1-x)*b
        contrast=x*(1-x)*(a-b)**2
        t=f.temperature_K.to_numpy(np.float32)
        matrices[name]=np.concatenate([s,mixed,s*mixed,contrast,x*(1-x),
            np.column_stack([(t-300)/50,10*(300/t-1)])],axis=1).astype(np.float32)
    return matrices,state


def scores(frame,values):
    r=metrics(frame.value.to_numpy(float),values)
    errors=pd.DataFrame(dict(family=frame.family_id,error=np.abs(frame.value.to_numpy(float)-values)))
    r['family_macro_mae']=float(errors.groupby('family').error.mean().mean())
    return r


def train(config,out):
    c=read_json(config)
    if c['schema']!='minimol_mixture_baseline_config_v1':
        raise ValueError('fixed mixture baseline required')
    for name,digest in c['pins'].items():
        if sha256_file(WORKSPACE/name)!=digest:
            raise ValueError('baseline dependency changed')
    _,parts=load(c['data'],('train','validation'))
    matrices,state=representation(parts)
    y=parts['train'].value.to_numpy(float)
    state.update(target_mean=float(y.mean()),target_scale=max(float(y.std()),1e-6),median=float(np.median(y)))
    out=cache_destination(out,'artifacts')
    out.mkdir(parents=True)
    write_json(out/'protocol.json',c)
    write_json(out/'normalization.json',state)
    results={}
    for name,model in [('ridge',Ridge(alpha=10.,solver='lsqr',tol=1e-6,max_iter=500)),
        ('extra_trees',ExtraTreesRegressor(n_estimators=64,max_depth=16,min_samples_leaf=8,max_features=.5,n_jobs=2,random_state=11))]:
        start=time.monotonic()
        model.fit(matrices['train'],((y-state['target_mean'])/state['target_scale']).astype(np.float32))
        pred=np.minimum(model.predict(matrices['validation'])*state['target_scale']+state['target_mean'],0.)
        joblib.dump(model,out/(name+'.joblib'))
        np.savez(out/(name+'_validation.npz'),prediction=pred,record_id=parts['validation'].record_id.to_numpy(str))
        results[name]=scores(parts['validation'],pred)|dict(fit_seconds=time.monotonic()-start)
    results['median']=scores(parts['validation'],np.full(len(parts['validation']),state['median']))
    result=dict(schema='minimol_mixture_baseline_v1',status='TRAIN_VALIDATION_CONTROLS_COMPLETE',
        features=matrices['train'].shape[1],results=results,rows={k:len(f) for k,f in parts.items()},
        composition_permutation_invariant=True,holdout_inputs_read=False,holdout_labels_read=False,
        independent_quality_claim=False,stable_phase_verified=False,neural_models_trained=False,automatic_publication=False,
        files={p.name:sha256_file(p) for p in out.iterdir()})
    write_json(out/'report.json',result)
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('config')
    p.add_argument('--out',required=True)
    args=p.parse_args(argv)
    train(args.config,args.out)


if __name__=='__main__':
    main()
