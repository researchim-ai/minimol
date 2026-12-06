"""Fresh compact12-head predictor and train-independent Platt calibration."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

from minimol.hub.core import cache_destination, environment, read_json, write_json
from minimol.hub.multitask import fingerprints, fit, metrics, network
from minimol.hub.panel_data import ASSAYS, SOURCE_ID, development
from minimol.tracking import sha256_file


def features(frame):
    return fingerprints(frame.assign(assay_id=SOURCE_ID))


def targets(frame):
    values=frame[ASSAYS].to_numpy(dtype=np.float32)
    mask=np.isfinite(values)
    if not set(values[mask])<={0.,1.}:
        raise ValueError('observed panel labels must be binary')
    return torch.tensor(np.nan_to_num(values)),torch.tensor(mask)


def calibrated(logits,calibrators):
    result=torch.tensor(logits).sigmoid().numpy()
    for j,c in enumerate(calibrators):
        if c is not None:
            result[:,j]=c.predict_proba(logits[:,j:j+1])[:,1]
    return result


def train(assembly,out,*,seed=11,epochs=30,seconds=120):
    if not 1<=epochs<=30 or not 0<seconds<=120:
        raise ValueError('fixed short pilot allows up to30epochs/120seconds')
    parts,manifest=development(assembly)
    out=cache_destination(out,'artifacts')
    torch.set_num_threads(2)
    t,c,v=[parts[s] for s in ['train','calibration','validation']]
    x,cx,vx=[torch.tensor(features(frame)) for frame in [t,c,v]]
    y,mask=targets(t)
    cy,cmask=targets(c)
    vy,vmask=targets(v)
    for j,a in enumerate(ASSAYS):
        if len(torch.unique(y[mask[:,j],j]))!=2 or len(torch.unique(vy[vmask[:,j],j]))!=2:
            raise ValueError('both training/development classes required for '+a)
    model,training=fit(x,y,mask,vx,vy,vmask,['binary']*len(ASSAYS),seed=seed,epochs=epochs,seconds=seconds)
    with torch.no_grad():
        cl=model(cx).numpy()
        vl=model(vx).numpy()
    calibrators=[]
    for j in range(len(ASSAYS)):
        present=cmask[:,j].numpy()
        labels=cy[present,j].numpy()
        calibrator=LogisticRegression(C=1.,solver='liblinear',max_iter=1000,random_state=seed).fit(cl[present,j:j+1],labels) if len(np.unique(labels))==2 else None
        calibrators.append(calibrator)
    raw=torch.tensor(vl).sigmoid().numpy()
    pred=calibrated(vl,calibrators)
    out.mkdir(parents=True)
    torch.save(dict(model=model.state_dict(),assays=ASSAYS),out/'model.pt')
    joblib.dump(calibrators,out/'calibration.joblib')
    baselines=[]
    results={}
    predictions=[]
    for j,a in enumerate(ASSAYS):
        tm,vm=mask[:,j].numpy(),vmask[:,j].numpy()
        truth=vy[vm,j].numpy()
        linear=LogisticRegression(C=1.,solver='liblinear',max_iter=1000,random_state=seed).fit(x[tm].numpy(),y[tm,j].numpy())
        lp=linear.predict_proba(vx[vm].numpy())[:,1]
        baselines.append(linear)
        constant=np.full(len(truth),float(y[tm,j].mean()))
        results[a]=dict(train_labels=int(tm.sum()),calibration_labels=int(cmask[:,j].sum()),validation_labels=int(vm.sum()),
                        validation_positive=int(truth.sum()),raw=metrics(truth,raw[vm,j],'binary'),
                        calibrated=metrics(truth,pred[vm,j],'binary'),linear=metrics(truth,lp,'binary'),constant=metrics(truth,constant,'binary'),
                        calibration_fitted=calibrators[j] is not None)
        for position,i in enumerate(np.flatnonzero(vm)):
            predictions.append(dict(entity_id=v.iloc[i].entity_id,group_id=v.iloc[i].group_id,assay=a,target=float(vy[i,j]),
                                    raw=float(raw[i,j]),calibrated=float(pred[i,j]),linear=float(lp[position])))
    joblib.dump(baselines,out/'linear.joblib')
    pd.DataFrame(predictions).to_parquet(out/'validation_predictions.parquet',index=False)
    report=dict(schema='minimol_tox21_model_v1',status=training['status'],assembly_identity=manifest['identity'],seed=seed,
                parameters=sum(p.numel() for p in model.parameters()),assays=ASSAYS,training=training,
                architecture='fresh Morgan1024 ->256 LN/SiLU/dropout.2 ->128 LN/SiLU/dropout.2 ->12logits',
                pretrained_weights_used=False,external_source_training=False,calibration_split='calibration only, scalar Platt/logit per assay',
                validation_used_for_checkpoint_selection=True,test_labels_read=False,source_official_test_downloaded=False,
                metrics=results,macro_auroc={name:float(np.mean([r[name]['auroc'] for r in results.values()])) for name in ['raw','calibrated','linear']},
                environment=environment()|dict(torch=str(torch.__version__)),
                code_sha256=sha256_file(__file__),dependency_hashes={name:sha256_file(Path(__file__).with_name(name)) for name in ['multitask.py','learning.py']},
                files={p.name:sha256_file(p) for p in out.iterdir()},
                rights='LOCAL_USE, no publication',scope='own scaffold development split inside original training archive; not official Tox21 leaderboard/clinical toxicity')
    write_json(out/'report.json',report)
    restored,reloaded,_=runtime(out)
    with torch.no_grad():
        restored_predictions=calibrated(restored(vx).numpy(),reloaded)
    if not np.allclose(pred,restored_predictions,atol=1e-7):
        raise ValueError('panel calibration reload mismatch')
    return report


def runtime(run):
    root=Path(run)
    report=read_json(root/'report.json')
    if report.get('schema')!='minimol_tox21_model_v1' or report['code_sha256']!=sha256_file(__file__):
        raise ValueError('panel runtime changed/unsupported')
    for name,sha in report['dependency_hashes'].items():
        if sha256_file(Path(__file__).with_name(name))!=sha:
            raise ValueError('panel dependency changed')
    for name in ['model.pt','calibration.joblib']:
        if sha256_file(root/name)!=report['files'][name]:
            raise ValueError('panel model/calibration changed')
    blob=torch.load(root/'model.pt',weights_only=True,map_location='cpu')
    if blob['assays']!=ASSAYS:
        raise ValueError('panel assay order mismatch')
    model=network(len(ASSAYS))
    model.load_state_dict(blob['model'])
    model.eval()
    return model,joblib.load(root/'calibration.joblib'),report


def probabilities(run,frame):
    model,calibrators,report=runtime(run)
    with torch.no_grad():
        logits=model(torch.tensor(features(frame))).numpy()
    return calibrated(logits,calibrators),report


def predict(run,records):
    from minimol.hub.assembly import molecule

    if not records:
        raise ValueError('nonempty molecular inputs required')
    frame=pd.DataFrame([dict(smiles=molecule(r['smiles'])[0]) for r in records])
    values,_=probabilities(run,frame)
    return [dict(id=str(r.get('id',i)),probabilities={a:float(values[i,j]) for j,a in enumerate(ASSAYS)},
                 kind='calibration_split_fitted_assay_probability_not_clinical_risk') for i,r in enumerate(records)]
