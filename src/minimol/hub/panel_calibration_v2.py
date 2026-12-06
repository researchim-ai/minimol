"""Versioned calibration-only selection; original panel model/runtime stay frozen."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from minimol.hub.core import cache_destination, digest, environment, read_json, write_json
from minimol.hub.learning import bootstrap_delta
from minimol.hub.multitask import metrics
from minimol.hub.panel_data import ASSAYS, load
from minimol.hub.panel_model import features
from minimol.hub.panel_model import runtime as base_runtime
from minimol.tracking import sha256_file

METHODS=['identity','temperature','platt']


def fit_calibrator(z,y,method):
    if method not in METHODS:
        raise ValueError('unknown calibration method')
    identity=dict(method='identity',a=1.,b=0.)
    if method=='identity' or len(np.unique(y))<2:
        return identity
    if method=='temperature':
        def objective(log_temperature):
            value=z/np.exp(log_temperature)
            return float(np.mean(np.logaddexp(0.,value)-y*value))
        fit=minimize_scalar(objective,bounds=(-np.log(4.),np.log(4.)),method='bounded')
        return dict(method=method,a=float(np.exp(-fit.x)),b=0.) if fit.success else identity
    fit=LogisticRegression(C=1.,solver='liblinear',max_iter=1000,random_state=11).fit(z.reshape(-1,1),y)
    a,b=float(fit.coef_[0,0]),float(fit.intercept_[0])
    return dict(method=method,a=a,b=b) if a>0 else identity


def apply(z,parameters):
    z=np.asarray(z,dtype=float)
    if z.ndim!=2 or z.shape[1]!=len(parameters) or not np.isfinite(z).all():
        raise ValueError('finite aligned logit matrix required')
    return np.column_stack([expit(p['a']*z[:,j]+p['b']) for j,p in enumerate(parameters)])


def select(z,labels,groups,*,seed=11):
    """No validation labels/reports or measurements outside calibration accepted."""
    z=np.asarray(z,dtype=float)
    labels=np.asarray(labels,dtype=float)
    groups=np.asarray(groups)
    if z.shape!=labels.shape or z.ndim!=2 or len(groups)!=len(z) or not np.isfinite(z).all():
        raise ValueError('aligned finite logits, sparse labels and scaffold groups required')
    if not np.isin(labels[np.isfinite(labels)],[0.,1.]).all():
        raise ValueError('binary observed labels required')
    parameters=[]
    reports=[]
    fold_rows=[]
    for j in range(z.shape[1]):
        known=np.isfinite(labels[:,j])
        zz,y,g=z[known,j],labels[known,j],groups[known]
        if len(y)<50 or min(np.bincount(y.astype(int),minlength=2))<5 or len(np.unique(g))<6:
            parameters.append(dict(method='identity',a=1.,b=0.))
            reports.append(dict(selected='identity',reason='insufficient_calibration_support',observed=len(y)))
            continue
        predictions={name:np.zeros(len(y)) for name in METHODS}
        fold_id=np.empty(len(y),dtype=int)
        for k,(train,held) in enumerate(GroupKFold(n_splits=3).split(zz,y,g)):
            if set(g[train])&set(g[held]):
                raise ValueError('calibration cross-fold scaffold leakage')
            fold_id[held]=k
            for name in METHODS:
                fitted=fit_calibrator(zz[train],y[train],name)
                predictions[name][held]=expit(fitted['a']*zz[held]+fitted['b'])
        loss={name:float(np.mean((p-y)**2)) for name,p in predictions.items()}
        best=min(METHODS,key=lambda name:loss[name])
        comparison=None
        chosen='identity'
        if best!='identity':
            comparison=bootstrap_delta((predictions[best]-y)**2,(predictions['identity']-y)**2,g,seed)
            comparison['candidate_minus_identity']=comparison.pop('candidate_minus_constant')
            if loss[best]<=.99*loss['identity'] and comparison['descriptive_CI95'][1]<0:
                chosen=best
        parameters.append(fit_calibrator(zz,y,chosen))
        reports.append(dict(selected=chosen,reason='calibration_OOF_guard_only',observed=len(y),positive=int(y.sum()),groups=len(np.unique(g)),
                            candidate_oof_brier=loss,best_candidate=best,comparison_to_identity=comparison,
                            selected_effective_method=parameters[-1]['method']))
        fold_rows.extend(dict(head=j,calibration_row=int(i),fold=int(fold_id[k])) for k,i in enumerate(np.flatnonzero(known)))
    return parameters,reports,fold_rows


def dependency_hashes():
    root=Path(__file__).parent
    return {name:sha256_file(root/name) for name in ['panel_model.py','panel_data.py','multitask.py','learning.py']}


def raw_logits(base_runs,frame):
    x=torch.tensor(features(frame))
    probabilities=[]
    reports=[]
    for run in base_runs:
        model,_,report=base_runtime(run)
        with torch.no_grad():
            probabilities.append(torch.sigmoid(model(x)).numpy().astype(float))
        reports.append(report)
    mean=np.mean(probabilities,axis=0)
    return logit(np.clip(mean,1e-7,1-1e-7)),reports


def fit_wrapper(assembly,base_runs,out):
    root,manifest=load(assembly)
    out=cache_destination(out,'artifacts')
    if len(base_runs) not in {1,3} or len({str(Path(p).resolve()) for p in base_runs})!=len(base_runs):
        raise ValueError('one base model or three distinct fixed seeds required')
    torch.set_num_threads(2)
    calibration=pd.read_parquet(root/'calibration.parquet')
    cz,base_reports=raw_logits(base_runs,calibration[['smiles']])
    if any(r['assembly_identity']!=manifest['identity'] or r['pretrained_weights_used'] or r['status']!='COMPLETED_DEVELOPMENT_PILOT' for r in base_reports):
        raise ValueError('completed fresh base predictors on the same assembly required')
    seeds=[r['seed'] for r in base_reports]
    if len(seeds)==3 and seeds!=[11,29,47]:
        raise ValueError('ensemble must use all three predeclared seeds11/29/47 in order')
    pars,selection,folds=select(cz,calibration[ASSAYS].to_numpy(float),calibration.group_id.to_numpy())
    out.mkdir(parents=True)
    sealed=dict(schema='minimol_calibration_selection_v2',assembly_identity=manifest['identity'],parameters=pars,heads=selection,
                labels_scope='calibration only',validation_labels_read_for_selection=False,
                guard_scope='OOF+bootstrap heuristic; not formal simultaneous/error/OOD guarantee')
    sealed['identity']=digest(sealed)
    write_json(out/'selection.json',sealed)  # sealed BEFORE validation table is opened
    pd.DataFrame(folds).to_parquet(out/'folds.parquet',index=False)
    val=pd.read_parquet(root/'validation.parquet')
    vz,_=raw_logits(base_runs,val[['smiles']])
    raw=expit(vz)
    pred=apply(vz,pars)
    heads={}
    rows=[]
    for j,a in enumerate(ASSAYS):
        mask=val[a].notna().to_numpy()
        truth=val.loc[mask,a].to_numpy(float)
        heads[a]=dict(raw=metrics(truth,raw[mask,j],'binary'),selected=metrics(truth,pred[mask,j],'binary'),method=pars[j]['method'])
        for i in np.flatnonzero(mask):
            rows.append(dict(entity_id=val.iloc[i].entity_id,group_id=val.iloc[i].group_id,assay=a,target=float(val.iloc[i][a]),
                             raw=float(raw[i,j]),selected=float(pred[i,j])))
    pd.DataFrame(rows).to_parquet(out/'validation_predictions.parquet',index=False)
    base_parameters=sum(r['parameters'] for r in base_reports)
    calibration_parameters=sum(0 if p['method']=='identity' else 1 if p['method']=='temperature' else 2 for p in pars)
    report=dict(schema='minimol_panel_calibration_v2',status='COMPLETED_CALIBRATION_ONLY_SELECTION',assembly_identity=manifest['identity'],
                seeds=seeds,base_runs=[dict(path=str(Path(p).resolve()),report_sha256=sha256_file(Path(p)/'report.json')) for p in base_runs],
                model_count=len(base_runs),base_parameters=base_parameters,calibration_parameters=calibration_parameters,
                parameters_total=base_parameters+calibration_parameters,combination='uniform raw probability mean, then selected scalar calibration per head',
                parameters=pars,metrics=heads,macro={mode:{metric:float(np.mean([r[mode][metric] for r in heads.values()])) for metric in ['auroc','auprc','brier']} for mode in ['raw','selected']},
                selection_identity=sealed['identity'],validation_labels_read_for_calibration_selection=False,
                base_checkpoint_selection_used_validation=True,test_labels_read=False,source_official_test_downloaded=False,
                code_sha256=sha256_file(__file__),dependency_hashes=dependency_hashes(),
                environment=environment()|dict(torch=str(torch.__version__)),
                files={p.name:sha256_file(p) for p in out.iterdir()},rights='LOCAL_USE; no publication',
                scope='one fixed development split; three seeds are not three independent data sets; ensemble not an independent fourth seed')
    write_json(out/'report.json',report)
    reload,loaded=probabilities(out,val[['smiles']])
    if loaded['selection_identity']!=sealed['identity'] or not np.allclose(reload,pred,atol=1e-7):
        raise ValueError('calibration wrapper reload mismatch')
    return report


def runtime(run):
    root=Path(run)
    report=read_json(root/'report.json')
    if report.get('schema')!='minimol_panel_calibration_v2' or report['code_sha256']!=sha256_file(__file__):
        raise ValueError('calibration wrapper changed or unsupported')
    if report['dependency_hashes']!=dependency_hashes():
        raise ValueError('calibration dependency changed')
    for name in ['selection.json','folds.parquet','validation_predictions.parquet']:
        if sha256_file(root/name)!=report['files'][name]:
            raise ValueError('calibration wrapper files changed')
    sealed=read_json(root/'selection.json')
    identity=sealed.pop('identity')
    if digest(sealed)!=identity or identity!=report['selection_identity'] or sealed['parameters']!=report['parameters']:
        raise ValueError('calibration selection identity mismatch')
    for base in report['base_runs']:
        if sha256_file(Path(base['path'])/'report.json')!=base['report_sha256']:
            raise ValueError('base predictor metadata changed')
    return report


def probabilities(run,frame):
    report=runtime(run)
    z,_=raw_logits([r['path'] for r in report['base_runs']],frame)
    return apply(z,report['parameters']),report


def predict(run,records):
    from minimol.hub.assembly import molecule

    if not records:
        raise ValueError('nonempty structures required')
    frame=pd.DataFrame([dict(smiles=molecule(r['smiles'])[0]) for r in records])
    values,report=probabilities(run,frame)
    return [dict(id=str(r.get('id',i)),probabilities={a:float(values[i,j]) for j,a in enumerate(ASSAYS)},
                 model_count=report['model_count'],parameters_total=report['parameters_total'],kind='calibration_CV_selected_assay_probabilities_not_clinical_risk')
            for i,r in enumerate(records)]
