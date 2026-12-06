"""Masked, mixed-endpoint molecular learning with matched single-task controls."""
import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from torch import nn

from minimol.hub.core import cache_destination, environment, read_json, write_json
from minimol.hub.learning import encode
from minimol.hub.studio_data import development
from minimol.tracking import sha256_file


def network(heads):
    return nn.Sequential(nn.Linear(1024,256),nn.LayerNorm(256),nn.SiLU(),nn.Dropout(.2),
                         nn.Linear(256,128),nn.LayerNorm(128),nn.SiLU(),nn.Dropout(.2),nn.Linear(128,heads))


def fingerprints(frame):
    return encode(frame,'molecule')[:,:1024].toarray().astype(np.float32)


def matrices(frame,sources,stats):
    entities = frame.drop_duplicates('entity_id').sort_values('entity_id').reset_index(drop=True)
    indices = {v:i for i,v in enumerate(entities.entity_id)}
    y = np.zeros((len(entities),len(sources)),dtype=np.float32)
    mask = np.zeros_like(y,dtype=bool)
    for row in frame.itertuples():
        i,j = indices[row.entity_id],int(row.task_index)
        value = (float(row.value)-stats[j]['mean'])/stats[j]['scale']
        if mask[i,j] and y[i,j]!=np.float32(value):
            raise ValueError('conflicting entity/task targets; cannot invent averages')
        y[i,j],mask[i,j] = value,True
    return entities,torch.tensor(fingerprints(entities)),torch.tensor(y),torch.tensor(mask)


def masked_loss(logits,targets,mask,kinds):
    terms = []
    for j,kind in enumerate(kinds):
        present = mask[:,j]
        if present.any():
            a,b = logits[present,j],targets[present,j]
            terms.append(nn.functional.binary_cross_entropy_with_logits(a,b) if kind=='binary' else (a-b).square().mean())
    if not terms:
        raise ValueError('batch has no observed labels')
    return torch.stack(terms).mean()


def metrics(y,p,kind):
    if kind=='binary':
        return dict(auroc=float(roc_auc_score(y,p)),auprc=float(average_precision_score(y,p)),brier=float(brier_score_loss(y,p)))
    correlation = spearmanr(y,p).statistic if np.ptp(p)>0 and np.ptp(y)>0 else None
    return dict(mae=float(np.abs(y-p).mean()),rmse=float(np.sqrt(np.mean((y-p)**2))),
                spearman=float(correlation) if correlation is not None and np.isfinite(correlation) else None)


def fit(x,y,mask,vx,vy,vmask,kinds,*,seed,epochs,seconds):
    torch.manual_seed(seed)
    model = network(len(kinds))
    opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    gen = torch.Generator().manual_seed(seed)
    best,best_value,best_epoch,stale,history = None,float('inf'),0,0,[]
    start = time.monotonic()
    stop = 'max_epochs'
    for epoch in range(1,epochs+1):
        model.train()
        summed,n = 0.,0
        for ids in torch.randperm(len(x),generator=gen).split(256):
            opt.zero_grad(set_to_none=True)
            loss = masked_loss(model(x[ids]),y[ids],mask[ids],kinds)
            if not torch.isfinite(loss):
                raise ValueError('nonfinite masked loss')
            loss.backward()
            opt.step()
            summed += float(loss.detach())*len(ids)
            n += len(ids)
            if time.monotonic()-start>=seconds:
                break
        if time.monotonic()-start>=seconds:
            stop = 'walltime'
            break
        model.eval()
        with torch.no_grad():
            score = float(masked_loss(model(vx),vy,vmask,kinds))
        history.append(dict(epoch=epoch,train_loss=summed/n,validation_balanced_loss=score))
        if score<best_value:
            best,best_value,best_epoch,stale = copy.deepcopy(model.state_dict()),score,epoch,0
        else:
            stale += 1
        if epoch>=10 and stale>=6:
            stop='patience'
            break
    if best is None:
        raise ValueError('budget expired before a complete epoch; no eligible model')
    model.load_state_dict(best)
    model.eval()
    return model,dict(history=history,best_epoch=best_epoch,stop=stop,elapsed_seconds=time.monotonic()-start,
                      status='INCOMPLETE_WALLTIME' if stop=='walltime' else 'COMPLETED_DEVELOPMENT_PILOT')


def train(assembly,out,*,seed=11,epochs=30,seconds_per_fit=60):
    if not 1<=epochs<=30 or not 0<seconds_per_fit<=120:
        raise ValueError('bounded pilot: up to30epochs and120seconds per fit')
    train,val,manifest = development(assembly)
    out = cache_destination(out,'artifacts')
    sources = manifest['sources']
    if [s['task_index'] for s in sources]!=list(range(len(sources))):
        raise ValueError('contiguous task schema required')
    stats = []
    for source in sources:
        part = train[train.task_index==source['task_index']]
        validation_part = val[val.task_index==source['task_index']]
        if part.entity_id.duplicated().any() or validation_part.entity_id.duplicated().any():
            raise ValueError('one measured row per entity/task required; evaluation duplicates need an explicit weighted adapter')
        y = part.value.to_numpy()
        if source['kind']=='binary':
            if set(y)!={0.,1.}:
                raise ValueError('both binary training classes required')
            stats.append(dict(mean=0.,scale=1.))
        else:
            stats.append(dict(mean=float(y.mean()),scale=max(float(y.std()),1e-6)))
    torch.set_num_threads(2)
    entities,x,y,mask = matrices(train,sources,stats)
    ventities,vx,vy,vmask = matrices(val,sources,stats)
    kinds = [s['kind'] for s in sources]
    joint,training = fit(x,y,mask,vx,vy,vmask,kinds,seed=seed,epochs=epochs,seconds=seconds_per_fit)
    out.mkdir(parents=True)
    torch.save(dict(model=joint.state_dict(),stats=stats,sources=sources),out/'model.pt')
    with torch.no_grad():
        logits = joint(vx).numpy()
    tasks,rows = {},[]
    for j,source in enumerate(sources):
        tm,vm = mask[:,j],vmask[:,j]
        single,run = fit(x[tm],y[tm,j:j+1],mask[tm,j:j+1],vx[vm],vy[vm,j:j+1],vmask[vm,j:j+1],
                         [source['kind']],seed=seed,epochs=epochs,seconds=seconds_per_fit)
        torch.save(dict(model=single.state_dict(),stats=stats[j],source=source),out/f'single_{j}.pt')
        with torch.no_grad():
            sp = single(vx[vm]).squeeze(1).numpy()
        yp = logits[vm,j]
        truth = val[val.task_index==j].set_index('entity_id').loc[ventities[vm.numpy()].entity_id,'value'].to_numpy(float)
        ty = train[train.task_index==j].set_index('entity_id').loc[entities[tm.numpy()].entity_id,'value'].to_numpy(float)
        if source['kind']=='binary':
            yp,sp = torch.tensor(yp).sigmoid().numpy(),torch.tensor(sp).sigmoid().numpy()
            linear = LogisticRegression(C=1.,solver='liblinear',max_iter=1000,random_state=seed).fit(x[tm].numpy(),ty)
            lp = linear.predict_proba(vx[vm].numpy())[:,1]
            constant = np.full(len(truth),ty.mean())
        else:
            yp = yp*stats[j]['scale']+stats[j]['mean']
            sp = sp*stats[j]['scale']+stats[j]['mean']
            linear = Ridge(alpha=1.,solver='lsqr',tol=1e-6).fit(x[tm].numpy(),ty)
            lp = linear.predict(vx[vm].numpy())
            constant = np.full(len(truth),np.median(ty))
        import joblib
        joblib.dump(linear,out/f'linear_{j}.joblib')
        tasks[source['id']] = dict(kind=source['kind'],units=source['units'],assay_id=source['assay_id'],
                                  train_rows=int(tm.sum()),validation_rows=int(vm.sum()),
                                  joint=metrics(truth,yp,source['kind']),single=metrics(truth,sp,source['kind']),
                                  linear=metrics(truth,lp,source['kind']),constant=metrics(truth,constant,source['kind']),
                                  single_training=run,single_parameters=sum(p.numel() for p in single.parameters()))
        part = ventities[vm.numpy()].reset_index(drop=True)
        for i,row in part.iterrows():
            rows.append(dict(source_id=source['id'],entity_id=row.entity_id,group_id=row.group_id,
                             target=float(truth[i]),joint=float(yp[i]),single=float(sp[i]),linear=float(lp[i])))
    pd.DataFrame(rows).to_parquet(out/'validation_predictions.parquet',index=False)
    status = 'INCOMPLETE_WALLTIME' if training['stop']=='walltime' or any(t['single_training']['stop']=='walltime' for t in tasks.values()) else 'COMPLETED_DEVELOPMENT_PILOT'
    report = dict(schema='minimol_studio_multitask_v1',status=status,assembly_identity=manifest['identity'],
                  seed=seed,architecture='Morgan1024 ->256 LN SiLU dropout.2 ->128 LN SiLU dropout.2 -> task heads',
                  parameters=sum(p.numel() for p in joint.parameters()),sources=sources,stats=stats,tasks=tasks,training=training,
                  train_entities=len(entities),validation_entities=len(ventities),
                  observed_train_labels=int(mask.sum()),possible_train_labels=int(mask.numel()),missing_labels_masked=True,
                  training_only_scaling=True,test_labels_read=False,seconds_per_fit=seconds_per_fit,epochs=epochs,
                  selection='joint: equal-head validation BCE/MSE in train-normalized units; singles same architecture and per-head loss',
                  comparison_scope='same globally-filtered train and untouched source validation; not comparable to earlier AMES assembly',
                  code_sha256=sha256_file(__file__),feature_sha256=sha256_file(Path(__file__).with_name('learning.py')),
                  environment=environment()|dict(torch=str(torch.__version__)),rights='LOCAL_USE; no release approval',
                  files={p.name:sha256_file(p) for p in out.iterdir() if p.is_file()})
    write_json(out/'report.json',report)
    # Full development reload parity for every endpoint (raw units/probabilities).
    for j,source in enumerate(sources):
        subset = val[val.task_index==j].drop_duplicates('entity_id').sort_values('entity_id')
        predictions = predict(out,[dict(smiles=s,source_id=source['id']) for s in subset.smiles])
        expected = np.array([r['joint'] for r in rows if r['source_id']==source['id']])
        if not np.allclose(expected,[r['prediction'] for r in predictions],atol=1e-5):
            raise ValueError('multihead reload parity failed')
    return report


def runtime(run):
    root = Path(run)
    report = read_json(root/'report.json')
    if report.get('schema')!='minimol_studio_multitask_v1' or report['code_sha256']!=sha256_file(__file__):
        raise ValueError('unsupported/changed multihead runtime')
    if report['feature_sha256']!=sha256_file(Path(__file__).with_name('learning.py')) or report['files']['model.pt']!=sha256_file(root/'model.pt'):
        raise ValueError('multihead features/model changed')
    blob = torch.load(root/'model.pt',map_location='cpu',weights_only=True)
    model = network(len(report['sources']))
    model.load_state_dict(blob['model'])
    model.eval()
    return model,report


def predict(run,records):
    from minimol.hub.assembly import molecule

    model,report = runtime(run)
    if not records:
        raise ValueError('nonempty records required')
    sources = {s['id']:s for s in report['sources']}
    prepared = []
    for r in records:
        if r['source_id'] not in sources:
            raise ValueError('unknown endpoint')
        source = sources[r['source_id']]
        if r.get('assay_id',source['assay_id'])!=source['assay_id']:
            raise ValueError('unknown assay')
        prepared.append(dict(smiles=molecule(r['smiles'])[0],assay_id=source['assay_id']))
    with torch.no_grad():
        logits = model(torch.tensor(fingerprints(pd.DataFrame(prepared)))).numpy()
    results = []
    for i,r in enumerate(records):
        source = sources[r['source_id']]
        j = source['task_index']
        v = float(torch.tensor(logits[i,j]).sigmoid()) if source['kind']=='binary' else float(logits[i,j]*report['stats'][j]['scale']+report['stats'][j]['mean'])
        results.append(dict(id=str(r.get('id',i)),source_id=source['id'],prediction=v,units=source['units'],
                            kind='uncalibrated_model_probability' if source['kind']=='binary' else 'model_prediction_not_measurement'))
    return results
