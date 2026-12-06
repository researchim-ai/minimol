"""Frozen cross-leader RNA evaluation; prediction artifacts precede new MRL decoding."""

import argparse
import time

import numpy as np
import pandas as pd
import torch

from minimol import research_rna_masked as masked
from minimol import research_rna_pretrained as pretrained
from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_admet_continuous_checks import metrics
from minimol.research_rna_castillo_source import verify as source_verify
from minimol.research_rna_variable import encode
from minimol.tracking import sha256_file

FAMILIES=['gated63k','reference']
SEEDS=[11,29,47]
COHORTS=['n50','n25']


def protocol(path):
    c=read_json(path)
    if c['schema']!='minimol_rna_castillo_assessment_protocol_v1' or c['primary_cohort']!='n50' or c['primary']!='fixed3seedensemble_MAE_delta':
        raise ValueError('fixed N50 ensemble MAE primary required')
    if c['bootstrap_draws']!=1000 or c['bootstrap_seed']!=20261206 or c['batch']!=512:
        raise ValueError('fixed bounded inference/interval recipe required')
    if [(m['family'],m['seed']) for m in c['models']]!=[(f,s) for f in FAMILIES for s in SEEDS]:
        raise ValueError('six fixed models in fixed order required')
    for name,digest in c['pins'].items():
        if sha256_file(WORKSPACE/name)!=digest:
            raise ValueError('frozen assessment dependency changed')
    return c


def inputs(c,cohort):
    root=(WORKSPACE/c['inputs']).resolve()
    if not root.is_relative_to((WORKSPACE/'artifacts').resolve()):
        raise ValueError('frozen local RNA inputs required')
    r=read_json(root/'report.json')
    if r['schema']!='minimol_rna_castillo_inputs_v1' or r['outcomes_numerically_decoded'] or r['assay_identity_equals_training']:
        raise ValueError('explicit cross-leader,outcome-blind inputs required')
    p=root/f'{cohort}_inputs.parquet'
    if sha256_file(p)!=r['files'][p.name]:
        raise ValueError('new RNA inputs changed')
    f=pd.read_parquet(p)
    if {'value','MRL','MRL_avg'}&set(f):
        raise ValueError('labels cannot be prediction inputs')
    return f


def model(item,device):
    root=(WORKSPACE/item['path']).resolve()
    if not root.is_relative_to((WORKSPACE/'artifacts').resolve()):
        raise ValueError('local own model artifact required')
    r=read_json(root/'report.json')
    if r['schema']!='minimol_rna_pretrained_model_v1' or r['family']!=item['family'] or r['seed']!=item['seed'] or r['completed_epochs']!=90:
        raise ValueError('matched completed pretrained family/seed required')
    for name in ['model.pt','normalization.json']:
        if sha256_file(root/name)!=r['files'][name]:
            raise ValueError('fixed model/scaler changed')
    net=pretrained.FullGated() if item['family']=='gated63k' else masked.MaskedOptimus()
    net.load_state_dict(torch.load(root/'model.pt',map_location='cpu',weights_only=True))
    expected=62753 if item['family']=='gated63k' else 714681
    if sum(p.numel() for p in net.parameters())!=expected or any(not torch.isfinite(p).all() for p in net.parameters()):
        raise ValueError('finite exact-size model required')
    state=read_json(root/'normalization.json')
    if state['fit_split']!='train' or not np.isfinite([state['mean'],state['scale']]).all() or state['scale']<=0:
        raise ValueError('fixed original TRAIN normalization required')
    return net.to(device).eval(),state


def predictions(net,state,sequences,device,batch):
    result=[]
    with torch.inference_mode():
        for start in range(0,len(sequences),batch):
            x,mask=encode(sequences[start:start+batch])
            pred=net(torch.from_numpy(x).to(device),torch.from_numpy(mask).to(device)).cpu().numpy().astype(float)
            result.append(pred*state['scale']+state['mean'])
    values=np.concatenate(result)
    if not np.isfinite(values).all():
        raise ValueError('nonfinite transfer prediction')
    return values


def predict(config,out,device='cpu'):
    c=protocol(config)
    torch.set_num_threads(2)
    if device=='cuda:0':
        torch.cuda.set_per_process_memory_fraction(.15,0)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False
    elif device!='cpu':
        raise ValueError('CPU/GPU0 only')
    torch.use_deterministic_algorithms(True)
    out=cache_destination(out,'artifacts')
    out.mkdir(parents=True)
    write_json(out/'protocol.json',c)
    start=time.monotonic()
    frames={cohort:inputs(c,cohort) for cohort in COHORTS}
    values={cohort:{} for cohort in COHORTS}
    replay=[]
    for item in c['models']:
        net,state=model(item,device)
        key=f"{item['family']}_{item['seed']}"
        for cohort,frame in frames.items():
            pred=predictions(net,state,frame.sequence.tolist(),device,c['batch'])
            values[cohort][key]=pred
            cpu,_=model(item,'cpu')
            check=predictions(cpu,state,frame.sequence.iloc[:32].tolist(),'cpu',32)
            error=float(np.abs(check-pred[:32]).max())
            if error>1e-5:
                raise ValueError('CPU/GPU transfer replay mismatch')
            replay.append(dict(cohort=cohort,model=key,max_absolute_error=error))
            print('PREDICTED_NO_LABELS',cohort,key,len(pred),flush=True)
        del net
    for cohort,frame in frames.items():
        for family in FAMILIES:
            values[cohort][family+'_ensemble']=np.mean([values[cohort][f'{family}_{s}'] for s in SEEDS],axis=0)
        np.savez(out/f'{cohort}_predictions.npz',record_id=frame.record_id.to_numpy(str),**values[cohort])
    result=dict(schema='minimol_rna_castillo_predictions_v1',status='ALL_PREDICTIONS_SAVED_BEFORE_TARGETS',
        cohorts={k:len(f) for k,f in frames.items()},cpu_replay=replay,elapsed_seconds=time.monotonic()-start,
        outcomes_numerically_decoded=False,assay_identity_equals_training=False,transfer_context=c['transfer_context'],
        independent_laboratory=False,new_fits=0,source_scalers_unchanged=True,automatic_publication=False,
        files={p.name:sha256_file(p) for p in out.iterdir()})
    write_json(out/'report.json',result)
    return result


def interval(y,a,b,groups,draws=1000,seed=20261206):
    _,ids=np.unique(groups,return_inverse=True)
    delta=np.bincount(ids,weights=np.abs(a-y)-np.abs(b-y))
    counts=np.bincount(ids)
    rng=np.random.default_rng(seed)
    result=[]
    for start in range(0,draws,32):
        pick=rng.integers(len(counts),size=(min(32,draws-start),len(counts)))
        result.extend(delta[pick].sum(1)/counts[pick].sum(1))
    return dict(delta=float(np.mean(np.abs(a-y)-np.abs(b-y))),ci95=np.quantile(result,[.025,.975]).tolist(),
        draws=draws,groups=len(counts),scope='conditional on six frozen models and observed experiment;derived suffix groups,not genes/labs')


def score_cohort(frame,pred,y):
    good=np.isfinite(y)
    if good.mean()<.99 or good.sum()<1000:
        raise ValueError('insufficient finite measured cohort;do not weaken frozen QC')
    y=y[good]
    result={name:metrics(y,value[good]) for name,value in pred.items()}
    primary=interval(y,pred['gated63k_ensemble'][good],pred['reference_ensemble'][good],frame.group_id.to_numpy(str)[good])
    return dict(rows=len(y),nonfinite_targets_excluded=int((~good).sum()),metrics=result,
        ensemble_mae_delta=primary,compact_primary_superiority_supported=primary['ci95'][1]<0,
        all_seed_pairs_lower_mae=all(result[f'gated63k_{s}']['mae']<result[f'reference_{s}']['mae'] for s in SEEDS))


def assess(run,out):
    root=(WORKSPACE/run).resolve()
    if not root.is_relative_to((WORKSPACE/'artifacts').resolve()):
        raise ValueError('saved prediction artifact required')
    r=read_json(root/'report.json')
    if r['schema']!='minimol_rna_castillo_predictions_v1' or r['outcomes_numerically_decoded'] or r['status']!='ALL_PREDICTIONS_SAVED_BEFORE_TARGETS':
        raise ValueError('all fixed predictions must precede targets')
    for name,digest in r['files'].items():
        p=(root/name).resolve()
        if not p.is_relative_to(root) or sha256_file(p)!=digest:
            raise ValueError('prediction artifact changed')
    c=protocol(root/'protocol.json')
    raw,_=source_verify(c['source'])
    out=cache_destination(out,'artifacts')
    out.mkdir(parents=True)
    write_json(out/'protocol.json',c)
    results={}
    for cohort in COHORTS:
        frame=inputs(c,cohort)
        with np.load(root/f'{cohort}_predictions.npz',allow_pickle=False) as archive:
            if not np.array_equal(archive['record_id'],frame.record_id.to_numpy(str)):
                raise ValueError('prediction IDs changed')
            pred={name:archive[name].copy() for name in archive.files if name!='record_id'}
        file,field=('Fig_S14.csv','MRL') if cohort=='n50' else ('Fig_S13.csv','MRL_avg')
        # First numerical outcome decoding in the project for these two libraries.
        labels=pd.read_csv(raw/file,usecols=['UTR',field],dtype=str,keep_default_na=False).iloc[frame.source_row.to_numpy()]
        if not np.array_equal(labels.UTR,frame.sequence):
            raise ValueError('source row/sequence alignment changed')
        y=pd.to_numeric(labels[field],errors='coerce').to_numpy(float)
        pd.DataFrame(dict(record_id=frame.record_id,value=y)).to_parquet(out/f'{cohort}_labels.parquet',index=False)
        results[cohort]=score_cohort(frame,pred,y)
    result=dict(schema='minimol_rna_castillo_assessment_v1',status='COMPLETED_FROZEN_CROSS_LEADER_EVALUATION',
        primary_cohort='n50',primary='fixed3seedensemble_MAE_delta',results=results,
        primary_superiority_supported=results['n50']['compact_primary_superiority_supported'],
        new_cohorts_consumed=True,predictions_saved_before_targets=True,prediction_report_sha256=sha256_file(root/'report.json'),
        prediction_run=str(root.relative_to(WORKSPACE)),independent_laboratory=False,
        new_experimental_library=True,assay_identity_equals_training=False,new_model_fits=0,
        limitations=['same research group,newfullyrandom5primeleader;notindependentlab',
            'suffix25Hamming1exclusionisnotglobalhomology/geneindependence',
            'unalteredsourceTRAINscalers;no targetfit/calibration;conditionalclusterCI'],
        automatic_publication=False,files={p.name:sha256_file(p) for p in out.iterdir()})
    write_json(out/'report.json',result)
    return result


def verify(run,out):
    root=(WORKSPACE/run).resolve()
    if not root.is_relative_to((WORKSPACE/'artifacts').resolve()):
        raise ValueError('local assessment required')
    r=read_json(root/'report.json')
    if r['schema']!='minimol_rna_castillo_assessment_v1':
        raise ValueError('completed RNA assessment required')
    for name,digest in r['files'].items():
        path=(root/name).resolve()
        if not path.is_relative_to(root) or sha256_file(path)!=digest:
            raise ValueError('assessment artifact changed')
    c=protocol(root/'protocol.json')
    predictions_root=WORKSPACE/r['prediction_run']
    if sha256_file(predictions_root/'report.json')!=r['prediction_report_sha256']:
        raise ValueError('prediction receipt changed')
    pr=read_json(predictions_root/'report.json')
    results={}
    for cohort in COHORTS:
        p=predictions_root/f'{cohort}_predictions.npz'
        if sha256_file(p)!=pr['files'][p.name]:
            raise ValueError('persisted predictions changed')
        frame=inputs(c,cohort)
        labels=pd.read_parquet(root/f'{cohort}_labels.parquet')
        with np.load(p,allow_pickle=False) as archive:
            if not np.array_equal(labels.record_id,frame.record_id) or not np.array_equal(archive['record_id'],frame.record_id.to_numpy(str)):
                raise ValueError('persisted label/prediction ordering changed')
            values={name:archive[name].copy() for name in archive.files if name!='record_id'}
        results[cohort]=score_cohort(frame,values,labels.value.to_numpy(float))
    if results!=r['results'] or r['primary_superiority_supported']!=results['n50']['compact_primary_superiority_supported']:
        raise ValueError('RNA assessment metrics or primary gate disagree')
    out=cache_destination(out,'artifacts')
    out.mkdir(parents=True)
    result=dict(schema='minimol_rna_castillo_assessment_verification_v1',status='PASS',
        source_report_sha256=sha256_file(root/'report.json'),raw_outcomes_reopened=False,
        metrics_and_cluster_intervals_recomputed=True,new_model_fits=0,automatic_publication=False)
    write_json(out/'report.json',result)
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='operation',required=True)
    pr=sub.add_parser('predict')
    pr.add_argument('config')
    pr.add_argument('--out',required=True)
    pr.add_argument('--device',choices=['cpu','cuda:0'],default='cpu')
    for name in ['assess','verify']:
        s=sub.add_parser(name)
        s.add_argument('run')
        s.add_argument('--out',required=True)
    args=p.parse_args(argv)
    if args.operation=='predict':
        predict(args.config,args.out,args.device)
    elif args.operation=='assess':
        assess(args.run,args.out)
    else:
        verify(args.run,args.out)


if __name__=='__main__':
    main()
