#!/usr/bin/env python3
"""Stage B: paired attribution on frozen validation and one fixed train probe."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from minimol.evaluation.decision_repair import verify_receipts
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage

ROOT=Path('artifacts/reg_gap_report_v3')
PARENT=Path('artifacts/reg_gap_report_v2')
EMA_SOURCE=Path('artifacts/reg_ema_heads_v2')


def grouped(own,teacher,y,labels):
    error=np.abs(own-y).mean(1)
    reference=np.abs(teacher-y).mean(1)
    rows=[]
    for name in sorted(set(labels)):
        keep=labels==name
        rows.append({'group':str(name),'rows':int(keep.sum()),'own_mae':float(error[keep].mean()),
            'malinois_mae':float(reference[keep].mean()),
            'contribution_to_total_MAE_gap':float((error[keep]-reference[keep]).sum()/len(y))})
    return rows


def worker():
    from minimol.data.normalize import LabelScaler
    from minimol.models.reg_published_malinois import PublishedMalinois
    from minimol.training.reg_activity_corrector import score
    from minimol.training.reg_array_train import predict
    from minimol.training.reg_author_split_data import load_author_cache, load_public_frame
    from minimol.training.reg_median_finish import source
    _,arrays=load_author_cache('data/processed/malinois_full_author_v1')
    teacher=np.load('artifacts/reg_validation_gap_v1/predictions.npz')
    val=arrays['validation']
    if (not np.array_equal(teacher['sequence_hash'],val['sequence_hash'])
            or not np.array_equal(teacher['y'],val['y'])
            or not np.array_equal(teacher['locus_group'],val['locus_group'])):
        raise ValueError('teacher validation identity mismatch')
    frame,_=load_public_frame('data/raw/malinois','validation')
    if not np.array_equal(frame['sequence_hash'].to_numpy(),val['sequence_hash']):
        raise ValueError('metadata identity mismatch')
    from minimol.training.reg_author_split_data import ERRORS, TARGETS
    meta=pd.read_parquet('data/raw/malinois/data/validation-00000-of-00001.parquet',columns=['sequence','data_project',*ERRORS,*TARGETS])
    targets,se=meta[TARGETS].to_numpy(float),meta[ERRORS].to_numpy(float)
    keep=np.isfinite(targets).all(1)&np.isfinite(se).all(1)&(se<1).all(1)
    meta=meta.loc[keep].reset_index(drop=True)
    sequences=meta['sequence'].str.strip().str.upper().str.replace('U','T').to_numpy()
    if not np.array_equal(sequences,frame['sequence'].to_numpy()):
        raise ValueError('quality-filtered sequence metadata order differs')
    projects=meta['data_project'].astype(str).to_numpy()
    lengths=np.asarray(val['lengths'])
    gc=((val['codes']==1)|(val['codes']==2)).sum(1)/lengths
    peak=np.asarray(val['y']).max(1)
    labels={'activity':np.where(peak<.5,'weak',np.where(peak<2,'moderate','strong')),
        'length':np.where(lengths<200,'under200','200'),
        'GC':np.select([gc<.3,gc<.45,gc<.6],['under.30','.30-.45','.45-.60'],default='atleast.60'),
        'data_project':projects}
    current=json.loads((EMA_SOURCE/'report.json').read_text())
    use_ema=current['status'] in {'OWN_GATES_PASS','MAIN_GATE_READY'}
    folders=([EMA_SOURCE/f'seed_{seed}'/'calibrated' for seed in [11,23]] if use_ema
             else [Path('artifacts/reg_median_finish_v1/calibrated'),Path('artifacts/reg_median_finish_v1/confirmation')])
    teacher_mu=teacher['malinois'].astype(float)
    y=teacher['y'].astype(float)
    results={}
    ids=np.argsort(np.asarray(arrays['train']['sequence_hash']),kind='stable')[:2048]
    probe={k:v[ids] for k,v in arrays['train'].items()}
    scaler=LabelScaler().fit(arrays['train']['y'],arrays['train']['mask'])
    published=PublishedMalinois().to('cuda:0').eval()
    teacher_train,_,probe_y,_=predict(published,probe,scaler,torch.device('cuda:0'),128)
    for seed,folder in zip([11,23],folders,strict=True):
        report=json.loads((folder/'report.json').read_text())
        own=np.load(folder/'validation_predictions.npz')['mu'].astype(float)
        model,own_scaler=source({'checkpoint':str(folder/'candidate.pt'),'sha256':report['candidate_sha256']})
        own_train,_,_,_=predict(model,probe,own_scaler,torch.device('cuda:0'),128)
        results[str(seed)]={'checkpoint':str(folder/'candidate.pt'),'validation':score(torch.tensor(own),torch.tensor(y)),
            'by_group':{name:grouped(own,teacher_mu,y,lab) for name,lab in labels.items()},
            'per_cell_gap':(np.abs(own-y).mean(0)-np.abs(teacher_mu-y).mean(0)).tolist(),
            'fixed_train_probe':{'n':len(ids),'own':score(own_train,probe_y),
                'malinois':score(teacher_train,probe_y)},'train_probe_used_for_selection':False}
    atomic_json(ROOT/'report.json',{'status':'completed','source_family':'ema_pair' if use_ema else 'prior_median_pair',
        'results':results,'malinois_validation':score(torch.tensor(teacher_mu),torch.tensor(y)),
        'test_opened':False,'scope':'descriptive paired error attribution; groups overlap across views, not additive across views'})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',action='store_true')
    args=parser.parse_args()
    if args.worker:
        worker()
        return
    if ROOT.exists():
        raise ValueError('report stage already exists')
    parent,status=verify_receipts(PARENT)
    if status['status']!='failed':
        raise ValueError('expected recorded failed metadata diagnostic parent')
    verify_receipts('artifacts/reg_validation_gap_v1')
    remaining=parent.max_wall_seconds-status['elapsed_seconds']
    files=[__file__,str(PARENT/'execution_plan.json'),str(PARENT/'execution/status.json'),str(EMA_SOURCE/'report.json'),
        'artifacts/reg_validation_gap_v1/predictions.npz','src/minimol/models/construct_reg_v2.py',
        'docs/Reg_Win_Plan_2026_11_26.md']
    for path in [EMA_SOURCE/'seed_11/calibrated',EMA_SOURCE/'seed_23/calibrated',
                 Path('artifacts/reg_median_finish_v1/calibrated'),Path('artifacts/reg_median_finish_v1/confirmation')]:
        files.extend(str(path/name) for name in ['candidate.pt','report.json','validation_predictions.npz'])
    inputs=dict(parent.input_hashes)|{str(Path(p)):sha256_file(p) for p in files}
    ROOT.mkdir()
    atomic_json(ROOT/'budget_ledger.json',{'parent':str(PARENT),'remaining_seconds':remaining,'new_allocation_seconds':0,'gpu':'0'})
    plan=StagePlan(gpu='0',journal_dir=str(ROOT/'execution'),input_hashes=inputs,max_wall_seconds=remaining,
        jobs=[{'name':'gap_report','argv':['.venv/bin/python',__file__,'--worker'],'timeout_seconds':min(600,remaining-15),
        'expected_outputs':[str(ROOT/'report.json')]}])
    atomic_json(ROOT/'execution_plan.json',plan.model_dump())
    run_stage(ROOT/'execution_plan.json')


if __name__=='__main__':
    main()
