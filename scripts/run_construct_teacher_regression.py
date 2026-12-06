#!/usr/bin/env python3
"""One20min teacher-dominant regression pilot, cached train-only supervision."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from minimol.evaluation.decision_repair import verify_receipts
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage

ROOT = Path('artifacts/reg_construct_teacher_regression_v1')
PARENT = Path('artifacts/reg_own_ensemble_benchmark_v1')
TEACHER = Path('artifacts/reg_construct_own_distill_v2')
CONFIG = Path('configs/evaluation/reg_construct_teacher_regression_v1.json')


def worker(config):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0':
        raise ValueError('GPU0 only')
    from minimol.training.construct_teacher_finish import refine
    from minimol.training.reg_author_split_data import load_author_cache
    from minimol.training.reg_selective_finish import ci_delta
    state = json.loads((ROOT/'execution/status.json').read_text())
    deadline = time.monotonic()+1200-state['elapsed_seconds']-30
    torch.backends.cudnn.benchmark = True
    _,arrays = load_author_cache(config['cache'])
    teacher = json.loads((TEACHER/'teacher.json').read_text())
    if (sha256_file(TEACHER/'teacher_train.npy')!=teacher['teacher_train_sha256']
            or sha256_file(config['source'])!=teacher['identity']['source']
            or sha256_file(Path(config['cache'])/'train/sequence_hash.npy')!=teacher['identity']['train_order']):
        raise ValueError('teacher/checkpoint/train order identity mismatch')
    old_config = json.loads(Path('configs/evaluation/reg_construct_own_distill_v2.json').read_text())
    for name in ['source','seed','epochs','batch_size','precision','lr','patience','cache']:
        if config[name]!=old_config[name]:
            raise ValueError('historical supervised control recipe mismatch: '+name)
    config['reference'] = teacher['reference']
    config['teacher_train_sha256'] = teacher['teacher_train_sha256']
    arrays['train'] = dict(arrays['train'],teacher_mu=np.load(TEACHER/'teacher_train.npy',mmap_mode='r'))
    with np.load(old_config['saved_current_validation']) as a, np.load(old_config['saved_other_validation']) as b:
        for values in [a,b]:
            if (not np.array_equal(values['y'],arrays['validation']['y']) or
                    not np.array_equal(values['locus_group'],arrays['validation']['locus_group'])):
                raise ValueError('teacher validation order mismatch')
        val_teacher = (a['mu'].astype(float)+b['summary'].astype(float))*.5
    arrays['validation'] = dict(arrays['validation'],teacher_mu=val_teacher)
    speed = json.loads(Path('artifacts/reg_construct_speed_v1/report.json').read_text())
    rate = next(r['examples_per_second'] for r in speed['cases'] if r['status']=='PASS' and r['batch_size']==512 and r['precision']=='bf16')
    required = config['epochs']*len(arrays['train']['y'])/rate*1.3+180
    admitted = required<deadline-time.monotonic()
    atomic_json(ROOT/'admission.json',{'status':'PASS' if admitted else 'NOT_ADMITTED','required_seconds':required,
                                      'epochs':config['epochs'],'horizon_cut':False})
    if not admitted:
        atomic_json(ROOT/'report.json',{'status':'NOT_ADMITTED','test_opened':False})
        return
    report = refine(config,arrays,ROOT/'fit',deadline)
    control_report = json.loads((TEACHER/'supervised/report.json').read_text())
    previous_best = json.loads((TEACHER/'distilled/report.json').read_text())
    a,b = np.load(ROOT/'fit/validation_predictions.npz'),np.load(TEACHER/'supervised/validation_predictions.npz')
    for name in ['y','sequence_hash','locus_group']:
        if not np.array_equal(a[name],b[name]):
            raise ValueError('historical control validation mismatch')
    ci = ci_delta(a['mu']-a['y'],b['mu']-b['y'],a['locus_group'])
    metric,control = report['best'],control_report['best']
    complete = report['epochs']==config['epochs'] and report['steps']==control_report['steps'] and report['reason']=='max_epochs'
    promising = (complete and metric['mae']<=min(control['mae'],previous_best['best']['mae'])*.9975 and ci[1]<0
        and all(x<=y*1.005 for x,y in zip(metric['per_cell_mae'],control['per_cell_mae'],strict=True))
        and all(metric['strata_mae'][s]<=control['strata_mae'][s]*1.005 for s in ['weak','moderate','strong']))
    atomic_json(ROOT/'report.json',{'status':'PROMISING_PILOT' if promising else 'NO_GO_PILOT' if complete else 'INCOMPLETE_NOT_COMPARABLE',
        'fit':report,'historical_supervised_control':control_report['best'],
        'previous_weak_distillation':previous_best['best'],'matched_historical_recipe':complete,
        'candidate_minus_historical_control_group_CI95':ci,
        'control_scope':'previous completed same-init/seed/loader/LR/update-count supervised control; not concurrent rerun',
        'test_opened':False,'test_metrics_used_for_selection':False,'release':'NOT_READY','automatic_follow_on':False,
        'output_hashes':{str(p):sha256_file(p) for p in (ROOT/'fit').rglob('*') if p.is_file()}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text())
    if args.worker:
        worker(config)
        return
    if args.resume:
        run_stage(ROOT/'execution_plan.json',resume=True)
        return
    if ROOT.exists():
        raise ValueError('preserve run; explicit --resume only, no cumulativecap reset')
    parent,status = verify_receipts(PARENT)
    if status['status']!='completed':
        raise ValueError('verified benchmark parent required')
    ledger = json.loads((PARENT/'budget_ledger.json').read_text())
    remaining = ledger['remaining_original_allocation_seconds']-status['elapsed_seconds']
    if remaining<1200:
        raise ValueError('original allocation exhausted')
    files = [__file__,str(CONFIG),'src/minimol/training/construct_teacher_finish.py',
        'src/minimol/training/construct_teacher_objective.py','tests/unit/test_construct_teacher_objective.py',
        'tests/unit/test_construct_teacher_finish.py','docs/Reg_After_Ensemble_Win.md',
        str(TEACHER/'teacher_train.npy'),str(TEACHER/'teacher.json'),str(TEACHER/'supervised/report.json'),
        str(TEACHER/'distilled/report.json'),str(TEACHER/'supervised/validation_predictions.npz'),
        str(PARENT/'report.json'),str(PARENT/'execution/status.json'),str(PARENT/'execution_plan.json')]
    inputs = dict(parent.input_hashes) | {str(Path(p)):sha256_file(p) for p in files}
    ROOT.mkdir()
    atomic_json(ROOT/'budget_ledger.json',{'new_allocation_seconds':0,'short_cap_seconds':1200,
        'remaining_original_allocation_seconds':remaining,'gpu':'0','budget_reset':False,'automatic_follow_on':False})
    plan = StagePlan(gpu='0',journal_dir=str(ROOT/'execution'),input_hashes=inputs,max_wall_seconds=1200,
        jobs=[{'name':'teacher_regression','argv':['.venv/bin/python',__file__,'--worker'],
               'timeout_seconds':1170,'expected_outputs':[str(ROOT/'report.json')]}])
    atomic_json(ROOT/'execution_plan.json',plan.model_dump())
    run_stage(ROOT/'execution_plan.json')


if __name__=='__main__':
    main()
