#!/usr/bin/env python3
"""One matched paired-RC pilot, two arms, cumulative30min cap, no test."""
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

ROOT = Path('artifacts/reg_construct_rc_pair_v1')
CONFIG = Path('configs/evaluation/reg_construct_rc_pair_v1.json')
PARENT = Path('artifacts/reg_construct_fast_finish_v1')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text())
    if args.worker:
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
            raise ValueError('GPU0 only')
        from minimol.training.construct_rc_finish import refine
        from minimol.training.reg_activity_corrector import score
        from minimol.training.reg_author_split_data import load_author_cache
        from minimol.training.reg_selective_finish import ci_delta
        state = json.loads((ROOT/'execution/status.json').read_text())
        deadline = time.monotonic()+1800-state['elapsed_seconds']-30
        torch.backends.cudnn.benchmark = True
        _,arrays = load_author_cache(config['cache'])
        with np.load(config['validation_reference']) as ref:
            if (not np.array_equal(ref['sequence_hash'],arrays['validation']['sequence_hash'])
                    or not np.array_equal(ref['y'],arrays['validation']['y'])):
                raise ValueError('validation reference mismatch')
            config['reference'] = score(torch.tensor(ref['malinois']),torch.tensor(ref['y']))
        reports = {}
        for name,weight in [('paired_control',0.),('rc_consistency',.1)]:
            options = dict(config,consistency_weight=weight)
            reports[name] = refine(options,arrays,ROOT/name,deadline)
            atomic_json(ROOT/'progress.json',{'completed_arms':reports,'test_opened':False})
        matched = all(r['epochs']==config['epochs'] and r['reason']=='max_epochs' for r in reports.values())
        matched = matched and len({r['steps'] for r in reports.values()}) == 1
        a = np.load(ROOT/'rc_consistency/validation_predictions.npz')
        b = np.load(ROOT/'paired_control/validation_predictions.npz')
        for key in ['y','sequence_hash','locus_group']:
            if not np.array_equal(a[key],b[key]):
                raise ValueError('arm identity mismatch')
        ci = ci_delta(a['mu']-a['y'],b['mu']-b['y'],a['locus_group'])
        candidate,control = reports['rc_consistency']['best'],reports['paired_control']['best']
        promising = (matched and candidate['mae'] <= control['mae']*.9975 and ci[1]<0
                      and all(x<=y*1.005 for x,y in zip(candidate['per_cell_mae'],control['per_cell_mae'],strict=True))
                      and all(candidate['strata_mae'][s]<=control['strata_mae'][s]*1.005
                              for s in ['weak','moderate','strong']))
        atomic_json(ROOT/'report.json',{'status':'PROMISING_PILOT' if promising else 'NO_GO_PILOT' if matched else 'INCOMPLETE_NOT_COMPARABLE',
            'matched_full_epochs':matched,'reports':reports,'candidate_minus_control_group_CI95':ci,
            'scope':'two-epoch paired-objective pilot on one existing encoder; not fresh encoder seeds',
            'test_opened':False,'release':'NOT_READY','automatic_follow_on':False,
            'output_hashes':{str(p):sha256_file(p) for arm in ['paired_control','rc_consistency']
                             for p in (ROOT/arm).rglob('*') if p.is_file()}})
        return
    if args.resume:
        run_stage(ROOT/'execution_plan.json',resume=True)
        return
    if ROOT.exists():
        raise ValueError('preserve pilot; explicit --resume only, no cumulativecap reset')
    parent,status = verify_receipts(PARENT)
    if status['status'] != 'completed':
        raise ValueError('complete verified previous stage required')
    ledger = json.loads((PARENT/'budget_ledger.json').read_text())
    diagnostic = json.loads(Path('artifacts/reg_construct_diagnosis_v1/report.json').read_text())
    if diagnostic['status'] != 'COMPLETED_DIAGNOSTIC':
        raise ValueError('complete diagnostic required')
    available = ledger['available_original_seconds']-status['elapsed_seconds']-diagnostic['elapsed_seconds']
    if available < 1800:
        raise ValueError('original allocation exhausted')
    speed = json.loads(Path('artifacts/reg_construct_speed_v1/report.json').read_text())
    rate = next(r['examples_per_second'] for r in speed['cases']
                if r['status']=='PASS' and r['precision']=='bf16' and r['batch_size']==512)
    estimate = 2*2*627661*2/rate*1.3+200
    if estimate >= 1770:
        raise ValueError('matched pilot not admitted into30min window')
    files = [__file__,str(CONFIG),'src/minimol/training/construct_rc_finish.py',
        'src/minimol/training/construct_rc_objective.py','tests/unit/test_construct_rc_objective.py',
        'tests/unit/test_construct_rc_finish.py','docs/ConstructRegV2_Diagnosis_and_RC_Pilot.md',
        'scripts/diagnose_construct_errors.py','artifacts/reg_construct_diagnosis_v1/report.json',
        str(PARENT/'report.json'),str(PARENT/'execution/status.json'),str(PARENT/'execution_plan.json')]
    inputs = dict(parent.input_hashes) | {str(Path(p)):sha256_file(p) for p in files}
    ROOT.mkdir()
    atomic_json(ROOT/'budget_ledger.json',{'new_allocation_seconds':0,'short_cap_seconds':1800,
        'original_allocation_remaining_seconds':available,'diagnostic_charged_seconds':diagnostic['elapsed_seconds'],
        'estimated_two_complete_arms_seconds':estimate,'budget_reset':False,'gpu':'0',
        'automatic_follow_on':False})
    plan = StagePlan(gpu='0',journal_dir=str(ROOT/'execution'),input_hashes=inputs,max_wall_seconds=1800,
        jobs=[{'name':'pair','argv':['.venv/bin/python',__file__,'--worker'],
               'timeout_seconds':1770,'expected_outputs':[str(ROOT/'report.json')]}])
    atomic_json(ROOT/'execution_plan.json',plan.model_dump())
    run_stage(ROOT/'execution_plan.json')


if __name__ == '__main__':
    main()
