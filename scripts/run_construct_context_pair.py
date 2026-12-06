#!/usr/bin/env python3
"""Bounded function-preserving architecture-extension pilot; GPU0,30min total."""
import argparse
import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from minimol.evaluation.decision_repair import verify_receipts
from minimol.models.construct_context import ConstructContextReg
from minimol.models.construct_reg_v2 import ConstructRegV2
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage

ROOT = Path('artifacts/reg_construct_context_pair_v1')
PARENT = Path('artifacts/reg_construct_rc_pair_v1')
CONFIG = Path('configs/evaluation/reg_construct_context_pair_v1.json')


def profile(config,arrays):
    from minimol.data.normalize import LabelScaler
    from minimol.training.loop import move_batch
    from minimol.training.reg_array_train import forward_batch, make_loader
    from minimol.training.reg_mae_refine import EMAReg
    blob = torch.load(config['source'],map_location='cpu',weights_only=False)
    base = ConstructRegV2().cuda().eval()
    base.load_state_dict(blob['model_state'])
    model = ConstructContextReg().cuda().eval()
    model.load_base(blob['model_state'])
    scaler = LabelScaler().load_state_dict(blob['metadata']['scaler'])
    subset = {k:v[:1024] for k,v in arrays['train'].items()}
    loader = make_loader(subset,scaler,batch_size=512)
    parity = 0.
    with torch.no_grad():
        for batch in loader:
            batch = move_batch(batch,torch.device('cuda:0'))
            a,b = forward_batch(base,batch),forward_batch(model,batch)
            parity = max(parity,float((a-b).abs().max()))
    if parity!=0.:
        raise ValueError(f'context identity parity failed: {parity}')
    del base
    ema = EMAReg(model).cuda().train()
    optimizer = torch.optim.AdamW(ema.student.parameters(),lr=3e-5,weight_decay=.01)
    # Disposable copies only; no profile weights are used by either arm.
    initial = copy.deepcopy(ema.student.state_dict())
    torch.cuda.reset_peak_memory_stats()
    seconds = None
    for step in range(15):
        if step==3:
            torch.cuda.synchronize()
            tick = time.monotonic()
        start = (step%2)*512
        batch = loader.dataset.collate(list(range(start,start+512)))
        batch['full_length_batch'] = bool(batch['pad_mask'].all())
        batch = move_batch(batch,torch.device('cuda:0'))
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            mu = forward_batch(ema.student,batch)
            loss = (mu.float()-batch['y_raw']).abs().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ema.student.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        ema.update()
    torch.cuda.synchronize()
    seconds = time.monotonic()-tick
    key = 'context_gates.0.expand.weight'
    if torch.equal(initial[key],ema.student.state_dict()[key]):
        raise ValueError('new context module did not learn')
    return {'status':'PASS','initial_prediction_max_delta':parity,'new_parameters':84240,
        'parameters':ema.student.parameter_count,'batch_size':512,'precision':'bf16',
        'examples_per_second':12*512/seconds,'peak_cuda_bytes':torch.cuda.max_memory_allocated(),
        'profile_weights_used':False,'test_opened':False}


def worker(config):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0':
        raise ValueError('GPU0 only')
    from minimol.training.construct_context_finish import refine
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
            raise ValueError('validation reference identity mismatch')
        config['reference'] = score(torch.tensor(ref['malinois']),torch.tensor(ref['y']))
    if (ROOT/'profile.json').exists():
        measured = json.loads((ROOT/'profile.json').read_text())
    else:
        measured = profile(config,arrays)
        atomic_json(ROOT/'profile.json',measured)
    required = 2*config['epochs']*len(arrays['train']['y'])/measured['examples_per_second']*1.3+160
    admission = {'status':'PASS' if required<deadline-time.monotonic() and measured['peak_cuda_bytes']<20*1024**3 else 'NOT_ADMITTED',
                 'required_seconds':required,'epochs_per_arm':config['epochs'],'horizon_cut':False}
    atomic_json(ROOT/'admission.json',admission)
    if admission['status']!='PASS':
        atomic_json(ROOT/'report.json',{'status':'NOT_ADMITTED','profile':measured,'admission':admission,'test_opened':False})
        return
    reports = {}
    for architecture in ['base','context']:
        reports[architecture] = refine(dict(config,architecture=architecture),arrays,ROOT/architecture,deadline)
        atomic_json(ROOT/'progress.json',{'completed_arms':reports,'test_opened':False})
    matched = all(r['epochs']==config['epochs'] and r['reason']=='max_epochs' for r in reports.values())
    matched = matched and reports['base']['steps']==reports['context']['steps']
    a,b = np.load(ROOT/'context/validation_predictions.npz'),np.load(ROOT/'base/validation_predictions.npz')
    for key in ['y','sequence_hash','locus_group']:
        if not np.array_equal(a[key],b[key]):
            raise ValueError('arm identity mismatch')
    ci = ci_delta(a['mu']-a['y'],b['mu']-b['y'],a['locus_group'])
    candidate,control = reports['context']['best'],reports['base']['best']
    promising = (matched and candidate['mae']<=control['mae']*.9975 and ci[1]<0
        and all(x<=y*1.005 for x,y in zip(candidate['per_cell_mae'],control['per_cell_mae'],strict=True))
        and all(candidate['strata_mae'][s]<=control['strata_mae'][s]*1.005 for s in ['weak','moderate','strong']))
    atomic_json(ROOT/'report.json',{'status':'PROMISING_PILOT' if promising else 'NO_GO_PILOT' if matched else 'INCOMPLETE_NOT_COMPARABLE',
        'reports':reports,'matched_full_epochs':matched,'candidate_minus_control_group_CI95':ci,
        'profile':measured,'admission':admission,'test_opened':False,'release':'NOT_READY',
        'automatic_follow_on':False,'scope':'function-preserving warm-start architecture and optimization recipe pilot, not fresh model seeds',
        'output_hashes':{str(p):sha256_file(p) for arm in ['base','context'] for p in (ROOT/arm).rglob('*') if p.is_file()}})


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
        raise ValueError('existing pilot requires explicit --resume, same cumulativecap')
    parent,status = verify_receipts(PARENT)
    if status['status']!='completed':
        raise ValueError('completed verified parent required')
    old = json.loads((PARENT/'budget_ledger.json').read_text())
    remaining = old['original_allocation_remaining_seconds']-status['elapsed_seconds']
    if remaining<1800:
        raise ValueError('original allocation exhausted')
    files = [__file__,str(CONFIG),config['source'],'src/minimol/models/construct_context.py',
        'src/minimol/training/construct_context_finish.py','tests/unit/test_construct_context.py',
        'tests/unit/test_construct_context_finish.py','docs/ConstructReg_Context_Pilot.md',
        str(PARENT/'report.json'),str(PARENT/'execution/status.json'),str(PARENT/'execution_plan.json')]
    inputs = dict(parent.input_hashes) | {str(Path(p)):sha256_file(p) for p in files}
    ROOT.mkdir()
    atomic_json(ROOT/'budget_ledger.json',{'new_allocation_seconds':0,'short_cap_seconds':1800,
        'remaining_original_allocation_seconds':remaining,'budget_reset':False,'gpu':'0','automatic_follow_on':False})
    plan = StagePlan(gpu='0',journal_dir=str(ROOT/'execution'),input_hashes=inputs,max_wall_seconds=1800,
        jobs=[{'name':'context','argv':['.venv/bin/python',__file__,'--worker'],
               'timeout_seconds':1770,'expected_outputs':[str(ROOT/'report.json')]}])
    atomic_json(ROOT/'execution_plan.json',plan.model_dump())
    run_stage(ROOT/'execution_plan.json')


if __name__=='__main__':
    main()
