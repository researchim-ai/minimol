#!/usr/bin/env python3
"""User-approved 24h ConstructRegV2 campaign: cost profiles, full fits, three seeds."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from minimol.evaluation.decision_repair import verify_receipts
from minimol.models.construct_reg_v2 import CONSTANTS, ConstructRegV2
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage

ROOT=Path('artifacts/reg_construct_campaign_v1')
CONFIG=Path('configs/evaluation/reg_construct_campaign_v1.json')
PARENT=Path('artifacts/reg_gap_report_v3')


def gpu_resume_smoke(config,arrays,deadline):
    from minimol.training import construct_reg_train as trainer
    root=ROOT/'smoke'
    if (root/'report.json').exists():
        return
    tiny={split:{k:v[:4] for k,v in ar.items()} for split,ar in arrays.items()}
    options=dict(config,epochs=2,minimum_epochs=2,batch_size=2,save_steps=1)
    trainer.trial(options,tiny,'construct_2m',11,root/'reference',deadline)
    original=trainer.save_resume

    class InterruptedForCheck(Exception):
        pass

    def stop(*args):
        original(*args)
        raise InterruptedForCheck()

    trainer.save_resume=stop
    try:
        try:
            trainer.trial(options,tiny,'construct_2m',11,root/'resumed',deadline)
        except InterruptedForCheck:
            pass
        else:
            raise ValueError('GPU resume interruption was not exercised')
    finally:
        trainer.save_resume=original
    trainer.trial(options,tiny,'construct_2m',11,root/'resumed',deadline)
    a=torch.load(root/'reference/resume.pt',map_location='cpu',weights_only=False)['model_state']
    b=torch.load(root/'resumed/resume.pt',map_location='cpu',weights_only=False)['model_state']
    for k in a:
        torch.testing.assert_close(a[k],b[k],atol=1e-6,rtol=1e-5)
    atomic_json(root/'report.json',{'status':'PASS','bitwise_all_states':all(torch.equal(a[k],b[k]) for k in a),
        'scope':'disposable four-example GPU interruption check, no quality evidence','test_opened':False})
    for path in root.rglob('*'):
        if path.suffix in {'.pt','.npz'}:
            path.unlink()


def evaluate_fixed(config,recipe,path):
    from minimol.data.normalize import LabelScaler
    from minimol.training.checkpoint import load_checkpoint
    from minimol.training.construct_reg_train import reference_guard
    from minimol.training.reg_activity_corrector import score
    from minimol.training.reg_array_train import predict
    from minimol.training.reg_author_split_data import frame_arrays, load_public_frame
    from minimol.training.reg_selective_finish import ci_delta
    frame,_=load_public_frame('data/raw/malinois','test')
    arrays=frame_arrays(frame)
    reference=np.load(config['test_reference'])
    y=np.asarray(arrays['y'],dtype=np.float32)
    if not np.array_equal(reference['sequence_hash'],arrays['sequence_hash']) or not np.array_equal(reference['y'],y):
        raise ValueError('fixed test identity changed')
    model=ConstructRegV2(recipe).to('cuda:0').eval()
    blob=load_checkpoint(path,model)
    if blob['metadata']['seed']!=11 or not blob['metadata']['full_training_completed']:
        raise ValueError('fixed full-training seed11 required')
    scaler=LabelScaler().load_state_dict(blob['metadata']['scaler'])
    mu,_,actual,mask=predict(model,arrays,scaler,torch.device('cuda:0'),128)
    if not bool(mask.all()) or not np.array_equal(actual.numpy(),y):
        raise ValueError('test mask/labels changed')
    a=mu.numpy().astype(float)
    b=reference['mu'].astype(float)
    candidate_metric=score(torch.tensor(a),torch.tensor(y))
    reference_metric=score(torch.tensor(b),torch.tensor(y))
    ci=ci_delta(a-y,b-y,reference['locus_group'])
    passed=reference_guard(candidate_metric,reference_metric,config['test_target']) and ci[1]<0
    result={'status':'completed','test_opened':True,'fixed_seed':11,'parameters':model.parameter_count,
        'candidate':candidate_metric,'malinois':reference_metric,'public_test_gate_pass':passed,
        'paired_group_delta_MAE_CI95':ci,
        'checkpoint':str(path),'checkpoint_sha256':sha256_file(path),
        'release':'NOT_READY_PENDING_EXTERNAL_PANEL','scope':'previously inspected public test replication'}
    np.savez_compressed(ROOT/'test_predictions.npz',mu=a,y=y,sequence_hash=arrays['sequence_hash'],
        locus_group=reference['locus_group'])
    atomic_json(ROOT/'test_report.json',result)
    return result


def worker(config):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0':
        raise ValueError('GPU0 only')
    from minimol.training.construct_reg_train import campaign_admission, reference_guard, trial
    from minimol.training.reg_activity_corrector import score
    from minimol.training.reg_author_split_data import load_author_cache
    state=json.loads((ROOT/'execution/status.json').read_text())
    deadline=time.monotonic()+86400-state['elapsed_seconds']-90
    _,arrays=load_author_cache(config['cache'])
    gpu_resume_smoke(config,arrays,deadline)
    ref=np.load(config['validation_reference'])
    if not np.array_equal(ref['sequence_hash'],arrays['validation']['sequence_hash']) or not np.array_equal(ref['y'],arrays['validation']['y']):
        raise ValueError('validation reference identity mismatch')
    reference=score(torch.tensor(ref['malinois']),torch.tensor(ref['y']))
    timings={}
    for recipe in ['construct_2m','construct_4m']:
        target=ROOT/'profiles'/f'{recipe}.json'
        if target.exists():
            profile=json.loads(target.read_text())
        else:
            torch.cuda.reset_peak_memory_stats()
            profile=trial(config,arrays,recipe,11,ROOT/'trials'/recipe/'seed_11',deadline,stop_after_epochs=1)
            profile['peak_cuda_bytes']=torch.cuda.max_memory_allocated()
            profile['quality_used_for_ranking']=False
            atomic_json(target,profile)
        if profile['peak_cuda_bytes']>20*1024**3:
            atomic_json(ROOT/'report.json',{'status':'NOT_ADMITTED_MEMORY','recipe':recipe,'test_opened':False})
            return
        timings[recipe]=profile['cumulative_trial_seconds']
    admission=campaign_admission(timings,deadline-time.monotonic(),config['epochs'])
    atomic_json(ROOT/'admission.json',admission)
    if admission['status']!='PASS':
        atomic_json(ROOT/'report.json',{'status':'NOT_ADMITTED_BUDGET','admission':admission,'test_opened':False})
        return
    reports={}
    for recipe in admission['recipes']:
        reports[recipe]=trial(config,arrays,recipe,11,ROOT/'trials'/recipe/'seed_11',deadline)
    eligible=[name for name,r in reports.items() if reference_guard(r['best'],reference,config['validation_target'])]
    winner=min(eligible,key=lambda name:reports[name]['best']['mae']) if eligible else None
    atomic_json(ROOT/'selection.json',{'winner':winner,'reports':reports,'reference':reference,'test_opened':False})
    confirmations={}
    if winner:
        for seed in [23,47]:
            confirmations[str(seed)]=trial(config,arrays,winner,seed,ROOT/'trials'/winner/f'seed_{seed}',deadline)
    confirmed=winner is not None and all(reference_guard(r['best'],reference,config['validation_target']) for r in confirmations.values())
    comparison={'test_opened':False}
    if confirmed:
        comparison=evaluate_fixed(config,winner,ROOT/'trials'/winner/'seed_11/candidate.pt')
    hashes={str(p):sha256_file(p) for p in (ROOT/'trials').rglob('*') if p.is_file()}
    final_status=('WIN_ON_KNOWN_PUBLIC_TEST' if comparison.get('public_test_gate_pass')
                  else 'NO_GO_TEST' if confirmed else 'NO_GO')
    atomic_json(ROOT/'report.json',{'status':final_status,'three_seed_validation_pass':confirmed,
        'winner':winner,'seed11_trials':reports,'confirmations':confirmations,'comparison':comparison,
        'output_hashes':hashes,'admission':admission,'new_allocation_seconds':86400,
        'test_opened':comparison['test_opened'],'release':'NOT_READY','reference':reference})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    config=json.loads(CONFIG.read_text())
    if args.worker:
        worker(config)
        return
    if args.resume:
        run_stage(ROOT/'execution_plan.json',resume=True)
        return
    if ROOT.exists():
        raise ValueError('campaign exists; explicit --resume only, no allocation reset')
    parent,status=verify_receipts(PARENT)
    if status['status']!='completed':
        raise ValueError('gap report must be complete first')
    old_remaining=parent.max_wall_seconds-status['elapsed_seconds']
    files=[__file__,str(CONFIG),'src/minimol/models/construct_reg_v2.py','src/minimol/training/construct_reg_train.py',
        'tests/unit/test_construct_reg_v2.py','tests/unit/test_construct_reg_train.py','docs/ConstructRegV2_Campaign.md',
        str(CONSTANTS),str(PARENT/'report.json'),str(PARENT/'execution/status.json'),str(PARENT/'execution_plan.json'),
        config['validation_reference'],config['test_reference']]
    inputs=dict(parent.input_hashes)|{str(Path(p)):sha256_file(p) for p in files}
    ROOT.mkdir()
    atomic_json(ROOT/'budget_ledger.json',{'new_allocation_seconds':86400,'campaign_cap_seconds':86400,
        'prior_remaining_reserved_seconds':old_remaining,'prior_seconds_carried_into_campaign':0,
        'authorization':config['authorization'],'gpu':'0','budget_reset':False})
    plan=StagePlan(gpu='0',journal_dir=str(ROOT/'execution'),input_hashes=inputs,max_wall_seconds=86400,
        jobs=[{'name':'campaign','argv':['.venv/bin/python',__file__,'--worker'],
        'timeout_seconds':86370,'expected_outputs':[str(ROOT/'report.json')]}])
    atomic_json(ROOT/'execution_plan.json',plan.model_dump())
    run_stage(ROOT/'execution_plan.json')


if __name__=='__main__':
    main()
