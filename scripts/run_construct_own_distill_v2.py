#!/usr/bin/env python3
"""Train-only distillation of a fixed own-model mean, cumulative30min pilot."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from minimol.evaluation.decision_repair import verify_receipts
from minimol.models.construct_reg_v2 import ConstructRegV2
from minimol.models.reg_expanded import ExpandedReg
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage

ROOT = Path('artifacts/reg_construct_own_distill_v2')
PARENT = Path('artifacts/reg_construct_own_distill_v1')
CONFIG = Path('configs/evaluation/reg_construct_own_distill_v2.json')


@torch.no_grad()
def prepare_teacher(config,arrays,deadline):
    from minimol.data.normalize import LabelScaler
    from minimol.training.checkpoint import load_checkpoint
    from minimol.training.construct_reg_train import reference_guard
    from minimol.training.construct_teacher_parity import check_parity
    from minimol.training.loop import move_batch
    from minimol.training.reg_activity_corrector import score
    from minimol.training.reg_array_train import forward_batch, make_loader, predict
    from minimol.training.reg_readout_probe import ResidualReadout
    from minimol.training.reg_selective_finish import ci_delta
    path = ROOT/'teacher_train.npy'
    metadata_path = ROOT/'teacher.json'
    key = {'source':sha256_file(config['source']),'other':sha256_file(config['other_teacher']),
           'train_order':sha256_file(Path(config['cache'])/'train/sequence_hash.npy'),
           'rows':len(arrays['train']['y']),'blend':'fixed arithmetic mean 0.5/0.5'}
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        if metadata['identity']!=key or sha256_file(path)!=metadata['teacher_train_sha256']:
            raise ValueError('teacher data/source identity changed')
        return metadata
    if path.exists():
        raise ValueError('unreceipted teacher cache; inspect before continuing')
    tick = time.monotonic()
    current = ConstructRegV2().cuda().eval()
    current_blob = load_checkpoint(config['source'],current)
    other = ResidualReadout(ExpandedReg(),'summary').cuda().eval()
    other_blob = load_checkpoint(config['other_teacher'],other)
    if any(blob['metadata'].get('test_labels_used') is not False for blob in [current_blob,other_blob]):
        raise ValueError('both teacher checkpoints must be train-only')
    scaler = LabelScaler().load_state_dict(current_blob['metadata']['scaler'])
    a,_,y,_ = predict(current,arrays['validation'],scaler,torch.device('cuda:0'),128)
    b,_,_,_ = predict(other,arrays['validation'],scaler,torch.device('cuda:0'),128)
    with np.load(config['saved_current_validation']) as saved:
        if (not np.array_equal(saved['sequence_hash'],arrays['validation']['sequence_hash'])
                or not np.array_equal(saved['y'],y.numpy()) or not np.array_equal(saved['locus_group'],arrays['validation']['locus_group'])):
            raise ValueError('current teacher validation identity mismatch')
        current_parity = check_parity(a.numpy(),saved['mu'],y.numpy())
    with np.load(config['saved_other_validation']) as saved:
        if not np.array_equal(saved['y'],y.numpy()) or not np.array_equal(saved['locus_group'],arrays['validation']['locus_group']):
            raise ValueError('other teacher validation identity mismatch')
        other_parity = check_parity(b.numpy(),saved['summary'],y.numpy())
    mean = (a.double()+b.double())*.5
    with np.load(config['validation_reference']) as ref:
        if not np.array_equal(ref['sequence_hash'],arrays['validation']['sequence_hash']) or not np.array_equal(ref['y'],y.numpy()):
            raise ValueError('reference validation identity mismatch')
        reference = score(torch.tensor(ref['malinois']),y)
        ci = ci_delta(mean.numpy()-y.numpy(),ref['malinois']-y.numpy(),arrays['validation']['locus_group'])
    metric = score(mean,y)
    diagnostic = {'current_parity':current_parity,'other_parity':other_parity,'identity':key,'validation':metric,'reference':reference,
        'validation_gate_pass':reference_guard(metric,reference,config['validation_target']),
        'candidate_minus_malinois_group_CI95':ci,'test_opened':False,
        'ensemble_parameters':sum(p.numel() for p in current.parameters())+sum(p.numel() for p in other.parameters()),
        'student_parameters':current.parameter_count,
        'scope':'reused development validation, ensemble discovery only, not independent test evidence'}
    atomic_json(ROOT/'teacher_validation.json',diagnostic)
    if metric['mae']>=reference['mae']:
        raise ValueError('fixed own ensemble does not beat reference macro validation MAE')
    # Only TRAIN receives predictions as soft supervision; validation is diagnostic only.
    temporary = ROOT/'teacher_train.partial.npy'
    targets = np.lib.format.open_memmap(temporary,mode='w+',dtype=np.float32,shape=(len(arrays['train']['y']),3))
    position = 0
    for batch in make_loader(arrays['train'],scaler,batch_size=256):
        if time.monotonic()>=deadline-180:
            raise TimeoutError('short teacher generation cap reached')
        batch = move_batch(batch,torch.device('cuda:0'))
        new = forward_batch(current,batch)
        old,_ = forward_batch(other,batch)
        value = ((new.float()+old.float())*.5).cpu().numpy()
        if not np.isfinite(value).all():
            raise ValueError('nonfinite teacher prediction')
        targets[position:position+len(value)] = value
        position += len(value)
    if position!=len(targets):
        raise ValueError('incomplete teacher coverage')
    targets.flush()
    del targets
    temporary.replace(path)
    metadata = dict(diagnostic,teacher_train_sha256=sha256_file(path),elapsed_seconds=time.monotonic()-tick,
                    validation_predictions_used_for_training=False,teacher_targets_are_experimental_labels=False)
    atomic_json(metadata_path,metadata)
    return metadata


def worker(config):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0':
        raise ValueError('GPU0 only')
    from minimol.training.construct_distill_finish import refine
    from minimol.training.reg_author_split_data import load_author_cache
    from minimol.training.reg_selective_finish import ci_delta
    state = json.loads((ROOT/'execution/status.json').read_text())
    plan = StagePlan.model_validate_json((ROOT/'execution_plan.json').read_text())
    deadline = time.monotonic()+plan.max_wall_seconds-state['elapsed_seconds']-30
    torch.backends.cudnn.benchmark = True
    _,arrays = load_author_cache(config['cache'])
    teacher = prepare_teacher(config,arrays,deadline)
    torch.cuda.empty_cache()
    config['reference'] = teacher['reference']
    config['teacher_train_sha256'] = teacher['teacher_train_sha256']
    # Frozen measured training-step speed from this same1.88M family and BF16/512.
    speed = json.loads(Path('artifacts/reg_construct_speed_v1/report.json').read_text())
    rate = next(r['examples_per_second'] for r in speed['cases'] if r['status']=='PASS' and r['batch_size']==512 and r['precision']=='bf16')
    required = 2*config['epochs']*len(arrays['train']['y'])/rate*1.3+160
    admission = {'status':'PASS' if required<deadline-time.monotonic() else 'NOT_ADMITTED',
                 'required_training_seconds':required,'horizon_cut':False,'epochs_per_arm':config['epochs']}
    atomic_json(ROOT/'admission.json',admission)
    if admission['status']!='PASS':
        atomic_json(ROOT/'report.json',{'status':'NOT_ADMITTED','teacher':teacher,'admission':admission,'test_opened':False})
        return
    arrays['train'] = dict(arrays['train'],teacher_mu=np.load(ROOT/'teacher_train.npy',mmap_mode='r'))
    reports = {}
    for arm,weight in [('supervised',0.),('distilled',.5)]:
        reports[arm] = refine(dict(config,distillation_weight=weight),arrays,ROOT/arm,deadline)
        atomic_json(ROOT/'progress.json',{'completed_arms':reports,'test_opened':False})
    matched = all(r['epochs']==config['epochs'] and r['reason']=='max_epochs' for r in reports.values())
    matched = matched and reports['supervised']['steps']==reports['distilled']['steps']
    a,b = np.load(ROOT/'distilled/validation_predictions.npz'),np.load(ROOT/'supervised/validation_predictions.npz')
    for k in ['y','sequence_hash','locus_group']:
        if not np.array_equal(a[k],b[k]):
            raise ValueError('arm validation identity mismatch')
    ci = ci_delta(a['mu']-a['y'],b['mu']-b['y'],a['locus_group'])
    candidate,control = reports['distilled']['best'],reports['supervised']['best']
    promising = (matched and candidate['mae']<=control['mae']*.9975 and ci[1]<0
        and all(x<=y*1.005 for x,y in zip(candidate['per_cell_mae'],control['per_cell_mae'],strict=True))
        and all(candidate['strata_mae'][s]<=control['strata_mae'][s]*1.005 for s in ['weak','moderate','strong']))
    atomic_json(ROOT/'report.json',{'status':'PROMISING_PILOT' if promising else 'NO_GO_PILOT' if matched else 'INCOMPLETE_NOT_COMPARABLE',
        'reports':reports,'matched_full_epochs':matched,'teacher':teacher,'admission':admission,
        'candidate_minus_control_group_CI95':ci,'test_opened':False,'release':'NOT_READY','automatic_follow_on':False,
        'scope':'own-ensemble train-only distillation pilot, one inherited encoder, no fresh seed confirmation',
        'output_hashes':{str(p):sha256_file(p) for arm in ['supervised','distilled'] for p in (ROOT/arm).rglob('*') if p.is_file()}})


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
        raise ValueError('preserve run; explicit --resume only with same cumulativecap')
    parent,status = verify_receipts(PARENT)
    if status['status']!='failed' or status.get('child'):
        raise ValueError('expected verified failed/reaped parity-check parent')
    ledger = json.loads((PARENT/'budget_ledger.json').read_text())
    remaining = ledger['remaining_original_allocation_seconds']-status['elapsed_seconds']
    diagnostic_cost = json.loads(Path('artifacts/reg_construct_distill_parity_diagnostic_v1/report.json').read_text())['elapsed_seconds']
    remaining -= diagnostic_cost
    cap = parent.max_wall_seconds-status['elapsed_seconds']-diagnostic_cost
    if remaining<cap or cap<600:
        raise ValueError('original allocation/short cumulative cap exhausted')
    files = [__file__,str(CONFIG),config['source'],config['other_teacher'],
        config['saved_current_validation'],config['saved_other_validation'],
        'src/minimol/training/construct_distill_finish.py','src/minimol/training/construct_distillation.py',
        'tests/unit/test_construct_distillation.py','tests/unit/test_construct_distill_finish.py',
        'docs/ConstructReg_Own_Distillation.md','docs/ConstructReg_Own_Distillation_Repair.md',
        'src/minimol/training/construct_teacher_parity.py','tests/unit/test_construct_teacher_parity.py',
        'artifacts/reg_construct_distill_parity_diagnostic_v1/report.json',
        str(PARENT/'execution/status.json'),str(PARENT/'execution_plan.json')]
    inputs = dict(parent.input_hashes) | {str(Path(p)):sha256_file(p) for p in files}
    ROOT.mkdir()
    atomic_json(ROOT/'budget_ledger.json',{'new_allocation_seconds':0,'short_cap_seconds':cap,'prior_attempt_charged_seconds':status['elapsed_seconds'],'diagnostic_charged_seconds':diagnostic_cost,
        'remaining_original_allocation_seconds':remaining,'budget_reset':False,'gpu':'0','automatic_follow_on':False})
    plan = StagePlan(gpu='0',journal_dir=str(ROOT/'execution'),input_hashes=inputs,max_wall_seconds=cap,
        jobs=[{'name':'distill','argv':['.venv/bin/python',__file__,'--worker'],
               'timeout_seconds':cap-30,'expected_outputs':[str(ROOT/'report.json')]}])
    atomic_json(ROOT/'execution_plan.json',plan.model_dump())
    run_stage(ROOT/'execution_plan.json')


if __name__=='__main__':
    main()
