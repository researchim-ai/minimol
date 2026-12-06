#!/usr/bin/env python3
"""User-requested fixed-ensemble comparison on known public validation/test."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from minimol.data.normalize import LabelScaler
from minimol.evaluation.decision_repair import verify_receipts
from minimol.evaluation.reg_ensemble_metrics import (
    event_calibration,
    event_metrics,
    paired_interval,
    regression_metrics,
    win_summary,
)
from minimol.models.construct_reg_v2 import ConstructRegV2
from minimol.models.own_reg_ensemble import OwnRegEnsemble
from minimol.models.reg_expanded import ExpandedReg
from minimol.models.reg_published_malinois import PublishedMalinois
from minimol.tracking import sha256_file
from minimol.training.checkpoint import load_checkpoint
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage
from minimol.training.loop import move_batch
from minimol.training.reg_array_train import forward_batch, make_loader, predict
from minimol.training.reg_author_split_data import (
    frame_arrays,
    load_author_cache,
    load_public_frame,
)
from minimol.training.reg_readout_probe import ResidualReadout

ROOT = Path('artifacts/reg_own_ensemble_benchmark_v1')
PARENT = Path('artifacts/reg_construct_own_distill_v2')
CONFIG = Path('configs/evaluation/reg_own_ensemble_benchmark_v1.json')


@torch.no_grad()
def timing(model,batch,device):
    model.to(device).eval()
    batch = move_batch(batch,device)
    if device.type=='cuda':
        torch.cuda.reset_peak_memory_stats()
        resident = torch.cuda.memory_allocated()
    for _ in range(3):
        forward_batch(model,batch)
    if device.type=='cuda':
        torch.cuda.synchronize()
    elapsed = []
    for _ in range(12):
        tick = time.perf_counter()
        forward_batch(model,batch)
        if device.type=='cuda':
            torch.cuda.synchronize()
        elapsed.append(time.perf_counter()-tick)
    median = float(np.median(elapsed))
    report = {'batch_size':len(batch['x']),'median_batch_seconds':median,
        'p10_batch_seconds':float(np.quantile(elapsed,.1)),
        'p90_batch_seconds':float(np.quantile(elapsed,.9)),
        'examples_per_second':len(batch['x'])/median,'warmup':3,'repetitions':12,
        'scope':'resident model/device tensors, includes construct and all model views; excludes CPU encoding/load/transfer'}
    if device.type=='cuda':
        report['peak_incremental_cuda_allocated_bytes'] = max(0,torch.cuda.max_memory_allocated()-resident)
        model.cpu()
        torch.cuda.empty_cache()
    return report


def worker(config):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0':
        raise ValueError('GPU0 only')
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device('cuda:0')
    manifest,arrays = load_author_cache(config['cache'])
    for path,digest in manifest['source_hashes'].items():
        if sha256_file(path)!=digest:
            raise ValueError('raw source changed before test evaluation')
    current = ConstructRegV2().to(device).eval()
    blob = load_checkpoint(config['construct_checkpoint'],current)
    old = ResidualReadout(ExpandedReg(),'summary').to(device).eval()
    old_blob = load_checkpoint(config['expanded_checkpoint'],old)
    if any(x['metadata'].get('test_labels_used') is not False for x in [blob,old_blob]):
        raise ValueError('own checkpoint metadata must exclude test label training')
    scaler = LabelScaler().load_state_dict(blob['metadata']['scaler'])
    ensemble = OwnRegEnsemble(current,old).eval()
    malinois = PublishedMalinois().to(device).eval()
    model_info = {'ensemble':{'parameters':ensemble.parameter_count,'forward_views':3,
        'construct_sha256':sha256_file(config['construct_checkpoint']),
        'expanded_sha256':sha256_file(config['expanded_checkpoint']),
        'blend':'fixed arithmetic mean0.5/0.5, selected before this test'},
        'malinois':{'parameters':sum(p.numel() for p in malinois.parameters()),'forward_views':2,
        'checkpoint_sha256':sha256_file('artifacts/specialist_sources_v1/malinois_checkpoint.pt')}}
    predictions = {}
    result = {'status':'RUNNING_VALIDATION','models':model_info,'test_opened':False,'splits':{},
        'scope':'previously inspected public Gosai test, user-requested fixed-model comparison, no independent release holdout',
        'prior_training_lineage':'Expanded model includes prior external Basset features; historical Malinois training exposure not fully known',
        'weights_tuned_on_test':False,'student_training_started':False,'release':'NOT_READY'}
    for name,model in [('ensemble',ensemble),('malinois',malinois)]:
        mu,_,y,mask = predict(model,arrays['validation'],scaler,device,128)
        if not bool(mask.all()):
            raise ValueError('all three observed assays required')
        predictions[name] = {'validation':mu.numpy().astype(float)}
    with np.load(config['validation_reference']) as ref:
        if (not np.array_equal(ref['sequence_hash'],arrays['validation']['sequence_hash'])
                or not np.array_equal(ref['y'],arrays['validation']['y'])):
            raise ValueError('validation reference identity mismatch')
        delta = float(np.abs(predictions['malinois']['validation']-ref['malinois']).mean())
        if delta>.001:
            raise ValueError('fresh Malinois validation disagrees with pinned reference')
        result['malinois_validation_mean_prediction_delta_vs_cached'] = delta
    calibrators = {name:event_calibration(values['validation'],arrays['validation']['y'])
                   for name,values in predictions.items()}
    atomic_json(ROOT/'progress.json',result)
    # Test access is explicitly authorized by the user's new benchmark request.
    frame,counts = load_public_frame('data/raw/malinois','test')
    test = frame_arrays(frame)
    with np.load(config['test_reference']) as ref:
        if (not np.array_equal(ref['sequence_hash'],test['sequence_hash'])
                or not np.array_equal(ref['y'],test['y'].astype(np.float32)) or not bool(ref['mask'].all())):
            raise ValueError('known public test identity mismatch')
        test['locus_group'] = ref['locus_group'].copy()
        cached_malinois_test = ref['mu'].astype(float)
    if set(test['sequence_hash']) & set(arrays['train']['sequence_hash']):
        raise ValueError('exact train/test sequence overlap')
    if set(test['sequence_hash']) & set(arrays['validation']['sequence_hash']):
        raise ValueError('exact validation/test overlap')
    result.update(status='RUNNING_TEST',test_opened=True)
    atomic_json(ROOT/'progress.json',result)
    for name,model in [('ensemble',ensemble),('malinois',malinois)]:
        atomic_json(ROOT/'phase.json',{'phase':'test_inference','model':name,'test_opened':True})
        mu,_,y,mask = predict(model,test,scaler,device,128)
        if not bool(mask.all()) or not np.array_equal(y.numpy(),test['y'].astype(np.float32)):
            raise ValueError('test labels/mask mismatch')
        predictions[name]['test'] = mu.numpy().astype(float)
    result['test_opened'] = True
    result['test_counts'] = counts
    cached_delta = float(np.abs(predictions['malinois']['test']-cached_malinois_test).mean())
    if cached_delta>.001:
        raise ValueError('fresh Malinois test disagrees with pinned reference')
    result['malinois_test_mean_prediction_delta_vs_cached'] = cached_delta
    for split,ar in [('validation',arrays['validation']),('test',test)]:
        y = np.asarray(ar['y'],dtype=float)
        models,rows = {},{}
        for name,values in predictions.items():
            mu = values[split]
            reg = regression_metrics(mu,y)
            events,brier,nll = event_metrics(mu,y,calibrators[name])
            models[name] = {'regression':reg,'events':events}
            rows[name] = {'mae':np.abs(mu-y).mean(1),'mse':((mu-y)**2).mean(1),'brier':brier,'nll':nll}
            np.savez_compressed(ROOT/f'{split}_{name}.npz',mu=mu,y=y,
                sequence_hash=ar['sequence_hash'],locus_group=ar['locus_group'])
        wins = win_summary(models['ensemble']['regression'],models['malinois']['regression'])
        wins['events'] = {metric:models['ensemble']['events'][metric]<models['malinois']['events'][metric]
                          for metric in ['brier','nll','ece_10_equal_width_bins']}
        wins['strictly_better_on_all_listed_metrics'] = wins['strictly_better_on_all_listed_regression_metrics'] and all(wins['events'].values())
        result['splits'][split] = {'rows':len(y),'models':models,'wins':wins,
            'paired_intervals':{key:paired_interval(rows['ensemble'][key],rows['malinois'][key],ar['locus_group'])
                                for key in ['mae','mse','brier','nll']},
            'calibration_fit_on_this_split':split=='validation'}
    sample = {k:v[:128] for k,v in arrays['train'].items()}
    batch = next(iter(make_loader(sample,scaler,batch_size=128)))
    cpu_sample = {k:v[:1] for k,v in arrays['train'].items()}
    cpu_batch = next(iter(make_loader(cpu_sample,scaler,batch_size=1)))
    for name,model in [('ensemble',ensemble),('malinois',malinois)]:
        model_info[name]['gpu_timing'] = timing(model,batch,device)
        model_info[name]['cpu_timing'] = timing(model,cpu_batch,torch.device('cpu'))
        model_info[name]['parameter_bytes_fp32'] = sum(p.numel()*p.element_size() for p in model.parameters())
    result.update(status='COMPLETED_FIXED_BENCHMARK',calibration_thresholds=[.25,.75,1.25,1.75],
        calibration_method='same residual-sigma+scalar-temperature logistic link, fitted on validation only',
        runtime={'torch':torch.__version__,'cuda_device':torch.cuda.get_device_name(0),'cpu_threads':2,
                 'fp32':True,'cudnn_benchmark':False,'cudnn_tf32':True,'matmul_tf32':False},
        all_listed_metrics_win_on_test=result['splits']['test']['wins']['strictly_better_on_all_listed_metrics'])
    atomic_json(ROOT/'report.json',result)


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
        raise ValueError('preserve evaluation, explicit --resume only; no test-based weight changes')
    parent,status = verify_receipts(PARENT)
    if status['status']!='completed':
        raise ValueError('verified completed own-distillation parent required')
    ledger = json.loads((PARENT/'budget_ledger.json').read_text())
    diagnosis = json.loads(Path('artifacts/reg_distill_fit_diagnosis_v1/report.json').read_text())
    remaining = ledger['remaining_original_allocation_seconds']-status['elapsed_seconds']-diagnosis['elapsed_seconds']
    if remaining<600:
        raise ValueError('original allocation exhausted')
    files = [__file__,str(CONFIG),'src/minimol/models/own_reg_ensemble.py',
        'src/minimol/evaluation/reg_ensemble_metrics.py','tests/unit/test_reg_ensemble_metrics.py',
        'docs/Own_Ensemble_Fixed_Benchmark.md',config['construct_checkpoint'],config['expanded_checkpoint'],
        config['validation_reference'],config['test_reference'],str(PARENT/'report.json'),
        str(PARENT/'execution/status.json'),str(PARENT/'execution_plan.json'),
        'artifacts/reg_distill_fit_diagnosis_v1/report.json']
    inputs = dict(parent.input_hashes) | {str(Path(p)):sha256_file(p) for p in files}
    ROOT.mkdir()
    atomic_json(ROOT/'budget_ledger.json',{'new_allocation_seconds':0,'evaluation_cap_seconds':600,
        'remaining_original_allocation_seconds':remaining,'diagnosis_charged_seconds':diagnosis['elapsed_seconds'],
        'gpu':'0','budget_reset':False,'authorization':config['authorization']})
    plan = StagePlan(gpu='0',journal_dir=str(ROOT/'execution'),input_hashes=inputs,max_wall_seconds=600,
        jobs=[{'name':'evaluate','argv':['.venv/bin/python',__file__,'--worker'],
               'timeout_seconds':570,'expected_outputs':[str(ROOT/'report.json')]}])
    atomic_json(ROOT/'execution_plan.json',plan.model_dump())
    run_stage(ROOT/'execution_plan.json')


if __name__=='__main__':
    main()
