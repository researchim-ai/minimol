#!/usr/bin/env python3
"""Error attribution and RC-view diagnosis; no model fitting or test evaluation."""
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.stats import spearmanr

from minimol.data.normalize import LabelScaler
from minimol.evaluation.decision_repair import verify_receipts
from minimol.models.construct_reg_v2 import ConstructRegV2
from minimol.tracking import sha256_file
from minimol.training.checkpoint import load_checkpoint
from minimol.training.decision_workflow import atomic_json
from minimol.training.loop import move_batch
from minimol.training.reg_array_train import make_loader
from minimol.training.reg_author_split_data import load_author_cache
from minimol.training.reg_selective_finish import ci_delta

ROOT = Path('artifacts/reg_construct_diagnosis_v1')
SOURCE = Path('artifacts/reg_construct_campaign_v1/trials/construct_2m/seed_11')
FINISH = Path('artifacts/reg_construct_fast_finish_v1/fit')
REFERENCE = Path('artifacts/reg_validation_gap_v1/predictions.npz')


def strata(y):
    peak = y.max(1)
    return {'weak':peak < .5, 'moderate':(peak >= .5) & (peak < 2), 'strong':peak >= 2}


def metrics(p, y):
    result = {}
    for name, mask in {'all':np.ones(len(y),bool), **strata(y)}.items():
        error = p[mask] - y[mask]
        result[name] = {'n':int(mask.sum()), 'mae':float(np.abs(error).mean()),
            'per_cell_mae':np.abs(error).mean(0).tolist(),
            'bias':error.mean(0).tolist(), 'median_residual':np.median(error,axis=0).tolist(),
            'rmse':np.sqrt((error**2).mean(0)).tolist(), 'prediction_std':p[mask].std(0).tolist(),
            'target_std':y[mask].std(0).tolist(),
            'spearman':[float(spearmanr(p[mask,c],y[mask,c]).statistic) for c in range(3)]}
    result['per_cell_activity'] = []
    for c in range(3):
        bins = []
        for lo, hi in [(-100,0),(0,.5),(.5,1),(1,2),(2,100)]:
            mask = (y[:,c] >= lo) & (y[:,c] < hi)
            e = p[mask,c] - y[mask,c]
            bins.append({'range':[lo,hi], 'n':int(mask.sum()), 'mae':float(np.abs(e).mean()),
                         'bias':float(e.mean()), 'median_residual':float(np.median(e))})
        result['per_cell_activity'].append(bins)
    return result


def diagnostic_affine(p, y, groups):
    # This uses validation labels and is EXPLICITLY NOT a deployable candidate.
    unique, inverse = np.unique(groups, return_inverse=True)
    folds = np.array([int(hashlib.sha256(str(g).encode()).hexdigest()[:8],16)%5 for g in unique])[inverse]
    out = np.empty_like(p)
    coefficients = []
    for f in range(5):
        fit, hold = folds != f, folds == f
        coef = []
        for c in range(3):
            a, b = p[fit,c], y[fit,c]
            solved = minimize(lambda q:np.abs(q[0]*a+q[1]-b).mean(), [1.,0.],
                              method='Powell',bounds=[(.5,1.5),(-.5,.5)])
            if not solved.success:
                raise ValueError('diagnostic affine did not converge')
            out[hold,c] = solved.x[0]*p[hold,c] + solved.x[1]
            coef.append(solved.x.tolist())
        coefficients.append(coef)
    return {'scope':'validation-label-fitted, locus-group cross-fitted DIAGNOSTIC ONLY',
        'usable_for_release':False, 'candidate_exported':False,
        'coefficients':coefficients, 'metrics':metrics(out,y)}


@torch.no_grad()
def views(model, arrays, scaler):
    forward, reverse = [], []
    for batch in make_loader(arrays,scaler,batch_size=256):
        batch = move_batch(batch,torch.device('cuda:0'))
        full = model.construct(batch['x'],None if batch['full_length_batch'] else batch['pad_mask'])
        forward.append(model.forward_construct(full).cpu())
        reverse.append(model.forward_construct(model.reverse_construct(full)).cpu())
    return torch.cat(forward).numpy().astype(float), torch.cat(reverse).numpy().astype(float)


def orientation_report(a, b, y):
    result = {}
    mean = (a+b)*.5
    for name, mask in {'all':np.ones(len(y),bool), **strata(y)}.items():
        disagreement = np.abs(a[mask]-b[mask]).mean(1)
        error = np.abs(mean[mask]-y[mask]).mean(1)
        result[name] = {'n':int(mask.sum()), 'forward_mae':float(np.abs(a[mask]-y[mask]).mean()),
            'reverse_mae':float(np.abs(b[mask]-y[mask]).mean()), 'average_mae':float(error.mean()),
            'mean_abs_view_disagreement':float(disagreement.mean()),
            'disagreement_p90':float(np.quantile(disagreement,.9)),
            'disagreement_error_spearman':float(spearmanr(disagreement,error).statistic)}
    return result


def main():
    if ROOT.exists():
        raise ValueError('preserve diagnostic')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
        raise ValueError('GPU0 only')
    tick = time.monotonic()
    for stage in ['artifacts/reg_construct_campaign_v1','artifacts/reg_construct_fast_finish_v1']:
        _, status = verify_receipts(stage)
        if status['status'] != 'completed':
            raise ValueError('complete verified parents required')
    ROOT.mkdir()
    data = {name:np.load(path) for name,path in {
        'source':SOURCE/'validation_predictions.npz','finish':FINISH/'validation_predictions.npz',
        'reference':REFERENCE}.items()}
    y = data['source']['y'].astype(float)
    for values in data.values():
        for key in ['sequence_hash','y','locus_group']:
            if not np.array_equal(values[key],data['source'][key]):
                raise ValueError('comparison identity mismatch: '+key)
    predictions = {'source':data['source']['mu'].astype(float),'finish':data['finish']['mu'].astype(float),
                   'malinois':data['reference']['malinois'].astype(float)}
    result = {'status':'CPU_COMPLETE_GPU_PENDING', 'test_opened':False,
        'metrics':{k:metrics(p,y) for k,p in predictions.items()},
        'source_vs_reference_gap_contributions':{}, 'finish_vs_source_gap_contributions':{}}
    for name, mask in strata(y).items():
        for key, a, b in [('source_vs_reference_gap_contributions','source','malinois'),
                          ('finish_vs_source_gap_contributions','finish','source')]:
            delta = np.abs(predictions[a][mask]-y[mask])-np.abs(predictions[b][mask]-y[mask])
            result[key][name] = {'macro_contribution':float(delta.sum()/(3*len(y))),
                                'per_cell_contribution':(delta.sum(0)/(3*len(y))).tolist()}
    groups = data['source']['locus_group']
    result['finish_minus_source_group_bootstrap_CI95'] = ci_delta(predictions['finish']-y,predictions['source']-y,groups)
    result['diagnostic_affine'] = diagnostic_affine(predictions['source'],y,groups)
    atomic_json(ROOT/'report.json',result)
    _, arrays = load_author_cache('data/processed/malinois_full_author_v1')
    model = ConstructRegV2().cuda().eval()
    blob = load_checkpoint(SOURCE/'candidate.pt',model)
    scaler = LabelScaler().load_state_dict(blob['metadata']['scaler'])
    a,b = views(model,arrays['validation'],scaler)
    max_delta = float(np.abs((a+b)*.5-predictions['source']).max())
    if max_delta > 1e-4:
        raise ValueError(f'orientation parity failed {max_delta}')
    result['validation_views'] = orientation_report(a,b,y)
    result['view_prediction_max_delta'] = max_delta
    ids = np.argsort(arrays['train']['sequence_hash'],kind='stable')[:8192]
    probe = {k:v[ids] for k,v in arrays['train'].items()}
    a,b = views(model,probe,scaler)
    result['train_probe_views'] = orientation_report(a,b,np.asarray(probe['y']))
    result.update(status='COMPLETED_DIAGNOSTIC', elapsed_seconds=time.monotonic()-tick,
        script_sha256=sha256_file(__file__), input_hashes={str(p):sha256_file(p) for p in
        [SOURCE/'candidate.pt',SOURCE/'validation_predictions.npz',FINISH/'validation_predictions.npz',REFERENCE]})
    atomic_json(ROOT/'report.json',result)
    print(json.dumps({'views':result['validation_views'],'ci':result['finish_minus_source_group_bootstrap_CI95']}),flush=True)


if __name__ == '__main__':
    main()
