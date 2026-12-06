#!/usr/bin/env python3
"""Fixed train-probe/validation teacher fitting audit, no training and no test."""
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from minimol.data.normalize import LabelScaler
from minimol.evaluation.decision_repair import verify_receipts
from minimol.models.construct_reg_v2 import ConstructRegV2
from minimol.tracking import sha256_file
from minimol.training.checkpoint import load_checkpoint
from minimol.training.decision_workflow import atomic_json
from minimol.training.reg_array_train import predict
from minimol.training.reg_author_split_data import load_author_cache

ROOT = Path('artifacts/reg_distill_fit_diagnosis_v1')
PARENT = Path('artifacts/reg_construct_own_distill_v2')


def metric(prediction,teacher,y):
    p,t,y = [np.asarray(v,dtype=float) for v in [prediction,teacher,y]]
    result = {}
    peak = y.max(1)
    for name,mask in {'all':np.ones(len(y),bool),'weak':peak<.5,
                     'moderate':(peak>=.5)&(peak<2),'strong':peak>=2}.items():
        d = p[mask]-t[mask]
        result[name] = {'rows':int(mask.sum()),'student_true_mae':float(np.abs(p[mask]-y[mask]).mean()),
            'teacher_true_mae':float(np.abs(t[mask]-y[mask]).mean()),
            'student_teacher_mae':float(np.abs(d).mean()),'student_teacher_mse':float((d*d).mean()),
            'teacher_true_mae_distance':float(np.abs(t[mask]-y[mask]).mean())}
    return result


def main():
    if ROOT.exists():
        raise ValueError('preserve prior diagnostic')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0':
        raise ValueError('GPU0 only')
    tick = time.monotonic()
    _,status = verify_receipts(PARENT)
    if status['status']!='completed':
        raise ValueError('complete verified distillation required')
    teacher_meta = json.loads((PARENT/'teacher.json').read_text())
    if sha256_file(PARENT/'teacher_train.npy')!=teacher_meta['teacher_train_sha256']:
        raise ValueError('teacher cache changed')
    _,arrays = load_author_cache('data/processed/malinois_full_author_v1')
    ids = np.argsort(arrays['train']['sequence_hash'],kind='stable')[:16384]
    probe = {k:v[ids] for k,v in arrays['train'].items()}
    train_teacher = np.load(PARENT/'teacher_train.npy',mmap_mode='r')[ids]
    config = json.loads(Path('configs/evaluation/reg_construct_own_distill_v2.json').read_text())
    with np.load(config['saved_current_validation']) as current, np.load(config['saved_other_validation']) as other:
        for d in [current,other]:
            if (not np.array_equal(d['y'],arrays['validation']['y']) or
                    not np.array_equal(d['locus_group'],arrays['validation']['locus_group'])):
                raise ValueError('validation teacher identity mismatch')
        val_teacher = (current['mu'].astype(float)+other['summary'].astype(float))*.5
    result = {'status':'COMPLETED_DIAGNOSTIC','probe_selection':'fixed SHA order16384train inputs',
              'validation_teacher_scope':'saved predictions, previously fresh-checkpoint verified in parent',
              'test_opened':False,'training_performed':False,'models':{}}
    for name,path in [('initial',Path(config['source'])),('distilled',PARENT/'distilled/candidate.pt')]:
        model = ConstructRegV2().cuda().eval()
        blob = load_checkpoint(path,model)
        scaler = LabelScaler().load_state_dict(blob['metadata']['scaler'])
        mu,_,y,_ = predict(model,probe,scaler,torch.device('cuda:0'),128)
        val_path = Path(config['saved_current_validation']) if name=='initial' else PARENT/'distilled/validation_predictions.npz'
        with np.load(val_path) as val:
            if not np.array_equal(val['sequence_hash'],arrays['validation']['sequence_hash']):
                raise ValueError('student validation identity mismatch')
            result['models'][name] = {'train_probe':metric(mu.numpy(),train_teacher,y.numpy()),
                'validation':metric(val['mu'],val_teacher,val['y']), 'checkpoint_sha256':sha256_file(path)}
        del model
    result['elapsed_seconds'] = time.monotonic()-tick
    result['teacher_train_sha256'] = teacher_meta['teacher_train_sha256']
    result['script_sha256'] = sha256_file(__file__)
    atomic_json(ROOT/'report.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    main()
