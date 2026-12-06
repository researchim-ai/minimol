#!/usr/bin/env python3
"""One short accelerated refinement; total stage hard cap30minutes on GPU0."""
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

ROOT = Path('artifacts/reg_construct_fast_finish_v1')
CONFIG = Path('configs/evaluation/reg_construct_fast_finish_v1.json')
PARENT = Path('artifacts/reg_construct_uniform_v1')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text())
    if args.worker:
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
            raise ValueError('GPU0 only')
        from minimol.training.construct_fast_finish import refine
        from minimol.training.reg_activity_corrector import score
        from minimol.training.reg_author_split_data import load_author_cache
        state = json.loads((ROOT/'execution/status.json').read_text())
        deadline = time.monotonic() + 1800 - state['elapsed_seconds'] - 30
        torch.backends.cudnn.benchmark = True
        _, arrays = load_author_cache(config['cache'])
        with np.load(config['validation_reference']) as ref:
            if (not np.array_equal(ref['sequence_hash'],arrays['validation']['sequence_hash'])
                    or not np.array_equal(ref['y'],arrays['validation']['y'])):
                raise ValueError('validation identity mismatch')
            config['reference'] = score(torch.tensor(ref['malinois']),torch.tensor(ref['y']))
        refine(config,arrays,ROOT/'fit',deadline)
        atomic_json(ROOT/'report.json',json.loads((ROOT/'fit/report.json').read_text()))
        return
    if args.resume:
        run_stage(ROOT/'execution_plan.json',resume=True)
        return
    if ROOT.exists():
        raise ValueError('preserve run; explicit --resume only, same cumulative30min cap')
    parent,status = verify_receipts(PARENT)
    if status['status'] != 'failed' or status.get('child'):
        raise ValueError('expected previously interrupted and reaped uniform run')
    speed = json.loads(Path('artifacts/reg_construct_speed_v1/report.json').read_text())
    if not any(r['status']=='PASS' and r['batch_size']==512 and r['precision']=='bf16' for r in speed['cases']):
        raise ValueError('batch512 BF16 must be measured successfully')
    diagnostics = speed['elapsed_seconds'] + json.loads(Path('artifacts/reg_construct_bn_v1/report.json').read_text())['elapsed_seconds']
    available = parent.max_wall_seconds - status['elapsed_seconds'] - diagnostics
    if available < 1800:
        raise ValueError('original allocation exhausted')
    files = [__file__,str(CONFIG),'src/minimol/training/construct_fast_finish.py',
        'tests/unit/test_construct_fast_finish.py','docs/ConstructRegV2_Fast_Finish.md',
        str(PARENT/'execution/status.json'),str(PARENT/'execution_plan.json'),config['source'],
        'artifacts/reg_construct_speed_v1/report.json','artifacts/reg_construct_bn_v1/report.json']
    inputs = dict(parent.input_hashes) | {str(Path(p)):sha256_file(p) for p in files}
    ROOT.mkdir()
    atomic_json(ROOT/'budget_ledger.json',{'new_allocation_seconds':0,'short_cap_seconds':1800,
        'parent_remaining_seconds':parent.max_wall_seconds-status['elapsed_seconds'],
        'diagnostics_charged_seconds':diagnostics,'available_original_seconds':available,
        'budget_reset':False,'gpu':'0','automatic_confirmation':False})
    plan = StagePlan(gpu='0',journal_dir=str(ROOT/'execution'),input_hashes=inputs,max_wall_seconds=1800,
        jobs=[{'name':'finish','argv':['.venv/bin/python',__file__,'--worker'],
               'timeout_seconds':1770,'expected_outputs':[str(ROOT/'report.json')]}])
    atomic_json(ROOT/'execution_plan.json',plan.model_dump())
    run_stage(ROOT/'execution_plan.json')


if __name__ == '__main__':
    main()
