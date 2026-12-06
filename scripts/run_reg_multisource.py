#!/usr/bin/env python3
"""Bounded multisource profiling or admitted validation-only training."""
import argparse
import json
import os
import time
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/evaluation/reg_multisource_v1.json')
    parser.add_argument('--root', default='artifacts/reg_multisource_profile_v1')
    parser.add_argument('--mode', choices=['profile', 'development'], default='profile')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    config, root = json.loads(Path(args.config).read_text()), Path(args.root)
    if args.worker:
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
            raise ValueError('GPU0 only')
        from minimol.training.reg_multisource import profile, run_development
        begin = time.monotonic()
        remaining = json.loads((root/'budget_ledger.json').read_text())['inherited_remaining_seconds']
        admitted = profile(config, root, remaining-30)
        result = {'status': 'PROFILE_ONLY', 'test_opened': False}
        if args.mode == 'development':
            result = run_development(config, root, admitted, begin+remaining-30)
        result.update(admission=admitted, elapsed_seconds=time.monotonic()-begin)
        atomic_json(root/'report.json', result)
        return
    if root.exists():
        raise ValueError('existing study cannot be overwritten or budget-reset')
    parent, state = verify_receipts(config['parent'])
    remaining = parent.max_wall_seconds-state['elapsed_seconds']
    if state['status'] != 'completed' or abs(remaining-config['remaining_at_creation']) > 1e-6:
        raise ValueError('incorrect inherited budget')
    timeout = min(180., remaining-15) if args.mode == 'profile' else remaining-15
    if timeout < 60:
        raise ValueError('insufficient budget even for bounded profiling')
    files = [args.config, __file__, 'src/minimol/training/reg_multisource.py',
        'tests/unit/test_reg_multisource.py', 'docs/Reg_Multisource_Training.md',
        config['initialization'], str(Path(config['parent'])/'execution/status.json'),
        str(Path(config['parent'])/'execution_plan.json')]
    for key in ['lenti_cache', 'sharpr_cache']:
        files.extend(str(Path(config[key])/n) for n in ['data.parquet', 'manifest.json'])
    inputs = dict(parent.input_hashes) | {str(Path(p)): sha256_file(p) for p in files}
    root.mkdir(parents=True)
    atomic_json(root/'budget_ledger.json', {'parent': config['parent'],
        'inherited_remaining_seconds': remaining, 'new_allocation_seconds': 0,
        'budget_reset': False, 'gpu': '0', 'mode': args.mode, 'job_cap_seconds': timeout})
    plan = StagePlan(gpu='0', journal_dir=str(root/'execution'), input_hashes=inputs,
        max_wall_seconds=remaining, jobs=[{'name': args.mode, 'argv': ['.venv/bin/python', __file__,
        '--config', args.config, '--root', args.root, '--mode', args.mode, '--worker'],
        'timeout_seconds': timeout, 'expected_outputs': [str(root/'admission.json'), str(root/'report.json')]}])
    atomic_json(root/'execution_plan.json', plan.model_dump())
    run_stage(root/'execution_plan.json')


if __name__ == '__main__':
    main()
