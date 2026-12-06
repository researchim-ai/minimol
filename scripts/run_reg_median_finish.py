#!/usr/bin/env python3
"""Bounded train-only intercept correction after head alignment."""
import argparse
import json
import os
import time
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage

ROOT = Path('artifacts/reg_median_finish_v1')
CONFIG = Path('configs/evaluation/reg_median_finish_v1.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text())
    if args.worker:
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
            raise ValueError('GPU0 only')
        from minimol.training.reg_median_finish import run
        state = json.loads((ROOT/'execution/status.json').read_text())
        spent = sum(a['elapsed_seconds'] for a in state['attempts'])
        remaining = min(config['job_cap_seconds']-spent,
                        config['remaining_at_creation']-state['elapsed_seconds'])-30
        result = run(config, ROOT, time.monotonic()+remaining)
        atomic_json(ROOT/'report.json', result)
        return
    if args.resume:
        run_stage(ROOT/'execution_plan.json', resume=True)
        return
    if ROOT.exists():
        raise ValueError('existing stage; explicit resume only, no budget reset')
    parent, state = verify_receipts(config['parent'])
    remaining = parent.max_wall_seconds-state['elapsed_seconds']
    if state['status'] != 'completed' or abs(remaining-config['remaining_at_creation']) > 1e-6:
        raise ValueError('parent provenance or remaining budget mismatch')
    files = [str(CONFIG), __file__, 'src/minimol/training/reg_median_finish.py',
        'tests/unit/test_reg_median_finish.py', 'docs/Reg_Median_Finish.md', config['head_confirmation_config'],
        str(Path(config['parent'])/'execution_plan.json'), str(Path(config['parent'])/'execution/status.json'),
        str(Path(config['parent'])/'report.json')]
    for entry in config['sources'].values():
        files.append(entry['checkpoint'])
        report = Path(entry['checkpoint']).with_name('report.json')
        if report.exists():
            files.append(str(report))
        if sha256_file(entry['checkpoint']) != entry['sha256']:
            raise ValueError('fixed source changed')
    inputs = dict(parent.input_hashes) | {str(Path(p)): sha256_file(p) for p in files}
    ROOT.mkdir()
    atomic_json(ROOT/'budget_ledger.json', {'parent': config['parent'], 'remaining_seconds': remaining,
        'new_allocation_seconds': 0, 'budget_reset': False, 'gpu': '0', 'job_cap_seconds': config['job_cap_seconds']})
    plan = StagePlan(gpu='0', journal_dir=str(ROOT/'execution'), input_hashes=inputs,
        max_wall_seconds=remaining, jobs=[{'name': 'median_finish', 'argv': ['.venv/bin/python', __file__, '--worker'],
        'timeout_seconds': config['job_cap_seconds'], 'expected_outputs': [str(ROOT/'report.json')]}])
    atomic_json(ROOT/'execution_plan.json', plan.model_dump())
    run_stage(ROOT/'execution_plan.json')


if __name__ == '__main__':
    main()
