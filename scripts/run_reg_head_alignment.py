#!/usr/bin/env python3
"""Bounded, resumable adaptation of existing heads after multisource learning."""
import argparse
import json
import os
import time
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage

ROOT = Path('artifacts/reg_head_alignment_v1')
CONFIG = Path('configs/evaluation/reg_head_alignment_v1.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text())
    if args.worker:
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
            raise ValueError('GPU0 only')
        from minimol.training.reg_head_alignment import run
        status = json.loads((ROOT/'execution/status.json').read_text())
        spent = sum(a['elapsed_seconds'] for a in status['attempts'])
        remaining = min(config['job_cap_seconds']-spent,
                        config['remaining_at_creation']-status['elapsed_seconds'])-30
        result = run(config, ROOT, time.monotonic()+remaining)
        atomic_json(ROOT/'report.json', result)
        return
    if args.resume:
        run_stage(ROOT/'execution_plan.json', resume=True)
        return
    if ROOT.exists():
        raise ValueError('stage exists; use explicit --resume, no budget reset')
    parent, state = verify_receipts(config['parent'])
    remaining = parent.max_wall_seconds-state['elapsed_seconds']
    if state['status'] != 'completed' or abs(remaining-config['remaining_at_creation']) > 1e-6:
        raise ValueError('parent status or remaining budget mismatch')
    report = json.loads((Path(config['parent'])/'report.json').read_text())
    for p, digest in report['outputs']['output_hashes'].items():
        if sha256_file(p) != digest:
            raise ValueError('source output receipt changed')
    files = [str(CONFIG), __file__, 'src/minimol/training/reg_head_alignment.py',
        'tests/unit/test_reg_head_alignment.py', 'docs/Reg_Head_Alignment.md',
        config['initialization'], str(Path(config['parent'])/'report.json'),
        str(Path(config['parent'])/'execution_plan.json'), str(Path(config['parent'])/'execution/status.json')]
    inputs = dict(parent.input_hashes) | {str(Path(p)): sha256_file(p) for p in files}
    ROOT.mkdir()
    atomic_json(ROOT/'budget_ledger.json', {'parent': config['parent'], 'remaining_seconds': remaining,
        'new_allocation_seconds': 0, 'budget_reset': False, 'job_cap_seconds': config['job_cap_seconds'], 'gpu': '0'})
    plan = StagePlan(gpu='0', journal_dir=str(ROOT/'execution'), input_hashes=inputs,
        max_wall_seconds=remaining, jobs=[{'name': 'alignment', 'argv': ['.venv/bin/python', __file__, '--worker'],
        'timeout_seconds': config['job_cap_seconds'], 'expected_outputs': [str(ROOT/'report.json')]}])
    atomic_json(ROOT/'execution_plan.json', plan.model_dump())
    run_stage(ROOT/'execution_plan.json')


if __name__ == '__main__':
    main()
