#!/usr/bin/env python3
"""Confirm the summary-head refinement, then evaluate only the fixed seed11 model."""
import argparse
import json
import os
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage

OUT = Path('artifacts/reg_readout_confirmation_v1')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--job', choices=['confirm', 'evaluate'])
    a = p.parse_args()
    if a.job:
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
            raise ValueError('GPU0 only')
        from minimol.training.reg_readout_confirmation import confirm, evaluate
        if a.job == 'confirm':
            folder = OUT/'confirmation'
            folder.mkdir(exist_ok=False)
            result = confirm(folder)
        else:
            result = evaluate(OUT)
        print(json.dumps(result), flush=True)
        return
    if OUT.exists():
        raise ValueError('confirmation already exists; no budget reset')
    parent, state = verify_receipts('artifacts/reg_readout_probe_v1')
    if state['status'] != 'completed':
        raise ValueError('probe must finish first')
    remaining = parent.max_wall_seconds-state['elapsed_seconds']
    if remaining < 800:
        raise ValueError('insufficient inherited confirmation budget')
    files = ['src/minimol/training/reg_readout_confirmation.py', 'scripts/run_reg_readout_confirmation.py',
        'tests/unit/test_reg_readout_confirmation.py', 'docs/Reg_Readout_Confirmation.md',
        'artifacts/reg_readout_probe_v1/execution_plan.json', 'artifacts/reg_readout_probe_v1/execution/status.json',
        'artifacts/reg_readout_probe_v1/report.json', 'artifacts/reg_readout_probe_v1/summary/candidate.pt']
    inputs = dict(parent.input_hashes) | {path: sha256_file(path) for path in files}
    OUT.mkdir()
    atomic_json(OUT/'budget_ledger.json', {'parent': 'artifacts/reg_readout_probe_v1',
        'inherited_remaining_seconds': remaining, 'new_allocation_seconds': 0, 'gpu': '0'})
    plan = StagePlan(gpu='0', journal_dir=str(OUT/'execution'), max_wall_seconds=remaining,
        input_hashes=inputs, jobs=[
            {'name': 'confirm', 'argv': ['.venv/bin/python', 'scripts/run_reg_readout_confirmation.py', '--job', 'confirm'],
             'timeout_seconds': 400, 'expected_outputs': [str(OUT/'confirmation'/f) for f in ['report.json', 'candidate.pt']]},
            {'name': 'evaluate', 'argv': ['.venv/bin/python', 'scripts/run_reg_readout_confirmation.py', '--job', 'evaluate'],
             'timeout_seconds': 300, 'expected_outputs': [str(OUT/'comparison.json')]},
        ])
    atomic_json(OUT/'execution_plan.json', plan.model_dump())
    run_stage(OUT/'execution_plan.json')


if __name__ == '__main__':
    main()
