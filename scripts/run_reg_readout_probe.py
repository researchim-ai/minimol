#!/usr/bin/env python3
"""One bounded frozen readout comparison after completed validation diagnosis."""
import argparse
import json
import os
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage

OUT = Path('artifacts/reg_readout_probe_v1')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit', action='store_true')
    args = parser.parse_args()
    if args.fit:
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
            raise ValueError('GPU0 only')
        from minimol.training.reg_readout_probe import run
        print(json.dumps(run(OUT)), flush=True)
        return
    if OUT.exists():
        raise ValueError('probe stage already exists')
    parent, state = verify_receipts('artifacts/reg_validation_gap_v1')
    if state['status'] != 'completed':
        raise ValueError('validation diagnosis must finish first')
    remaining = parent.max_wall_seconds-state['elapsed_seconds']
    if remaining < 1020:
        raise ValueError('insufficient inherited diagnostic budget')
    files = ['src/minimol/training/reg_readout_probe.py', 'scripts/run_reg_readout_probe.py',
        'tests/unit/test_reg_readout_probe.py', 'docs/Reg_Readout_Probe.md',
        'artifacts/reg_validation_gap_v1/execution_plan.json',
        'artifacts/reg_validation_gap_v1/execution/status.json', 'artifacts/reg_validation_gap_v1/report.json']
    inputs = dict(parent.input_hashes) | {p: sha256_file(p) for p in files}
    OUT.mkdir()
    atomic_json(OUT/'budget_ledger.json', {'parent': 'artifacts/reg_validation_gap_v1',
        'inherited_remaining_seconds': remaining, 'new_allocation_seconds': 0, 'gpu': '0',
        'fit_hard_cap_seconds': 900})
    plan = StagePlan(gpu='0', journal_dir=str(OUT/'execution'), input_hashes=inputs,
        max_wall_seconds=remaining, jobs=[{'name': 'probe', 'argv': ['.venv/bin/python',
        'scripts/run_reg_readout_probe.py', '--fit'], 'timeout_seconds': 900,
        'expected_outputs': [str(OUT/f) for f in ['report.json', 'validation_predictions.npz',
            'summary/candidate.pt', 'bins/candidate.pt']]}])
    atomic_json(OUT/'execution_plan.json', plan.model_dump())
    run_stage(OUT/'execution_plan.json')


if __name__ == '__main__':
    main()
