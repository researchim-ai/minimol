#!/usr/bin/env python3
"""Run the user-authorized, separately allocated three-hour multisource study."""
import argparse
import json
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage
from minimol.training.reg_multisource_launch import budget_ledger, worker

ROOT = Path('artifacts/reg_multisource_full_v1')
CONFIG = Path('configs/evaluation/reg_multisource_full_v1.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text())
    if args.worker:
        worker(config, ROOT, config['new_allocation_seconds'])
        return
    if ROOT.exists():
        raise ValueError('study exists; no overwrite, retry, or budget reset')
    parent, state = verify_receipts(config['parent'])
    remaining = parent.max_wall_seconds-state['elapsed_seconds']
    if state['status'] != 'completed' or abs(remaining-config['parent_remaining_seconds']) > 1e-6:
        raise ValueError('parent budget/provenance mismatch')
    ledger = budget_ledger(config['parent'], remaining, config['new_allocation_seconds'], config['authorization'])
    files = [str(CONFIG), __file__, 'src/minimol/training/reg_multisource_launch.py',
        'tests/unit/test_reg_multisource_launch.py', 'docs/Reg_Multisource_Full_Run.md',
        str(Path(config['parent'])/'execution_plan.json'),
        str(Path(config['parent'])/'execution/status.json')]
    inputs = dict(parent.input_hashes) | {str(Path(p)): sha256_file(p) for p in files}
    ROOT.mkdir()
    atomic_json(ROOT/'budget_ledger.json', ledger)
    outputs = ['admission.json', 'report.json', 'smoke/report.json', 'outputs_manifest.json', 'progress.json']
    plan = StagePlan(gpu='0', journal_dir=str(ROOT/'execution'), input_hashes=inputs,
        max_wall_seconds=ledger['study_cap_seconds'], jobs=[{'name': 'development',
        'argv': ['.venv/bin/python', __file__, '--worker'],
        'timeout_seconds': ledger['study_cap_seconds']-30,
        'expected_outputs': [str(ROOT/p) for p in outputs]}])
    atomic_json(ROOT/'execution_plan.json', plan.model_dump())
    run_stage(ROOT/'execution_plan.json')


if __name__ == '__main__':
    main()
