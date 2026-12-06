#!/usr/bin/env python3
"""One fixed final-only versus multi-depth probe; no implicit budget resets."""
import argparse
import json
import os
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage

OUT = Path('artifacts/reg_multidepth_v1')
CONFIG = Path('configs/evaluation/reg_multidepth_v1.json')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fit', action='store_true')
    args = p.parse_args()
    config = json.loads(CONFIG.read_text())
    if args.fit:
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
            raise ValueError('GPU0 only')
        from minimol.training.reg_multidepth import run
        print(json.dumps(run(config, OUT)), flush=True)
        return
    if OUT.exists():
        raise ValueError('study already exists; no implicit retry or reset')
    parent, state = verify_receipts('artifacts/sharpr_transfer_v1')
    remaining = parent.max_wall_seconds-state['elapsed_seconds']
    if state['status'] != 'completed' or remaining < 850 or abs(remaining-config['remaining_at_creation']) > 1e-6:
        raise ValueError('previous stage/budget lineage mismatch')
    sources = [str(CONFIG), 'src/minimol/training/reg_multidepth.py', 'scripts/run_reg_multidepth.py',
        'tests/unit/test_reg_multidepth.py', 'docs/Reg_Multidepth_Next.md',
        'docs/Reg_Multidepth_Execution.md', 'artifacts/sharpr_transfer_v1/execution_plan.json',
        'artifacts/sharpr_transfer_v1/execution/status.json', 'artifacts/sharpr_transfer_v1/comparison.json',
        config['initialization'], 'artifacts/reg_readout_confirmation_v1/test_predictions.npz',
        'artifacts/reg_full_author_v1/test_comparison/malinois.npz']
    inputs = dict(parent.input_hashes) | {s: sha256_file(s) for s in sources}
    if inputs[config['initialization']] != config['initialization_sha256']:
        raise ValueError('best source checkpoint changed')
    OUT.mkdir()
    atomic_json(OUT/'budget_ledger.json', {'parent': 'artifacts/sharpr_transfer_v1',
        'inherited_remaining_seconds': remaining, 'new_allocation_seconds': 0,
        'experiment_hard_cap_seconds': 800, 'gpu': '0', 'budget_reset': False})
    outputs = ['admission.json', 'selection.json', 'comparison.json', 'confirmation/report.json']
    for name in ['final', 'multi']:
        outputs.extend([name+'/report.json', name+'/candidate.pt', name+'/validation_predictions.npz'])
    plan = StagePlan(gpu='0', journal_dir=str(OUT/'execution'), input_hashes=inputs,
        max_wall_seconds=remaining, jobs=[{'name': 'probe', 'argv': ['.venv/bin/python',
        'scripts/run_reg_multidepth.py', '--fit'], 'timeout_seconds': 800,
        'expected_outputs': [str(OUT/s) for s in outputs]}])
    atomic_json(OUT/'execution_plan.json', plan.model_dump())
    run_stage(OUT/'execution_plan.json')


if __name__ == '__main__':
    main()
