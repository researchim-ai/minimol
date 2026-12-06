#!/usr/bin/env python3
"""A single800s-max frozen readout study, inheriting actual unused time."""
import argparse
import json
import os
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage

OUT = Path('artifacts/reg_activity_corrector_v1')
CONFIG = Path('configs/evaluation/reg_activity_corrector_v1.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit', action='store_true')
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text())
    if args.fit:
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
            raise ValueError('GPU0 only')
        from minimol.training.reg_activity_corrector import run
        print(json.dumps(run(config, OUT)), flush=True)
        return
    if OUT.exists():
        raise ValueError('activity study exists; no reset or implicit retry')
    parent, state = verify_receipts('artifacts/reg_selective_finish_v1')
    if state['status'] != 'completed':
        raise ValueError('previous study not complete')
    remaining = parent.max_wall_seconds-state['elapsed_seconds']
    if remaining < 850 or abs(remaining-config['remaining_at_creation']) > 1e-6:
        raise ValueError('budget lineage mismatch or insufficient time')
    sources = [str(CONFIG), 'src/minimol/training/reg_activity_corrector.py',
        'scripts/run_reg_activity_corrector.py', 'tests/unit/test_reg_activity_corrector.py',
        'docs/Reg_Activity_Corrector_Execution.md', 'docs/Reg_Activity_Aware_Next.md',
        'artifacts/reg_selective_finish_v1/execution_plan.json',
        'artifacts/reg_selective_finish_v1/execution/status.json',
        'artifacts/reg_selective_finish_v1/comparison.json',
        'artifacts/reg_readout_confirmation_v1/test_predictions.npz',
        'artifacts/reg_full_author_v1/test_comparison/malinois.npz', config['initialization']]
    hashes = dict(parent.input_hashes) | {s: sha256_file(s) for s in sources}
    if hashes[config['initialization']] != config['initialization_sha256']:
        raise ValueError('source checkpoint identity mismatch')
    OUT.mkdir()
    atomic_json(OUT/'budget_ledger.json', {'parent': 'artifacts/reg_selective_finish_v1',
        'inherited_remaining_seconds': remaining, 'new_allocation_seconds': 0, 'gpu': '0',
        'experiment_hard_cap_seconds': 800, 'budget_reset': False})
    outputs = ['comparison.json', 'selection.json', 'profile.json', 'confirmation/report.json',
               'plain/report.json', 'plain/candidate.pt', 'plain/validation_predictions.npz',
               'gated/report.json', 'gated/candidate.pt', 'gated/validation_predictions.npz']
    plan = StagePlan(gpu='0', journal_dir=str(OUT/'execution'), input_hashes=hashes,
        max_wall_seconds=remaining, jobs=[{'name': 'study', 'argv': ['.venv/bin/python',
        'scripts/run_reg_activity_corrector.py', '--fit'], 'timeout_seconds': 800,
        'expected_outputs': [str(OUT/s) for s in outputs]}])
    atomic_json(OUT/'execution_plan.json', plan.model_dump())
    run_stage(OUT/'execution_plan.json')


if __name__ == '__main__':
    main()
