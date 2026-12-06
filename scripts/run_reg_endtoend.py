#!/usr/bin/env python3
"""Matched target fine-tuning after SHARPR versus unchanged prior."""
import argparse
import json
import os
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage

ROOT = Path('artifacts/reg_endtoend_v1')
CONFIG = Path('configs/evaluation/reg_endtoend_v1.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit', action='store_true')
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text())
    if args.fit:
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
            raise ValueError('GPU0 only')
        from minimol.training.reg_endtoend_finish import run
        print(json.dumps(run(config, ROOT)), flush=True)
        return
    if ROOT.exists():
        raise ValueError('stage already exists; no budget reset or implicit retry')
    parent, state = verify_receipts('artifacts/reg_multidepth_v1')
    _, source_state = verify_receipts('artifacts/sharpr_transfer_v1')
    remaining = parent.max_wall_seconds-state['elapsed_seconds']
    if (state['status'] != 'completed' or source_state['status'] != 'completed' or remaining < 1220
            or abs(remaining-config['remaining_at_creation']) > 1e-6):
        raise ValueError('insufficient inherited budget or incorrect provenance')
    files = [str(CONFIG), 'scripts/run_reg_endtoend.py', 'src/minimol/training/reg_endtoend_finish.py',
        'tests/unit/test_reg_endtoend_finish.py', 'docs/Reg_Endtoend_Finish.md',
        'artifacts/reg_multidepth_v1/execution_plan.json', 'artifacts/reg_multidepth_v1/execution/status.json',
        'artifacts/sharpr_transfer_v1/execution/status.json', 'artifacts/reg_readout_probe_v1/validation_predictions.npz']
    for entry in config['sources'].values():
        files.append(entry['checkpoint'])
        files.append(str(Path(entry['checkpoint']).with_name('report.json')))
    inputs = dict(parent.input_hashes) | {p: sha256_file(p) for p in files}
    for entry in config['sources'].values():
        if inputs[entry['checkpoint']] != entry['sha256']:
            raise ValueError('source identity mismatch')
    ROOT.mkdir()
    atomic_json(ROOT/'budget_ledger.json', {'parent': 'artifacts/reg_multidepth_v1',
        'inherited_remaining_seconds': remaining, 'experiment_cap_seconds': 1200,
        'new_allocation_seconds': 0, 'budget_reset': False, 'gpu': '0'})
    outputs = ['admission.json', 'selection.json', 'comparison.json', 'confirmation/report.json']
    for arm in ['none', 'sharpr']:
        outputs.extend([arm+'/report.json', arm+'/candidate.pt', arm+'/validation_predictions.npz'])
    plan = StagePlan(gpu='0', journal_dir=str(ROOT/'execution'), input_hashes=inputs,
        max_wall_seconds=remaining, jobs=[{'name': 'endtoend', 'argv': ['.venv/bin/python',
        'scripts/run_reg_endtoend.py', '--fit'], 'timeout_seconds': 1200,
        'expected_outputs': [str(ROOT/o) for o in outputs]}])
    atomic_json(ROOT/'execution_plan.json', plan.model_dump())
    run_stage(ROOT/'execution_plan.json')


if __name__ == '__main__':
    main()
