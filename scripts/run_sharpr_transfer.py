#!/usr/bin/env python3
"""Bounded warm functional-transfer pilot with immutable source/data receipts."""
import argparse
import json
import os
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage

OUT = Path('artifacts/sharpr_transfer_v1')
CONFIG = Path('configs/evaluation/sharpr_transfer_v1.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit', action='store_true')
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text())
    if args.fit:
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
            raise ValueError('GPU0 only')
        from minimol.training.reg_functional_transfer import run
        print(json.dumps(run(config, OUT)), flush=True)
        return
    if OUT.exists():
        raise ValueError('transfer study exists; no implicit budget reset or retry')
    parent, state = verify_receipts('artifacts/reg_activity_corrector_v1')
    remaining = parent.max_wall_seconds-state['elapsed_seconds']
    if state['status'] != 'completed' or remaining < 1850 or abs(remaining-config['remaining_at_creation']) > 1e-6:
        raise ValueError('parent/budget lineage does not permit complete pilot')
    files = [str(CONFIG), 'src/minimol/training/reg_functional_transfer.py', 'src/minimol/data/sharpr.py',
        'scripts/run_sharpr_transfer.py', 'scripts/prepare_sharpr.py', 'scripts/fetch_sharpr.py',
        'tests/unit/test_sharpr.py', 'tests/unit/test_functional_transfer.py',
        'configs/data/sharpr_ernst2016.json', 'LICENSES/SHARPR_Attribution.md', 'docs/Reg_SHARPR_Transfer.md',
        'data/raw/sharpr_ernst2016/Scaleup_counts_sequences.zip',
        'data/processed/sharpr_v1/data.parquet', 'data/processed/sharpr_v1/manifest.json',
        'artifacts/reg_activity_corrector_v1/execution_plan.json', 'artifacts/reg_activity_corrector_v1/execution/status.json',
        'artifacts/reg_readout_probe_v1/validation_predictions.npz', config['initialization']]
    hashes = dict(parent.input_hashes) | {p: sha256_file(p) for p in files}
    if hashes[config['initialization']] != config['initialization_sha256']:
        raise ValueError('source checkpoint mismatch')
    m = json.loads(Path('data/processed/sharpr_v1/manifest.json').read_text())
    if (hashes['data/processed/sharpr_v1/data.parquet'] != config['auxiliary_data_sha256']
            or hashes['src/minimol/data/sharpr.py'] != m['importer_sha256']):
        raise ValueError('prepared source/provenance changed')
    OUT.mkdir()
    atomic_json(OUT/'budget_ledger.json', {'parent': 'artifacts/reg_activity_corrector_v1',
        'inherited_remaining_seconds': remaining, 'new_allocation_seconds': 0, 'experiment_cap_seconds': 1800,
        'gpu': '0', 'budget_reset': False})
    outputs = ['admission.json', 'selection.json', 'comparison.json', 'confirmation/report.json']
    for arm in ['none', 'gosai', 'sharpr']:
        outputs.extend([arm+'/report.json', arm+'/candidate.pt', arm+'/validation_predictions.npz'])
    plan = StagePlan(gpu='0', journal_dir=str(OUT/'execution'), max_wall_seconds=remaining,
        input_hashes=hashes, jobs=[{'name': 'transfer', 'argv': ['.venv/bin/python',
        'scripts/run_sharpr_transfer.py', '--fit'], 'timeout_seconds': 1800,
        'expected_outputs': [str(OUT/p) for p in outputs]}])
    atomic_json(OUT/'execution_plan.json', plan.model_dump())
    run_stage(OUT/'execution_plan.json')


if __name__ == '__main__':
    main()
