#!/usr/bin/env python3
"""Bounded GPU0 paired functional-data study, inheriting the finished HPO ledger."""
import argparse
import json
import os
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage

CONFIG = Path('configs/evaluation/reg_functional_v1.json')
OUT = Path('artifacts/reg_functional_v1')
SOURCES = [str(CONFIG), 'src/minimol/training/reg_joint_functional.py',
    'scripts/run_reg_functional.py', 'tests/unit/test_reg_joint_functional.py',
    'docs/Reg_Functional_Data_Next.md']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', choices=['profile', 'control', 'joint', 'compare', 'coordinate'], default='coordinate')
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text())
    if args.job != 'coordinate':
        from minimol.training.reg_joint_functional import compare, profile, train
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
            raise ValueError('GPU0-only execution required')
        if args.job == 'profile':
            result = profile(config, OUT/'profile.json')
        elif args.job == 'compare':
            result = compare(OUT)
        else:
            result = train(config, args.job, OUT/'profile.json', OUT/args.job)
        print(json.dumps(result), flush=True)
        return
    if OUT.exists():
        raise ValueError('functional study already exists; no implicit budget reset/relaunch')
    parent, state = verify_receipts('artifacts/expanded_hpo_v1')
    if state['status'] != 'completed':
        raise ValueError('HPO must be completed')
    remaining = parent.max_wall_seconds-state['elapsed_seconds']
    if remaining < 5100:
        raise ValueError('not enough inherited budget for bounded paired study')
    OUT.mkdir()
    hashes = dict(parent.input_hashes) | {p: sha256_file(p) for p in SOURCES}
    for path in ['artifacts/expanded_hpo_v1/execution_plan.json',
        'artifacts/expanded_hpo_v1/execution/status.json', config['initialization'],
        'artifacts/expanded_hpo_v1/trials/backbone_lr/training_result.json',
        'data/processed/lentimpra_v1/manifest.json', 'data/processed/lentimpra_v1/data.parquet',
        'data/processed/malinois_full_author_v1/manifest.json']:
        hashes[path] = sha256_file(path)
    manifest = json.loads(Path('data/processed/lentimpra_v1/manifest.json').read_text())
    # Recheck both pinned held-out source files by hash only; no labels parsed.
    for path, expected in manifest['gosai_heldout_metadata_hashes'].items():
        if sha256_file(path) != expected:
            raise ValueError('held metadata source changed')
        hashes[path] = expected
    if hashes[config['initialization']] != config['initialization_sha256']:
        raise ValueError('initialization fingerprint mismatch')
    jobs = []
    for name, timeout in [('profile', 120), ('control', 2400), ('joint', 2400), ('compare', 120)]:
        outputs = [str(OUT/('comparison.json' if name == 'compare' else 'profile.json'))]
        if name in {'control', 'joint'}:
            outputs = [str(OUT/name/f) for f in ['training_result.json', 'candidate.pt', 'validation_predictions.npz']]
        jobs.append({'name': name, 'argv': ['.venv/bin/python', 'scripts/run_reg_functional.py', '--job', name],
            'timeout_seconds': timeout, 'expected_outputs': outputs})
    plan = StagePlan(version=2, gpu='0', journal_dir=str(OUT/'execution'), input_hashes=hashes,
                     max_wall_seconds=remaining, jobs=jobs)
    atomic_json(OUT/'budget_ledger.json', {'parent': 'artifacts/expanded_hpo_v1',
        'parent_cap_seconds': parent.max_wall_seconds, 'parent_spent_seconds': state['elapsed_seconds'],
        'inherited_remaining_seconds': remaining, 'new_allocation_seconds': 0, 'budget_reset': False,
        'gpu': '0', 'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip()})
    atomic_json(OUT/'execution_plan.json', plan.model_dump())
    run_stage(OUT/'execution_plan.json')


if __name__ == '__main__':
    main()
