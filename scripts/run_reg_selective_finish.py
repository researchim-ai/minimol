#!/usr/bin/env python3
"""One bounded continuation study, actual remaining compute inherited unchanged."""
import argparse
import json
import os
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage

OUT = Path('artifacts/reg_selective_finish_v1')
CONFIG = Path('configs/evaluation/reg_selective_finish_v1.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', choices=['profile', 'control', 'tail', 'select', 'confirm', 'evaluate'])
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text())
    if args.job:
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
            raise ValueError('GPU0 only')
        from minimol.training.reg_selective_finish import (
            evaluate,
            profile,
            qualifies,
            select,
            train,
        )
        if args.job == 'profile':
            result = profile(config, OUT/'profile.json')
        elif args.job == 'select':
            result = select(OUT)
        elif args.job == 'evaluate':
            result = evaluate(config, OUT)
        elif args.job == 'confirm':
            selection = json.loads((OUT/'selection.json').read_text())
            if selection['status'] != 'PASS':
                atomic_json(OUT/'confirmation/report.json', {'status': 'NOT_RUN', 'promotion': 'NO_GO'})
                return
            admission = json.loads((OUT/'profile.json').read_text())
            result = train(config, selection['winner'], 23, admission, OUT/'confirmation')
            passed = qualifies(result['best'], selection['baseline'])
            if selection['winner'] == 'tail':
                passed = passed and qualifies(result['best'], selection['control_best'])
            result['promotion'] = 'PASS' if passed else 'NO_GO'
            atomic_json(OUT/'confirmation/report.json', result)
        else:
            result = train(config, args.job, 11, json.loads((OUT/'profile.json').read_text()), OUT/args.job)
        print(json.dumps(result), flush=True)
        return
    if OUT.exists():
        raise ValueError('stage already exists; no implicit resume/reset')
    parent, state = verify_receipts('artifacts/reg_readout_confirmation_v1')
    if state['status'] != 'completed':
        raise ValueError('source model confirmation not complete')
    remaining = parent.max_wall_seconds-state['elapsed_seconds']
    if abs(remaining-config['remaining_at_creation']) > 1e-6 or remaining < 3200:
        raise ValueError('budget lineage differs or insufficient')
    files = [str(CONFIG), 'scripts/run_reg_selective_finish.py', 'src/minimol/training/reg_selective_finish.py',
        'tests/unit/test_reg_selective_finish.py', 'docs/Reg_Selective_Finish.md',
        'artifacts/reg_readout_confirmation_v1/execution_plan.json',
        'artifacts/reg_readout_confirmation_v1/execution/status.json',
        'artifacts/reg_readout_confirmation_v1/comparison.json',
        'artifacts/reg_readout_confirmation_v1/test_predictions.npz',
        'artifacts/reg_full_author_v1/test_comparison/malinois.npz', config['initialization']]
    inputs = dict(parent.input_hashes) | {f: sha256_file(f) for f in files}
    if inputs[config['initialization']] != config['initialization_sha256']:
        raise ValueError('initial checkpoint fingerprint mismatch')
    jobs = []
    for name, cap in [('profile', 120), ('control', 850), ('tail', 950), ('select', 30), ('confirm', 950), ('evaluate', 180)]:
        if name in {'control', 'tail'}:
            outputs = [str(OUT/name/f) for f in ['report.json', 'candidate.pt', 'validation_predictions.npz']]
        else:
            outputs = [str(OUT/f)] if (f := {'profile': 'profile.json', 'select': 'selection.json',
                'confirm': 'confirmation/report.json', 'evaluate': 'comparison.json'}.get(name)) else []
        jobs.append({'name': name, 'argv': ['.venv/bin/python', 'scripts/run_reg_selective_finish.py', '--job', name],
                     'timeout_seconds': cap, 'expected_outputs': outputs})
    OUT.mkdir()
    atomic_json(OUT/'budget_ledger.json', {'parent': 'artifacts/reg_readout_confirmation_v1',
        'inherited_remaining_seconds': remaining, 'new_allocation_seconds': 0, 'gpu': '0', 'budget_reset': False})
    plan = StagePlan(gpu='0', journal_dir=str(OUT/'execution'), input_hashes=inputs,
                     max_wall_seconds=remaining, jobs=jobs)
    atomic_json(OUT/'execution_plan.json', plan.model_dump())
    run_stage(OUT/'execution_plan.json')


if __name__ == '__main__':
    main()
