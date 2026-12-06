#!/usr/bin/env python3
"""Execute a bounded reconstruction of the original author training machinery."""
import json
import os
import time
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage

PARENT = Path('artifacts/reg_common_contrast_v1')
OUT = Path('artifacts/reg_recipe_reproduction_v1')
SOURCES = ['src/minimol/training/reg_author_reproduction.py', 'scripts/train_reg_author_reproduction.py',
    'scripts/admit_reg_author_reproduction.py', 'scripts/report_reg_author_reproduction.py',
    'scripts/run_reg_author_reproduction.py', 'tests/unit/test_reg_author_reproduction.py',
    'docs/Reg_Author_Recipe_Reproduction.md', 'artifacts/reg_recipe_reproduction_v1/train_qc_audit.json',
    'artifacts/reg_method_audit_v1/cpu.json', 'artifacts/basset_transfer_audit_v1/mpra_datamodule.py',
    'artifacts/basset_transfer_audit_v1/cnn_prediction.py']


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'source_snapshot.json').exists():
        raise ValueError('reproduction already initialized')
    tick = time.monotonic()
    parent, state = verify_receipts(PARENT)
    if state['status'] != 'completed':
        raise ValueError('current candidate must finish first')
    hashes = {p: sha256_file(p) for p in SOURCES}
    inputs = dict(parent.input_hashes) | hashes
    for p in [PARENT/'execution_plan.json', PARENT/'execution/status.json',
              PARENT/'run/training_result.json', PARENT/'run/history.jsonl']:
        inputs[str(p)] = sha256_file(p)
    remaining = parent.max_wall_seconds-state['elapsed_seconds']-(time.monotonic()-tick)
    atomic_json(OUT/'source_snapshot.json', hashes)
    base = ['.venv/bin/python', 'scripts/train_reg_author_reproduction.py', '--out', str(OUT/'run')]
    plan = {'version': 2, 'gpu': '0', 'journal_dir': str(OUT/'execution'), 'input_hashes': inputs,
        'max_wall_seconds': remaining, 'jobs': [
            {'name': 'profile', 'argv': base+['--stop-after-epochs', '1'], 'timeout_seconds': 240,
             'expected_outputs': [str(OUT/'run/rung_1.json')]},
            {'name': 'admission', 'argv': ['.venv/bin/python', 'scripts/admit_reg_author_reproduction.py', '--stage', str(OUT)],
             'timeout_seconds': 30, 'expected_outputs': [str(OUT/'admission.json')]},
            {'name': 'diagnostic', 'argv': base+['--stop-after-epochs', '8', '--resume'], 'timeout_seconds': 1100,
             'expected_outputs': [str(OUT/'run/rung_8.json')]},
            {'name': 'report', 'argv': ['.venv/bin/python', 'scripts/report_reg_author_reproduction.py'], 'timeout_seconds': 30,
             'expected_outputs': [str(OUT/'report.json')]},
        ]}
    StagePlan.model_validate(plan)
    atomic_json(OUT/'execution_plan.json', plan)
    atomic_json(OUT/'status.json', {'status': 'running', 'pid': os.getpid(), 'budget_reset': False})
    run_stage(OUT/'execution_plan.json')
    atomic_json(OUT/'status.json', {'status': 'completed_diagnostic', 'budget_reset': False})


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        admission = OUT/'admission.json'
        no_go = admission.exists() and json.loads(admission.read_text()).get('status') == 'NO_GO'
        atomic_json(OUT/'status.json', {'status': 'NO_GO' if no_go else 'failed', 'error': repr(exc)})
        raise
