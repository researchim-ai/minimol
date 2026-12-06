#!/usr/bin/env python3
"""Run a bounded measured-edit comparison after the existing lentiMPRA queue."""
import json
import os
import time
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage

PARENT = Path('artifacts/lentimpra_context_v1')
OUT = Path('artifacts/satmut_edits_v1')
SOURCES = ['src/minimol/data/satmut.py', 'src/minimol/models/reg_edit.py',
    'src/minimol/training/reg_edit_engine.py', 'src/minimol/evaluation/reg_edit_decisions.py',
    'src/minimol/evaluation/reg_query_replay.py', 'scripts/train_reg_edit.py',
    'scripts/admit_reg_edits.py', 'scripts/follow_reg_edits.py', 'scripts/report_reg_edits.py',
    'scripts/predict_reg_edits.py', 'scripts/audit_satmut.py', 'scripts/prepare_satmut.py', 'scripts/fetch_satmut_references.py',
    'configs/data/satmut_kircher2019.json', 'configs/data/satmut_element_split.json',
    'docs/Reg_Measured_Edit_Model.md', 'tests/unit/test_reg_edit.py', 'tests/unit/test_satmut.py',
    'tests/unit/test_reg_edit_admission.py', 'LICENSES/SatMut_Attribution.md',
    'data/processed/satmut_decision_v1/manifest.json',
    'data/processed/satmut_decision_v1/variants.parquet',
    'data/processed/satmut_decision_v1/activity_replay.parquet',
    'data/processed/satmut_decision_v1/parents.json',
    'data/raw/satmut_kircher2019/provenance.json', 'data/raw/satmut_kircher2019/references.json',
    'artifacts/reg_gated_features_v1/pretrain/encoder.pt']


def process_identity(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return {'pid': pid, 'start_token': fields[19],
                'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                'state': fields[0]}
    except FileNotFoundError:
        return None


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'source_snapshot.json').exists():
        raise ValueError('edit comparison queue already initialized')
    hashes = {p: sha256_file(p) for p in SOURCES}
    atomic_json(OUT/'source_snapshot.json', hashes)
    parent = json.loads((PARENT/'status.json').read_text())
    identity = process_identity(parent.get('pid', 300320))
    atomic_json(OUT/'status.json', {'status': 'waiting_for_lentimpra', 'budget_reset': False})
    started = time.monotonic()
    while True:
        s = json.loads((PARENT/'status.json').read_text())
        if s['status'] in {'completed', 'NO_GO'}:
            break
        now = process_identity(parent.get('pid', 300320))
        if (s['status'] in {'failed', 'NOT_RUN'} or now is None or identity is None
                or now['state'] == 'Z' or any(now[k] != identity[k] for k in ['pid', 'start_token', 'boot_id'])
                or time.monotonic()-started > 13000):
            atomic_json(OUT/'status.json', {'status': 'NOT_RUN', 'reason': 'parent failed or bounded wait expired'})
            return
        time.sleep(15)
    if not (PARENT/'execution_plan.json').exists():
        atomic_json(OUT/'status.json', {'status': 'NOT_RUN', 'reason': 'no inherited executed allowance'})
        return
    tick = time.monotonic()
    original, state = verify_receipts(PARENT)
    if any(sha256_file(p) != h for p, h in hashes.items()):
        raise ValueError('measured edit sources changed while waiting')
    inputs = dict(original.input_hashes) | hashes
    for p in [PARENT/'execution_plan.json', PARENT/'execution/status.json', PARENT/'status.json']:
        inputs[str(p)] = sha256_file(p)
    remaining = original.max_wall_seconds-state['elapsed_seconds']-(time.monotonic()-tick)
    if remaining < 900:
        atomic_json(OUT/'status.json', {'status': 'NO_GO', 'reason': 'insufficient inherited profiling reserve',
                    'remaining_seconds': remaining, 'budget_reset': False})
        return
    jobs = []
    bases = {}
    for mode in ['paired', 'map']:
        base = ['.venv/bin/python', 'scripts/train_reg_edit.py', '--out', str(OUT/mode), '--mode', mode]
        bases[mode] = base
        jobs.append({'name': f'{mode}_profile', 'argv': base+['--stop-after-epochs', '5'],
                     'timeout_seconds': 300, 'expected_outputs': [str(OUT/mode/'rung_5.json')]})
    jobs.append({'name': 'admission', 'argv': ['.venv/bin/python', 'scripts/admit_reg_edits.py', '--stage', str(OUT)],
                 'timeout_seconds': 30, 'expected_outputs': [str(OUT/'admission.json')]})
    for mode, cap in [('paired', 1800), ('map', 900)]:
        jobs.append({'name': f'{mode}_fit', 'argv': bases[mode]+['--resume'], 'timeout_seconds': cap,
            'expected_outputs': [str(OUT/mode/'result.json'), str(OUT/mode/'test_predictions.npz'),
                                 str(OUT/mode/'query_replays.json')]})
    jobs.append({'name': 'report', 'argv': ['.venv/bin/python', 'scripts/report_reg_edits.py', '--stage', str(OUT)],
                 'timeout_seconds': 60, 'expected_outputs': [str(OUT/'comparison.json')]})
    plan = {'version': 2, 'gpu': '0', 'journal_dir': str(OUT/'execution'), 'input_hashes': inputs,
            'max_wall_seconds': remaining, 'jobs': jobs}
    StagePlan.model_validate(plan)
    atomic_json(OUT/'execution_plan.json', plan)
    atomic_json(OUT/'experiment.json', {'seed': 11, 'epochs_budget': 80, 'patience': 15,
        'steps_per_epoch': 32, 'variants_per_step': 64, 'activity_rows_per_step': 32,
        'initialization': 'same feature-only Basset prior, fresh edit/activity heads',
        'parent_elapsed_seconds': state['elapsed_seconds'], 'remaining_inherited_seconds': remaining,
        'budget_reset': False, 'overlapping_wait_in_parent_elapsed': True,
        'test_used_for_selection': False, 'release_decision': 'NOT_READY'})
    atomic_json(OUT/'status.json', {'status': 'running', 'pid': os.getpid(), 'budget_reset': False})
    result = run_stage(OUT/'execution_plan.json')
    atomic_json(OUT/'status.json', {'status': result['status'], 'budget_reset': False})


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        admission = OUT/'admission.json'
        no_go = admission.exists() and json.loads(admission.read_text()).get('status') == 'NO_GO'
        atomic_json(OUT/'status.json', {'status': 'NO_GO' if no_go else 'failed', 'error': repr(exc)})
        raise
