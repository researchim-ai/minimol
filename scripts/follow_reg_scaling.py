#!/usr/bin/env python3
"""Wait for a frozen screen, then run two fresh seeds within its remaining budget."""
import argparse
import hashlib
import json
import time
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.training.decision_workflow import atomic_json, run_stage
from minimol.training.reg_scaling_followup import choose_followup

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--stage', required=True)
p.add_argument('--out', required=True)
a = p.parse_args()
root, out = Path(a.stage), Path(a.out)
out.mkdir(exist_ok=False)
atomic_json(out/'status.json', {'status': 'waiting_for_screen', 'old_test_reused': False})
try:
    deadline = time.monotonic()+21600
    while time.monotonic() < deadline:
        state = json.loads((root/'execution/status.json').read_text())
        if state['status'] != 'running':
            break
        time.sleep(15)
    else:
        raise TimeoutError('screen wait deadline exceeded')
    parent, state = verify_receipts(root)
    if state['status'] != 'completed':
        raise ValueError('screen failed; no follow-up launched')
    screen = json.loads((root/'screen.json').read_text())
    decision = choose_followup(screen, state, parent.max_wall_seconds)
    atomic_json(out/'admission.json', decision)
    if decision['status'] != 'PASS':
        atomic_json(out/'status.json', {'status': decision['status'], 'training_started': False})
    else:
        recipe = decision['recipe']
        inputs = dict(parent.input_hashes)
        for name in [str(root/'execution_plan.json'), str(root/'execution/status.json'),
                     str(root/'screen.json'), str(out/'admission.json'),
                     'scripts/follow_reg_scaling.py', 'src/minimol/training/reg_scaling_followup.py',
                     'scripts/report_reg_scaling_followup.py']:
            inputs[name] = hashlib.sha256(Path(name).read_bytes()).hexdigest()
        template = next(j for j in parent.jobs if j.name == 'seed11_'+recipe)
        jobs = []
        for seed in decision['seeds']:
            target = str(out/'runs'/f'seed{seed}'/recipe)
            argv = list(template.argv)
            argv[argv.index('--out')+1] = target
            argv[argv.index('--seed')+1] = str(seed)
            jobs.append({'name': f'seed{seed}_{recipe}', 'argv': argv,
                'timeout_seconds': 7200, 'expected_outputs': [target+'/metrics.json', target+'/development_predictions.npz']})
        jobs.append({'name': 'report', 'argv': ['.venv/bin/python', 'scripts/report_reg_scaling_followup.py',
            '--stage', str(out), '--screen-stage', str(root), '--out', str(out/'comparison.json')],
            'timeout_seconds': 180, 'expected_outputs': [str(out/'comparison.json')]})
        plan = {'version': 2, 'gpu': parent.gpu, 'journal_dir': str(out/'execution'),
            'input_hashes': inputs, 'max_wall_seconds': decision['remaining_seconds'], 'jobs': jobs}
        atomic_json(out/'execution_plan.json', plan)
        atomic_json(out/'status.json', {'status': 'training', 'recipe': recipe, 'budget_reset': False})
        result = run_stage(out/'execution_plan.json')
        atomic_json(out/'status.json', {'status': result['status'], 'budget_reset': False,
            'parent_elapsed_seconds': state['elapsed_seconds'], 'followup_elapsed_seconds': result['elapsed_seconds']})
except Exception as exc:
    atomic_json(out/'status.json', {'status': 'failed', 'error': repr(exc)})
    raise
