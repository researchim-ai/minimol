#!/usr/bin/env python3
"""Queue readout ablation after supervised controls, retaining their total R2 cap."""
import argparse
import hashlib
import json
import time
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.training.decision_workflow import atomic_json, run_stage

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--parent', required=True)
p.add_argument('--out', required=True)
a = p.parse_args()
parent, out = Path(a.parent), Path(a.out)
out.mkdir(exist_ok=False)
source_paths = ['src/minimol/models/reg_million.py', 'src/minimol/models/reg_assay_positional.py',
    'src/minimol/training/reg_million_engine.py', 'scripts/train_reg_million.py',
    'scripts/admit_reg_million.py', 'scripts/report_reg_million.py', __file__]
frozen_sources = {str(Path(path)): hashlib.sha256(Path(path).read_bytes()).hexdigest()
                  for path in source_paths}
atomic_json(out/'source_snapshot.json', frozen_sources)
atomic_json(out/'status.json', {'status': 'waiting_for_supervised_controls', 'budget_reset': False})
try:
    deadline = time.monotonic()+43200
    while time.monotonic() < deadline:
        journal = parent/'execution/status.json'
        if not journal.exists():
            time.sleep(15)
            continue
        state = json.loads(journal.read_text())
        if state['status'] != 'running':
            break
        time.sleep(15)
    else:
        raise TimeoutError('bounded architecture wait expired')
    old, state = verify_receipts(parent)
    for path, digest in frozen_sources.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError('queued architecture source changed: '+path)
    if state['status'] != 'completed':
        raise ValueError('supervised controls failed; no architecture training launched')
    remaining = old.max_wall_seconds-state['elapsed_seconds']
    if remaining < 1800:
        atomic_json(out/'status.json', {'status': 'NO_GO_BUDGET', 'remaining_seconds': remaining})
    else:
        inputs = dict(old.input_hashes)
        paths = ['src/minimol/models/reg_million.py', str(out/'source_snapshot.json'), str(parent/'execution_plan.json'), str(parent/'execution/status.json'), str(parent/'comparison.json'),
            'src/minimol/models/reg_assay_positional.py', 'src/minimol/training/reg_million_engine.py',
            'scripts/train_reg_million.py', 'scripts/admit_reg_million.py',
            'scripts/report_reg_million.py', 'scripts/follow_reg_million.py']
        for path in paths:
            inputs[path] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        template = next(j for j in old.jobs if j.name == 'seed11_positional_1m_rc')
        jobs = []
        for profile in [True, False]:
            target = str(out/('profile' if profile else 'run'))
            argv = list(template.argv)
            argv[1] = 'scripts/train_reg_million.py'
            for flag, value in [('--recipe', 'assay_positional_rc'), ('--out', target),
                                ('--epochs', '2' if profile else '60'), ('--patience', '0' if profile else '12')]:
                argv[argv.index(flag)+1] = value
            job = {'name': 'profile_assay_positional_rc' if profile else 'seed11_assay_positional_rc',
                'argv': argv, 'timeout_seconds': 900 if profile else 10800,
                'expected_outputs': [target+'/metrics.json', target+'/development_predictions.npz']}
            jobs.append(job)
            if profile:
                jobs.append({'name': 'admission', 'argv': ['.venv/bin/python', 'scripts/admit_reg_million.py',
                    '--stage', str(out), '--out', str(out/'admission.json')], 'timeout_seconds': 60,
                    'expected_outputs': [str(out/'admission.json')]})
        jobs.append({'name': 'report', 'argv': ['.venv/bin/python', 'scripts/report_reg_million.py',
            '--stage', str(out), '--parent', str(parent), '--out', str(out/'comparison.json')],
            'timeout_seconds': 300, 'expected_outputs': [str(out/'comparison.json')]})
        atomic_json(out/'execution_plan.json', {'version': 2, 'gpu': old.gpu,
            'journal_dir': str(out/'execution'), 'input_hashes': inputs,
            'max_wall_seconds': remaining, 'jobs': jobs})
        atomic_json(out/'status.json', {'status': 'running', 'parent_elapsed_seconds': state['elapsed_seconds'],
            'remaining_original_R2_seconds': remaining, 'budget_reset': False})
        result = run_stage(out/'execution_plan.json')
        atomic_json(out/'status.json', {'status': result['status'], 'budget_reset': False,
            'parent_elapsed_seconds': state['elapsed_seconds'], 'elapsed_seconds': result['elapsed_seconds']})
except Exception as exc:
    atomic_json(out/'status.json', {'status': 'failed', 'error': repr(exc)})
    raise
