import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import minimol.evaluation.decision_repair as receipts


@pytest.mark.parametrize(('fit', 'budget', 'expected'), [(10, 10000, 'PASS'), (10, 100, 'NO_GO'), (400, 100000, 'job_cap')])
def test_admission_checks_total_and_individual_caps(tmp_path, monkeypatch, fit, budget, expected):
    script = Path('scripts/admit_reg_supervised.py').resolve()
    root = tmp_path/'stage'
    recipes = ['positional_1m', 'positional_1m_rc']
    for recipe in recipes:
        d = root/'profiles'/recipe
        d.mkdir(parents=True)
        (d/'metrics.json').write_text(json.dumps({'recipe': recipe, 'epochs_ran': 2,
            'epochs_budget': 2, 'phase_seconds': {'fit': fit}, 'elapsed_seconds': fit+1,
            'cuda_peak_allocated_bytes': 1024**3, 'teacher_used': False}))
    audit = tmp_path/'artifacts/compact_reg_r2_audit_v1/audit.json'
    audit.parent.mkdir(parents=True)
    audit.write_text(json.dumps({'gate': 'PASS_SOURCE_PARITY'}))
    state = {'completed': {'profile_'+r: {} for r in recipes}, 'elapsed_seconds': 0,
        'attempts': [{'job': 'profile_'+r, 'elapsed_seconds': fit+2} for r in recipes]}
    monkeypatch.setattr(receipts, 'verify_receipts', lambda _: (SimpleNamespace(max_wall_seconds=budget), state))
    out = root/'admission.json'
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, 'argv', ['admit', '--stage', str(root), '--out', str(out)])
    if expected == 'PASS':
        runpy.run_path(str(script), run_name='__main__')
        assert json.loads(out.read_text())['status'] == 'PASS'
    else:
        with pytest.raises(ValueError, match='10800s' if expected == 'job_cap' else 'budget'):
            runpy.run_path(str(script), run_name='__main__')
        if expected == 'NO_GO':
            assert json.loads(out.read_text())['status'] == 'NO_GO'
