import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import minimol.evaluation.decision_repair as receipts


@pytest.mark.parametrize('parameters', [823191, 1000001])
def test_attention_admission_enforces_hard_cap(tmp_path, monkeypatch, parameters):
    script = Path('scripts/admit_reg_attention.py').resolve()
    root = tmp_path/'stage'
    (root/'profile').mkdir(parents=True)
    (root/'profile/metrics.json').write_text(json.dumps({'recipe': 'attention_positional',
        'model_family': 'attention_reg_v1', 'epochs_budget': 2, 'epochs_ran': 2, 'phase_seconds': {'fit': 10},
        'elapsed_seconds': 11, 'param_count': parameters, 'cuda_peak_allocated_bytes': 1024**3,
        'teacher_used': False}))
    state = {'completed': {'profile_attention_positional': {}}, 'elapsed_seconds': 12,
        'attempts': [{'job': 'profile_attention_positional', 'elapsed_seconds': 12}]}
    monkeypatch.setattr(receipts, 'verify_receipts', lambda _: (SimpleNamespace(max_wall_seconds=1000), state))
    out = root/'admission.json'
    monkeypatch.setattr(sys, 'argv', ['admit', '--stage', str(root), '--out', str(out)])
    if parameters <= 1000000:
        runpy.run_path(str(script), run_name='__main__')
        assert json.loads(out.read_text())['status'] == 'PASS'
    else:
        with pytest.raises(ValueError, match='profile failed'):
            runpy.run_path(str(script), run_name='__main__')
        assert not out.exists()
