"""The new experiment inherits compute and never buys a new allowance implicitly."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, Path('scripts')/(name+'.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_admission_requires_both_profiles_and_remaining_budget(tmp_path, monkeypatch):
    module = load_script('admit_reg_edits')
    state = {'elapsed_seconds': 200, 'completed': {'map_profile': {}, 'paired_profile': {}}}
    plan = SimpleNamespace(max_wall_seconds=1000)
    monkeypatch.setattr(module, 'verify_receipts', lambda _: (plan, state))
    for mode in ['map', 'paired']:
        (tmp_path/mode).mkdir()
        (tmp_path/mode/'rung_5.json').write_text(json.dumps(dict(epochs=5, train_variants=22270,
            param_count=909792, best_validation_mae=.2, fit_seconds=2)))
    assert module.admission(tmp_path)['status'] == 'PASS'
    plan.max_wall_seconds = 210
    with pytest.raises(ValueError, match='runtime allowance'):
        module.admission(tmp_path)
    assert json.loads((tmp_path/'admission.json').read_text())['budget_reset'] is False
    state['completed'].pop('paired_profile')
    with pytest.raises(ValueError, match='both completed profiles'):
        module.admission(tmp_path)
