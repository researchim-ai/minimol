import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('reg_budget', Path(__file__).parents[2]/'scripts/admit_reg_array_budget.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_projection_includes_setup_eval_all_seeds_and_margin():
    report = {'phase_seconds': {'fit': 100}, 'elapsed_seconds': 130, 'epochs_ran': 2, 'epochs_budget': 2}
    result = module.projection(report, profile_wall=140, remaining_seconds=20000)
    assert result['projected_series_seconds'] == 9*1040*1.2
    assert result['status'] == 'PASS'
    assert module.projection(report, profile_wall=140, remaining_seconds=10000)['status'] == 'NO_GO'


@pytest.mark.parametrize('fit,elapsed,wall', [(float('nan'), 100, 110), (101, 100, 110), (100, 301, 310), (100, 130, 110)])
def test_invalid_profile_cannot_admit_matrix(fit, elapsed, wall):
    report = {'phase_seconds': {'fit': fit}, 'elapsed_seconds': elapsed, 'epochs_ran': 2, 'epochs_budget': 2}
    with pytest.raises(ValueError, match='invalid'):
        module.projection(report, profile_wall=wall, remaining_seconds=20000)
