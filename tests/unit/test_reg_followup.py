import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location('reg_follow', Path(__file__).parents[2]/'scripts/follow_reg_confirmation.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def values():
    config = {'deadline_unix': 1000, 'prior_charged_seconds': 2000,
              'original_cap_seconds': 28800, 'maximum_work_seconds': 1800}
    status = {'status': 'completed', 'completed': {'report': {}}, 'elapsed_seconds': 20000}
    report = {'development_decision': 'PASS_FOR_INDEPENDENT_EVALUATION', 'selected_recipe': 'positional'}
    return config, status, report


def test_holdout_waits_for_complete_passing_confirmation():
    config, status, report = values()
    assert module.admission(config, status, report, now=0) == 'ready'
    assert module.admission(config, {**status, 'status': 'running'}, report, now=0) == 'waiting_for_confirmation'
    assert module.admission(config, {**status, 'status': 'failed'}, report, now=0) == 'confirmation_failed'
    assert module.admission(config, status, {**report, 'development_decision': 'NO_GO'}, now=0) == 'quality_no_go'


def test_holdout_never_resets_budget_or_extends_deadline():
    config, status, report = values()
    assert module.admission(config, status, report, now=1000) == 'deadline_reached'
    assert module.admission(config, {**status, 'elapsed_seconds': 26000}, report, now=0) == 'insufficient_original_budget'
    assert module.admission(config, {**status, 'completed': {}}, report, now=0) == 'incomplete_confirmation'
