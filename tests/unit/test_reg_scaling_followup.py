import pytest

from minimol.training.reg_scaling_followup import choose_followup


def fixture():
    return ({'old_test_reused': False, 'comparisons': {
        'positional_1m': {'relative_gain_vs_699k': .015, 'parameters': 1088963, 'promising_for_more_seeds': True},
        'positional_2m': {'relative_gain_vs_699k': .02, 'parameters': 1978131, 'promising_for_more_seeds': True}}},
        {'status': 'completed', 'elapsed_seconds': 6000, 'attempts': [
            {'job': 'seed11_positional_1m', 'elapsed_seconds': 1800},
            {'job': 'seed11_positional_2m', 'elapsed_seconds': 3000}]})


def test_select_best_size_and_keep_original_remaining_budget():
    screen, state = fixture()
    r = choose_followup(screen, state)
    assert r['recipe'] == 'positional_2m'
    assert r['status'] == 'PASS'
    assert r['remaining_seconds'] == 15600
    assert r['seeds'] == [23, 47]
    state['elapsed_seconds'] = 19000
    assert choose_followup(screen, state)['status'] == 'NO_GO_BUDGET'


def test_no_fallback_to_small_model_or_failed_screen():
    screen, state = fixture()
    state['elapsed_seconds'] = 16000
    assert choose_followup(screen, state)['status'] == 'NO_GO_BUDGET'
    for value in screen['comparisons'].values():
        value['promising_for_more_seeds'] = False
    assert choose_followup(screen, state)['status'] == 'NO_PROMISING_SIZE'
    state['status'] = 'failed'
    with pytest.raises(ValueError, match='completed'):
        choose_followup(screen, state)
