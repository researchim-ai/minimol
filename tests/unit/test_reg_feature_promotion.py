import pytest

from minimol.training.reg_feature_promotion import promotion_gate


def report():
    return {'epochs_finetuning': 24, 'param_count': 915375, 'official_test_used': False,
            'best_uncalibrated_brier': .0835, 'random_init_same_rung_brier': .0845,
            'inner_macro_mae': .395}


def test_promotion_requires_quality_and_budget():
    kwargs = dict(previous_mae=.406, remaining_seconds=10000, fit_wall_seconds=1600)
    assert promotion_gate(report(), **kwargs)['status'] == 'PASS'
    assert promotion_gate({**report(), 'best_uncalibrated_brier': .0844}, **kwargs)['status'] == 'NO_GO'
    assert promotion_gate({**report(), 'inner_macro_mae': .407}, **kwargs)['status'] == 'NO_GO'
    assert promotion_gate(report(), **{**kwargs, 'remaining_seconds': 1000})['status'] == 'NO_GO'
    assert promotion_gate(report(), **{**kwargs, 'fit_wall_seconds': 4000})['status'] == 'NO_GO'


@pytest.mark.parametrize('change', [{'official_test_used': True}, {'epochs_finetuning': 8},
                                  {'inner_macro_mae': float('nan')}])
def test_reject_incompatible_reports(change):
    with pytest.raises(ValueError):
        promotion_gate({**report(), **change}, previous_mae=.406,
                       remaining_seconds=10000, fit_wall_seconds=1600)
