import numpy as np
import pytest

from minimol.evaluation.reg_biological_confirmation import biological_confirmation


def results():
    output = {}
    for seed in [11, 23, 47]:
        output[seed] = {}
        for name, factor in [('huber', 1.), ('distribution', .9), ('positional', .8)]:
            output[seed][name] = {'report': {'seed': seed, 'recipe': name, 'data_sha256': 'data',
                'source_hashes': {'code': 'same'}, 'epochs_budget': 20, 'patience': 5,
                'held_out_thresholds': [.25, .75], 'param_count': 700000},
                'errors': np.linspace(.2, .6, 100)*factor, 'groups': np.repeat(np.arange(20).astype(str), 5),
                'sequence_hash': np.arange(100).astype(str), 'y': np.tile([1., 0., 0.], (100, 1)),
                'mask': np.ones((100, 3), dtype=bool), 'assay_choice_correct': np.ones(100, dtype=bool),
                'assay_choice_groups': np.repeat(np.arange(20).astype(str), 5), 'per_assay_mae': [.4, .5, .6]}
    return output


def test_brier_improvement_cannot_hide_assay_choice_regression():
    data = results()
    for seed in data:
        data[seed]['positional']['assay_choice_correct'][:2] = False
    report = biological_confirmation(data)
    assert not report['comparisons']['positional']['pass']
    assert report['comparisons']['distribution']['pass']
    assert report['selected_recipe'] == 'distribution'
    assert report['release_decision'] == 'NOT_READY'


def test_one_percentage_point_boundary_is_allowed_but_no_independent_claim():
    data = results()
    for seed in data:
        data[seed]['positional']['assay_choice_correct'][0] = False
    report = biological_confirmation(data)
    assert report['selected_recipe'] == 'positional'
    assert report['development_decision'] == 'PASS_FOR_INDEPENDENT_EVALUATION'


def test_choice_object_tampering_rejected():
    data = results()
    data[23]['positional']['assay_choice_groups'][0] = 'different'
    with pytest.raises(ValueError, match='objects/groups'):
        biological_confirmation(data)
