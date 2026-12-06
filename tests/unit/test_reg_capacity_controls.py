import copy

import numpy as np
import pytest

from minimol.evaluation.reg_capacity_controls import compare_controls


def results():
    def result(seed, recipe, errors, params):
        return {'report': {'seed': seed, 'recipe': recipe, 'epochs_budget': 20, 'patience': 5,
                'data_sha256': 'same', 'source_hashes': {'control_engine': 'same'},
                'held_out_thresholds': [.25, .75], 'param_count': params},
                'errors': errors, 'sequence_hash': np.arange(60).astype(str),
                'groups': np.repeat(np.arange(20).astype(str), 3),
                'y': np.zeros((60, 3)), 'mask': np.ones((60, 3), dtype=bool)}
    base = np.linspace(.08, .12, 60)
    ref = {s: result(s, 'positional', base, 699139) for s in [11, 23, 47]}
    controls = {s: {'huber_matched': result(s, 'huber_matched', base+.01, 695234),
                    'positional_huber': result(s, 'positional_huber', base+.005, 682114)} for s in ref}
    return ref, controls


def test_controls_are_development_diagnostic_with_adjusted_ci():
    ref, controls = results()
    report = compare_controls(ref, controls)
    assert report['comparisons']['huber_matched']['supports_improvement_over_control']
    assert report['comparisons']['positional_huber']['adjusted_ci975'][1] < 0
    assert not report['old_test_reused'] and report['release_decision'] == 'NOT_READY'
    assert 'Post-holdout development' in report['scope']


def test_pairing_and_source_drift_cannot_hide_behind_aggregate():
    ref, controls = results()
    changed = copy.deepcopy(controls)
    changed[23]['huber_matched']['report']['source_hashes'] = {'control_engine': 'changed'}
    with pytest.raises(ValueError, match='source'):
        compare_controls(ref, changed)
    changed = copy.deepcopy(controls)
    changed[47]['positional_huber']['groups'][0] = 'different'
    with pytest.raises(ValueError, match='paired'):
        compare_controls(ref, changed)
