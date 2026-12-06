import copy

import numpy as np
import pytest

from minimol.evaluation.reg_scaling_screen import RECIPES, admit_profiles, compare_screen


def test_admission_enforces_time_memory_and_remaining_budget():
    profiles = {r: {'recipe': r, 'epochs_budget': 2, 'epochs_ran': 2,
        'phase_seconds': {'fit': 100}, 'elapsed_seconds': 120,
        'cuda_peak_allocated_bytes': 1024**3} for r in RECIPES}
    walls = dict.fromkeys(RECIPES, 125)
    assert admit_profiles(profiles, walls, 5000)['status'] == 'PASS'
    assert admit_profiles(profiles, walls, 1000)['status'] == 'NO_GO'
    profiles[RECIPES[0]]['cuda_peak_allocated_bytes'] = 21*1024**3
    with pytest.raises(ValueError, match='gate failed'):
        admit_profiles(profiles, walls, 5000)


def test_screen_rejects_object_drift_and_reports_single_seed():
    reference = {'report': {'seed': 11, 'data_sha256': 'data', 'held_out_thresholds': [.25]},
        'groups': np.array(['a', 'a', 'b', 'c']), 'sequence_hash': np.arange(4),
        'y': np.zeros((4, 3)), 'mask': np.ones((4, 3), bool), 'errors': np.full(4, .1)}
    candidates = {r: copy.deepcopy(reference) for r in RECIPES}
    for recipe, result in candidates.items():
        result['report'].update(recipe=recipe, epochs_budget=20, patience=5,
            source_hashes={'src': 'same'}, param_count=1000000, elapsed_seconds=100, per_assay={})
        result['errors'][:] = .09
    out = compare_screen(reference, candidates)
    assert out['old_test_reused'] is False
    assert out['seed'] == 11
    assert all(v['promising_for_more_seeds'] for v in out['comparisons'].values())
    candidates[RECIPES[0]]['y'][0, 0] = 1
    with pytest.raises(ValueError, match='objects differ'):
        compare_screen(reference, candidates)
