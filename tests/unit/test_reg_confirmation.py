import copy
import json

import numpy as np
import pytest
import torch

from minimol.evaluation.reg_confirmation import paired_seed_confirmation, read_reg_result
from minimol.models.tiny_screen import event_probability
from minimol.tracking import sha256_file


def results():
    output = {}
    for seed in [11, 23, 47]:
        output[seed] = {}
        for recipe, factor in [('huber', 1.), ('distribution', .9), ('positional', .8)]:
            output[seed][recipe] = {
                'report': {'seed': seed, 'recipe': recipe, 'data_sha256': 'data', 'source_hashes': {'code': 'same'},
                           'epochs_budget': 20, 'patience': 5, 'held_out_thresholds': [.25, .75]},
                'errors': np.linspace(.2, .6, 12)*factor,
                'groups': np.repeat(['a', 'b', 'c', 'd'], 3), 'sequence_hash': np.array([str(i) for i in range(12)]),
                'y': np.zeros((12, 3)), 'mask': np.ones((12, 3), dtype=bool)}
    return output


def test_confirmation_uses_biological_groups_and_keeps_seed_dispersion_separate():
    report = paired_seed_confirmation(results())
    assert report['groups'] == 4 and report['objects'] == 12
    assert report['seeds'] == [11, 23, 47]
    assert report['comparisons']['positional']['pass']
    assert report['comparisons']['positional']['adjusted_ci975'][1] < 0
    assert report['release_decision'] == 'NOT_READY'


def test_missing_seed_source_drift_or_single_seed_regression_cannot_confirm():
    source = results()
    del source[47]
    with pytest.raises(ValueError, match='three'):
        paired_seed_confirmation(source)
    source = results()
    source[23]['huber']['report']['source_hashes'] = {'code': 'changed'}
    with pytest.raises(ValueError, match='identity'):
        paired_seed_confirmation(source)
    source = results()
    source[47]['positional']['errors'] = source[47]['huber']['errors']*1.01
    assert not paired_seed_confirmation(source)['comparisons']['positional']['pass']


def test_reader_recomputes_saved_scores_and_requires_interval_groups(tmp_path):
    mu = np.zeros((6, 3), dtype=np.float32)
    scale = np.ones_like(mu)
    y = np.zeros_like(mu)
    mask = np.ones_like(mu, dtype=bool)
    thresholds = np.array([.25, .75], dtype=np.float32)
    probability = event_probability(torch.from_numpy(mu), torch.from_numpy(thresholds), torch.from_numpy(scale)).numpy()
    expected = float((probability**2).mean())
    checkpoint = tmp_path/'checkpoint_best.pt'
    checkpoint.write_text('fixture')
    report = {'official_test_used': False, 'official_validation_used': False,
              'data_sha256': 'data', 'source_hashes': {'code': 'same'},
              'checkpoint_sha256': sha256_file(checkpoint), 'temperature': 1.,
              'held_out_thresholds': thresholds.tolist(), 'development_object_macro_brier': expected}
    (tmp_path/'metrics.json').write_text(json.dumps(report))
    values = dict(mu=mu, scale=scale, y=y, mask=mask, held_out_thresholds=thresholds,
                  temperature=np.array([1.]), sequence_hash=np.array([str(i) for i in range(6)]),
                  locus_group=np.array(['a', 'a', 'b', 'b', 'c', 'c']))
    np.savez(tmp_path/'development_predictions.npz', **values)
    assert len(read_reg_result(tmp_path)['errors']) == 6
    changed = copy.deepcopy(report)
    changed['development_object_macro_brier'] = .9
    (tmp_path/'metrics.json').write_text(json.dumps(changed))
    with pytest.raises(ValueError, match='Brier'):
        read_reg_result(tmp_path)
    (tmp_path/'metrics.json').write_text(json.dumps(report))
    values['locus_group'] = np.array(['']*6)
    np.savez(tmp_path/'development_predictions.npz', **values)
    with pytest.raises(ValueError, match='interval'):
        read_reg_result(tmp_path)
