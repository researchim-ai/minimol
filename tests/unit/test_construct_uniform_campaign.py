import runpy
from pathlib import Path

import numpy as np

from minimol.data.normalize import LabelScaler
from minimol.training.construct_reg_train import train_loader


def test_uniform_campaign_reserves_three_full_models_without_reset(monkeypatch):
    monkeypatch.syspath_prepend(str(Path('scripts').resolve()))
    module = runpy.run_path('scripts/run_construct_uniform.py')
    admit = module['admission']
    required = (59 + 120) * 300 * 1.3 + 600
    assert admit(300, required + 1, 60)['status'] == 'PASS'
    rejected = admit(300, required, 60)
    assert rejected['status'] == 'INSUFFICIENT_BUDGET'
    assert not rejected['horizon_cut']
    assert rejected['winner_encoder_seeds'] == [11, 23, 47]


def test_uniform_sampler_covers_mixed_lengths_and_activity_exactly_once():
    ar = {'codes': np.zeros((6,200), np.uint8),
          'lengths': np.array([200,145,200,145,200,145], np.int32),
          'y': np.array([[i,i,i] for i in range(6)], np.float32),
          'mask': np.ones((6,3), bool)}
    scaler = LabelScaler().fit(ar['y'], ar['mask'])
    loader = train_loader({'active_duplication':False,'batch_size':2}, ar, scaler, 11)
    actual = np.concatenate([batch['y_raw'].numpy()[:,0] for batch in loader])
    np.testing.assert_array_equal(np.sort(actual), np.arange(6))
