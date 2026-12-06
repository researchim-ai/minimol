import json

import numpy as np
import pytest
import torch

from minimol.reg_cpu_calibration import brier, calibrate_cpu_bundle
from minimol.reg_tiny_runtime import TinyRegPredictor


def test_cpu_brier_is_object_macro_with_missing_assays():
    mu = torch.tensor([[0., 1.], [2., 3.]])
    scale = torch.ones_like(mu)
    y = torch.tensor([[1., 0.], [0., 0.]])
    mask = torch.tensor([[True, True], [True, False]])
    thresholds = [.25, .75]
    p = 1/(1+np.exp(-(mu.numpy()[..., None]-np.asarray(thresholds))/1.2))
    errors = (p-(y.numpy()[..., None] > np.asarray(thresholds)))**2
    expected = np.mean([errors[0].mean(), errors[1, 0].mean()])
    assert brier(mu, scale, y, mask, thresholds, 1.2) == pytest.approx(expected, abs=1e-7)


def test_cpu_derivative_fits_calibration_only_and_keeps_weights(tmp_path, monkeypatch):
    from test_reg_evidence_package import make_package

    import minimol.reg_cpu_calibration as module
    from minimol.reg_evidence_package import sha

    package = make_package(tmp_path, monkeypatch)
    cache = tmp_path/'cache'
    cache.mkdir()
    (cache/'manifest.json').write_text('{}')
    original_read = module.read

    def read(path):
        if str(path).endswith('metrics.json'):
            return {'checkpoint_sha256': 'c'*64, 'source_hashes': {'array_manifest': sha(cache/'manifest.json')}}
        return original_read(path)
    monkeypatch.setattr(module, 'read', read)
    monkeypatch.setattr(module, 'verify_receipts', lambda _: (None, {'status': 'completed'}))
    partition = {'codes': np.zeros((4, 200), dtype=np.uint8), 'lengths': np.full(4, 200, dtype=np.int32),
                 'y': np.array([[0., 1., 2.]]*4), 'mask': np.ones((4, 3), dtype=bool)}
    arrays = {name: {k: v.copy() for k, v in partition.items()} for name in ['train', 'validation', 'calibration']}
    # Deliberately different dev labels: the fitter must never see these tensors.
    arrays['validation']['y'][:] = -10
    monkeypatch.setattr(module, 'load_cache', lambda _: ({'data_sha256': 'b'*64, 'official_test_used': False}, arrays))
    fitted = []
    original_fit = module.calibrate_temperature

    def fit(mu, scale, y, mask):
        fitted.append(y.clone())
        return original_fit(mu, scale, y, mask)
    monkeypatch.setattr(module, 'calibrate_temperature', fit)
    out = tmp_path/'cpu'
    report = calibrate_cpu_bundle(package, cache, out)
    assert len(fitted) == 1
    np.testing.assert_array_equal(fitted[0].numpy(), arrays['calibration']['y'])
    assert not report['test_labels_opened'] and not report['weights_changed']
    assert not report['development_used_for_fit_or_selection']
    assert sha(out/'model.safetensors') == sha(package/'models/seed11/model.safetensors')
    assert TinyRegPredictor.load(out).manifest.calibration_device_type == 'cpu'
    assert json.loads((out/'calibration.json').read_text())['fit_split'] == 'inner_calibration'
    with pytest.raises(ValueError, match='already exists'):
        calibrate_cpu_bundle(package, cache, out)
