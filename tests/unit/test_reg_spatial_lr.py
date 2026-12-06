"""Factorization, exact source transfer, fresh heads and split-safe resumability."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from minimol.models.reg_author_fresh import AuthorFreshReg
from minimol.models.reg_author_transfer import PARENT
from minimol.models.reg_spatial_lr import FactorizedLinear, SpatialLRReg
from minimol.seeding import set_seed
from minimol.training.reg_spatial_lr_engine import train_spatial


def test_factorization_reconstruction_and_bias():
    torch.set_num_threads(2)
    torch.manual_seed(4)
    weight, bias = torch.randn(8, 13), torch.randn(8)
    layer = FactorizedLinear(weight, bias, 8)
    x = torch.randn(3, 13)
    torch.testing.assert_close(layer(x), torch.nn.functional.linear(x, weight, bias), atol=1e-5, rtol=1e-5)
    assert layer.energy_retained == pytest.approx(1.)
    with pytest.raises(ValueError):
        FactorizedLinear(weight, bias, 0)


def test_parent_transfer_fresh_heads_and_construct():
    torch.set_num_threads(2)
    set_seed(11)
    fresh = AuthorFreshReg().eval()
    set_seed(11)
    model = SpatialLRReg().eval()
    parent = torch.load(PARENT, weights_only=True, map_location='cpu')
    state = model.network.state_dict()
    assert model.parameter_count == 1967983
    assert model.transfer['transferred_parameters'] == 1428700
    for name, value in state.items():
        if name.startswith(('conv1.', 'conv2.', 'conv3.', 'linear1.bn_layer.')):
            torch.testing.assert_close(value, parent[name], rtol=0, atol=0)
        if name.startswith(('branched.', 'output.')):
            torch.testing.assert_close(value, fresh.network.state_dict()[name], rtol=0, atol=0)
    linear = model.network.linear1.linear
    reconstructed = linear.up.weight @ linear.down.weight
    error = (reconstructed-parent['linear1.linear.weight']).square().sum()/parent['linear1.linear.weight'].square().sum()
    assert float(error.detach()) == pytest.approx(1-model.transfer['energy_retained'], abs=2e-6)
    x = torch.nn.functional.one_hot(torch.arange(37)%4, 5).T.float()[None]
    with torch.no_grad():
        full = model.construct(x)
        expected = (model.network(full)+model.network(full.flip([1, 2])))/2
        torch.testing.assert_close(model(x), expected, rtol=0, atol=0)
        padded = torch.nn.functional.pad(x, (0, 8), value=float('nan'))
        torch.testing.assert_close(model(x), model(padded, torch.arange(45)[None] < 37), rtol=0, atol=0)


def toy():
    rng = np.random.default_rng(11)
    return {'codes': rng.integers(0, 4, (6, 32), dtype=np.uint8), 'lengths': np.full(6, 32),
        'y': rng.normal(size=(6, 3)), 'mask': np.ones((6, 3), dtype=bool),
        **{k: np.array([str(i) for i in range(6)]) for k in ['sequence_hash', 'group_id', 'locus_group']}}


def test_full_training_resume_and_test_exclusion(tmp_path):
    torch.set_num_threads(2)
    data = toy()
    arrays = {'train': data, 'validation': data}
    manifest = {'data_sha256': 'fixture', 'assays': ['a', 'b', 'c']}
    kw = dict(provenance={'fixture': 'fixed'}, reference_mae=.409193596, epochs=2, batch_size=3)
    with pytest.raises(ValueError, match='only author train'):
        train_spatial(arrays | {'test': data}, manifest, tmp_path/'bad', **kw)
    with pytest.raises(ValueError, match='singleton'):
        train_spatial(arrays, manifest, tmp_path/'badbn', **dict(kw, batch_size=5))
    train_spatial(arrays, manifest, tmp_path/'whole', **kw)
    train_spatial(arrays, manifest, tmp_path/'part', stop_after_epochs=1, **kw)
    assert not (tmp_path/'part/training_result.json').exists()
    train_spatial(arrays, manifest, tmp_path/'part', resume=True, **kw)
    a = torch.load(tmp_path/'whole/checkpoint_last.pt', weights_only=False)
    b = torch.load(tmp_path/'part/checkpoint_last.pt', weights_only=False)
    for name, value in a['model_state'].items():
        torch.testing.assert_close(value, b['model_state'][name], rtol=0, atol=0)
    assert a['metadata']['test_labels_used'] is False


def script(name):
    spec = importlib.util.spec_from_file_location(name, Path('scripts')/(name+'.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_runtime_memory_gate_and_validation_failure(tmp_path, monkeypatch):
    module = script('admit_reg_spatial_lr')
    plan = SimpleNamespace(max_wall_seconds=3400)
    monkeypatch.setattr(module, 'verify_receipts', lambda _: (plan, {'elapsed_seconds': 200, 'completed': {'profile': {}}}))
    (tmp_path/'run').mkdir()
    report = {'epochs': 1, 'training_rows': 627661, 'param_count': 1967983,
        'fit_seconds': 100, 'best_validation_mae': .5, 'cuda_peak_allocated_bytes': 4*1024**3}
    (tmp_path/'run/rung_1.json').write_text(json.dumps(report))
    assert module.admission(tmp_path)['status'] == 'PASS'
    report['fit_seconds'] = 250
    (tmp_path/'run/rung_1.json').write_text(json.dumps(report))
    with pytest.raises(ValueError):
        module.admission(tmp_path)
    module = script('evaluate_reg_spatial_lr')
    monkeypatch.setattr(module, 'verify_receipts', lambda _: (None, {'completed': {'full_fit': {}}}))
    (tmp_path/'run/training_result.json').write_text(json.dumps({'promotion': 'NO_GO'}))
    def forbidden(*args, **kwargs):
        raise AssertionError('test must stay unopened')
    monkeypatch.setattr(module, 'load_public_frame', forbidden)
    assert module.evaluate(tmp_path)['test_opened'] is False
