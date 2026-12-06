"""Intact pretraining, task decomposition, exact resume and bounded promotion."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from minimol.models.reg_author_transfer import AuthorTransferReg
from minimol.models.reg_common_contrast import CommonContrastReg
from minimol.seeding import set_seed
from minimol.training.reg_common_contrast_engine import attach_warmup, train_common_contrast


def test_intact_features_decomposition_and_padding():
    torch.set_num_threads(2)
    set_seed(11)
    parent = AuthorTransferReg().eval()
    set_seed(11)
    model = CommonContrastReg().eval()
    assert model.parameter_count == 3901280
    x = torch.nn.functional.one_hot(torch.arange(37)%4, 5).T.float()[None]
    full = model.construct(x)
    with torch.no_grad():
        target = parent.network.nonlin(parent.network.linear1(parent.network.encode(full)))
        torch.testing.assert_close(model.shared_features(full), target, rtol=0, atol=0)
        model.initialize_target_means([.2, .5, -.1])
        torch.testing.assert_close(model(x), torch.tensor([[.2, .5, -.1]]))
        for head in [model.common, *model.cell]:
            head[-1].weight.normal_(std=.01)
        features = model.shared_features(full)
        torch.testing.assert_close(model.decode_features(features).mean(1, keepdim=True), model.common(features))
        padded = torch.nn.functional.pad(x, (0, 9), value=float('nan'))
        torch.testing.assert_close(model(x), model(padded, torch.arange(46)[None] < 37), rtol=0, atol=0)
    model.train()
    y = model(x.expand(2, -1, -1))
    y.square().mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_warmup_differential_lr_and_counter():
    a, b = torch.nn.Parameter(torch.zeros(1)), torch.nn.Parameter(torch.zeros(1))
    model = SimpleNamespace(optimizer_steps=torch.zeros((), dtype=torch.long))
    opt = torch.optim.SGD([{'params': [a], 'lr_multiplier': .1}, {'params': [b], 'lr_multiplier': 1.}], lr=.1)
    attach_warmup(opt, model, 2)
    a.grad, b.grad = torch.ones_like(a), torch.ones_like(b)
    opt.step()
    assert a.item() == pytest.approx(-.0055)
    assert b.item() == pytest.approx(-.055)
    assert all(g['lr'] == pytest.approx(.1) for g in opt.param_groups)
    assert model.optimizer_steps == 1


def test_train_resume_and_split_isolation(tmp_path):
    torch.set_num_threads(2)
    rng = np.random.default_rng(11)
    data = {'codes': rng.integers(0, 4, (6, 32), dtype=np.uint8), 'lengths': np.full(6, 32),
        'y': rng.normal(size=(6, 3)), 'mask': np.ones((6, 3), dtype=bool),
        **{k: np.array([str(i) for i in range(6)]) for k in ['sequence_hash', 'group_id', 'locus_group']}}
    arrays = {'train': data, 'validation': data}
    manifest = {'data_sha256': 'fixture', 'assays': ['a', 'b', 'c']}
    kw = dict(provenance={'fixture': 'same'}, reference_mae=.409193596, epochs=2, batch_size=3)
    with pytest.raises(ValueError, match='only author train'):
        train_common_contrast(arrays | {'test': data}, manifest, tmp_path/'bad', **kw)
    train_common_contrast(arrays, manifest, tmp_path/'whole', **kw)
    train_common_contrast(arrays, manifest, tmp_path/'part', stop_after_epochs=1, **kw)
    assert not (tmp_path/'part/training_result.json').exists()
    train_common_contrast(arrays, manifest, tmp_path/'part', resume=True, **kw)
    a = torch.load(tmp_path/'whole/checkpoint_last.pt', weights_only=False)
    b = torch.load(tmp_path/'part/checkpoint_last.pt', weights_only=False)
    for k, v in a['model_state'].items():
        torch.testing.assert_close(v, b['model_state'][k], rtol=0, atol=0)
    assert a['model_state']['optimizer_steps'] == 4


def script(name):
    spec = importlib.util.spec_from_file_location(name, Path('scripts')/(name+'.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_failed_validation_leaves_test_unopened(tmp_path, monkeypatch):
    module = script('evaluate_reg_common_contrast')
    (tmp_path/'run').mkdir()
    (tmp_path/'run/training_result.json').write_text(json.dumps({'promotion': 'NO_GO'}))
    monkeypatch.setattr(module, 'verify_receipts', lambda _: (None, {'completed': {'full_fit': {}}}))
    def forbidden(*args, **kwargs):
        raise AssertionError('test must remain unopened')
    monkeypatch.setattr(module, 'load_public_frame', forbidden)
    assert module.evaluate(tmp_path)['test_opened'] is False


def test_common_runtime_admission(tmp_path, monkeypatch):
    module = script('admit_reg_common_contrast')
    monkeypatch.setattr(module, 'verify_receipts', lambda _: (
        SimpleNamespace(max_wall_seconds=2900), {'elapsed_seconds': 100, 'completed': {'profile': {}}}))
    (tmp_path/'run').mkdir()
    report = {'epochs': 1, 'training_rows': 627661, 'param_count': 3901280,
        'fit_seconds': 50, 'best_validation_mae': .5, 'cuda_peak_allocated_bytes': 4*1024**3}
    (tmp_path/'run/rung_1.json').write_text(json.dumps(report))
    assert module.admission(tmp_path)['status'] == 'PASS'
    report['fit_seconds'] = 80
    (tmp_path/'run/rung_1.json').write_text(json.dumps(report))
    with pytest.raises(ValueError):
        module.admission(tmp_path)
