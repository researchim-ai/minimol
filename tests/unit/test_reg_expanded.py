"""Expansion preserves fitted predictions, valid padding and optimizer schedule state."""
import numpy as np
import pytest
import torch

from minimol.data.normalize import LabelScaler
from minimol.models.reg_expanded import ExpandedReg, MultiscaleExpansion
from minimol.models.reg_gated import GatedReg
from minimol.training.checkpoint import save_checkpoint
from minimol.training.reg_expanded_engine import attach_expansion_hooks, train_expanded
from minimol.training.reg_mae_refine import EMAReg


def test_expansion_preserves_initial_predictions_and_handles_padding():
    torch.set_num_threads(2)
    torch.manual_seed(11)
    base = GatedReg().eval()
    with torch.no_grad():
        base.head.out.weight.normal_()
    model = ExpandedReg().eval()
    model.initialize_from(base)
    assert model.parameter_count == 1762671
    x = torch.nn.functional.one_hot(torch.arange(45) % 4, 5).T.float()[None]
    with torch.no_grad():
        for a, b in zip(base(x), model(x), strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        # Nonzero extension makes this an actual masking test, not only zero-init parity.
        for b in model.encoder.blocks:
            if isinstance(b, MultiscaleExpansion):
                b.output.weight.normal_(std=.01)
        full = model(x)
        padded = torch.nn.functional.pad(x, (0, 9), value=float('nan'))
        mask = torch.arange(54)[None] < 45
        for a, b in zip(full, model(padded, mask), strict=True):
            torch.testing.assert_close(a, b, atol=2e-5, rtol=1e-5)
    model.train()
    loss = model(x)[0].square().mean()
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert any(b.output.weight.grad.abs().sum() > 0 for b in model.encoder.blocks if isinstance(b, MultiscaleExpansion))


def test_optimizer_ratio_and_ema_update():
    model = EMAReg(torch.nn.Linear(1, 1))
    model.student.weight.data.zero_()
    model.student.bias.data.zero_()
    optimizer = torch.optim.SGD([{'params': [model.student.weight], 'lr_multiplier': .1},
        {'params': [model.student.bias], 'lr_multiplier': 1.}], lr=.1)
    attach_expansion_hooks(optimizer, model)
    for p in model.student.parameters():
        p.grad = torch.ones_like(p)
    optimizer.step()
    assert model.student.weight.item() == pytest.approx(-.01)
    assert model.student.bias.item() == pytest.approx(-.1)
    assert all(g['lr'] == pytest.approx(.1) for g in optimizer.param_groups)
    assert model.updates.item() == 1


def test_expanded_training_exact_resume_and_no_test_access(tmp_path):
    torch.set_num_threads(2)
    rng = np.random.default_rng(11)
    data = {'codes': rng.integers(0, 4, (6, 32), dtype=np.uint8), 'lengths': np.full(6, 32),
        'y': rng.normal(size=(6, 3)), 'mask': np.ones((6, 3), dtype=bool),
        **{k: np.array([str(i) for i in range(6)]) for k in ['sequence_hash', 'group_id', 'locus_group']}}
    arrays = {'train': data, 'validation': data}
    scaler = LabelScaler().fit(data['y'], data['mask'])
    init = tmp_path/'init.pt'
    save_checkpoint(init, GatedReg(), None, {'model_family': 'gated_full_author_v1',
        'data_sha256': 'fixture', 'test_labels_used': False, 'scaler': scaler.state_dict()})
    kw = dict(initialization=init, provenance={'fixture': 'fixed'}, epochs=3, batch_size=3)
    with pytest.raises(ValueError, match='only accepts'):
        train_expanded(arrays | {'test': data}, {'data_sha256': 'fixture'}, tmp_path/'bad', **kw)
    train_expanded(arrays, {'data_sha256': 'fixture'}, tmp_path/'whole', **kw)
    train_expanded(arrays, {'data_sha256': 'fixture'}, tmp_path/'part', stop_after_epochs=1, **kw)
    assert not (tmp_path/'part/training_result.json').exists()
    train_expanded(arrays, {'data_sha256': 'fixture'}, tmp_path/'part', resume=True, **kw)
    a = torch.load(tmp_path/'whole/checkpoint_last.pt', weights_only=False)
    b = torch.load(tmp_path/'part/checkpoint_last.pt', weights_only=False)
    for k in a['model_state']:
        torch.testing.assert_close(a['model_state'][k], b['model_state'][k], rtol=0, atol=0)


def load_script(name):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(name, Path('scripts')/(name+'.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_admission_enforces_runtime_and_memory(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    module = load_script('admit_reg_expanded')
    plan = SimpleNamespace(max_wall_seconds=6000)
    monkeypatch.setattr(module, 'verify_receipts', lambda _: (plan, {'elapsed_seconds': 200, 'completed': {'profile': {}}}))
    (tmp_path/'run').mkdir()
    report = {'epochs': 1, 'training_rows': 627661, 'param_count': 1762671,
        'fit_seconds': 200, 'best_validation_mae': .415, 'cuda_peak_allocated_bytes': 4*1024**3}
    (tmp_path/'run/rung_1.json').write_text(json.dumps(report))
    assert module.admission(tmp_path)['status'] == 'PASS'
    report['cuda_peak_allocated_bytes'] = None
    (tmp_path/'run/rung_1.json').write_text(json.dumps(report))
    with pytest.raises(ValueError):
        module.admission(tmp_path)
    report['cuda_peak_allocated_bytes'] = 4*1024**3
    report['fit_seconds'] = 300
    (tmp_path/'run/rung_1.json').write_text(json.dumps(report))
    with pytest.raises(ValueError):
        module.admission(tmp_path)


def test_expansion_rejects_test_when_validation_gate_fails(tmp_path, monkeypatch):
    import json
    module = load_script('evaluate_reg_expanded')
    (tmp_path/'run').mkdir()
    (tmp_path/'run/training_result.json').write_text(json.dumps({'promotion': 'NO_GO'}))
    monkeypatch.setattr(module, 'verify_receipts', lambda _: (None, {'completed': {'full_fit': {}}}))
    def forbidden(*args, **kwargs):
        raise AssertionError('test must not be opened')
    monkeypatch.setattr(module, 'load_public_frame', forbidden)
    assert module.evaluate(tmp_path)['test_opened'] is False
