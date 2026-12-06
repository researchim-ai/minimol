"""EMA math, unchanged deployment, raw-MAE gradients and exact continuation."""
import numpy as np
import pytest
import torch
from torch import nn

from minimol.data.normalize import LabelScaler
from minimol.models.reg_gated import GatedReg
from minimol.training.checkpoint import save_checkpoint
from minimol.training.reg_array_train import make_loader
from minimol.training.reg_mae_refine import EMAReg, masked_mae, refine


def test_ema_math_and_no_average_gradients():
    source = nn.Linear(2, 1)
    model = EMAReg(source, decay=.75)
    old = model.average.weight.detach().clone()
    with torch.no_grad():
        source.weight.add_(4)
    model.update()
    torch.testing.assert_close(model.average.weight, old+1)
    assert model.updates == 1
    assert not any(p.requires_grad for p in model.average.parameters())
    assert sum(p.numel() for p in EMAReg(GatedReg()).average.parameters()) == 915375


def test_mae_resume_and_test_exclusion(tmp_path):
    torch.set_num_threads(2)
    rng = np.random.default_rng(11)
    data = {'codes': rng.integers(0, 4, (6, 32), dtype=np.uint8),
        'lengths': np.full(6, 32), 'y': rng.normal(size=(6, 3)), 'mask': np.ones((6, 3), dtype=bool),
        'sequence_hash': np.array([str(i) for i in range(6)]),
        'group_id': np.array([str(i) for i in range(6)]), 'locus_group': np.array([str(i) for i in range(6)])}
    arrays = {'train': data, 'validation': data}
    scaler = LabelScaler().fit(data['y'], data['mask'])
    init = tmp_path/'initial.pt'
    torch.manual_seed(13)
    original = GatedReg()
    save_checkpoint(init, original, None, {'model_family': 'gated_full_author_v1',
        'data_sha256': 'fixture', 'test_labels_used': False, 'scaler': scaler.state_dict()})
    kwargs = dict(initialization=init, provenance={'fixture': 'fixed'}, epochs=3, batch_size=3)
    with pytest.raises(ValueError, match='only accepts'):
        refine(arrays | {'test': data}, {'data_sha256': 'fixture'}, tmp_path/'bad', **kwargs)
    refine(arrays, {'data_sha256': 'fixture'}, tmp_path/'whole', **kwargs)
    refine(arrays, {'data_sha256': 'fixture'}, tmp_path/'part', stop_after_epochs=1, **kwargs)
    assert not (tmp_path/'part/training_result.json').exists()
    refine(arrays, {'data_sha256': 'fixture'}, tmp_path/'part', resume=True, **kwargs)
    a = torch.load(tmp_path/'whole/checkpoint_last.pt', weights_only=False)
    b = torch.load(tmp_path/'part/checkpoint_last.pt', weights_only=False)
    for k in a['model_state']:
        torch.testing.assert_close(a['model_state'][k], b['model_state'][k], rtol=0, atol=0)
    assert a['model_state']['updates'] == 6
    batch = next(iter(make_loader(data, scaler, batch_size=3)))
    original.scale_head.requires_grad_(False)
    loss = masked_mae(original, batch)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is None for p in original.scale_head.parameters())
    assert all(torch.equal(a['model_state']['student.scale_head.'+k], original.scale_head.state_dict()[k])
               for k in original.scale_head.state_dict())


def test_validation_failure_never_opens_test(tmp_path, monkeypatch):
    import importlib.util
    import json
    from pathlib import Path
    spec = importlib.util.spec_from_file_location('refine_eval', Path('scripts/evaluate_reg_mae_refine.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    (tmp_path/'run').mkdir()
    (tmp_path/'run/training_result.json').write_text(json.dumps({'promotion': 'NO_GO'}))
    monkeypatch.setattr(module, 'verify_receipts', lambda _: (None, {'completed': {'full_fit': {}}}))
    def forbidden(*args, **kwargs):
        raise AssertionError('test source must remain unopened')
    monkeypatch.setattr(module, 'load_public_frame', forbidden)
    result = module.evaluate(tmp_path)
    assert result['status'] == 'NO_GO' and result['test_opened'] is False
