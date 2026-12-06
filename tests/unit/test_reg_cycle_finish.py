"""Cycle-end probing never crosses a restart or pretends a partial epoch is resumable."""
import importlib.util
import json
from pathlib import Path

import pytest
import torch

from minimol.training.reg_author_reproduction import AuthorAdam
from minimol.training.reg_cycle_finish import advance_to_cycle_end, next_cycle_end


def test_cycle_boundaries():
    assert next_cycle_end(6932, 4096) == 8192
    assert next_cycle_end(8192, 4096) == 12288
    with pytest.raises(ValueError):
        next_cycle_end(1, 0)


def test_stops_before_restart_and_preserves_original_schedule():
    model = torch.nn.Linear(2, 1)
    optimizer = AuthorAdam(model.parameters(), period=8)
    optimizer.param_groups[0]['author_step'] = 6
    batches = [dict(x=torch.ones(2, 2), y=torch.zeros(2, 1)) for _ in range(3)]
    def loss(module, batch):
        return (module(batch['x'])-batch['y']).square().mean()
    r = advance_to_cycle_end(model, optimizer, batches, loss, torch.device('cpu'), 8)
    assert r['additional_updates'] == 2
    assert optimizer.param_groups[0]['author_step'] == 8
    assert 0 < r['last_effective_lr'] < optimizer.param_groups[0]['author_base_lr']*.1
    with pytest.raises(ValueError):
        advance_to_cycle_end(model, optimizer, batches, loss, torch.device('cpu'), 9)


def test_no_test_when_endpoint_does_not_improve_best(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location('eval_cycle', Path('scripts/evaluate_reg_cycle_finish.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    (tmp_path/'run').mkdir()
    (tmp_path/'run/training_result.json').write_text(json.dumps({'promotion': 'NO_GO'}))
    monkeypatch.setattr(module, 'verify_receipts', lambda _: (None, {'completed': {'cycle_finish': {}}}))
    def forbidden(*args, **kwargs):
        raise AssertionError('test must remain unopened')
    monkeypatch.setattr(module, 'load_public_frame', forbidden)
    assert module.evaluate(tmp_path)['test_opened'] is False
