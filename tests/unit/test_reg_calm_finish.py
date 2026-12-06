"""A cooldown preserves Adam history and changes only the declared future schedule."""
import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

from minimol.data.normalize import LabelScaler
from minimol.models.reg_author_transfer import AuthorTransferReg
from minimol.tracking import sha256_file
from minimol.training.checkpoint import save_checkpoint
from minimol.training.reg_author_reproduction import AuthorAdam
from minimol.training.reg_calm_finish import CalmAdam, calm_finish


def test_moments_and_counters_survive_new_schedule():
    a = torch.nn.Parameter(torch.ones(1))
    old = AuthorAdam([a])
    a.grad = torch.ones_like(a)
    old.step()
    b = torch.nn.Parameter(a.detach().clone())
    new = CalmAdam([b])
    new.load_state_dict(copy.deepcopy(old.state_dict()))
    torch.testing.assert_close(new.state[b]['exp_avg'], old.state[a]['exp_avg'], rtol=0, atol=0)
    for g in new.param_groups:
        g.update(calm_step=0, calm_total=2, calm_base_lr=.0003)
    rates = []
    for _ in range(2):
        b.grad = torch.ones_like(b)
        new.step()
        rates.append(new.param_groups[0]['effective_lr'])
    assert rates == [.0003, .00015]
    assert new.param_groups[0]['author_step'] == 3
    assert new.state[b]['step'].item() == 3


def test_cooldown_finite_parent_unchanged_and_no_false_promotion(tmp_path):
    torch.set_num_threads(2)
    rng = np.random.default_rng(11)
    a = {'codes': rng.integers(0, 4, (4, 32), dtype=np.uint8), 'lengths': np.full(4, 32),
        'y': rng.normal(size=(4, 3)), 'mask': np.ones((4, 3), dtype=bool),
        **{k: np.array([str(i) for i in range(4)]) for k in ['sequence_hash', 'group_id', 'locus_group']}}
    scaler = LabelScaler().fit(a['y'], a['mask'])
    model = AuthorTransferReg()
    source = tmp_path/'cycle.pt'
    save_checkpoint(source, model, AuthorAdam(model.parameters()),
        {'data_sha256': 'fixture', 'scaler': scaler.state_dict()})
    digest = sha256_file(source)
    r = calm_finish({'train': a, 'validation': a}, {'data_sha256': 'fixture'}, tmp_path/'run',
        source=source, reference_mae=1e-12, provenance={'fixture': 'same'})
    assert r['promotion'] == 'NO_GO' and r['test_read'] is False
    assert len(r['history']) == 2 and sha256_file(source) == digest
    assert not (tmp_path/'run/candidate.pt').exists()


def test_failed_gate_does_not_open_test(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location('calm_eval', Path('scripts/evaluate_reg_calm_finish.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    (tmp_path/'run').mkdir()
    (tmp_path/'run/training_result.json').write_text(json.dumps({'promotion': 'NO_GO'}))
    monkeypatch.setattr(module, 'verify_receipts', lambda _: (None, {'completed': {'calm_finish': {}}}))
    def forbidden(*args, **kwargs):
        raise AssertionError('no test access allowed')
    monkeypatch.setattr(module, 'load_public_frame', forbidden)
    assert module.evaluate(tmp_path)['test_opened'] is False
