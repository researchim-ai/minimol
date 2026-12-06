"""Correct orientation/exposure counts and uninterrupted author Adam restarts."""
import math

import numpy as np
import pytest
import torch

from minimol.data.normalize import LabelScaler
from minimol.training.reg_author_reproduction import AuthorAdam, AuthorExposureDataset, reproduce


def arrays():
    rng = np.random.default_rng(11)
    return {'codes': rng.integers(0, 4, (4, 32), dtype=np.uint8), 'lengths': np.full(4, 32),
        'y': np.array([[0., 0., 0.], [.5, .1, 0.], [1., 0., .2], [.1, .1, .1]]),
        'mask': np.ones((4, 3), dtype=bool),
        **{k: np.array([str(i) for i in range(4)]) for k in ['sequence_hash', 'group_id', 'locus_group']}}


def test_exposure_multiplicities():
    a = arrays()
    d = AuthorExposureDataset(a, LabelScaler().fit(a['y'], a['mask']))
    assert len(d) == 12 and d.active == 2
    counts = {}
    for i in range(len(d)):
        b = d.collate([i])
        key = tuple(b['y_raw'][0].tolist()), bool(b['take_rc'][0])
        counts[key] = counts.get(key, 0)+1
    for (target, rc), count in counts.items():
        assert count == (2 if max(target) >= .5 else 1)


def test_author_lr_overrides_driver_and_resumes():
    a, b = torch.nn.Parameter(torch.ones(1)), torch.nn.Parameter(torch.ones(1))
    first = AuthorAdam([a], period=4)
    rates = []
    for _ in range(3):
        a.grad = torch.ones_like(a)
        first.param_groups[0]['lr'] = 1e-9  # Generic loop driver cannot alter actual author schedule.
        first.step()
        rates.append(first.param_groups[0]['effective_lr'])
    second = AuthorAdam([b], period=4)
    second.load_state_dict(first.state_dict())
    b.data.copy_(a)
    a.grad, b.grad = torch.ones_like(a), torch.ones_like(b)
    first.step()
    second.step()
    torch.testing.assert_close(a, b, atol=0, rtol=0)
    for i, lr in enumerate(rates):
        assert lr == pytest.approx(.0032658700881052086*.5*(1+math.cos(math.pi*i/4)))


def test_reproduction_resume_and_test_exclusion(tmp_path):
    torch.set_num_threads(2)
    a = arrays()
    data = {'train': a, 'validation': a}
    manifest = {'data_sha256': 'fixture'}
    kw = dict(provenance={'fixture': 'same'}, batch_size=2, declared_epochs=4)
    with pytest.raises(ValueError, match='only public train'):
        reproduce(data | {'test': a}, manifest, tmp_path/'bad', stop_after_epochs=2, **kw)
    reproduce(data, manifest, tmp_path/'whole', stop_after_epochs=2, **kw)
    reproduce(data, manifest, tmp_path/'part', stop_after_epochs=1, **kw)
    reproduce(data, manifest, tmp_path/'part', stop_after_epochs=2, resume=True, **kw)
    x = torch.load(tmp_path/'whole/checkpoint_last.pt', weights_only=False)
    y = torch.load(tmp_path/'part/checkpoint_last.pt', weights_only=False)
    for k, v in x['model_state'].items():
        torch.testing.assert_close(v, y['model_state'][k], atol=0, rtol=0)
    assert x['optimizer_state']['param_groups'][0]['author_step'] == 12
    assert not (tmp_path/'part/training_result.json').exists()


def test_profile_admission_checks_full_exposure_identity(tmp_path, monkeypatch):
    import importlib.util
    import json
    from pathlib import Path
    from types import SimpleNamespace
    spec = importlib.util.spec_from_file_location('admit', Path('scripts/admit_reg_author_reproduction.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, 'verify_receipts', lambda _: (
        SimpleNamespace(max_wall_seconds=1500), {'elapsed_seconds': 150, 'completed': {'profile': {}}}))
    (tmp_path/'run').mkdir()
    report = {'parameters': 4107183, 'unique_train': 627661, 'examples_per_epoch': 1864212,
        'epoch_completed': 1, 'fit_seconds': 100, 'peak_bytes': 8*1024**3}
    (tmp_path/'run/rung_1.json').write_text(json.dumps(report))
    assert module.admission(tmp_path)['status'] == 'PASS'
    report['fit_seconds'] = 150
    (tmp_path/'run/rung_1.json').write_text(json.dumps(report))
    with pytest.raises(ValueError):
        module.admission(tmp_path)
