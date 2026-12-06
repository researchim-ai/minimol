import random
import time

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from minimol.data.normalize import LabelScaler
from minimol.tracking import sha256_file
from minimol.training import reg_multisource as engine
from minimol.training import reg_multisource_resume as recovery
from minimol.training.checkpoint import save_checkpoint
from minimol.training.reg_endtoend_finish import FullPointReg
from minimol.training.reg_length_batches import RegLengthBatchSampler
from minimol.training.reg_length_train import grouped_loader


def ids_loader(kind):
    generator = torch.Generator().manual_seed(32)
    if kind == 'weighted':
        sampler = WeightedRandomSampler(torch.arange(1, 14).float(), 13, generator=generator)
        return DataLoader(list(range(13)), batch_size=4, sampler=sampler, generator=generator)
    sampler = RegLengthBatchSampler(np.array([20]*9+[15]*4), 4, generator=generator)
    return DataLoader(list(range(13)), batch_sampler=sampler, generator=generator)


@pytest.mark.parametrize('kind', ['grouped', 'weighted'])
@pytest.mark.parametrize('used', [0, 2, 4])
def test_replay_restores_order_including_exact_traversal_boundary(kind, used):
    stream = recovery.ReplayStream(ids_loader(kind))
    for _ in range(used):
        next(stream)
    state = stream.state_dict()
    expected = [next(stream) for _ in range(9)]
    resumed = recovery.ReplayStream(ids_loader(kind))
    resumed.load_state_dict(state)
    assert all(torch.equal(a, next(resumed)) for a in expected)


def test_checkpoint_restores_optimizer_and_all_rng_for_stochastic_updates(tmp_path):
    torch.manual_seed(4)
    np.random.seed(4)
    random.seed(4)
    model = torch.nn.Sequential(torch.nn.Linear(1, 8), torch.nn.Dropout(.3), torch.nn.Linear(8, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
    stream = recovery.ReplayStream(ids_loader('weighted'))

    def update(module, opt, loader):
        x = next(loader).float()[:, None]
        opt.zero_grad()
        loss = (module(x)-torch.rand_like(x)-np.random.rand()-random.random()).square().mean()
        loss.backward()
        opt.step()
        return float(loss.detach())

    for _ in range(2):
        update(model, optimizer, stream)
    path = tmp_path/'resume.pt'
    recovery.save_resume(path, model, optimizer, 'key', 'test', {'streams': {'data': stream.state_dict()}})
    expected = [update(model, optimizer, stream) for _ in range(6)]
    restored = torch.nn.Sequential(torch.nn.Linear(1, 8), torch.nn.Dropout(.3), torch.nn.Linear(8, 1))
    opt = torch.optim.AdamW(restored.parameters(), lr=.01)
    loader = recovery.ReplayStream(ids_loader('weighted'))
    recovery.restore(path, restored, opt, 'key', 'test', {'data': loader})
    assert [update(restored, opt, loader) for _ in range(6)] == expected
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), restored.parameters(), strict=True))
    with pytest.raises(ValueError, match='changed'):
        recovery.restore(path, restored, opt, 'different_key', 'test', {'data': loader})


@pytest.mark.parametrize('phase', ['pretrain', 'target'])
def test_real_full_model_interruption_and_resume_matches_uninterrupted_run(tmp_path, monkeypatch, phase):
    rng = np.random.default_rng(7)
    arrays = {'codes': rng.integers(0, 5, (260, 25), dtype=np.uint8),
        'lengths': np.full(260, 25, dtype=np.int32), 'y': rng.normal(size=(260, 3)).astype(np.float32),
        'mask': np.ones((260, 3), dtype=bool)}
    scaler = LabelScaler().fit(arrays['y'], arrays['mask'])
    source = tmp_path/'source.pt'
    torch.manual_seed(7)
    save_checkpoint(source, FullPointReg().eval(), None, {'scaler': scaler.state_dict(), 'test_labels_used': False})
    config = {'device': 'cpu', 'initialization': str(source), 'initialization_sha256': sha256_file(source),
        'encoder_lr': 1e-5, 'auxiliary_head_lr': 3e-4, 'target_epochs': 2,
        'pretrain_save_cycles': 1, 'target_save_steps': 1}
    admitted = {'status': 'PASS', 'pretrain_cycles': 3, 'pretrain_updates_per_arm': 9, 'target_updates_per_arm': 6}

    def inputs(*_):
        gosai = grouped_loader(arrays, scaler, batch_size=128, shuffle=True, seed=11)
        aux = dict(arrays, y=rng.normal(size=(260, 4)).astype(np.float32), mask=np.ones((260, 4), dtype=bool))
        # Fixed auxiliary measurements; source RNG is reset below for every loader construction.
        aux['y'] = np.zeros((260, 4), dtype=np.float32)
        sharpr = grouped_loader(aux, LabelScaler().fit(aux['y'], aux['mask']), batch_size=128, shuffle=True, seed=12)
        batches = []
        for batch in grouped_loader(arrays, scaler, batch_size=128, shuffle=True, seed=13):
            batches.append({'x': batch['x'], 'context': torch.arange(len(batch['x'])) % 3,
                            'target': torch.zeros(len(batch['x']))})
        generator = torch.Generator().manual_seed(13)
        lenti = DataLoader(list(range(3)), batch_size=1, generator=generator, collate_fn=lambda ids: batches[ids[0]])
        return {'train': arrays, 'validation': arrays}, {'gosai': gosai, 'sharpr': sharpr, 'lenti': lenti}, {}

    monkeypatch.setattr(engine, 'load_training', inputs)
    baseline = tmp_path/'baseline'
    recovery.train_arm(config, admitted, 'multisource', 11, baseline, time.monotonic()+120)
    real_save = recovery.save_resume

    class Interrupted(Exception):
        pass

    def stop(path, bundle, optimizer, key, current_phase, state):
        real_save(path, bundle, optimizer, key, current_phase, state)
        if current_phase == phase:
            raise Interrupted()

    monkeypatch.setattr(recovery, 'save_resume', stop)
    resumed = tmp_path/'resumed'
    with pytest.raises(Interrupted):
        recovery.train_arm(config, admitted, 'multisource', 11, resumed, time.monotonic()+120)
    monkeypatch.setattr(recovery, 'save_resume', real_save)
    report, mu = recovery.train_arm(config, admitted, 'multisource', 11, resumed, time.monotonic()+120)
    assert report['updates'] == 6
    assert np.array_equal(mu, np.load(baseline/'target/validation_predictions.npz')['mu'])
    a = torch.load(baseline/'target/resume.pt', weights_only=False)['model_state']
    b = torch.load(resumed/'target/resume.pt', weights_only=False)['model_state']
    assert all(torch.equal(a[k], b[k]) for k in a)
