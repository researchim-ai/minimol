"""A reduced diagnostic forks complete state and leaves the failed parent immutable."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from minimol.tracking import sha256_file
from minimol.training.reg_author_reproduction import reproduce


def clone_function():
    spec = importlib.util.spec_from_file_location('clone', Path('scripts/clone_reg_recipe_checkpoint.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.clone_bundle


def test_clone_preserves_parent_and_resumes_bitexact(tmp_path):
    torch.set_num_threads(2)
    rng = np.random.default_rng(11)
    a = {'codes': rng.integers(0, 4, (4, 32), dtype=np.uint8), 'lengths': np.full(4, 32),
        'y': np.array([[0., 0., 0.], [.5, .1, 0.], [1., 0., .2], [.1, .1, .1]]),
        'mask': np.ones((4, 3), dtype=bool),
        **{k: np.array([str(i) for i in range(4)]) for k in ['sequence_hash', 'group_id', 'locus_group']}}
    data, manifest = {'train': a, 'validation': a}, {'data_sha256': 'fixture'}
    kw = dict(provenance={'fixture': 'same'}, batch_size=2, declared_epochs=4)
    reproduce(data, manifest, tmp_path/'whole', stop_after_epochs=2, **kw)
    reproduce(data, manifest, tmp_path/'source', stop_after_epochs=1, **kw)
    names = ['checkpoint_last.pt', 'checkpoint_best.pt']
    before = {n: sha256_file(tmp_path/'source'/n) for n in names}
    clone = clone_function()
    receipt = clone(tmp_path/'source', tmp_path/'fork'/'run')
    assert receipt['next_epoch'] == 1 and receipt['declared_horizon'] == 4
    reproduce(data, manifest, tmp_path/'fork'/'run', stop_after_epochs=2, resume=True, **kw)
    x = torch.load(tmp_path/'whole/checkpoint_last.pt', weights_only=False)
    y = torch.load(tmp_path/'fork/run/checkpoint_last.pt', weights_only=False)
    for k, v in x['model_state'].items():
        torch.testing.assert_close(v, y['model_state'][k], rtol=0, atol=0)
    assert x['optimizer_state']['param_groups'][0]['author_step'] == y['optimizer_state']['param_groups'][0]['author_step']
    assert all(sha256_file(tmp_path/'source'/n) == before[n] for n in names)
    with pytest.raises(ValueError, match='already exists'):
        clone(tmp_path/'source', tmp_path/'fork/run')
