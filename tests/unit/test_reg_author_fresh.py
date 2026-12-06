from pathlib import Path

import numpy as np
import pytest
import torch

from minimol.models.reg_author_fresh import AuthorFreshReg

pytestmark = pytest.mark.skipif(not Path('artifacts/specialist_sources_v1/malinois_checkpoint.pt').exists(),
                                reason='local author assets unavailable')


def test_construct_and_parameter_count():
    model = AuthorFreshReg().eval()
    x = torch.nn.functional.one_hot(torch.arange(200) % 4, 5).T.float()[None]
    construct = model.construct(x)
    torch.testing.assert_close(construct[:, :, :200], model.left[None, :, -200:])
    torch.testing.assert_close(construct[:, :, 200:400], x[:, :4])
    torch.testing.assert_close(construct[:, :, 400:], model.right[None, :, :200])
    assert sum(p.numel() for p in model.parameters()) == 4107183
    short = x[:, :, :17]
    padded = torch.nn.functional.pad(short, (0, 183), value=float('nan'))
    mask = torch.arange(200)[None] < 17
    torch.testing.assert_close(model.construct(short), model.construct(padded, mask))


def test_rung_resume_matches_uninterrupted(tmp_path):
    from minimol.training.reg_author_engine import train_author_recipe
    from minimol.training.reg_length_train import grouped_loader
    arrays = {s: {'codes': np.tile(np.arange(32, dtype=np.uint8) % 4, (3, 1)),
        'lengths': np.full(3, 32), 'y': np.tile([.2, .4, .6], (3, 1)), 'mask': np.ones((3, 3), bool),
        **{k: np.arange(3).astype(str) for k in ['sequence_hash', 'group_id', 'locus_group']}}
        for s in ['train', 'validation', 'calibration']}
    kwargs = dict(provenance={'data_sha256': 'a'*64, 'source_hashes': {'fixture': 'same'}},
                  split_version='fixture', epochs=4, patience=0, batch_size=3, loader_factory=grouped_loader)
    train_author_recipe('author_fresh', arrays, ['A', 'B', 'C'], tmp_path/'whole', **kwargs)
    train_author_recipe('author_fresh', arrays, ['A', 'B', 'C'], tmp_path/'split', stop_after_epochs=2, **kwargs)
    assert (tmp_path/'split/rung_2.json').exists()
    assert not (tmp_path/'split/metrics.json').exists()
    train_author_recipe('author_fresh', arrays, ['A', 'B', 'C'], tmp_path/'split',
                        resume_from=tmp_path/'split/checkpoint_last.pt', **kwargs)
    a = torch.load(tmp_path/'whole/checkpoint_last.pt', weights_only=False)
    b = torch.load(tmp_path/'split/checkpoint_last.pt', weights_only=False)
    # Compare actual model state, not just summary metrics.
    key = 'model_state'
    for name, value in a[key].items():
        torch.testing.assert_close(value, b[key][name], rtol=0, atol=0)
