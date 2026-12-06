from pathlib import Path

import numpy as np
import pytest
import torch

from minimol.training.reg_activity_sampling import activity_indices


def test_activity_duplication_masks_and_threshold():
    y = np.array([[.5, 0., 0.], [.49, .1, .2], [float('nan'), .9, .1]])
    mask = np.array([[1, 1, 1], [1, 1, 1], [0, 0, 1]], dtype=bool)
    np.testing.assert_array_equal(activity_indices(y, mask), [0, 1, 2, 0])


@pytest.mark.skipif(not Path('artifacts/basset_transfer_audit_v1/parent.pkl').exists(), reason='local weights absent')
def test_mapping_and_random_heads():
    from minimol.models.reg_author_fresh import AuthorFreshReg
    from minimol.models.reg_author_transfer import AuthorTransferReg
    torch.manual_seed(11)
    fresh = AuthorFreshReg()
    torch.manual_seed(11)
    transfer = AuthorTransferReg()
    parent = torch.load('artifacts/basset_transfer_audit_v1/parent.pkl', weights_only=True, map_location='cpu')
    for k, value in transfer.network.state_dict().items():
        if k in transfer.transfer['matched_keys']:
            torch.testing.assert_close(value, parent[k], rtol=0, atol=0)
        else:
            torch.testing.assert_close(value, fresh.network.state_dict()[k], rtol=0, atol=0)
    assert transfer.transfer['transferred_parameters'] == 3567900


@pytest.mark.skipif(not Path("artifacts/basset_transfer_audit_v1/parent.pkl").exists(), reason="local weights absent")
def test_rung_resume_matches_uninterrupted(tmp_path):
    from minimol.training.reg_activity_sampling import activity_loader
    from minimol.training.reg_transfer_engine import train_transfer_recipe
    arrays = {s: {'codes': np.tile(np.arange(32, dtype=np.uint8) % 4, (3, 1)),
        'lengths': np.full(3, 32), 'y': np.tile([.2, .4, .6], (3, 1)), 'mask': np.ones((3, 3), bool),
        **{k: np.arange(3).astype(str) for k in ['sequence_hash', 'group_id', 'locus_group']}}
        for s in ['train', 'validation', 'calibration']}
    kwargs = dict(provenance={'data_sha256': 'a'*64, 'source_hashes': {'fixture': 'same'}},
                  split_version='fixture', epochs=4, patience=0, batch_size=3, loader_factory=activity_loader)
    train_transfer_recipe('author_transfer', arrays, ['A', 'B', 'C'], tmp_path/'whole', **kwargs)
    train_transfer_recipe('author_transfer', arrays, ['A', 'B', 'C'], tmp_path/'split', stop_after_epochs=2, **kwargs)
    assert (tmp_path/'split/rung_2.json').exists()
    assert not (tmp_path/'split/metrics.json').exists()
    train_transfer_recipe('author_transfer', arrays, ['A', 'B', 'C'], tmp_path/'split',
                        resume_from=tmp_path/'split/checkpoint_last.pt', **kwargs)
    a = torch.load(tmp_path/'whole/checkpoint_last.pt', weights_only=False)
    b = torch.load(tmp_path/'split/checkpoint_last.pt', weights_only=False)
    # Compare actual model state, not just summary metrics.
    key = 'model_state'
    for name, value in a[key].items():
        torch.testing.assert_close(value, b[key][name], rtol=0, atol=0)
