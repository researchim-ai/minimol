import numpy as np
import pytest
import torch

from minimol.errors import MinimolError
from minimol.models.reg_scaled import ScaledPositionalReg
from minimol.models.reg_supervised_r2 import SupervisedRegR2, reverse_valid_sequence
from minimol.training.reg_length_train import grouped_loader
from minimol.training.reg_supervised_engine import train_supervised_recipe


def test_rc_preserves_padding_and_is_an_involution():
    codes = torch.tensor([[0, 1, 2, 4, 4], [0, 1, 2, 3, 4]])
    x = torch.nn.functional.one_hot(codes, 5).permute(0, 2, 1).float()
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
    rc = reverse_valid_sequence(x, mask)
    assert rc.argmax(1).tolist() == [[1, 2, 3, 4, 4], [4, 0, 1, 2, 3]]
    torch.testing.assert_close(reverse_valid_sequence(rc, mask), x, rtol=0, atol=0)
    with pytest.raises(ValueError, match='right-contiguous'):
        reverse_valid_sequence(x, ~mask)


def test_initialization_and_canonical_inference_preserved():
    torch.manual_seed(11)
    original = ScaledPositionalReg('positional_1m').eval()
    torch.manual_seed(11)
    model = SupervisedRegR2('positional_1m_rc').eval()
    for k, v in original.state_dict().items():
        torch.testing.assert_close(v, model.state_dict()[k], rtol=0, atol=0)
    x = torch.randn(2, 5, 32)
    for a, b in zip(original(x), model(x), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_augmented_resume_preserves_full_training_state(tmp_path):
    arrays = {s: {'codes': np.tile(np.arange(32, dtype=np.uint8) % 4, (6, 1)),
        'lengths': np.full(6, 32), 'y': np.tile([.2, .4, .6], (6, 1)),
        'mask': np.ones((6, 3), bool),
        **{k: np.arange(6).astype(str) for k in ['sequence_hash', 'group_id', 'locus_group']}}
        for s in ['train', 'validation', 'calibration']}
    args = dict(provenance={'data_sha256': 'a'*64, 'source_hashes': {'fixture': 'same'}},
        split_version='fixture', epochs=2, patience=0, batch_size=3, loader_factory=grouped_loader)
    full, resumed = tmp_path/'full', tmp_path/'resumed'
    train_supervised_recipe('positional_1m_rc', arrays, ['A', 'B', 'C'], full, **args)
    with pytest.raises(MinimolError, match='interruption saved'):
        train_supervised_recipe('positional_1m_rc', arrays, ['A', 'B', 'C'], resumed, stop_after_epochs=1, **args)
    result = train_supervised_recipe('positional_1m_rc', arrays, ['A', 'B', 'C'], resumed,
        resume_from=resumed/'checkpoint_last.pt', **args)
    a, b = [torch.load(p/'checkpoint_last.pt', weights_only=False) for p in [full, resumed]]
    assert a['training_state']['history'] == b['training_state']['history']
    for k in a['model_state']:
        torch.testing.assert_close(a['model_state'][k], b['model_state'][k], rtol=0, atol=0)
    assert result['teacher_used'] is False
    assert result['rc_augmentation'] is True
