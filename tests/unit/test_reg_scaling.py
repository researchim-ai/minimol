import numpy as np
import pytest
import torch

from minimol.errors import MinimolError
from minimol.models.blocks import count_parameters
from minimol.models.reg_scaled import ScaledPositionalReg
from minimol.models.tiny_screen import TinyScreen
from minimol.training.reg_length_train import grouped_loader
from minimol.training.reg_scaling_engine import train_scaled_recipe


def test_reference_weights_outputs_and_padding_are_preserved():
    torch.manual_seed(11)
    original = TinyScreen('positional').eval()
    torch.manual_seed(11)
    scaled = ScaledPositionalReg('positional_700k').eval()
    for name, weight in original.state_dict().items():
        torch.testing.assert_close(weight, scaled.state_dict()[name], atol=0, rtol=0)
    x = torch.randn(2, 5, 32)
    mask = torch.arange(32)[None, :] < torch.tensor([20, 32])[:, None]
    with torch.no_grad():
        a, b = original(x, mask), scaled(x, mask)
        padded = scaled(torch.nn.functional.pad(x, (0, 8)), torch.nn.functional.pad(mask, (0, 8)))
    for i in range(2):
        torch.testing.assert_close(a[i], b[i], atol=0, rtol=0)
        torch.testing.assert_close(b[i], padded[i], atol=1e-6, rtol=1e-5)
    assert count_parameters(ScaledPositionalReg('positional_1m')) == 1088963
    assert count_parameters(ScaledPositionalReg('positional_2m')) == 1978131


def test_scaled_training_resume_preserves_weights(tmp_path):
    partitions = {name: {'codes': np.zeros((3, 24), dtype=np.uint8),
        'lengths': np.array([24, 20, 16]), 'y': np.tile([.2, .4, .6], (3, 1)),
        'mask': np.ones((3, 3), dtype=bool),
        **{k: np.arange(3).astype(str) for k in ['sequence_hash', 'group_id', 'locus_group']}}
        for name in ['train', 'validation', 'calibration']}
    args = dict(provenance={'data_sha256': 'a'*64, 'source_hashes': {'fixture': 'same'}},
        split_version='fixture', epochs=2, patience=0, batch_size=3,
        loader_factory=grouped_loader, pipeline='reg_length_grouped_v1')
    full, resumed = tmp_path/'full', tmp_path/'resumed'
    train_scaled_recipe('positional_1m', partitions, ['A', 'B', 'C'], full, **args)
    with pytest.raises(MinimolError, match='interruption saved'):
        train_scaled_recipe('positional_1m', partitions, ['A', 'B', 'C'], resumed,
            stop_after_epochs=1, **args)
    result = train_scaled_recipe('positional_1m', partitions, ['A', 'B', 'C'], resumed,
        resume_from=resumed/'checkpoint_last.pt', **args)
    a, b = [torch.load(p/'checkpoint_last.pt', weights_only=False) for p in [full, resumed]]
    assert a['training_state']['history'] == b['training_state']['history']
    for name, weight in a['model_state'].items():
        torch.testing.assert_close(weight, b['model_state'][name], atol=0, rtol=0)
    assert result['official_test_used'] is False
    assert result['param_count'] == 1088963
