import numpy as np
import pytest
import torch

from minimol.errors import MinimolError
from minimol.models.blocks import count_parameters
from minimol.models.tiny_screen import TinyScreen
from minimol.training.reg_control_engine import train_control_recipe
from minimol.training.reg_length_train import grouped_loader, train_length_recipe


def arrays():
    return {name: {'codes': np.zeros((6, 32), dtype=np.uint8), 'lengths': np.array([32]*4+[20, 25]),
        'y': np.tile([.2, .4, .6], (6, 1)), 'mask': np.ones((6, 3), dtype=bool),
        'sequence_hash': np.arange(6).astype(str), 'group_id': np.arange(6).astype(str),
        'locus_group': np.repeat(['a', 'b', 'c'], 2)} for name in ['train', 'validation', 'calibration']}


@pytest.mark.parametrize('recipe', ['huber', 'distribution', 'positional'])
def test_control_engine_preserves_existing_recipe_math(tmp_path, recipe):
    params = dict(provenance={'data_sha256': 'a'*64, 'source_hashes': {'fixture': 'same'}},
        split_version='fixture', epochs=2, patience=0, batch_size=3)
    original, current = tmp_path/'original', tmp_path/'current'
    train_length_recipe(recipe, arrays(), ['A', 'B', 'C'], original, **params)
    train_control_recipe(recipe, arrays(), ['A', 'B', 'C'], current, loader_factory=grouped_loader,
        pipeline='reg_length_grouped_v1', **params)
    a, b = [torch.load(p/'checkpoint_last.pt', map_location='cpu', weights_only=False) for p in [original, current]]
    assert a['training_state']['history'] == b['training_state']['history']
    for key, value in a['model_state'].items():
        torch.testing.assert_close(value, b['model_state'][key], rtol=0, atol=0)


@pytest.mark.parametrize('recipe', ['huber_matched', 'positional_huber'])
def test_new_controls_resume_with_same_weights_and_budget(tmp_path, recipe):
    params = dict(provenance={'data_sha256': 'a'*64, 'source_hashes': {'fixture': 'same'}},
        split_version='fixture', epochs=2, patience=0, batch_size=3,
        loader_factory=grouped_loader, pipeline='reg_length_grouped_v1')
    full, interrupted = tmp_path/'full', tmp_path/'interrupted'
    train_control_recipe(recipe, arrays(), ['A', 'B', 'C'], full, **params)
    with pytest.raises(MinimolError, match='interruption saved'):
        train_control_recipe(recipe, arrays(), ['A', 'B', 'C'], interrupted, stop_after_epochs=1, **params)
    train_control_recipe(recipe, arrays(), ['A', 'B', 'C'], interrupted,
        resume_from=interrupted/'checkpoint_last.pt', **params)
    a, b = [torch.load(p/'checkpoint_last.pt', map_location='cpu', weights_only=False) for p in [full, interrupted]]
    assert a['training_state']['history'] == b['training_state']['history']
    for key, value in a['model_state'].items():
        torch.testing.assert_close(value, b['model_state'][key], rtol=0, atol=0)


def test_controls_match_parameter_budget():
    assert count_parameters(TinyScreen('huber_matched', n_assays=3)) == 695234
    assert count_parameters(TinyScreen('positional_huber', n_assays=3)) == 682114
