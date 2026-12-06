import json

import numpy as np
import pytest
import torch

from minimol.data.normalize import LabelScaler
from minimol.training.reg_array_data import ArrayRegDataset, load_cache, save_partition
from minimol.training.train_reg import RegDataset, collate_reg


def rows():
    return [{'sequence': s, 'y': np.array([i/7, i/9], dtype=np.float64),
             'mask': np.array([True, i % 2 == 0]), 'sequence_hash': str(i),
             'group_id': str(i), 'locus_group': f'locus-{i//2}'}
            for i, s in enumerate(['acgun', 'NN', 'TGCATGC', 'ACGT'])]


def cache(tmp_path):
    hashes = {}
    for name in ['train', 'validation', 'calibration']:
        hashes.update(save_partition(rows(), tmp_path/name))
    (tmp_path/'manifest.json').write_text(json.dumps({'version': 'reg_array_cache_v1',
        'official_test_used': False, 'array_hashes': hashes}))
    return load_cache(tmp_path)[1]


def test_vectorized_batches_match_original_targets_masks_padding_and_order(tmp_path):
    arrays = cache(tmp_path)['train']
    data = rows()
    scaler = LabelScaler().fit(np.stack([r['y'] for r in data]), np.stack([r['mask'] for r in data]))
    old = RegDataset(data, scaler, np.ones((len(data), 2)))
    fast = ArrayRegDataset(arrays, scaler)
    for indices in [[0, 1], [3, 2, 0], [1]]:
        reference = collate_reg([old[i] for i in indices])
        actual = fast.collate(indices)
        assert reference.keys() == actual.keys()
        for key in reference:
            torch.testing.assert_close(actual[key], reference[key], rtol=0, atol=0)


def test_cache_corruption_and_incomplete_hash_coverage_rejected(tmp_path):
    cache(tmp_path)
    p = tmp_path/'train/y.npy'
    content = p.read_bytes()
    p.write_bytes(content[:-1]+bytes([content[-1] ^ 1]))
    with pytest.raises(ValueError, match='array changed'):
        load_cache(tmp_path)
    p.write_bytes(content)
    manifest = tmp_path/'manifest.json'
    value = json.loads(manifest.read_text())
    del value['array_hashes']['train/y.npy']
    manifest.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='coverage'):
        load_cache(tmp_path)


@pytest.mark.parametrize('recipe', ['huber', 'distribution', 'positional'])
def test_array_training_matches_original_and_resumes_exactly(tmp_path, recipe):
    from minimol.errors import MinimolError
    from minimol.training.reg_array_train import train_array_recipe
    from minimol.training.train_tiny_screen import train_tiny_recipe

    arrays = cache(tmp_path/'cache')
    grouped = {name: rows() for name in arrays}
    provenance = {'data_sha256': 'a'*64, 'source_hashes': {'fixture': 'b'*64}}
    kwargs = dict(split_version='test', seed=11, epochs=2, patience=0, batch_size=2, provenance=provenance)
    original, fast, interrupted = [tmp_path/s for s in ['original', 'fast', 'interrupted']]
    baseline = train_tiny_recipe(recipe, grouped, ['A', 'B'], original, **kwargs)
    optimized = train_array_recipe(recipe, arrays, ['A', 'B'], fast, **kwargs)
    with pytest.raises(MinimolError, match='interruption saved'):
        train_array_recipe(recipe, arrays, ['A', 'B'], interrupted, stop_after_epochs=1, **kwargs)
    assert not (interrupted/'metrics.json').exists()
    train_array_recipe(recipe, arrays, ['A', 'B'], interrupted,
                       resume_from=interrupted/'checkpoint_last.pt', **kwargs)
    checkpoints = [torch.load(p/'checkpoint_last.pt', map_location='cpu', weights_only=False)
                   for p in [original, fast, interrupted]]
    for candidate in checkpoints[1:]:
        assert candidate['training_state']['history'] == checkpoints[0]['training_state']['history']
        for key, value in checkpoints[0]['model_state'].items():
            torch.testing.assert_close(value, candidate['model_state'][key], rtol=0, atol=0)
    assert baseline['development_object_macro_brier'] == optimized['development_object_macro_brier']


@pytest.mark.parametrize('recipe', ['huber', 'distribution', 'positional'])
def test_full_length_fast_path_has_same_values_and_gradients(recipe):
    import copy

    from minimol.models.tiny_screen import TinyScreen

    torch.manual_seed(21)
    original = TinyScreen(recipe, n_assays=2)
    fast = copy.deepcopy(original)
    x = torch.randn(3, 5, 32)
    rng = torch.get_rng_state()
    output = original(x, torch.ones(3, 32, dtype=torch.bool))
    values = output if isinstance(output, tuple) else (output,)
    sum(v.sum() for v in values).backward()
    torch.set_rng_state(rng)
    result = fast(x, None)
    actual = result if isinstance(result, tuple) else (result,)
    sum(v.sum() for v in actual).backward()
    for left, right in zip(values, actual, strict=True):
        torch.testing.assert_close(left, right, atol=0, rtol=0)
    for left, right in zip(original.parameters(), fast.parameters(), strict=True):
        torch.testing.assert_close(left.grad, right.grad, atol=0, rtol=0)
