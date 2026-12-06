import numpy as np
import pytest
import torch

from minimol.training.reg_length_batches import RegLengthBatchSampler


def test_length_pools_keep_every_object_once_and_do_not_mix_full_with_short():
    lengths = np.array([200]*951+[199]*31+[170]*18)
    sampler = RegLengthBatchSampler(lengths, 128, generator=torch.Generator().manual_seed(11))
    batches = list(sampler)
    assert len(batches) == len(sampler) == 9
    assert sorted(i for batch in batches for i in batch) == list(range(1000))
    assert all(0 < len(batch) <= 128 for batch in batches)
    assert all(all(lengths[i] == 200 for i in batch) or all(lengths[i] < 200 for i in batch) for batch in batches)


def test_sampler_generator_resume_reproduces_next_epoch_and_shuffles():
    lengths = [200]*30+[199]*8
    generator = torch.Generator().manual_seed(11)
    sampler = RegLengthBatchSampler(lengths, 4, generator=generator)
    first = list(sampler)
    state = generator.get_state()
    second = list(sampler)
    other = torch.Generator()
    other.set_state(state)
    resumed = RegLengthBatchSampler(lengths, 4, generator=other)
    assert list(resumed) == second
    assert first != second
    assert list(RegLengthBatchSampler(lengths, 4, generator=torch.Generator().manual_seed(11))) == first


@pytest.mark.parametrize('lengths,batch_size', [([], 4), ([0, 200], 4), ([1.5, 2.5], 4), ([200], 0)])
def test_invalid_length_or_batch_inputs_rejected(lengths, batch_size):
    with pytest.raises(ValueError):
        RegLengthBatchSampler(lengths, batch_size, generator=torch.Generator())


@pytest.mark.parametrize('recipe', ['huber', 'distribution', 'positional'])
def test_grouped_training_epoch_resume_preserves_weights_and_history(tmp_path, recipe):
    from minimol.data.normalize import LabelScaler
    from minimol.errors import MinimolError
    from minimol.training.reg_array_data import save_partition
    from minimol.training.reg_length_train import grouped_loader, train_length_recipe

    rows = [{'sequence': s, 'sequence_hash': str(i), 'group_id': str(i),
             'locus_group': str(i//2), 'y': np.array([i/7, i/9]), 'mask': np.array([True, True])}
            for i, s in enumerate(['ACGT'*8]*7+['AC', 'ACGT', 'ACGTAC'])]
    parts = {}
    for split in ['train', 'validation', 'calibration']:
        directory = tmp_path/'cache'/split
        save_partition(rows, directory)
        parts[split] = {p.stem: np.load(p, mmap_mode='r', allow_pickle=False) for p in directory.glob('*.npy')}
    scaler = LabelScaler().fit(parts['train']['y'], parts['train']['mask'])
    loader = grouped_loader(parts['train'], scaler, batch_size=4, shuffle=True, seed=11)
    assert len(loader) == 3
    assert sum(len(batch['y']) for batch in loader) == len(rows)
    params = dict(provenance={'data_sha256': 'a'*64, 'source_hashes': {'fixture': 'b'*64}},
                  split_version='unit', epochs=2, patience=0, batch_size=4)
    full, resumed = tmp_path/'full', tmp_path/'resumed'
    train_length_recipe(recipe, parts, ['A', 'B'], full, **params)
    with pytest.raises(MinimolError, match='interruption saved'):
        train_length_recipe(recipe, parts, ['A', 'B'], resumed, stop_after_epochs=1, **params)
    train_length_recipe(recipe, parts, ['A', 'B'], resumed, resume_from=resumed/'checkpoint_last.pt', **params)
    a, b = [torch.load(p/'checkpoint_last.pt', map_location='cpu', weights_only=False) for p in [full, resumed]]
    assert a['training_state']['history'] == b['training_state']['history']
    assert a['metadata']['batching_policy'] == 'reg_length_grouped_v1'
    for key, value in a['model_state'].items():
        torch.testing.assert_close(value, b['model_state'][key], atol=0, rtol=0)
