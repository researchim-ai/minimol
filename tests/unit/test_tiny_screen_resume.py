import copy

import numpy as np
import pytest
import torch

from minimol.errors import MinimolError
from minimol.training.train_tiny_screen import train_tiny_recipe


def rows():
    result = {}
    for split in ['train', 'validation', 'calibration']:
        result[split] = [{'sequence': ('ACGT'*(8+i))[i:i+32],
                          'sequence_hash': f'{split}-{i}', 'group_id': f'{split}-{i}',
                          'locus_group': f'{split}-{i}', 'y': np.array([i/5, i/7, i/9], dtype=np.float32),
                          'mask': np.ones(3, dtype=bool)} for i in range(8)]
    return result


def execute(path, *, resume=False, stop=None, provenance=None):
    return train_tiny_recipe('huber', rows(), ['K562', 'HepG2', 'SK-N-SH'], path,
        split_version='test', epochs=2, patience=0, batch_size=4,
        provenance=provenance or {'data_sha256': 'a'*64, 'source_hashes': {'test': 'b'*64}},
        resume_from=path/'checkpoint_last.pt' if resume else None, stop_after_epochs=stop)


def test_tiny_recipe_epoch_resume_is_exact_and_does_not_publish_partial_metrics(tmp_path):
    full, interrupted = tmp_path/'full', tmp_path/'interrupted'
    execute(full)
    with pytest.raises(MinimolError, match='interruption saved'):
        execute(interrupted, stop=1)
    assert not (interrupted/'metrics.json').exists()
    execute(interrupted, resume=True)
    left = torch.load(full/'checkpoint_last.pt', map_location='cpu', weights_only=False)
    right = torch.load(interrupted/'checkpoint_last.pt', map_location='cpu', weights_only=False)
    assert left['training_state']['history'] == right['training_state']['history']
    for key, value in left['model_state'].items():
        torch.testing.assert_close(value, right['model_state'][key], atol=0, rtol=0)
    assert right['training_state']['step'] == 4


def test_legacy_or_changed_provenance_cannot_resume(tmp_path):
    root = tmp_path/'run'
    with pytest.raises(MinimolError, match='interruption saved'):
        execute(root, stop=1)
    changed = {'data_sha256': 'c'*64, 'source_hashes': {'test': 'b'*64}}
    with pytest.raises(MinimolError, match='metadata changed'):
        execute(root, resume=True, provenance=changed)
    blob = torch.load(root/'checkpoint_last.pt', map_location='cpu', weights_only=False)
    legacy = copy.deepcopy(blob)
    legacy['metadata'].pop('data_sha256')
    legacy['metadata'].pop('source_hashes')
    torch.save(legacy, root/'checkpoint_last.pt')
    with pytest.raises(MinimolError, match='metadata changed'):
        execute(root, resume=True)
