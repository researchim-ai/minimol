"""Functional-data controls: isolation, orientation, leakage and export equivalence."""
import copy
import hashlib

import numpy as np
import pandas as pd
import pytest
import torch
from torch.nn import functional as F

from minimol.training.reg_context_engine import ContextDataset, context_statistics
from minimol.training.reg_joint_functional import (
    BalancedAuxiliary,
    FunctionalReg,
    auxiliary_backward,
    guard_auxiliary,
    primary_loss,
)


def example_batch():
    torch.manual_seed(20)
    return {'x': F.one_hot(torch.randint(0, 5, (2, 24)), 5).permute(0, 2, 1).float(),
            'full_length_batch': True, 'y_raw': torch.randn(2, 3), 'y_mask': torch.ones(2, 3)}


def test_zero_auxiliary_preserves_primary_gradients_and_rng():
    a = FunctionalReg().train()
    b = copy.deepcopy(a)
    batch = example_batch()
    torch.manual_seed(23)
    primary_loss(a, batch).backward()
    expected_rng = torch.get_rng_state().clone()
    torch.manual_seed(23)
    primary_loss(b, batch).backward()
    assert auxiliary_backward(b, None, 0., 0, 11) == 0
    assert torch.equal(expected_rng, torch.get_rng_state())
    for x, y in zip(a.primary.parameters(), b.primary.parameters(), strict=True):
        if x.grad is not None:
            assert torch.equal(x.grad, y.grad)
    assert all(p.grad is None for p in b.auxiliary.parameters())


def test_auxiliary_supervises_encoder_without_primary_head_or_rng_changes():
    model = FunctionalReg().train()
    batch = example_batch()
    aux = {'x': batch['x'], 'context': torch.tensor([0, 2]), 'target': torch.tensor([1., -1.])}
    state = torch.get_rng_state().clone()
    auxiliary_backward(model, aux, .25, 1, 11)
    assert torch.equal(state, torch.get_rng_state())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.primary.encoder.parameters())
    assert all(p.grad is None for p in model.primary.head.parameters())
    assert all(p.grad is None for p in model.primary.scale_head.parameters())


def test_primary_export_and_padding_equivalence():
    model = FunctionalReg().eval()
    batch = example_batch()
    x = batch['x']
    padded = F.pad(x, (0, 8), value=17.)
    mask = torch.arange(32)[None, :].expand(2, -1) < 24
    with torch.no_grad():
        expected = model(x)[0]
        assert torch.equal(expected, model.primary(x)[0])
        assert torch.allclose(expected, model(padded, mask)[0], atol=2e-6)
    assert model.primary.parameter_count == 1762671


def metadata():
    return pd.DataFrame({'sequence': ['A'*200, 'C'*200], 'split': ['train', 'validation'],
        'group_id': ['a', 'b'], 'chromosome': ['chr1', 'chr19']})


def test_guard_rejects_groups_chromosomes_and_rc_held_identity():
    m = metadata()
    assert guard_auxiliary(m, set())['held_train_chromosomes'] == 0
    for column, value in [('group_id', 'b'), ('chromosome', 'chr7')]:
        invalid = m.copy()
        invalid.loc[0, column] = value
        with pytest.raises(ValueError):
            guard_auxiliary(invalid, set())
    with pytest.raises(ValueError):
        guard_auxiliary(m, {hashlib.sha256(('T'*200).encode()).hexdigest()})


def test_measured_orientation_targets_preserved_and_balanced_rng_independent():
    frame = pd.DataFrame({'sequence': ['A'*200, 'T'*200, 'C'*200, 'G'*200, 'A'*200, 'C'*200],
                          'context_id': [0, 0, 1, 1, 2, 2], 'activity': [1., 4., 2., 5., 3., 6.]})
    means, stds = context_statistics(frame, 3)
    data = ContextDataset(frame, means, stds)
    assert data.raw[0] != data.raw[1]
    sampler = BalancedAuxiliary(data, 20)
    state = np.random.get_state()
    b = sampler.batch(900)
    assert np.array_equal(state[1], np.random.get_state()[1])
    assert all(int((b['context'] == c).sum()) > 200 for c in range(3))
    assert torch.equal(data.collate([0, 1])['target'], torch.tensor([-1., 1.]))
