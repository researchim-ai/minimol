import numpy as np
import pytest
import torch

from minimol.errors import MinimolError
from minimol.models.reg_assay_positional import AssayPositionalReg
from minimol.models.reg_scaled import ScaledPositionalReg
from minimol.training.reg_architecture_engine import train_architecture_recipe
from minimol.training.reg_length_train import grouped_loader


def test_encoder_initialization_preserved_and_parameter_budget():
    torch.manual_seed(11)
    original = ScaledPositionalReg('positional_1m')
    torch.manual_seed(11)
    model = AssayPositionalReg()
    assert sum(p.numel() for p in model.parameters()) == 1057570
    for k, v in model.encoder.state_dict().items():
        torch.testing.assert_close(v, original.encoder.state_dict()[k], rtol=0, atol=0)


def test_pool_handles_empty_bins_and_has_assay_specific_weights():
    model = AssayPositionalReg(n_assays=2, channels=8, bins=8, projection=4)
    hidden = torch.arange(5.).reshape(1, 1, 5).expand(1, 8, 5)
    pooled = model.pool(hidden)
    assert torch.isfinite(pooled).all()
    assert torch.equal(pooled[:, :, 2], torch.zeros_like(pooled[:, :, 2]))
    model = AssayPositionalReg(n_assays=2, channels=8, bins=2, projection=4)
    with torch.no_grad():
        model.query[0].fill_(1)
        model.query[1].fill_(-1)
    assert not torch.allclose(model.pool(hidden)[:, 0], model.pool(hidden)[:, 1])


def test_nonzero_head_padding_invariance_and_all_gradients():
    model = AssayPositionalReg(n_assays=3, channels=8, bins=8, projection=8).eval()
    with torch.no_grad():
        model.head[-1].weight.normal_(0, .1)
    x = torch.randn(2, 5, 20)
    mask = torch.arange(20)[None] < torch.tensor([13, 20])[:, None]
    padded = torch.nn.functional.pad(x, (0, 11), value=1000.)
    pmask = torch.nn.functional.pad(mask, (0, 11))
    a, b = model(x, mask), model(padded, pmask)
    for v, w in zip(a, b, strict=True):
        torch.testing.assert_close(v, w, atol=2e-6, rtol=1e-5)
    loss = a[0].square().mean()+a[1].mean()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    with pytest.raises(ValueError, match='empty DNA'):
        model.pool(torch.zeros(1, 8, 4), torch.zeros(1, 4, dtype=torch.bool))


def test_new_architecture_resume_keeps_rng_and_weights(tmp_path):
    arrays = {s: {'codes': np.tile(np.arange(32, dtype=np.uint8) % 4, (6, 1)),
        'lengths': np.full(6, 32), 'y': np.tile([.2, .4, .6], (6, 1)), 'mask': np.ones((6, 3), bool),
        **{k: np.arange(6).astype(str) for k in ['sequence_hash', 'group_id', 'locus_group']}}
        for s in ['train', 'validation', 'calibration']}
    args = dict(provenance={'data_sha256': 'a'*64, 'source_hashes': {'fixture': 'same'}},
        split_version='fixture', epochs=2, patience=0, batch_size=3, loader_factory=grouped_loader)
    full, resumed = tmp_path/'full', tmp_path/'resumed'
    train_architecture_recipe('assay_positional_rc', arrays, ['A', 'B', 'C'], full, **args)
    with pytest.raises(MinimolError, match='interruption saved'):
        train_architecture_recipe('assay_positional_rc', arrays, ['A', 'B', 'C'], resumed, stop_after_epochs=1, **args)
    train_architecture_recipe('assay_positional_rc', arrays, ['A', 'B', 'C'], resumed,
        resume_from=resumed/'checkpoint_last.pt', **args)
    a, b = [torch.load(p/'checkpoint_last.pt', weights_only=False) for p in [full, resumed]]
    assert a['training_state']['history'] == b['training_state']['history']
    for k in a['model_state']:
        torch.testing.assert_close(a['model_state'][k], b['model_state'][k], rtol=0, atol=0)
