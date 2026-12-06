import pytest
import torch

from minimol.models.reg_grammar import GrammarReg


def nonzero_model():
    torch.manual_seed(17)
    model = GrammarReg().eval()
    with torch.no_grad():
        model.head[-1].weight.normal_(0, .1)
    return model


def test_padding_and_batch_composition_invariance():
    model = nonzero_model()
    x = torch.randn(1, 5, 17)
    alone = model(x)
    padded = torch.nn.functional.pad(x, (0, 16), value=float('nan'))
    batch = torch.cat([padded, torch.randn(1, 5, 33)])
    mask = torch.arange(33)[None] < torch.tensor([17, 33])[:, None]
    together = model(batch, mask)
    for a, b in zip(alone, together):
        torch.testing.assert_close(a, b[:1], atol=2e-6, rtol=2e-5)
    assert sum(p.numel() for p in model.parameters()) == 798290


def test_short_sequences_and_all_parameters_receive_finite_gradients():
    model = nonzero_model()
    mask = torch.arange(7)[None] < torch.tensor([1, 7])[:, None]
    mu, scale = model(torch.randn(2, 5, 7), mask)
    (mu.square().mean()+scale.mean()).backward()
    assert (scale > .05).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize('mask', [torch.zeros(1, 4, dtype=torch.bool),
                                  torch.tensor([[True, False, True, False]])])
def test_invalid_masks_rejected(mask):
    with pytest.raises(ValueError, match='right-contiguous'):
        GrammarReg()(torch.randn(1, 5, 4), mask)


def test_grammar_training_records_strict_identity(tmp_path):
    import numpy as np

    from minimol.training.reg_grammar_engine import train_grammar_recipe
    from minimol.training.reg_length_train import grouped_loader
    arrays = {s: {'codes': np.tile(np.arange(32, dtype=np.uint8) % 4, (3, 1)),
        'lengths': np.full(3, 32), 'y': np.tile([.2, .4, .6], (3, 1)), 'mask': np.ones((3, 3), bool),
        **{k: np.arange(3).astype(str) for k in ['sequence_hash', 'group_id', 'locus_group']}}
        for s in ['train', 'validation', 'calibration']}
    report = train_grammar_recipe('assay_positional_rc', arrays, ['A', 'B', 'C'], tmp_path/'run',
        provenance={'data_sha256': 'a'*64, 'source_hashes': {'fixture': 'same'}},
        split_version='fixture', epochs=2, patience=0, batch_size=3, loader_factory=grouped_loader)
    assert report['param_count'] == 798290
    assert report['parameter_cap'] == 1000000
    metadata = torch.load(tmp_path/'run/checkpoint_best.pt', weights_only=False)['metadata']
    assert metadata['model_family'] == 'grammar_reg_v1'
    assert metadata['channels'] == 152
