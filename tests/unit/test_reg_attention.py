import pytest
import torch

from minimol.models.reg_attention import AttentionReg, RelativeAttentionBlock


def test_padding_batch_and_gradients():
    torch.manual_seed(11)
    model = AttentionReg().eval()
    with torch.no_grad():
        model.head.out.weight.normal_(0, .1)
        model.scale_head.out.weight.normal_(0, .1)
    x = torch.randn(1, 5, 17)
    expected = model(x)
    batch = torch.cat([torch.nn.functional.pad(x, (0, 8), value=float('nan')), torch.randn(1, 5, 25)])
    mask = torch.arange(25)[None] < torch.tensor([17, 25])[:, None]
    actual = model(batch, mask)
    for a, b in zip(expected, actual):
        torch.testing.assert_close(a, b[:1], atol=2e-6, rtol=2e-5)
    sum(v.square().mean() for v in actual).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.encoder.blocks[-1].relative_bias.grad.abs().sum() > 0
    assert sum(p.numel() for p in model.parameters()) == 823191


def test_attention_connects_distant_positions():
    block = RelativeAttentionBlock().eval()
    x = torch.randn(1, 144, 200, requires_grad=True)
    block(x)[0, 0, 0].backward()
    assert x.grad[0, :, -1].abs().sum() > 0
    with pytest.raises(ValueError, match='1..200'):
        block(torch.randn(1, 144, 201))
    with pytest.raises(ValueError, match='empty sequence'):
        block(torch.randn(1, 144, 5), torch.zeros(1, 5, dtype=torch.bool))


def test_attention_training_records_strict_identity(tmp_path):
    import numpy as np

    from minimol.training.reg_attention_engine import train_attention_recipe
    from minimol.training.reg_length_train import grouped_loader
    arrays = {s: {'codes': np.tile(np.arange(32, dtype=np.uint8) % 4, (3, 1)),
        'lengths': np.full(3, 32), 'y': np.tile([.2, .4, .6], (3, 1)), 'mask': np.ones((3, 3), bool),
        **{k: np.arange(3).astype(str) for k in ['sequence_hash', 'group_id', 'locus_group']}}
        for s in ['train', 'validation', 'calibration']}
    report = train_attention_recipe('attention_positional', arrays, ['A', 'B', 'C'], tmp_path/'run',
        provenance={'data_sha256': 'a'*64, 'source_hashes': {'fixture': 'same'}},
        split_version='fixture', epochs=2, patience=0, batch_size=3, loader_factory=grouped_loader)
    assert report['param_count'] == 823191
    assert report['parameter_cap'] == 1000000
    metadata = torch.load(tmp_path/'run/checkpoint_best.pt', weights_only=False)['metadata']
    assert metadata['model_family'] == 'attention_reg_v1'
    assert metadata['channels'] == 144
