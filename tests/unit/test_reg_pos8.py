import torch


def test_gated_training_records_strict_identity(tmp_path):
    import numpy as np

    from minimol.training.reg_length_train import grouped_loader
    from minimol.training.reg_pos8_engine import train_pos8_recipe
    arrays = {s: {'codes': np.tile(np.arange(32, dtype=np.uint8) % 4, (3, 1)),
        'lengths': np.full(3, 32), 'y': np.tile([.2, .4, .6], (3, 1)), 'mask': np.ones((3, 3), bool),
        **{k: np.arange(3).astype(str) for k in ['sequence_hash', 'group_id', 'locus_group']}}
        for s in ['train', 'validation', 'calibration']}
    report = train_pos8_recipe('pos8', arrays, ['A', 'B', 'C'], tmp_path/'run',
        provenance={'data_sha256': 'a'*64, 'source_hashes': {'fixture': 'same'}},
        split_version='fixture', epochs=2, patience=0, batch_size=3, loader_factory=grouped_loader)
    assert report['param_count'] == 998319
    assert report['parameter_cap'] == 1000000
    metadata = torch.load(tmp_path/'run/checkpoint_best.pt', weights_only=False)['metadata']
    assert metadata['model_family'] == 'pos8_reg_v1'
    assert metadata['channels'] == 144

    assert metadata['objective_version'] == 'l1_5kl_brier_v1'
    assert report['activity_l1_weight'] == 1.
    assert report['assay_kl_weight'] == 5.


def test_pos8_padding_and_short_sequences():
    from minimol.models.reg_pos8 import Pos8Reg
    model = Pos8Reg().eval()
    with torch.no_grad():
        model.head.out.weight.normal_(0, .1)
        model.scale_head.out.weight.normal_(0, .1)
    x = torch.randn(1, 5, 3)
    expected = model(x)
    padded = torch.nn.functional.pad(x, (0, 8), value=float('nan'))
    mask = torch.arange(11)[None] < 3
    actual = model(padded, mask)
    for a, b in zip(expected, actual):
        torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)
    sum(t.square().mean() for t in actual).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.encoder.n_bins == 8
