import torch

from minimol.models.reg_gated import ChannelGate, GatedReg


def test_identity_gate_and_padding():
    gate = ChannelGate(144)
    x = torch.randn(2, 144, 17)
    torch.testing.assert_close(gate(x), x)
    model = GatedReg().eval()
    with torch.no_grad():
        model.head.out.weight.normal_(0, .1)
        model.scale_head.out.weight.normal_(0, .1)
    x = torch.randn(1, 5, 17)
    a = model(x)
    padded = torch.nn.functional.pad(x, (0, 10), value=float('nan'))
    mask = torch.arange(27)[None] < 17
    b = model(padded, mask)
    for aa, bb in zip(a, b):
        torch.testing.assert_close(aa, bb, atol=2e-6, rtol=2e-5)
    sum(t.square().mean() for t in b).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert sum(p.numel() for p in model.parameters()) == 915375


def test_gated_training_records_strict_identity(tmp_path):
    import numpy as np

    from minimol.training.reg_gated_engine import train_gated_recipe
    from minimol.training.reg_length_train import grouped_loader
    arrays = {s: {'codes': np.tile(np.arange(32, dtype=np.uint8) % 4, (3, 1)),
        'lengths': np.full(3, 32), 'y': np.tile([.2, .4, .6], (3, 1)), 'mask': np.ones((3, 3), bool),
        **{k: np.arange(3).astype(str) for k in ['sequence_hash', 'group_id', 'locus_group']}}
        for s in ['train', 'validation', 'calibration']}
    report = train_gated_recipe('gated_positional', arrays, ['A', 'B', 'C'], tmp_path/'run',
        provenance={'data_sha256': 'a'*64, 'source_hashes': {'fixture': 'same'}},
        split_version='fixture', epochs=2, patience=0, batch_size=3, loader_factory=grouped_loader)
    assert report['param_count'] == 915375
    assert report['parameter_cap'] == 1000000
    metadata = torch.load(tmp_path/'run/checkpoint_best.pt', weights_only=False)['metadata']
    assert metadata['model_family'] == 'gated_reg_v1'
    assert metadata['channels'] == 144
